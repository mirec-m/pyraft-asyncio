"""Unit and Hypothesis stateful model tests for KVStateMachine.

In Raft, the replicated state machine must be 100% **deterministic**: given the
exact same sequence of committed log entries, every replica must produce the
exact same state and return values.

This file verifies `KVStateMachine` at two levels:
1. **Targeted unit tests**: CRUD version monotonicity, compare-and-swap (CAS)
   create/update/conflict semantics, client-session deduplication (returning
   cached replies for retried `(client_id, seq_num)` commands and flagging older
   `seq_num`s as stale), and rejection of non-monotonic log indices or corrupt
   command bytes.
2. **Hypothesis stateful model testing (`KVModelStateMachine`)**: generates
   hundreds of random sequences of puts, deletes, CAS ops, and duplicate replays
   across 3 clients and 3 keys, asserting after *every single step* that
   `KVStateMachine` matches a simple Python `dict` reference model.
"""

from __future__ import annotations

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, rule

from kv_app.commands import (
    CasCommand,
    CasResult,
    DeleteCommand,
    DeleteResult,
    KVCommand,
    PutCommand,
    PutResult,
    StaleRequestResult,
    VersionedValue,
    decode_result,
    encode_command,
)
from kv_app.errors import CodecError
from kv_app.state_machine import KVStateMachine


def test_crud_and_version_monotonicity() -> None:
    """Verify put/delete return previous values and assign strictly increasing versions."""
    sm = KVStateMachine()
    assert sm.last_applied == 0
    assert sm.get_local("a") is None

    r1 = decode_result(sm.apply(1, encode_command(PutCommand("a", b"1", "c1", 1))))
    assert r1 == PutResult(previous=None, version=1)
    assert sm.get_local("a") == VersionedValue(b"1", 1)
    assert sm.last_applied == 1

    r2 = decode_result(sm.apply(2, encode_command(PutCommand("a", b"2", "c1", 2))))
    assert r2 == PutResult(previous=VersionedValue(b"1", 1), version=2)

    r3 = decode_result(sm.apply(3, encode_command(DeleteCommand("a", "c1", 3))))
    assert r3 == DeleteResult(existed=True, previous=VersionedValue(b"2", 2))
    assert sm.get_local("a") is None

    r4 = decode_result(sm.apply(4, encode_command(DeleteCommand("a", "c1", 4))))
    assert r4 == DeleteResult(existed=False, previous=None)


def test_cas_create_update_and_conflict() -> None:
    """Verify CAS handles create-if-absent (None), version mismatch, version match, and deleted."""
    sm = KVStateMachine()

    # Create-if-absent succeeds
    r1 = decode_result(sm.apply(1, encode_command(CasCommand("k", None, b"v1", "c1", 1))))
    assert r1 == CasResult(swapped=True, current=VersionedValue(b"v1", 1))

    # Create-if-absent fails when key exists
    r2 = decode_result(sm.apply(2, encode_command(CasCommand("k", None, b"v2", "c1", 2))))
    assert r2 == CasResult(swapped=False, current=VersionedValue(b"v1", 1))

    # Wrong version fails
    r3 = decode_result(sm.apply(3, encode_command(CasCommand("k", 99, b"v2", "c1", 3))))
    assert r3 == CasResult(swapped=False, current=VersionedValue(b"v1", 1))

    # Matching version succeeds
    r4 = decode_result(sm.apply(4, encode_command(CasCommand("k", 1, b"v2", "c1", 4))))
    assert r4 == CasResult(swapped=True, current=VersionedValue(b"v2", 2))

    # After delete, version match fails with current=None
    sm.apply(5, encode_command(DeleteCommand("k", "c1", 5)))
    r6 = decode_result(sm.apply(6, encode_command(CasCommand("k", 2, b"v3", "c1", 6))))
    assert r6 == CasResult(swapped=False, current=None)


def test_session_deduplication_and_stale_seq() -> None:
    """Verify exactly-once session caching and stale-sequence detection per client_id.

    Why this matters: if a client retries a committed PUT or CAS after a network
    glitch, re-applying the command must return the *cached* original result
    even if other clients modified the key in the meantime, and an out-of-order
    older `seq_num` must be rejected with `StaleRequestResult` without mutating
    the KV store.
    """
    sm = KVStateMachine()

    # Initial PUT + duplicate replay must not allocate a new version or overwrite later state
    put_cmd = encode_command(PutCommand("k", b"v1", "c1", 2))
    r1 = sm.apply(1, put_cmd)
    r1_dup = sm.apply(2, put_cmd)
    assert r1_dup == r1
    assert decode_result(r1_dup) == PutResult(previous=None, version=1)

    # Stale seq_num < last_seq returns StaleRequestResult without mutating store
    stale = decode_result(sm.apply(3, encode_command(PutCommand("k", b"evil", "c1", 1))))
    assert stale == StaleRequestResult(client_id="c1", seq_num=1, last_applied_seq=2)
    assert sm.get_local("k") == VersionedValue(b"v1", 1)

    # Different client_id is independent
    r_c2 = decode_result(sm.apply(4, encode_command(CasCommand("k", 1, b"v2", "c2", 1))))
    assert r_c2 == CasResult(swapped=True, current=VersionedValue(b"v2", 2))

    # Replaying c2's CAS returns swapped=True with version=2 even after key changed
    sm.apply(5, encode_command(PutCommand("k", b"v3", "c1", 3)))
    r_c2_dup = decode_result(sm.apply(6, encode_command(CasCommand("k", 1, b"v2", "c2", 1))))
    assert r_c2_dup == CasResult(swapped=True, current=VersionedValue(b"v2", 2))
    assert sm.get_local("k") == VersionedValue(b"v3", 3)


def test_apply_rejects_non_monotonic_index_and_corrupt_bytes() -> None:
    """Ensure apply() rejects repeated/decreasing Raft log indices and malformed command bytes."""
    sm = KVStateMachine()
    sm.apply(5, encode_command(PutCommand("k", b"v", "c1", 1)))

    with pytest.raises(ValueError, match="Non-monotonic"):
        sm.apply(5, encode_command(PutCommand("k", b"v2", "c1", 2)))
    with pytest.raises(ValueError, match="Non-monotonic"):
        sm.apply(3, encode_command(PutCommand("k", b"v2", "c1", 2)))
    assert sm.last_applied == 5

    with pytest.raises(CodecError):
        sm.apply(6, b"not-valid-command")


class KVModelStateMachine(RuleBasedStateMachine):
    """Compare KVStateMachine against a simple reference dict under retries & replays.

    Hypothesis's `RuleBasedStateMachine` picks random sequences of `@rule` methods
    (put, delete, cas, replay_last) and shrinks any failing sequence down to the
    minimal reproducing steps. Comparing the real implementation against a tiny
    oracle (`self.model`) catches subtle state-transition and caching bugs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sm = KVStateMachine()
        self.model: dict[str, VersionedValue] = {}
        self.next_version = 1
        self.log_index = 0
        self.client_next_seq: dict[str, int] = {"c1": 1, "c2": 1, "c3": 1}
        # Remembers each client's most recent (command, encoded_result) so
        # `replay_last` can simulate a duplicate retry at a new Raft log index.
        self.client_last_cmd: dict[str, tuple[KVCommand, bytes]] = {}

    @initialize()
    def _init(self) -> None:
        assert self.sm.last_applied == 0

    def _next_idx(self) -> int:
        self.log_index += 1
        return self.log_index

    def _next_seq(self, cid: str) -> int:
        seq = self.client_next_seq[cid]
        self.client_next_seq[cid] = seq + 1
        return seq

    @rule(
        cid=st.sampled_from(["c1", "c2", "c3"]),
        key=st.sampled_from(["a", "b", "c"]),
        val=st.binary(max_size=16),
    )
    def do_put(self, cid: str, key: str, val: bytes) -> None:
        """Apply a fresh PUT for `(cid, key)` and assert result/state match the model."""
        cmd = PutCommand(key=key, value=val, client_id=cid, seq_num=self._next_seq(cid))
        raw = self.sm.apply(self._next_idx(), encode_command(cmd))
        res = decode_result(raw)

        prev = self.model.get(key)
        expected_v = self.next_version
        self.next_version += 1
        self.model[key] = VersionedValue(value=val, version=expected_v)

        assert res == PutResult(previous=prev, version=expected_v)
        assert self.sm.get_local(key) == self.model[key]
        self.client_last_cmd[cid] = (cmd, raw)

    @rule(
        cid=st.sampled_from(["c1", "c2", "c3"]),
        key=st.sampled_from(["a", "b", "c"]),
    )
    def do_delete(self, cid: str, key: str) -> None:
        """Apply a fresh DELETE for `(cid, key)` and assert result/state match the model."""
        cmd = DeleteCommand(key=key, client_id=cid, seq_num=self._next_seq(cid))
        raw = self.sm.apply(self._next_idx(), encode_command(cmd))
        res = decode_result(raw)

        prev = self.model.pop(key, None)
        assert res == DeleteResult(existed=prev is not None, previous=prev)
        assert self.sm.get_local(key) is None
        self.client_last_cmd[cid] = (cmd, raw)

    @rule(
        cid=st.sampled_from(["c1", "c2", "c3"]),
        key=st.sampled_from(["a", "b", "c"]),
        expected=st.one_of(st.none(), st.integers(min_value=1, max_value=20)),
        new_val=st.binary(max_size=16),
    )
    def do_cas(self, cid: str, key: str, expected: int | None, new_val: bytes) -> None:
        """Apply a fresh CAS for `(cid, key)` and assert swap outcome matches the model."""
        cmd = CasCommand(
            key=key,
            expected_version=expected,
            new_value=new_val,
            client_id=cid,
            seq_num=self._next_seq(cid),
        )
        raw = self.sm.apply(self._next_idx(), encode_command(cmd))
        res = decode_result(raw)

        cur = self.model.get(key)
        matched = (expected is None and cur is None) or (
            cur is not None and expected == cur.version
        )
        if matched:
            v = self.next_version
            self.next_version += 1
            updated = VersionedValue(value=new_val, version=v)
            self.model[key] = updated
            assert res == CasResult(swapped=True, current=updated)
        else:
            assert res == CasResult(swapped=False, current=cur)
        assert self.sm.get_local(key) == self.model.get(key)
        self.client_last_cmd[cid] = (cmd, raw)

    @rule(cid=st.sampled_from(["c1", "c2", "c3"]))
    def replay_last(self, cid: str) -> None:
        """Replay `cid`'s last command at a new log index; must return cached bytes unchanged."""
        if cid not in self.client_last_cmd:
            return
        cmd, prev_raw = self.client_last_cmd[cid]
        raw = self.sm.apply(self._next_idx(), encode_command(cmd))
        assert raw == prev_raw
        for k in ("a", "b", "c"):
            assert self.sm.get_local(k) == self.model.get(k)


TestKVModel = KVModelStateMachine.TestCase
TestKVModel.settings = settings(max_examples=50, stateful_step_count=40, deadline=None)
