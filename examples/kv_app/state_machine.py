"""Synchronous in-memory KV state machine with client session deduplication.

In Raft, consensus guarantees that every node commits the exact same sequence
of log entries in the exact same order. The state machine is the deterministic
"engine" that turns that log into application state:

- **Determinism**: Given the same sequence of committed commands, every node
  must compute identical state and results (never read wall-clock time, random
  numbers, or external I/O inside ``apply()``).
- **At-most-once retries (session deduplication)**: If a leader commits a write
  and then crashes or loses leadership before replying (``LeadershipLostError``),
  the client does not know whether its write succeeded and retries with the
  same ``(client_id, seq_num)``. Tracking each client's last applied sequence
  number and cached result ensures the retry returns the original outcome
  instead of applying the mutation a second time.
- **Monotonic versions for CAS**: A single counter (``_next_version``) increments
  on every successful write so Compare-And-Swap checks are immune to ABA bugs.
- **Complete snapshots**: ``snapshot()`` and ``restore()`` capture not just the
  key-value map, but also ``_next_version`` and ``_sessions``. Otherwise, log
  compaction or ``InstallSnapshot`` would erase deduplication history and allow
  a retried write to execute twice.
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from kv_app.commands import (
    CasCommand,
    CasResult,
    DeleteCommand,
    DeleteResult,
    KVResult,
    PutCommand,
    PutResult,
    StaleRequestResult,
    VersionedValue,
    decode_command,
    encode_result,
    validate_key,
)
from kv_app.errors import CodecError, InvalidKeyError, InvalidValueError
from pyraft_asyncio.interfaces import StateMachine
from pyraft_asyncio.types import LogIndex


class KVStateMachine(StateMachine):
    """Deterministic key-value state machine driven strictly by Raft log replay."""

    def __init__(self) -> None:
        # Primary key -> (bytes value, monotonic version) map.
        self._store: dict[str, VersionedValue] = {}
        # Global monotonic version counter shared across all keys; starts at 1
        # and is incremented deterministically on every write that modifies data.
        self._next_version: int = 1
        # Deduplication table: client_id -> (last_applied_seq_num, encoded_result_bytes).
        # Stores the most recent response per client (Raft dissertation Section 6.3).
        self._sessions: dict[str, tuple[int, bytes]] = {}
        # Highest Raft log index applied (or installed via snapshot) so far.
        self._last_applied: LogIndex = 0

    @property
    def last_applied(self) -> LogIndex:
        """Highest Raft log index applied to this state machine."""
        return self._last_applied

    def get_local(self, key: str) -> VersionedValue | None:
        """Read current local value for ``key`` directly from in-memory state.

        WARNING: Calling this alone does NOT guarantee a linearizable read!
        A node could be a lagging follower or a partitioned former leader with
        stale data. ``KVNode.get()`` first runs ``raft.read_barrier()`` and
        checks ``last_applied >= barrier_index`` before calling this method.
        """
        validate_key(key)
        return self._store.get(key)

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        """Apply a committed Raft log entry strictly in monotonic index order.

        Called by ``RaftNode`` once an entry is committed on a majority of
        nodes. Returns serialized ``KVResult`` bytes which ``RaftNode`` hands
        back to the awaiting caller on the leader (and ignores on followers).
        """
        if index <= self._last_applied:
            raise ValueError(f"Non-monotonic log index: {index} <= {self._last_applied}")
        cmd = decode_command(command)
        # Advance last_applied even if this entry turns out to be a duplicate or
        # stale request -- the Raft log index itself has still been processed.
        self._last_applied = index

        # Check the per-client deduplication table before mutating state:
        # - seq_num == last_seq: duplicate retry of the most recent command;
        #   return the exact cached result without re-executing the write.
        # - seq_num < last_seq: obsolete command from an earlier sequence number
        #   whose cached result was already overwritten; report it as stale.
        cached = self._sessions.get(cmd.client_id)
        if cached is not None:
            last_seq, cached_bytes = cached
            if cmd.seq_num == last_seq:
                return cached_bytes
            if cmd.seq_num < last_seq:
                return encode_result(
                    StaleRequestResult(
                        client_id=cmd.client_id,
                        seq_num=cmd.seq_num,
                        last_applied_seq=last_seq,
                    )
                )

        # Fresh command (seq_num > last_seq, or first request from this client).
        result: KVResult
        match cmd:
            case PutCommand():
                previous = self._store.get(cmd.key)
                version = self._allocate_version()
                self._store[cmd.key] = VersionedValue(value=cmd.value, version=version)
                result = PutResult(previous=previous, version=version)
            case DeleteCommand():
                previous = self._store.pop(cmd.key, None)
                result = DeleteResult(existed=previous is not None, previous=previous)
            case CasCommand():
                current = self._store.get(cmd.key)
                # CAS matches either when creating a missing key (both None) or
                # when the existing key's version equals expected_version.
                matched = (cmd.expected_version is None and current is None) or (
                    current is not None and cmd.expected_version == current.version
                )
                if matched:
                    version = self._allocate_version()
                    updated = VersionedValue(value=cmd.new_value, version=version)
                    self._store[cmd.key] = updated
                    result = CasResult(swapped=True, current=updated)
                else:
                    # Failed CAS does not mutate the store or consume a version.
                    result = CasResult(swapped=False, current=current)

        # Persist the serialized response in the session table so any future
        # retry of (client_id, seq_num) receives the exact same bytes.
        encoded = encode_result(result)
        self._sessions[cmd.client_id] = (cmd.seq_num, encoded)
        return encoded

    def _allocate_version(self) -> int:
        """Return the next monotonic version number and advance the counter."""
        version = self._next_version
        self._next_version += 1
        return version

    def snapshot(self) -> bytes:
        """Serialize store, next_version, and client dedup sessions deterministically.

        Including ``next_version`` and ``sessions`` inside every snapshot is
        critical for correctness across log compaction and ``InstallSnapshot``:
        - Without ``sessions``, a node restored from a snapshot would forget
          recently applied ``(client_id, seq_num)`` pairs, causing a retrying
          client to apply the same write twice.
        - Without ``next_version``, writes after restore could reuse earlier
          version numbers and falsely satisfy an old CAS ``expected_version``.
        """
        payload = {
            "next_version": self._next_version,
            "store": {
                k: {
                    "value": base64.b64encode(v.value).decode("ascii"),
                    "version": v.version,
                }
                for k, v in self._store.items()
            },
            "sessions": {
                cid: [seq, base64.b64encode(res_bytes).decode("ascii")]
                for cid, (seq, res_bytes) in self._sessions.items()
            },
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        """Restore complete KV state machine from snapshot bytes.

        Parses and validates the entire snapshot into local staging variables
        first, then swaps ``_store``, ``_next_version``, ``_sessions``, and
        ``_last_applied`` together so a corrupt snapshot never leaves the state
        machine half-updated.
        """
        try:
            obj: Any = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise CodecError("Snapshot is not valid UTF-8 JSON") from exc
        if not isinstance(obj, dict):
            raise CodecError("Snapshot JSON must be an object")

        next_version = obj.get("next_version")
        raw_store = obj.get("store")
        raw_sessions = obj.get("sessions")
        if type(next_version) is not int or next_version < 1:
            raise CodecError("Snapshot next_version must be an int >= 1")
        if not isinstance(raw_store, dict) or not isinstance(raw_sessions, dict):
            raise CodecError("Snapshot store and sessions must be objects")

        # Validate every key/value entry before modifying live state.
        new_store: dict[str, VersionedValue] = {}
        for key, raw_val in raw_store.items():
            if not isinstance(raw_val, dict):
                raise CodecError("Snapshot store entry must be an object")
            b64_val = raw_val.get("value")
            ver = raw_val.get("version")
            if not isinstance(b64_val, str) or type(ver) is not int or ver < 1:
                raise CodecError("Snapshot store entry has invalid value/version")
            try:
                validate_key(key)
                raw_bytes = base64.b64decode(b64_val.encode("ascii"), validate=True)
                new_store[key] = VersionedValue(value=raw_bytes, version=ver)
            except (
                InvalidKeyError,
                InvalidValueError,
                UnicodeEncodeError,
                binascii.Error,
                ValueError,
            ) as exc:
                raise CodecError(str(exc)) from exc

        # Validate every client deduplication session entry.
        new_sessions: dict[str, tuple[int, bytes]] = {}
        for cid, raw_sess in raw_sessions.items():
            if (
                not isinstance(cid, str)
                or not cid
                or not isinstance(raw_sess, list)
                or len(raw_sess) != 2
                or type(raw_sess[0]) is not int
                or raw_sess[0] < 1
                or not isinstance(raw_sess[1], str)
            ):
                raise CodecError("Snapshot session entry is malformed")
            try:
                cached = base64.b64decode(raw_sess[1].encode("ascii"), validate=True)
            except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
                raise CodecError("Snapshot session result is not valid base64") from exc
            new_sessions[cid] = (raw_sess[0], cached)

        # All validation succeeded: commit the restored state atomically.
        self._store = new_store
        self._next_version = next_version
        self._sessions = new_sessions
        self._last_applied = last_included_index
