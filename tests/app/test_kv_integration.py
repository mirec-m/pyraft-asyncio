"""Positive and negative integration tests for KVNode, KVClient, and RaftNode stub."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from kv_app import (
    CasResult,
    ClusterUnavailableError,
    DeleteResult,
    InvalidKeyError,
    InvalidValueError,
    KVClient,
    KVNode,
    PutResult,
    StaleSequenceError,
    VersionedValue,
)
from raft import (
    ApplyResult,
    LeadershipLostError,
    NotLeaderError,
    ProposalTimeoutError,
    RaftNode,
    Role,
)
from raft.types import HardState, LogIndex, NodeId, PersistedState, RpcMessage
from tests.app.conftest import KVClusterFixture


async def test_crud_and_cas_lifecycle(kv_cluster: KVClusterFixture) -> None:
    client = KVClient(kv_cluster.kv_nodes, client_id="c1", retry_delay=0.0)

    assert await client.get("missing") is None

    p1 = await client.put("k", b"v1")
    assert p1 == PutResult(previous=None, version=1)
    assert await client.get("k") == VersionedValue(b"v1", 1)

    c_fail = await client.cas("k", expected_version=99, new_value=b"bad")
    assert c_fail == CasResult(swapped=False, current=VersionedValue(b"v1", 1))

    c_ok = await client.cas("k", expected_version=1, new_value=b"v2")
    assert c_ok == CasResult(swapped=True, current=VersionedValue(b"v2", 2))
    assert await client.get("k") == VersionedValue(b"v2", 2)

    d1 = await client.delete("k")
    assert d1 == DeleteResult(existed=True, previous=VersionedValue(b"v2", 2))
    assert await client.get("k") is None

    # All nodes converged
    for sm in kv_cluster.state_machines.values():
        assert sm.get_local("k") is None


async def test_follower_redirect_and_leader_failover(kv_cluster: KVClusterFixture) -> None:
    # Start client pointing at follower n2 first
    ordered_nodes = {
        "n2": kv_cluster.kv_nodes["n2"],
        "n3": kv_cluster.kv_nodes["n3"],
        "n1": kv_cluster.kv_nodes["n1"],
    }
    client = KVClient(ordered_nodes, retry_delay=0.0)

    r1 = await client.put("x", b"1")
    assert r1.version == 1

    # Fail over from n1 to n2
    await kv_cluster.cluster.stop_node("n1")
    kv_cluster.cluster.elect_leader("n2")

    r2 = await client.put("x", b"2")
    assert r2 == PutResult(previous=VersionedValue(b"1", 1), version=2)
    assert await client.get("x") == VersionedValue(b"2", 2)

    # Restart n1 and verify catch-up replay
    await kv_cluster.cluster.restart_node("n1")
    assert kv_cluster.state_machines["n1"].get_local("x") == VersionedValue(b"2", 2)
    assert kv_cluster.kv_nodes["n1"].status().role is Role.FOLLOWER
    assert kv_cluster.kv_nodes["n2"].status().role is Role.LEADER


async def test_ambiguous_commit_then_fail_retries_exactly_once(
    kv_cluster: KVClusterFixture,
) -> None:
    client = KVClient(kv_cluster.kv_nodes, client_id="c1", retry_delay=0.0)

    # PUT commits & applies, then raises LeadershipLostError -> retry must return SAME version=1
    kv_cluster.cluster.commit_then_fail_next_submit(LeadershipLostError(leader_id="n1"))
    p1 = await client.put("k", b"v1")
    assert p1 == PutResult(previous=None, version=1)
    assert await client.get("k") == VersionedValue(b"v1", 1)

    # CAS commits & applies, then raises ProposalTimeoutError -> retry must report swapped=True
    kv_cluster.cluster.commit_then_fail_next_submit(ProposalTimeoutError("timed out"))
    c1 = await client.cas("k", expected_version=1, new_value=b"v2")
    assert c1 == CasResult(swapped=True, current=VersionedValue(b"v2", 2))
    assert await client.get("k") == VersionedValue(b"v2", 2)

    # DELETE commits & applies, then raises LeadershipLostError -> retry must report existed=True
    kv_cluster.cluster.commit_then_fail_next_submit(LeadershipLostError())
    d1 = await client.delete("k")
    assert d1 == DeleteResult(existed=True, previous=VersionedValue(b"v2", 2))
    assert await client.get("k") is None


async def test_duplicate_log_delivery_is_idempotent(kv_cluster: KVClusterFixture) -> None:
    client = KVClient(kv_cluster.kv_nodes, client_id="c1", retry_delay=0.0)

    kv_cluster.cluster.enable_duplicate_delivery_once()
    c1 = await client.cas("k", expected_version=None, new_value=b"once")
    assert c1 == CasResult(swapped=True, current=VersionedValue(b"once", 1))

    kv_cluster.cluster.enable_duplicate_delivery_once()
    d1 = await client.delete("k")
    assert d1 == DeleteResult(existed=True, previous=VersionedValue(b"once", 1))
    assert await client.get("k") is None


async def test_concurrent_clients_and_single_client_lock(kv_cluster: KVClusterFixture) -> None:
    c1 = KVClient(kv_cluster.kv_nodes, client_id="c1", retry_delay=0.0)
    c2 = KVClient(kv_cluster.kv_nodes, client_id="c2", retry_delay=0.0)

    # Concurrent calls on c1 must be serialized safely (no StaleSequenceError)
    results = await asyncio.gather(
        c1.put("k1", b"a"),
        c1.put("k2", b"b"),
        c2.cas("race", expected_version=None, new_value=b"c2"),
        c1.cas("race", expected_version=None, new_value=b"c1"),
    )
    assert isinstance(results[0], PutResult)
    assert isinstance(results[1], PutResult)
    # Exactly one of the two CAS calls must win
    cas_wins = [r for r in results[2:] if isinstance(r, CasResult) and r.swapped]
    assert len(cas_wins) == 1


async def test_validation_errors_fail_fast_without_raft_call(
    kv_cluster: KVClusterFixture,
) -> None:
    kv_cluster.cluster.step_down()  # Even with no leader, validation fails immediately
    client = KVClient(kv_cluster.kv_nodes, retry_delay=0.0)

    with pytest.raises(InvalidKeyError):
        await client.put("", b"v")
    with pytest.raises(InvalidValueError):
        await client.put("k", "not-bytes")  # type: ignore[arg-type]
    with pytest.raises(InvalidKeyError):
        await client.get("a\x00b")
    with pytest.raises(InvalidKeyError):
        await client.delete("")
    with pytest.raises(ValueError):
        await client.cas("k", expected_version=0, new_value=b"v")


async def test_cluster_unavailable_when_no_leader_or_all_stopped(
    kv_cluster: KVClusterFixture,
) -> None:
    client = KVClient(kv_cluster.kv_nodes, max_retries=2, retry_delay=0.0)

    kv_cluster.cluster.step_down()
    with pytest.raises(ClusterUnavailableError):
        await client.put("k", b"v")

    await kv_cluster.cluster.stop_all()
    with pytest.raises(ClusterUnavailableError):
        await client.get("k")


async def test_read_barrier_retry_and_stale_guard(kv_cluster: KVClusterFixture) -> None:
    client = KVClient(kv_cluster.kv_nodes, retry_delay=0.0)
    await client.put("k", b"v")

    # Transient read barrier failure retried cleanly
    kv_cluster.cluster.fail_next_read_barrier(ProposalTimeoutError("barrier timeout"))
    assert await client.get("k") == VersionedValue(b"v", 1)

    # Buggy Raft returning barrier_index > last_applied caught by KVNode.get()
    kv_cluster.cluster.inject_read_barrier_lag_once()
    with pytest.raises(RuntimeError, match="Read barrier violated"):
        await kv_cluster.kv_nodes["n1"].get("k")


async def test_stale_sequence_raises_on_direct_node_submit(
    kv_cluster: KVClusterFixture,
) -> None:
    leader = kv_cluster.kv_nodes["n1"]
    await leader.put("k", b"v2", client_id="direct", seq_num=2)
    with pytest.raises(StaleSequenceError) as exc_info:
        await leader.put("k", b"v1", client_id="direct", seq_num=1)
    assert exc_info.value.seq_num == 1
    assert exc_info.value.last_applied_seq == 2


async def test_submit_failure_without_commit_and_redirect_without_hint(
    kv_cluster: KVClusterFixture,
) -> None:
    client = KVClient(kv_cluster.kv_nodes, max_retries=3, retry_delay=0.0)

    # Transient non-commit failure followed by success
    kv_cluster.cluster.fail_next_submit(NotLeaderError(leader_id=None))
    p = await client.put("k", b"ok")
    assert p == PutResult(previous=None, version=1)

    # Direct unknown-type response sanity check on KVNode
    class _WeirdRaft:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
            del command, timeout
            from kv_app.commands import DeleteResult, encode_result

            return ApplyResult(index=1, term=1, result=encode_result(DeleteResult(False, None)))

        async def read_barrier(self, timeout: float | None = None) -> LogIndex:
            del timeout
            return 0

        def status(self) -> Any:
            raise AssertionError("not used")

    bad_node = KVNode("weird", _WeirdRaft(), kv_cluster.state_machines["n1"])
    with pytest.raises(TypeError, match="Expected PutResult"):
        await bad_node.put("k", b"v", client_id="c", seq_num=1)
    with pytest.raises(TypeError, match="Expected CasResult"):
        await bad_node.cas("k", None, b"v", client_id="c", seq_num=2)

    class _WeirdPutRaft(_WeirdRaft):
        async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
            del command, timeout
            from kv_app.commands import PutResult, encode_result

            return ApplyResult(index=1, term=1, result=encode_result(PutResult(None, 1)))

    bad_put_node = KVNode("weird2", _WeirdPutRaft(), kv_cluster.state_machines["n1"])
    with pytest.raises(TypeError, match="Expected DeleteResult"):
        await bad_put_node.delete("k", client_id="c", seq_num=1)


def test_client_constructor_validation(kv_cluster: KVClusterFixture) -> None:
    with pytest.raises(ValueError, match="nodes"):
        KVClient({})
    with pytest.raises(ValueError, match="max_retries"):
        KVClient(kv_cluster.kv_nodes, max_retries=-1)
    with pytest.raises(ValueError, match="retry_delay"):
        KVClient(kv_cluster.kv_nodes, retry_delay=-0.1)
    with pytest.raises(ValueError, match="request_timeout"):
        KVClient(kv_cluster.kv_nodes, request_timeout=0.0)
    with pytest.raises(ValueError, match="client_id"):
        KVClient(kv_cluster.kv_nodes, client_id="")


async def test_client_retries_with_positive_delay_and_non_leader_hint(
    kv_cluster: KVClusterFixture,
) -> None:
    client = KVClient(kv_cluster.kv_nodes, max_retries=2, retry_delay=0.001)
    kv_cluster.cluster.fail_next_submit(NotLeaderError(leader_id="n1"))
    res = await client.put("delayed", b"ok")
    assert res.version == 1


async def test_raft_node_stub_raises_not_implemented() -> None:
    class _NoopSM:
        def apply(self, index: LogIndex, command: bytes) -> bytes:
            del index, command
            return b""

    class _NoopStorage:
        async def load(self) -> PersistedState:
            return PersistedState(HardState(), ())

        async def persist(
            self,
            hard_state: HardState | None = None,
            truncate_from: LogIndex | None = None,
            entries: Any = (),
        ) -> None:
            del hard_state, truncate_from, entries

    class _NoopTransport:
        def send(self, peer_id: NodeId, message: RpcMessage) -> None:
            del peer_id, message

        def set_handler(self, handler: Any) -> None:
            del handler

    node = RaftNode("n1", ["n2", "n3"], _NoopSM(), _NoopStorage(), _NoopTransport())
    with pytest.raises(NotImplementedError):
        await node.start()
    with pytest.raises(NotImplementedError):
        await node.stop()
    with pytest.raises(NotImplementedError):
        await node.submit(b"cmd")
    with pytest.raises(NotImplementedError):
        await node.read_barrier()
    with pytest.raises(NotImplementedError):
        node.status()
