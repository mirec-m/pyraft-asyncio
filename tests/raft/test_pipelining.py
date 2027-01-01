"""Tests for AppendEntries pipelining and group-commit proposal batching.

Covers the two throughput optimizations that let Raft saturate network/disk links safely:
- **Group-commit batching**: Coalescing concurrent client submits into a single WAL `persist()`
  and a single `AppendEntriesRequest` per peer while preserving strict FIFO ordering.
- **AppendEntries pipelining**: Advancing `next_index` optimistically (bounded by
  `max_inflight_msgs`) once a follower leaves probe mode, avoiding quadratic resends while
  gracefully dropping back to probe mode after packet loss.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence

import pytest

from benchmark import format_comparison, run_suite
from pyraft_asyncio.core import (
    ClientProposalBatchEvent,
    ClientProposalEvent,
    ElectionTimeoutEvent,
    HeartbeatTimeoutEvent,
    PersistEffect,
    ProposalCommittedEffect,
    RaftConfig,
    RaftCore,
    RaftEffect,
    ReadBarrierEvent,
    RejectProposalEffect,
    RpcReceivedEvent,
    SendRpcEffect,
    StartEvent,
)
from pyraft_asyncio.interfaces import StateMachine
from pyraft_asyncio.node import RaftNode
from pyraft_asyncio.storage.wal import InMemoryStorage
from pyraft_asyncio.transport.tcp import AsyncioTcpTransport
from pyraft_asyncio.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    HardState,
    LogEntry,
    LogIndex,
    RequestVoteResponse,
    Role,
    Snapshot,
)
from tests.harness.des import NetworkConfig, SimulatedCluster


def _elect_leader_core(
    *,
    pipeline: bool = True,
    max_inflight_msgs: int = 64,
    exit_probe: bool = True,
) -> RaftCore:
    """Create a 3-node RaftCore for n1 and drive it to LEADER (optionally exiting probe mode).

    When `exit_probe=True`, both peers acknowledge the election NOOP at index 1 so the leader
    switches them from conservative probe mode into optimistic pipelined replicate mode.
    """
    cfg = RaftConfig(
        pre_vote=False,
        append_noop_on_election=True,
        pipeline=pipeline,
        max_inflight_msgs=max_inflight_msgs,
    )
    core = RaftCore("n1", ["n2", "n3"], config=cfg, rng=random.Random(1))
    core.step(StartEvent(now_ms=0))
    core.step(ElectionTimeoutEvent(now_ms=200, timer_generation=1))
    core.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=RequestVoteResponse(term=1, vote_granted=True, pre_vote=False),
        )
    )
    assert core.role is Role.LEADER
    if exit_probe:
        # Both peers confirm the election NOOP at index 1 -> both exit probe mode.
        for peer in ("n2", "n3"):
            core.step(
                RpcReceivedEvent(
                    now_ms=220,
                    sender=peer,
                    message=AppendEntriesResponse(term=1, success=True, match_index=1),
                )
            )
    return core


def _ae_to(effects: Sequence[RaftEffect], peer: str) -> list[AppendEntriesRequest]:
    """Return every AppendEntriesRequest addressed to `peer` from a list of RaftCore effects."""
    return [
        eff.message
        for eff in effects
        if isinstance(eff, SendRpcEffect)
        and eff.peer_id == peer
        and isinstance(eff.message, AppendEntriesRequest)
    ]


def test_max_inflight_and_batch_size_validation() -> None:
    """Reject zero-sized pipeline windows or proposal batch limits in `RaftConfig`.

    Why it matters: `max_inflight_msgs=0` would permanently block all pipelined replication, and
    `max_batch_size=0` would prevent the node from ever draining queued client proposals.
    """
    with pytest.raises(ValueError, match="max_inflight_msgs"):
        RaftConfig(max_inflight_msgs=0)
    with pytest.raises(ValueError, match="max_batch_size"):
        RaftConfig(max_batch_size=0)


def test_client_proposal_batch_event_single_persist_and_rpc() -> None:
    """A proposal batch produces one PersistEffect and one AppendEntriesRequest per peer.

    Why it matters: Amortizing disk fsyncs and network frames across a batch of concurrent client
    writes multiplies write throughput without changing Raft's safety guarantees. Also verifies
    empty batches are no-ops, single-node leaders commit immediately, and followers reject every
    proposal ID in the batch.
    """
    leader = _elect_leader_core(pipeline=True, exit_probe=True)

    # Empty batch is a no-op.
    assert leader.step(ClientProposalBatchEvent(now_ms=225, proposals=())) == []

    batch = tuple((i, f"val-{i}".encode()) for i in range(1, 6))
    effs = leader.step(ClientProposalBatchEvent(now_ms=230, proposals=batch))

    persist_effs = [e for e in effs if isinstance(e, PersistEffect)]
    assert len(persist_effs) == 1
    assert [e.index for e in persist_effs[0].entries] == [2, 3, 4, 5, 6]

    reqs_n2 = _ae_to(effs, "n2")
    assert len(reqs_n2) == 1
    assert [e.index for e in reqs_n2[0].entries] == [2, 3, 4, 5, 6]
    assert leader.next_index["n2"] == 7

    # Single-node cluster commits the entire batch immediately in one step.
    solo = RaftCore("n1", [], config=RaftConfig(pre_vote=False), rng=random.Random(1))
    solo.step(StartEvent(now_ms=0))
    solo.step(ElectionTimeoutEvent(now_ms=200, timer_generation=1))
    solo_effs = solo.step(ClientProposalBatchEvent(now_ms=210, proposals=((1, b"a"), (2, b"b"))))
    committed = [e for e in solo_effs if isinstance(e, ProposalCommittedEffect)]
    assert [(c.proposal_id, c.index) for c in committed] == [(1, 2), (2, 3)]

    # Follower rejects every proposal ID in a batch.
    follower = RaftCore("n2", ["n1", "n3"], config=RaftConfig(), rng=random.Random(2))
    rej_effs = follower.step(ClientProposalBatchEvent(now_ms=10, proposals=((7, b"x"), (8, b"y"))))
    rejects = [e for e in rej_effs if isinstance(e, RejectProposalEffect)]
    assert [(r.proposal_id, r.reason) for r in rejects] == [(7, "not_leader"), (8, "not_leader")]


class _EchoStateMachine(StateMachine):
    """Minimal in-memory state machine that records and echoes every applied command."""

    def __init__(self) -> None:
        self.applied: list[tuple[LogIndex, bytes]] = []

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        self.applied.append((index, command))
        return command

    def snapshot(self) -> bytes:
        return b""

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        pass


class _CountingDelayedStorage(InMemoryStorage):
    """Counts persist() calls and adds a tiny async delay so concurrent submits coalesce."""

    def __init__(self, delay_s: float = 0.005) -> None:
        super().__init__()
        self._delay_s = delay_s
        self.entry_persist_calls: int = 0

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
        snapshot: Snapshot | None = None,
    ) -> None:
        if entries:
            self.entry_persist_calls += 1
        await asyncio.sleep(self._delay_s)
        await super().persist(
            hard_state=hard_state,
            truncate_from=truncate_from,
            entries=entries,
            snapshot=snapshot,
        )


async def test_raft_node_coalesces_concurrent_submits_and_preserves_order() -> None:
    """RaftNode batches queued submits into fewer persist() calls without losing FIFO order.

    Scenario: Fire 24 concurrent `node.submit()` coroutines followed by a `read_barrier()` against
    a storage backend with an 8ms write delay so requests pile up while the first persist runs.

    Why it matters: Proves `RaftNode`'s group-commit loop coalesces waiting writes (1-4 persists
    instead of 24) while keeping strict FIFO order and ensuring the trailing read barrier sees all
    24 prior writes.
    """
    storage = _CountingDelayedStorage(delay_s=0.008)
    transport = AsyncioTcpTransport("n1", "127.0.0.1", 0, {})
    sm = _EchoStateMachine()
    cfg = RaftConfig(
        heartbeat_interval_ms=30,
        election_timeout_min_ms=80,
        election_timeout_max_ms=120,
        max_batch_size=32,
    )
    node = RaftNode("n1", [], sm, storage, transport, config=cfg)
    await transport.start()
    await node.start()
    try:
        # Wait for single-node election.
        for _ in range(50):
            if node.status().role is Role.LEADER:
                break
            await asyncio.sleep(0.01)
        assert node.status().role is Role.LEADER

        base_persists = storage.entry_persist_calls
        # Fire 24 concurrent submits + an interleaved read_barrier.
        submit_tasks = [asyncio.create_task(node.submit(f"m-{i}".encode())) for i in range(24)]
        barrier_task = asyncio.create_task(node.read_barrier())
        results = await asyncio.gather(*submit_tasks)
        barrier_idx = await barrier_task

        assert [r.result for r in results] == [f"m-{i}".encode() for i in range(24)]
        assert barrier_idx >= results[-1].index
        # All 24 submits should have coalesced into at most a few persist() calls (far < 24).
        delta_persists = storage.entry_persist_calls - base_persists
        assert 1 <= delta_persists <= 4
    finally:
        await node.stop()
        await transport.stop()


def test_pipelining_avoids_quadratic_resends_vs_non_pipelined() -> None:
    """10 back-to-back proposals send 10 entries total with pipelining vs 55 without.

    Why it matters: Without pipelining, `next_index` does not advance until an ack arrives, so
    every new proposal re-transmits the entire unacknowledged suffix (1 + 2 + ... + 10 = 55
    entries). Optimistically advancing `next_index` keeps wire cost linear (O(N) vs O(N^2)).
    """
    pipe_leader = _elect_leader_core(pipeline=True, exit_probe=True)
    nopipe_leader = _elect_leader_core(pipeline=False, exit_probe=True)

    pipe_entries_sent = 0
    nopipe_entries_sent = 0
    for i in range(1, 11):
        p_effs = pipe_leader.step(
            ClientProposalEvent(now_ms=230 + i, proposal_id=i, command=f"cmd-{i}".encode())
        )
        n_effs = nopipe_leader.step(
            ClientProposalEvent(now_ms=230 + i, proposal_id=i, command=f"cmd-{i}".encode())
        )
        p_reqs = _ae_to(p_effs, "n2")
        n_reqs = _ae_to(n_effs, "n2")
        assert len(p_reqs) == 1
        assert len(p_reqs[0].entries) == 1
        assert p_reqs[0].prev_log_index == i
        pipe_entries_sent += len(p_reqs[0].entries)
        nopipe_entries_sent += len(n_reqs[0].entries)

    assert pipe_entries_sent == 10
    assert nopipe_entries_sent == 55  # 1 + 2 + ... + 10
    assert pipe_leader.next_index["n2"] == 12
    assert nopipe_leader.next_index["n2"] == 2


def test_probe_mode_waits_for_first_success_before_pipelining() -> None:
    """Right after election (probe mode), next_index does not jump optimistically.

    Why it matters: Immediately after winning an election, the leader does not yet know where each
    follower's log matches. Staying in probe mode until the first successful ack avoids blasting
    pipelined packets at a lagging or divergent follower that would only reject them.
    """
    leader = _elect_leader_core(pipeline=True, exit_probe=False)
    assert leader.next_index["n2"] == 1

    effs = leader.step(ClientProposalEvent(now_ms=230, proposal_id=1, command=b"c1"))
    reqs = _ae_to(effs, "n2")
    assert len(reqs) == 1
    assert [e.index for e in reqs[0].entries] == [1, 2]
    # Still probing n2 -> next_index stays at 1 until n2 confirms.
    assert leader.next_index["n2"] == 1

    # Once n2 confirms index 2, n2 enters replicate mode and pipelines index 3.
    leader.step(
        RpcReceivedEvent(
            now_ms=240,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=2),
        )
    )
    effs2 = leader.step(ClientProposalEvent(now_ms=250, proposal_id=2, command=b"c2"))
    reqs2 = _ae_to(effs2, "n2")
    assert [e.index for e in reqs2[0].entries] == [3]
    assert leader.next_index["n2"] == 4


def test_max_inflight_window_caps_and_refills_on_ack() -> None:
    """When max_inflight_msgs is reached, new writes pause until an ack frees a slot.

    Why it matters: Flow control prevents a slow follower from causing unbounded in-flight buffers
    on the leader, while empty heartbeats and ReadIndex pings MUST bypass the data cap so liveness
    and linearizable reads never stall behind heavy write bursts.
    """
    leader = _elect_leader_core(pipeline=True, max_inflight_msgs=3, exit_probe=True)

    # First 3 writes fill the window for n2 (indices 2, 3, 4).
    for i in range(1, 4):
        effs = leader.step(ClientProposalEvent(now_ms=230 + i, proposal_id=i, command=b"x"))
        assert len(_ae_to(effs, "n2")) == 1

    # 4th and 5th writes (indices 5, 6) are held back while window is full.
    effs4 = leader.step(ClientProposalEvent(now_ms=240, proposal_id=4, command=b"x"))
    effs5 = leader.step(ClientProposalEvent(now_ms=241, proposal_id=5, command=b"x"))
    assert _ae_to(effs4, "n2") == []
    assert _ae_to(effs5, "n2") == []
    assert leader.next_index["n2"] == 5

    # ReadIndex and HeartbeatTimeout MUST still send an empty ping even when window is full.
    read_effs = leader.step(ReadBarrierEvent(now_ms=245, barrier_id=1))
    read_reqs = _ae_to(read_effs, "n2")
    assert len(read_reqs) == 1
    assert read_reqs[0].entries == ()
    assert read_reqs[0].heartbeat_ctx > 0

    hb_effs = leader.step(HeartbeatTimeoutEvent(now_ms=260, timer_generation=1))
    hb_reqs = _ae_to(hb_effs, "n2")
    assert len(hb_reqs) == 1
    assert hb_reqs[0].entries == ()

    # Acking index 2 frees a slot and immediately sends waiting entries [5, 6].
    ack_effs = leader.step(
        RpcReceivedEvent(
            now_ms=270,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=2),
        )
    )
    refill_reqs = _ae_to(ack_effs, "n2")
    assert len(refill_reqs) == 1
    assert [e.index for e in refill_reqs[0].entries] == [5, 6]
    assert leader.next_index["n2"] == 7


def test_dropped_pipelined_packet_recovers_and_stale_rejection_ignored() -> None:
    """A log-mismatch rejection resets to probe mode; a stale rejection is ignored.

    Scenario: Pipeline indices 2, 3, 4. Packet 2 is dropped, so `n2` rejects packet 3 with
    `conflict_index=2`. The leader drops back to probe mode and retransmits `[2, 3, 4]`. After
    `n2` confirms index 4, a delayed stale rejection (`conflict_index=2`) arrives and is ignored.

    Why it matters: Packet loss during pipelining creates temporary gaps on followers. Falling back
    to probe repairs the gap cleanly, while ignoring stale rejections (behind `match_index`) keeps
    the peer from flapping back out of replicate mode on delayed packets.
    """
    leader = _elect_leader_core(pipeline=True, max_inflight_msgs=8, exit_probe=True)

    # Pipeline indices 2, 3, 4 to n2.
    for i in range(1, 4):
        leader.step(ClientProposalEvent(now_ms=230 + i, proposal_id=i, command=b"x"))
    assert leader.next_index["n2"] == 5

    # Suppose packet for index 2 was dropped; n2 receives index 3 and rejects with conflict_index=2.
    rej_effs = leader.step(
        RpcReceivedEvent(
            now_ms=240,
            sender="n2",
            message=AppendEntriesResponse(
                term=1,
                success=False,
                conflict_term=None,
                conflict_index=2,
            ),
        )
    )
    assert leader.next_index["n2"] == 2
    retransmit = _ae_to(rej_effs, "n2")
    assert len(retransmit) == 1
    assert [e.index for e in retransmit[0].entries] == [2, 3, 4]

    # n2 accepts [2, 3, 4] -> returns to replicate mode.
    leader.step(
        RpcReceivedEvent(
            now_ms=250,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=4),
        )
    )
    assert leader.match_index["n2"] == 4
    assert leader.next_index["n2"] == 5

    # A stale delayed rejection from earlier (conflict_index=2) must NOT reset next_index or probe.
    stale_effs = leader.step(
        RpcReceivedEvent(
            now_ms=260,
            sender="n2",
            message=AppendEntriesResponse(
                term=1,
                success=False,
                conflict_term=None,
                conflict_index=2,
            ),
        )
    )
    assert _ae_to(stale_effs, "n2") == []
    assert leader.next_index["n2"] == 5

    # Next proposal still pipelines cleanly (single entry, optimistic advance).
    p5_effs = leader.step(ClientProposalEvent(now_ms=270, proposal_id=4, command=b"x"))
    p5_reqs = _ae_to(p5_effs, "n2")
    assert [e.index for e in p5_reqs[0].entries] == [5]
    assert leader.next_index["n2"] == 6


def test_des_chaos_with_tight_pipeline_window() -> None:
    """Pipelining with max_inflight_msgs=4 stays linearizable & safe under drops/reordering.

    Why it matters: Stress-tests window backpressure, probe-mode fallback, and retransmission
    under 25% packet loss and reordering while the DES InvariantMonitor verifies safety on every
    step and full liveness resumes once packet loss stops.
    """
    cfg = RaftConfig(pipeline=True, max_inflight_msgs=4)
    cluster = SimulatedCluster(
        ("n1", "n2", "n3", "n4", "n5"),
        seed=77,
        raft_config=cfg,
        network_config=NetworkConfig(min_delay_ms=2, max_delay_ms=35, drop_rate=0.25),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3000)

    # Blast 40 concurrent proposals while 25% of packets are dropped and reordered.
    for i in range(40):
        cur_leader = cluster.single_leader()
        if cur_leader is not None:
            cluster.submit(cur_leader, f"p-{i}".encode())
        cluster.run_for_ms(5)

    # Heal packet loss and let the cluster settle.
    cluster.network_config = NetworkConfig(min_delay_ms=1, max_delay_ms=5, drop_rate=0.0)
    cluster.run_for_ms(1500)

    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=2000)
    final_leader = cluster.single_leader()
    assert final_leader is not None
    # Submit one more command after healing to confirm full liveness.
    last_pid = cluster.submit(final_leader, b"final-ok")
    cluster.run_for_ms(500)
    assert last_pid in cluster.committed_proposals
    assert len(cluster.committed_proposals) >= 20


async def test_benchmark_compare_smoke() -> None:
    """Smoke-test benchmark runner and comparison formatter end-to-end.

    Why it matters: Ensures the throughput benchmark suite and baseline-vs-pipelined comparison
    table stay compatible with `RaftConfig` and never silently break during changes.
    """
    base = await run_suite(
        num_nodes=3,
        storage_mode="memory",
        ops=30,
        concurrencies=[1, 8],
        payload_bytes=32,
        config=RaftConfig(
            heartbeat_interval_ms=30,
            election_timeout_min_ms=120,
            election_timeout_max_ms=240,
            pipeline=False,
        ),
    )
    pipe = await run_suite(
        num_nodes=3,
        storage_mode="memory",
        ops=30,
        concurrencies=[1, 8],
        payload_bytes=32,
        config=RaftConfig(
            heartbeat_interval_ms=30,
            election_timeout_min_ms=120,
            election_timeout_max_ms=240,
            pipeline=True,
            max_inflight_msgs=16,
        ),
    )
    table = format_comparison(base, pipe)
    assert "Comparison (baseline vs pipelined+batched):" in table
    assert "kv_put" in table
    assert "kv_get(ReadIndex)" in table
