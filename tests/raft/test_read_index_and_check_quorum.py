"""Phase 4C tests: ReadIndex (§6.4 zero-log linearizable reads) & Check-Quorum (§9.6)."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest

from kv_app import KVClient, KVNode, KVStateMachine, VersionedValue
from raft import (
    AsyncioTcpTransport,
    ElectionTimeoutEvent,
    FileWalStorage,
    NodeId,
    PersistEffect,
    RaftConfig,
    RaftCore,
    RaftNode,
    ReadBarrierEvent,
    ReadBarrierReadyEffect,
    Role,
    RpcReceivedEvent,
    SendRpcEffect,
    StartEvent,
)
from raft.types import AppendEntriesRequest, AppendEntriesResponse, RequestVoteResponse
from tests.harness.des import SimulatedCluster

# --- 1. ReadIndex (§6.4) Zero-Log-Write Linearizable Reads ---


@pytest.mark.parametrize("node_ids", [("n1",), ("n1", "n2", "n3"), ("n1", "n2", "n3", "n4", "n5")])
def test_read_index_performs_zero_log_writes_and_zero_persists(node_ids: tuple[str, ...]) -> None:
    cluster = SimulatedCluster(
        node_ids,
        seed=401,
        raft_config=RaftConfig(pre_vote=True, use_read_index=True, check_quorum=True),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    p1 = cluster.submit(leader, b"val-1")
    assert cluster.run_until(lambda: p1 in cluster.committed_proposals, max_ms=2_000)
    cmd_idx = cluster.committed_proposals[p1][0]

    log_len_before = len(cluster.node(leader).log)
    storage_len_before = len(cluster.storage(leader).entries)

    # Execute 20 consecutive ReadIndex barriers -> log and storage MUST NOT grow at all!
    for _ in range(20):
        bid = cluster.read_barrier(leader)
        assert cluster.run_until(lambda bid=bid: bid in cluster.ready_read_barriers, max_ms=2_000)  # type: ignore[misc]
        read_idx, last_cmd_idx = cluster.ready_read_barriers[bid]
        assert read_idx == cmd_idx
        assert last_cmd_idx == cmd_idx

    assert len(cluster.node(leader).log) == log_len_before
    assert len(cluster.storage(leader).entries) == storage_len_before


def test_read_index_ignores_stale_ctx_and_accepts_log_mismatch_ack() -> None:
    core = RaftCore(
        "n1",
        ["n2", "n3"],
        config=RaftConfig(pre_vote=False, use_read_index=True, append_noop_on_election=True),
        rng=random.Random(1),
    )
    from raft import ResetElectionTimerEffect

    start_eff = core.step(StartEvent(now_ms=0))
    timer_gen = next(
        e.timer_generation for e in start_eff if isinstance(e, ResetElectionTimerEffect)
    )
    core.step(ElectionTimeoutEvent(now_ms=200, timer_generation=timer_gen))
    core.step(
        RpcReceivedEvent(
            now_ms=205,
            sender="n2",
            message=RequestVoteResponse(term=1, vote_granted=True, pre_vote=False),
        )
    )
    assert core.role is Role.LEADER

    # ReadBarrier BEFORE current-term NOOP commits -> queued cleanly until NOOP commits!
    eff_queued = core.step(ReadBarrierEvent(now_ms=206, barrier_id=10))
    assert not any(isinstance(e, (PersistEffect, ReadBarrierReadyEffect)) for e in eff_queued)

    # n2 acks NOOP (index 1) -> commits NOOP and immediately kicks off ReadIndex round ctx=1!
    eff_noop_ack = core.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=1, heartbeat_ctx=0),
        )
    )
    assert core.commit_index == 1
    assert not any(isinstance(e, ReadBarrierReadyEffect) for e in eff_noop_ack)
    sent_ae = [
        e.message
        for e in eff_noop_ack
        if isinstance(e, SendRpcEffect) and isinstance(e.message, AppendEntriesRequest)
    ]
    assert any(m.heartbeat_ctx == 1 for m in sent_ae)

    # Stale reply with heartbeat_ctx=0 MUST NOT resolve ReadIndex round 1!
    eff_stale = core.step(
        RpcReceivedEvent(
            now_ms=212,
            sender="n3",
            message=AppendEntriesResponse(term=1, success=True, match_index=1, heartbeat_ctx=0),
        )
    )
    assert not any(isinstance(e, ReadBarrierReadyEffect) for e in eff_stale)

    # Even a log-mismatch reply (success=False) with term=1, heartbeat_ctx=1 confirms leadership!
    eff_ready = core.step(
        RpcReceivedEvent(
            now_ms=215,
            sender="n3",
            message=AppendEntriesResponse(term=1, success=False, conflict_index=1, heartbeat_ctx=1),
        )
    )
    assert ReadBarrierReadyEffect(barrier_id=10, index=1, last_command_index=0) in eff_ready


def test_log_based_read_barrier_fallback_when_read_index_disabled() -> None:
    cluster = SimulatedCluster(
        ("n1", "n2", "n3"),
        seed=402,
        raft_config=RaftConfig(pre_vote=True, use_read_index=False),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    leader = cluster.single_leader()
    assert leader is not None
    log_before = len(cluster.node(leader).log)

    bid = cluster.read_barrier(leader)
    assert cluster.run_until(lambda: bid in cluster.ready_read_barriers, max_ms=2_000)
    assert len(cluster.node(leader).log) == log_before + 1


# --- 2. Check-Quorum (§9.6) Isolated Leader Self-Step-Down ---


def test_check_quorum_isolated_leader_steps_down_without_waiting_for_heal() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(
        nodes,
        seed=403,
        raft_config=RaftConfig(
            election_timeout_min_ms=150,
            election_timeout_max_ms=300,
            heartbeat_interval_ms=50,
            pre_vote=True,
            use_read_index=True,
            check_quorum=True,
        ),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    old_leader = cluster.single_leader()
    assert old_leader is not None
    old_term = cluster.node(old_leader).current_term
    p0 = cluster.submit(old_leader, b"init")
    assert cluster.run_until(lambda: p0 in cluster.committed_proposals, max_ms=2_000)

    # Partition [old_leader, f1] (minority) from [f2, f3, f4] (majority)
    others = [n for n in nodes if n != old_leader]
    cluster.partition((old_leader, others[0]), tuple(others[1:]))

    # Submit a proposal & read barrier to the partitioned leader BEFORE Check-Quorum fires
    p_stuck = cluster.submit(old_leader, b"stuck")
    b_stuck = cluster.read_barrier(old_leader)

    # Without healing the partition, Check-Quorum MUST step down old_leader quickly!
    assert cluster.run_until(lambda: cluster.node(old_leader).role is Role.FOLLOWER, max_ms=1_000)
    assert p_stuck in cluster.rejected_proposals
    assert cluster.rejected_proposals[p_stuck][0] == "leadership_lost"
    assert b_stuck in cluster.rejected_read_barriers
    assert cluster.rejected_read_barriers[b_stuck][0] == "leadership_lost"
    # Stepping down did NOT inflate old_leader's term!
    assert cluster.node(old_leader).current_term == old_term

    # Subsequent calls on old_leader fail fast with not_leader!
    b_fast = cluster.read_barrier(old_leader)
    assert cluster.run_until(lambda: b_fast in cluster.rejected_read_barriers, max_ms=200)
    assert cluster.rejected_read_barriers[b_fast][0] == "not_leader"


def test_check_quorum_stays_leader_when_minority_crashes() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(
        nodes,
        seed=404,
        raft_config=RaftConfig(pre_vote=True, check_quorum=True),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    term = cluster.node(leader).current_term

    # Crash 2 followers (3 of 5 still alive = majority!) -> leader MUST stay leader!
    followers = [n for n in nodes if n != leader]
    cluster.crash_node(followers[0])
    cluster.crash_node(followers[1])
    cluster.run_for_ms(1_500)

    assert cluster.single_leader() == leader
    assert cluster.node(leader).current_term == term
    bid = cluster.read_barrier(leader)
    assert cluster.run_until(lambda: bid in cluster.ready_read_barriers, max_ms=1_000)


# --- 3. Real Asyncio E2E ReadIndex Zero-Log-Growth with KVClient ---


async def test_e2e_kv_read_index_zero_log_growth_over_tcp(tmp_path: Path) -> None:
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(
        election_timeout_min_ms=100,
        election_timeout_max_ms=180,
        heartbeat_interval_ms=30,
        pre_vote=True,
        use_read_index=True,
        check_quorum=True,
    )
    transports: dict[NodeId, AsyncioTcpTransport] = {
        nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
        for nid in node_ids
    }
    storages: dict[NodeId, FileWalStorage] = {
        nid: FileWalStorage(tmp_path / nid, fsync=False) for nid in node_ids
    }
    sms: dict[NodeId, KVStateMachine] = {nid: KVStateMachine() for nid in node_ids}
    raft_nodes: dict[NodeId, RaftNode] = {}
    kv_nodes: dict[NodeId, KVNode] = {}

    for t in transports.values():
        await t.start()
    try:
        for nid, t in transports.items():
            for peer_id, peer_t in transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for i, nid in enumerate(node_ids):
            rn = RaftNode(
                nid,
                [p for p in node_ids if p != nid],
                sms[nid],
                storages[nid],
                transports[nid],
                config=cfg,
                rng=random.Random(70 + i),
            )
            await rn.start()
            raft_nodes[nid] = rn
            kv_nodes[nid] = KVNode(nid, rn, sms[nid])

        deadline = asyncio.get_running_loop().time() + 3.0
        leader: NodeId | None = None
        while asyncio.get_running_loop().time() < deadline:
            leaders = [nid for nid, rn in raft_nodes.items() if rn.status().role is Role.LEADER]
            if len(leaders) == 1:
                leader = leaders[0]
                break
            await asyncio.sleep(0.01)
        assert leader is not None

        client = KVClient(kv_nodes, client_id="ri-c1", max_retries=10, retry_delay=0.03)
        await client.put("alpha", b"42")
        log_idx_after_put = raft_nodes[leader].status().last_log_index

        # 15 linearizable gets over real TCP -> ZERO new Raft log entries!
        for _ in range(15):
            assert await client.get("alpha") == VersionedValue(b"42", 1)

        assert raft_nodes[leader].status().last_log_index == log_idx_after_put
    finally:
        for rn in raft_nodes.values():
            await rn.stop()
        for t in transports.values():
            await t.stop()
        for s in storages.values():
            await s.close()
