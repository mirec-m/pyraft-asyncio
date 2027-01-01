"""Phase 4B tests: Dynamic Membership Changes (Ongaro Dissertation §4.1 + 2015 Erratum).

Tests safe online cluster reconfiguration (adding and removing one voter at a time):
1. July 2015 Erratum guard (must commit an entry in the current term before reconfiguring) and
   single-change-in-flight serialization so adjacent quorums always overlap.
2. Validation guards (duplicate member, unknown member, refusing to remove the last voter).
3. Growing a cluster (`3 -> 4 -> 5`) and proving newly joined nodes form a working quorum.
4. Shrinking a cluster (`4 -> 3 -> 2`), including leader self-removal (§4.2.2).
5. Reverting active membership if an uncommitted `CONFIG` log entry is truncated/overwritten.
6. Preserving dynamic voter sets across `InstallSnapshot` and local compaction/restarts.
7. Live asyncio TCP + WAL end-to-end add-server and leader self-removal.
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest

from kv_app import KVClient, KVNode, KVStateMachine, VersionedValue
from pyraft_asyncio import (
    AsyncioTcpTransport,
    ClientProposalEvent,
    ConfigChangeCommittedEffect,
    ConfigChangeError,
    ConfigChangeEvent,
    ElectionTimeoutEvent,
    FileWalStorage,
    HardState,
    LogEntry,
    NodeId,
    PersistedState,
    RaftConfig,
    RaftCore,
    RaftNode,
    RejectConfigChangeEffect,
    Role,
    RpcReceivedEvent,
    StartEvent,
    encode_voters,
)
from pyraft_asyncio.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    EntryKind,
    RequestVoteResponse,
)
from tests.harness.des import SimulatedCluster


def _wait_committed_cfg(
    cluster: SimulatedCluster, change_id: int, max_ms: int = 5_000
) -> tuple[str, ...]:
    """Run the simulator until `change_id` commits and return the new sorted voter tuple."""
    assert cluster.run_until(lambda: change_id in cluster.committed_config_changes, max_ms=max_ms)
    return cluster.committed_config_changes[change_id][2]


def _wait_committed_prop(cluster: SimulatedCluster, proposal_id: int, max_ms: int = 5_000) -> None:
    """Run the simulator until client proposal `proposal_id` commits."""
    assert cluster.run_until(lambda: proposal_id in cluster.committed_proposals, max_ms=max_ms)


# --- 1. July 2015 Erratum & Validation Guards ---


def test_2015_erratum_blocks_config_change_before_current_term_commit() -> None:
    """Enforce Ongaro's July 2015 erratum and the one-config-change-at-a-time safety invariant.

    Scenario: Elect a leader WITHOUT an automatic election NOOP, try to add `n4` immediately
    (must reject with `no_current_term_commit`), commit one anchor entry in term 1, add `n4`
    (succeeds and activates immediately), then try to add `n5` before `n4`'s change commits
    (must reject with `config_change_in_progress`).

    Why it matters: Ongaro discovered in 2015 that allowing a single-server membership change
    before committing in the current term -- or allowing two uncommitted changes concurrently --
    can let two disjoint majorities form simultaneously and elect two leaders (split-brain).
    """
    # Leader elected WITHOUT append_noop_on_election has NOT committed in its current term yet.
    core = RaftCore(
        "n1",
        ["n2", "n3"],
        config=RaftConfig(pre_vote=False, append_noop_on_election=False),
        rng=random.Random(1),
    )
    from pyraft_asyncio import ResetElectionTimerEffect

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

    # Must REJECT config change before any current-term entry commits.
    eff_rej = core.step(
        ConfigChangeEvent(now_ms=210, change_id=1, action="add", target_node_id="n4")
    )
    assert (
        RejectConfigChangeEffect(change_id=1, reason="no_current_term_commit", leader_id="n1")
        in eff_rej
    )

    # Commit one entry in term 1 -> now a single config change is permitted.
    core.step(ClientProposalEvent(now_ms=215, proposal_id=1, command=b"anchor"))
    core.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=1),
        )
    )
    assert core.commit_index == 1

    eff_ok = core.step(
        ConfigChangeEvent(now_ms=225, change_id=2, action="add", target_node_id="n4")
    )
    assert not any(isinstance(e, RejectConfigChangeEffect) for e in eff_ok)
    # Per §4.1, the new configuration takes effect immediately upon log append (before commit).
    assert core.voters == ("n1", "n2", "n3", "n4")

    # While change 2 is still uncommitted, a second concurrent change MUST be rejected.
    eff_in_prog = core.step(
        ConfigChangeEvent(now_ms=226, change_id=3, action="add", target_node_id="n5")
    )
    assert (
        RejectConfigChangeEffect(change_id=3, reason="config_change_in_progress", leader_id="n1")
        in eff_in_prog
    )

    # Commit change 2 using the NEW 4-node quorum of 3 (n1 + n2 + n3).
    core.step(
        RpcReceivedEvent(
            now_ms=230,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=2),
        )
    )
    eff_commit = core.step(
        RpcReceivedEvent(
            now_ms=231,
            sender="n3",
            message=AppendEntriesResponse(term=1, success=True, match_index=2),
        )
    )
    assert (
        ConfigChangeCommittedEffect(change_id=2, index=2, term=1, voters=("n1", "n2", "n3", "n4"))
        in eff_commit
    )


def test_config_change_validation_guards() -> None:
    """Reject invalid membership mutations and redirect follower config requests to the leader.

    Why it matters: Removing the last member would leave an empty, unrecoverable cluster; adding
    an existing member or removing a nonexistent one would corrupt quorum sizes.
    """
    # 1-node cluster cannot remove its last member, and rejects already_member / not_member.
    cluster = SimulatedCluster(("n1",), seed=3)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() == "n1", max_ms=1_000)

    c_dup = cluster.add_server("n1", "n1")
    c_missing = cluster.remove_server("n1", "ghost")
    c_last = cluster.remove_server("n1", "n1")
    assert cluster.run_until(
        lambda: all(c in cluster.rejected_config_changes for c in (c_dup, c_missing, c_last)),
        max_ms=1_000,
    )
    assert cluster.rejected_config_changes[c_dup][0] == "already_member"
    assert cluster.rejected_config_changes[c_missing][0] == "not_member"
    assert cluster.rejected_config_changes[c_last][0] == "cannot_remove_last_member"

    # Follower rejects config change with not_leader + leader hint.
    c3 = SimulatedCluster(("n1", "n2", "n3"), seed=4)
    c3.start_all()
    assert c3.run_until(lambda: c3.single_leader() is not None, max_ms=3_000)
    leader = c3.single_leader()
    assert leader is not None
    assert c3.run_until(
        lambda: all(c3.node(n).leader_id == leader for n in ("n1", "n2", "n3")), max_ms=1_000
    )
    follower = next(n for n in ("n1", "n2", "n3") if n != leader)
    cf = c3.add_server(follower, "n4")
    assert c3.run_until(lambda: cf in c3.rejected_config_changes, max_ms=1_000)
    assert c3.rejected_config_changes[cf] == ("not_leader", leader)


# --- 2. Grow Cluster 3 -> 4 -> 5 & Verify New Nodes Vote ---


def test_grow_cluster_from_3_to_5_and_new_nodes_form_quorum() -> None:
    """Grow a 3-node cluster to 5 nodes one by one, then prove the new nodes vote and form quorum.

    Scenario: Commit 4 commands on `(n1, n2, n3)`, add `n4`, add `n5`, and then crash two of the
    original nodes so the 3 survivors MUST include both `n4` and `n5` to elect a leader and commit.

    Why it matters: Verifies joining nodes stay silent before being added (never self-electing),
    replicate the full log history, and become full voting peers in the new 5-node quorum.
    """
    cluster = SimulatedCluster(("n1", "n2", "n3"), seed=42)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    leader = cluster.single_leader()
    assert leader is not None

    # Commit initial commands (also ensures current-term NOOP is committed).
    init_cmds = [f"k{i}".encode() for i in range(4)]
    for cmd in init_cmds:
        _wait_committed_prop(cluster, cluster.submit(leader, cmd))

    # Spawn joining node n4: must stay quiet and NOT self-elect while waiting to be added.
    cluster.spawn_joining_node("n4")
    cluster.run_for_ms(600)
    assert cluster.node("n4").role is Role.FOLLOWER
    assert cluster.single_leader() == leader

    # Add n4 -> 4-node cluster; n4 replicates all 4 prior commands.
    c4 = cluster.add_server(leader, "n4")
    assert _wait_committed_cfg(cluster, c4) == ("n1", "n2", "n3", "n4")
    assert cluster.run_until(lambda: cluster.applied_commands("n4") == init_cmds, max_ms=3_000)

    # Spawn and add n5 -> 5-node cluster.
    cluster.spawn_joining_node("n5")
    c5 = cluster.add_server(leader, "n5")
    assert _wait_committed_cfg(cluster, c5) == ("n1", "n2", "n3", "n4", "n5")
    assert cluster.run_until(lambda: cluster.applied_commands("n5") == init_cmds, max_ms=3_000)

    # Crash two original nodes -> remaining 3 (including n4 & n5) MUST elect leader & commit.
    other_orig = next(n for n in ("n1", "n2", "n3") if n != leader)
    to_crash = (other_orig, leader)
    for nid in to_crash:
        cluster.crash_node(nid)

    survivors = tuple(n for n in ("n1", "n2", "n3", "n4", "n5") if n not in to_crash)
    assert cluster.run_until(lambda: cluster.single_leader() in survivors, max_ms=5_000)
    p_after = cluster.submit_to_leader(b"after-grow")
    _wait_committed_prop(cluster, p_after)
    assert cluster.run_until(
        lambda: all(cluster.applied_commands(n) == [*init_cmds, b"after-grow"] for n in survivors),
        max_ms=3_000,
    )


# --- 3. Remove Follower & Leader Self-Removal (§4.2.2) ---


def test_remove_follower_and_leader_self_removal() -> None:
    """Remove a follower (4 -> 3), then have the leader remove ITSELF (3 -> 2) cleanly (§4.2.2).

    Why it matters: A leader removing itself is a tricky edge case -- it must still manage
    replication until the `CONFIG` entry excluding itself is committed by a majority of the NEW
    configuration, then immediately step down to follower and stop triggering elections so it does
    not disrupt the surviving 2-node cluster.
    """
    cluster = SimulatedCluster(("n1", "n2", "n3", "n4"), seed=71)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    leader = cluster.single_leader()
    assert leader is not None
    # Wait for initial NOOP + command commit in current term before reconfiguring.
    _wait_committed_prop(cluster, cluster.submit(leader, b"c0"))

    # Remove a follower first (4 -> 3).
    victim = next(n for n in ("n1", "n2", "n3", "n4") if n != leader)
    c_rem_f = cluster.remove_server(leader, victim)
    expected_3 = tuple(sorted(n for n in ("n1", "n2", "n3", "n4") if n != victim))
    assert _wait_committed_cfg(cluster, c_rem_f) == expected_3

    # Now leader removes ITSELF (3 -> 2).
    c_rem_self = cluster.remove_server(leader, leader)
    expected_2 = tuple(sorted(n for n in expected_3 if n != leader))
    assert _wait_committed_cfg(cluster, c_rem_self) == expected_2

    # Old leader MUST step down immediately and NOT re-elect itself.
    assert cluster.node(leader).role is Role.FOLLOWER
    assert leader not in cluster.node(leader).voters

    # Remaining 2 voters elect a new leader and commit new writes.
    assert cluster.run_until(lambda: cluster.single_leader() in expected_2, max_ms=5_000)
    new_leader = cluster.single_leader()
    assert new_leader in expected_2
    _wait_committed_prop(cluster, cluster.submit(new_leader, b"after-self-removal"))
    assert cluster.run_until(
        lambda: all(
            cluster.applied_commands(n) == [b"c0", b"after-self-removal"] for n in expected_2
        ),
        max_ms=3_000,
    )
    # Old removed leader stayed quiet (did not start disruptive elections).
    assert cluster.node(leader).role is Role.FOLLOWER


# --- 4. Uncommitted CONFIG Truncation Reverts Active Membership ---


def test_truncation_reverts_uncommitted_config_entry() -> None:
    """Revert active voters when a conflicting higher-term entry overwrites an uncommitted CONFIG.

    Scenario: Follower `n2` appends an uncommitted term-2 `CONFIG` entry adding `n4` (which takes
    effect immediately per §4.1), then receives a conflicting term-3 `COMMAND` at index 1.

    Why it matters: If `n2` forgot to roll back its active `voters` set upon truncating the
    uncommitted `CONFIG` entry, it would compute quorums using phantom member `n4` forever.
    """
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=2), ()),
    )
    assert follower.voters == ("n1", "n2", "n3")

    # Append uncommitted CONFIG adding n4 in term 2 -> activates immediately.
    cfg_entry = LogEntry(
        index=1, term=2, kind=EntryKind.CONFIG, command=encode_voters(("n1", "n2", "n3", "n4"))
    )
    follower.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n1",
            message=AppendEntriesRequest(
                term=2,
                leader_id="n1",
                prev_log_index=0,
                prev_log_term=0,
                entries=(cfg_entry,),
                leader_commit=0,
            ),
        )
    )
    assert follower.status().voters == ("n1", "n2", "n3", "n4")

    # Conflicting term-3 entry overwrites index 1 -> MUST revert voters back to (n1, n2, n3).
    overwrite = LogEntry(index=1, term=3, kind=EntryKind.COMMAND, command=b"override")
    follower.step(
        RpcReceivedEvent(
            now_ms=20,
            sender="n3",
            message=AppendEntriesRequest(
                term=3,
                leader_id="n3",
                prev_log_index=0,
                prev_log_term=0,
                entries=(overwrite,),
                leader_commit=1,
            ),
        )
    )
    assert follower.status().voters == ("n1", "n2", "n3")


# --- 5. AddServer on Compacted Leader (InstallSnapshot Preserves Voters) ---


def test_add_server_on_compacted_leader_via_install_snapshot() -> None:
    """Verify joining a compacted cluster preserves dynamic `voters` across snapshot + reboot.

    Scenario: Compact the leader at index 6, add brand-new `n4` (which must catch up via
    `InstallSnapshot` + tail + `CONFIG`), then compact, crash, and restart `n4`.

    Why it matters: Snapshots discard old `CONFIG` log entries. Storing `voters` inside snapshot
    metadata ensures compacted or rebooted servers remember their current cluster membership.
    """
    cluster = SimulatedCluster(("n1", "n2", "n3"), seed=88)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    leader = cluster.single_leader()
    assert leader is not None

    for i in range(8):
        _wait_committed_prop(cluster, cluster.submit(leader, f"m{i}".encode()))

    # Compact leader at index 6; snapshot captures the current voter set.
    cluster.take_snapshot(leader, last_included_index=6, data=b"snap-with-voters")
    cluster.run_for_ms(50)
    snap = cluster.storage(leader).snapshot
    assert snap is not None
    assert snap.voters == ("n1", "n2", "n3")

    # Join brand-new n4 -> catches up snapshot + tail + CONFIG entry.
    cluster.spawn_joining_node("n4")
    c4 = cluster.add_server(leader, "n4")
    assert _wait_committed_cfg(cluster, c4) == ("n1", "n2", "n3", "n4")
    assert cluster.run_until(
        lambda: (
            len(cluster.installed_snapshots["n4"]) >= 1
            and cluster.node("n4").voters == ("n1", "n2", "n3", "n4")
        ),
        max_ms=5_000,
    )

    # Compact n4 after CONFIG committed, crash & restart n4 -> voters MUST survive snapshot reload.
    n4_last = cluster.node("n4").last_applied
    cluster.take_snapshot("n4", last_included_index=n4_last, data=b"n4-snap")
    cluster.run_for_ms(50)
    cluster.crash_node("n4")
    cluster.restart_node("n4")
    assert cluster.node("n4").voters == ("n1", "n2", "n3", "n4")


# --- 6. Real Asyncio E2E Dynamic Membership (Add n4 + Leader Self-Remove) ---


async def test_e2e_asyncio_dynamic_add_and_leader_self_removal(tmp_path: Path) -> None:
    """End-to-end TCP + WAL test: live `add_server('n4')` followed by live leader self-removal.

    Scenario: Boot a 3-node KV cluster, write `k1`/`k2`, wire up a fresh joining node `n4`
    (`join=True`) over loopback TCP, add it live, wait for `n4` to replicate `k1`/`k2`, have the
    leader remove itself live, and verify the surviving 3 nodes serve reads and writes seamlessly.

    Why it matters: Proves dynamic reconfiguration works across real sockets, WAL persistence,
    and client retries (effectively a zero-downtime node replacement).
    """
    cfg = RaftConfig(
        election_timeout_min_ms=100,
        election_timeout_max_ms=180,
        heartbeat_interval_ms=30,
        pre_vote=True,
    )
    initial_ids = ("n1", "n2", "n3")
    transports: dict[NodeId, AsyncioTcpTransport] = {
        nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
        for nid in initial_ids
    }
    storages: dict[NodeId, FileWalStorage] = {
        nid: FileWalStorage(tmp_path / nid, fsync=False) for nid in initial_ids
    }
    sms: dict[NodeId, KVStateMachine] = {nid: KVStateMachine() for nid in initial_ids}
    raft_nodes: dict[NodeId, RaftNode] = {}
    kv_nodes: dict[NodeId, KVNode] = {}

    for t in transports.values():
        await t.start()
    try:
        for nid, t in transports.items():
            for peer_id, peer_t in transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for i, nid in enumerate(initial_ids):
            rn = RaftNode(
                nid,
                [p for p in initial_ids if p != nid],
                sms[nid],
                storages[nid],
                transports[nid],
                config=cfg,
                rng=random.Random(50 + i),
            )
            await rn.start()
            raft_nodes[nid] = rn
            kv_nodes[nid] = KVNode(nid, rn, sms[nid])

        # Wait for leader & initial write (guarantees current-term commit)
        deadline = asyncio.get_running_loop().time() + 3.0
        leader: NodeId | None = None
        while asyncio.get_running_loop().time() < deadline:
            leaders = [nid for nid, rn in raft_nodes.items() if rn.status().role is Role.LEADER]
            if len(leaders) == 1:
                leader = leaders[0]
                break
            await asyncio.sleep(0.01)
        assert leader is not None

        client = KVClient(kv_nodes, client_id="dyn-c1", max_retries=10, retry_delay=0.03)
        await client.put("k1", b"one")
        await client.put("k2", b"two")

        # Validation error check over real RaftNode
        with pytest.raises(ConfigChangeError, match="already_member"):
            await raft_nodes[leader].add_server(leader, timeout=2.0)

        # Dynamically spin up n4 (join=True) and wire TCP addresses
        t4 = AsyncioTcpTransport("n4", "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
        await t4.start()
        transports["n4"] = t4
        for nid in initial_ids:
            t4.update_peer_addr(nid, ("127.0.0.1", transports[nid].bound_port))
            transports[nid].update_peer_addr("n4", ("127.0.0.1", t4.bound_port))
        storages["n4"] = FileWalStorage(tmp_path / "n4", fsync=False)
        sms["n4"] = KVStateMachine()
        raft_nodes["n4"] = RaftNode(
            "n4",
            initial_ids,
            sms["n4"],
            storages["n4"],
            t4,
            config=cfg,
            rng=random.Random(99),
            join=True,
        )
        kv_nodes["n4"] = KVNode("n4", raft_nodes["n4"], sms["n4"])
        await raft_nodes["n4"].start()

        # Add n4 live!
        voters_4 = await raft_nodes[leader].add_server("n4", timeout=3.0)
        assert voters_4 == ("n1", "n2", "n3", "n4")

        # Wait for n4 to catch up k1 & k2
        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline:
            if sms["n4"].get_local("k2") == VersionedValue(b"two", 2):
                break
            await asyncio.sleep(0.02)
        assert sms["n4"].get_local("k1") == VersionedValue(b"one", 1)
        assert sms["n4"].get_local("k2") == VersionedValue(b"two", 2)

        # Old leader removes ITSELF live over TCP!
        remaining_voters = await raft_nodes[leader].remove_server(leader, timeout=3.0)
        assert leader not in remaining_voters
        assert len(remaining_voters) == 3

        # Surviving 3-node cluster (including newly added n4) serves reads & writes seamlessly
        surviving_kv = {nid: kv_nodes[nid] for nid in remaining_voters}
        client2 = KVClient(surviving_kv, client_id="dyn-c2", max_retries=15, retry_delay=0.04)
        assert await client2.get("k1") == VersionedValue(b"one", 1)
        await client2.put("k3", b"three")
        assert await client2.get("k3") == VersionedValue(b"three", 3)
    finally:
        for rn in raft_nodes.values():
            await rn.stop()
        for t in transports.values():
            await t.stop()
        for s in storages.values():
            await s.close()
