"""Slice 3 tests: symmetric/asymmetric partitions, crash/restart, and read barriers."""

from __future__ import annotations

import pytest

from raft.core import RaftConfig
from raft.types import Role
from tests.harness.des import NetworkConfig, SimulatedCluster


def _wait_all_applied(cluster: SimulatedCluster, nodes: tuple[str, ...], cmds: list[bytes]) -> None:
    assert cluster.run_until(
        lambda: all(cluster.applied_commands(n) == cmds for n in nodes),
        max_ms=10_000,
    )


def _wait_committed(cluster: SimulatedCluster, proposal_id: int, max_ms: int = 2_000) -> None:
    assert cluster.run_until(lambda: proposal_id in cluster.committed_proposals, max_ms=max_ms)


# --- Symmetric Partitions ---


def test_symmetric_partition_3_vs_2_leader_in_minority() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=101, raft_config=RaftConfig(pre_vote=True))
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    old_leader = cluster.single_leader()
    assert old_leader is not None
    old_term = cluster.node(old_leader).current_term

    # Commit initial entry across all 5 nodes
    p0 = cluster.submit_to_leader(b"cmd-0")
    assert cluster.run_until(lambda: p0 in cluster.committed_proposals, max_ms=2_000)
    _wait_all_applied(cluster, nodes, [b"cmd-0"])

    # Partition [old_leader, f1] (minority) from [f2, f3, f4] (majority)
    others = [n for n in nodes if n != old_leader]
    minority = (old_leader, others[0])
    majority = tuple(others[1:])
    cluster.partition(minority, majority)

    # Proposal to minority leader MUST NOT commit
    p_min = cluster.submit(old_leader, b"cmd-minority")

    # Majority elects a new leader in a higher term and commits two commands
    def _majority_leader() -> str | None:
        found = [n for n in majority if cluster.node(n).role is Role.LEADER]
        return found[0] if len(found) == 1 else None

    assert cluster.run_until(lambda: _majority_leader() is not None, max_ms=3_000)
    new_leader = _majority_leader()
    assert new_leader is not None
    assert cluster.node(new_leader).current_term > old_term

    pm1 = cluster.submit(new_leader, b"cmd-maj-1")
    pm2 = cluster.submit(new_leader, b"cmd-maj-2")
    assert cluster.run_until(
        lambda: pm1 in cluster.committed_proposals and pm2 in cluster.committed_proposals,
        max_ms=3_000,
    )
    assert p_min not in cluster.committed_proposals

    # Heal partition -> old leader steps down, rejects p_min, truncates suffix, all 5 converge
    cluster.heal_all()
    assert cluster.run_until(lambda: p_min in cluster.rejected_proposals, max_ms=3_000)
    reason, hint = cluster.rejected_proposals[p_min]
    assert reason == "leadership_lost"
    assert hint in (new_leader, None)

    expected_cmds = [b"cmd-0", b"cmd-maj-1", b"cmd-maj-2"]
    _wait_all_applied(cluster, nodes, expected_cmds)
    assert cluster.single_leader() == new_leader
    leader_log = cluster.node(new_leader).log
    for nid in nodes:
        assert cluster.node(nid).log == leader_log
        assert tuple(cluster.storage(nid).entries) == leader_log[1:]


def test_symmetric_partition_3_way_split_and_heal() -> None:
    nodes = ("n1", "n2", "n3")
    cluster = SimulatedCluster(nodes, seed=102, raft_config=RaftConfig(pre_vote=True))
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    p0 = cluster.submit_to_leader(b"before-split")
    assert cluster.run_until(lambda: p0 in cluster.committed_proposals, max_ms=2_000)
    _wait_all_applied(cluster, nodes, [b"before-split"])

    # Split 1 vs 1 vs 1
    for nid in nodes:
        cluster.isolate(nid)
    p_split = cluster.submit(leader, b"during-split")
    cluster.run_for_ms(1_500)
    assert p_split not in cluster.committed_proposals

    # Heal all -> cluster recovers and commits new entry (old leader may either commit
    # during-split if it stays leader, or lose it if a different leader wins a higher term)
    cluster.heal_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    p_after = cluster.submit_to_leader(b"after-heal")
    assert cluster.run_until(lambda: p_after in cluster.committed_proposals, max_ms=3_000)
    expected = (
        [b"before-split", b"during-split", b"after-heal"]
        if p_split in cluster.committed_proposals
        else [b"before-split", b"after-heal"]
    )
    _wait_all_applied(cluster, nodes, expected)


# --- Asymmetric Partitions with Active Replication ---


def test_asymmetric_leader_to_victim_drop_with_replication() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=103, raft_config=RaftConfig(pre_vote=True))
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    term = cluster.node(leader).current_term
    victim = next(n for n in nodes if n != leader)
    healthy = tuple(n for n in nodes if n != victim)

    cluster.drop_link(leader, victim)
    cmds = [f"asym-{i}".encode() for i in range(5)]
    pids = [cluster.submit(leader, c) for c in cmds]
    assert cluster.run_until(
        lambda: all(p in cluster.committed_proposals for p in pids), max_ms=3_000
    )
    _wait_all_applied(cluster, healthy, cmds)

    # Pre-Vote kept leader uninterrupted and prevented victim term inflation
    assert cluster.single_leader() == leader
    assert cluster.node(leader).current_term == term
    assert cluster.node(victim).current_term == term

    cluster.restore_link(leader, victim)
    _wait_all_applied(cluster, nodes, cmds)


def test_asymmetric_victim_to_leader_drop_with_replication() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=104, raft_config=RaftConfig(pre_vote=True))
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    victim = next(n for n in nodes if n != leader)

    # Leader can send to victim, but victim's replies back to leader are dropped
    cluster.drop_link(victim, leader)
    cmds = [f"reply-drop-{i}".encode() for i in range(4)]
    pids = [cluster.submit(leader, c) for c in cmds]
    assert cluster.run_until(
        lambda: all(p in cluster.committed_proposals for p in pids), max_ms=3_000
    )
    _wait_all_applied(cluster, nodes, cmds)

    cluster.restore_link(victim, leader)
    cluster.run_for_ms(500)
    assert cluster.single_leader() == leader


# --- Crash & Restart Persistence + Log Replay ---


def test_follower_crash_and_catch_up_replay() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=201)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    follower = next(n for n in nodes if n != leader)

    first = [b"c1", b"c2", b"c3"]
    for c in first:
        _wait_committed(cluster, cluster.submit(leader, c))

    cluster.crash_node(follower)
    second = [b"c4", b"c5", b"c6"]
    for c in second:
        _wait_committed(cluster, cluster.submit(leader, c))

    cluster.restart_node(follower)
    expected = first + second
    _wait_all_applied(cluster, nodes, expected)
    assert tuple(cluster.storage(follower).entries) == cluster.node(leader).log[1:]


def test_leader_crash_failover_and_restart_as_follower() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=202)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    old_leader = cluster.single_leader()
    assert old_leader is not None
    cmds = [b"a1", b"a2", b"a3"]
    for c in cmds:
        _wait_committed(cluster, cluster.submit(old_leader, c))

    cluster.crash_node(old_leader)
    assert cluster.run_until(
        lambda: cluster.single_leader() is not None and cluster.single_leader() != old_leader,
        max_ms=3_000,
    )
    new_leader = cluster.single_leader()
    assert new_leader is not None

    more = [b"a4", b"a5"]
    for c in more:
        _wait_committed(cluster, cluster.submit(new_leader, c))

    cluster.restart_node(old_leader)
    expected = cmds + more
    _wait_all_applied(cluster, nodes, expected)
    assert cluster.node(old_leader).role is Role.FOLLOWER
    assert cluster.single_leader() == new_leader


def test_rolling_crash_and_restart_all_five_nodes() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=203)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    committed: list[bytes] = []
    for i, victim in enumerate(nodes):
        cluster.crash_node(victim)
        assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
        cmd = f"roll-{i}".encode()
        _wait_committed(cluster, cluster.submit_to_leader(cmd), max_ms=3_000)
        committed.append(cmd)
        cluster.restart_node(victim)
        _wait_all_applied(cluster, nodes, committed)


def test_total_cluster_crash_and_cold_restart() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=204)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    initial = [f"cold-{i}".encode() for i in range(4)]
    for c in initial:
        _wait_committed(cluster, cluster.submit_to_leader(c))
    _wait_all_applied(cluster, nodes, initial)

    # Crash ALL 5 nodes simultaneously
    for nid in nodes:
        cluster.crash_node(nid)
    cluster.run_for_ms(200)

    # Cold restart all 5 nodes from SimStorage
    for nid in nodes:
        cluster.restart_node(nid)
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    # Leader NOOP auto-flushes previously persisted committed entries
    _wait_all_applied(cluster, nodes, initial)

    # New command commits cleanly after cold restart
    p_new = cluster.submit_to_leader(b"cold-4")
    assert cluster.run_until(lambda: p_new in cluster.committed_proposals, max_ms=2_000)
    _wait_all_applied(cluster, nodes, [*initial, b"cold-4"])


# --- Linearizable Read Barriers (§8) ---


@pytest.mark.parametrize("node_ids", [("n1",), ("n1", "n2", "n3"), ("n1", "n2", "n3", "n4", "n5")])
def test_read_barrier_tracks_last_command_index(node_ids: tuple[str, ...]) -> None:
    cluster = SimulatedCluster(node_ids, seed=301)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None

    # Before any command, last_command_index is 0
    b0 = cluster.read_barrier_on_leader()
    assert cluster.run_until(lambda: b0 in cluster.ready_read_barriers, max_ms=2_000)
    idx0, cmd_idx0 = cluster.ready_read_barriers[b0]
    assert idx0 >= 1
    assert cmd_idx0 == 0

    # After committing two commands, read barrier waits until both are applied
    p1 = cluster.submit_to_leader(b"cmd-1")
    p2 = cluster.submit_to_leader(b"cmd-2")
    assert cluster.run_until(
        lambda: p1 in cluster.committed_proposals and p2 in cluster.committed_proposals,
        max_ms=2_000,
    )
    last_cmd_idx = cluster.committed_proposals[p2][0]

    b1 = cluster.read_barrier_on_leader()
    assert cluster.run_until(lambda: b1 in cluster.ready_read_barriers, max_ms=2_000)
    idx1, cmd_idx1 = cluster.ready_read_barriers[b1]
    assert idx1 >= last_cmd_idx
    assert cmd_idx1 == last_cmd_idx
    assert cluster.applied_commands(leader) == [b"cmd-1", b"cmd-2"]


def test_follower_rejects_read_barrier_with_leader_hint() -> None:
    nodes = ("n1", "n2", "n3")
    cluster = SimulatedCluster(nodes, seed=302)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    leader = cluster.single_leader()
    assert leader is not None
    assert cluster.run_until(
        lambda: all(cluster.node(n).leader_id == leader for n in nodes),
        max_ms=1_000,
    )
    follower = next(n for n in nodes if n != leader)

    b = cluster.read_barrier(follower)
    assert cluster.run_until(lambda: b in cluster.rejected_read_barriers, max_ms=1_000)
    assert cluster.rejected_read_barriers[b] == ("not_leader", leader)


def test_partitioned_stale_leader_cannot_serve_read_barrier() -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(
        nodes,
        seed=303,
        raft_config=RaftConfig(pre_vote=True, check_quorum=False),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    old_leader = cluster.single_leader()
    assert old_leader is not None
    p1 = cluster.submit(old_leader, b"cmd-1")
    assert cluster.run_until(lambda: p1 in cluster.committed_proposals, max_ms=2_000)

    others = [n for n in nodes if n != old_leader]
    minority = (old_leader, others[0])
    majority = tuple(others[1:])
    cluster.partition(minority, majority)

    def _majority_leader() -> str | None:
        found = [n for n in majority if cluster.node(n).role is Role.LEADER]
        return found[0] if len(found) == 1 else None

    assert cluster.run_until(lambda: _majority_leader() is not None, max_ms=3_000)
    new_leader = _majority_leader()
    assert new_leader is not None
    p2 = cluster.submit(new_leader, b"cmd-2")
    assert cluster.run_until(lambda: p2 in cluster.committed_proposals, max_ms=2_000)

    # Stale leader attempts read barrier -> MUST NOT complete!
    stale_barrier = cluster.read_barrier(old_leader)
    cluster.run_for_ms(1_500)
    assert stale_barrier not in cluster.ready_read_barriers

    # Healing causes stale leader to step down and reject barrier with leadership_lost
    cluster.heal_all()
    assert cluster.run_until(lambda: stale_barrier in cluster.rejected_read_barriers, max_ms=3_000)
    reason, hint = cluster.rejected_read_barriers[stale_barrier]
    assert reason == "leadership_lost"
    assert hint in (new_leader, None)


# --- Combined Seeded Fault Chaos ---


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_combined_partition_crash_proposal_read_barrier_chaos(seed: int) -> None:
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(
        nodes,
        seed=seed,
        raft_config=RaftConfig(pre_vote=True, append_noop_on_election=True),
        network_config=NetworkConfig(
            min_delay_ms=5, max_delay_ms=30, drop_rate=0.10, dup_rate=0.10
        ),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)

    # Phase A: initial writes
    p0 = cluster.submit_to_leader(f"init-{seed}".encode())
    assert cluster.run_until(lambda: p0 in cluster.committed_proposals, max_ms=5_000)

    # Phase B: partition 2 vs 3 and crash one minority node
    leader = cluster.single_leader()
    assert leader is not None
    others = [n for n in nodes if n != leader]
    cluster.partition((leader, others[0]), tuple(others[1:]))
    cluster.crash_node(others[0])

    cluster.run_until(
        lambda: any(cluster.node(n).role is Role.LEADER for n in others[1:]),
        max_ms=5_000,
    )
    maj_leader = next(n for n in others[1:] if cluster.node(n).role is Role.LEADER)
    p1 = cluster.submit(maj_leader, f"maj-{seed}".encode())
    b1 = cluster.read_barrier(maj_leader)
    assert cluster.run_until(
        lambda: p1 in cluster.committed_proposals and b1 in cluster.ready_read_barriers,
        max_ms=5_000,
    )

    # Phase C: heal & restart crashed node -> full convergence
    cluster.heal_all()
    cluster.restart_node(others[0])
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)
    p2 = cluster.submit_to_leader(f"post-{seed}".encode())
    assert cluster.run_until(lambda: p2 in cluster.committed_proposals, max_ms=5_000)

    expected = [f"init-{seed}".encode(), f"maj-{seed}".encode(), f"post-{seed}".encode()]
    _wait_all_applied(cluster, nodes, expected)
