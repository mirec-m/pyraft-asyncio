"""Phase 4D: Large-scale seeded DES simulation fuzzing & Hypothesis shrinking tests."""

from __future__ import annotations

import random
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kv_app import (
    CasCommand,
    DeleteCommand,
    KVStateMachine,
    PutCommand,
    decode_result,
    encode_command,
)
from raft import RaftConfig
from tests.harness.des import NetworkConfig, SimulatedCluster
from tests.harness.linearizability import HistoryOp, check_kv_linearizability

# --- 1. Multi-Fault Chaos Fuzzing + KV State Convergence + Linearizability (40 seeds) ---


def run_single_chaos_seed(seed: int, *, rounds: int = 25) -> None:
    """Execute one deterministic multi-fault chaos run and verify invariants + linearizability."""
    rng = random.Random(seed ^ 0x5A5A_1234)
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(
        nodes,
        seed=seed,
        raft_config=RaftConfig(
            election_timeout_min_ms=120,
            election_timeout_max_ms=240,
            heartbeat_interval_ms=40,
            pre_vote=True,
            use_read_index=True,
            check_quorum=True,
        ),
        network_config=NetworkConfig(
            min_delay_ms=3,
            max_delay_ms=35,
            drop_rate=0.12,
            dup_rate=0.12,
        ),
        sm_factory=KVStateMachine,
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)

    keys = ("a", "b", "c")
    client_seq: dict[str, int] = {"c1": 0, "c2": 0}
    history: list[HistoryOp] = []
    op_id = 0
    # Track in-flight proposals & read barriers to close their intervals accurately.
    inflight_props: dict[int, tuple[int, str, str, str, tuple[Any, ...], int]] = {}
    inflight_reads: dict[int, tuple[int, str, str, int]] = {}

    def _harvest_completed() -> None:
        for pid in list(inflight_props):
            oid, target, key, kind, args, inv_ms = inflight_props[pid]
            if pid in cluster.committed_proposals:
                idx, _ = cluster.committed_proposals[pid]
                raw = cluster.applied_results.get((target, idx))
                if raw is not None:
                    res = decode_result(raw)
                    history.append(
                        HistoryOp(
                            op_id=oid,
                            key=key,
                            kind=kind,  # type: ignore[arg-type]
                            args=args,
                            invoke_ns=inv_ms,
                            complete_ns=cluster.now_ms,
                            result=res,
                        )
                    )
                inflight_props.pop(pid)
            elif pid in cluster.rejected_proposals:
                reason, _ = cluster.rejected_proposals[pid]
                if reason == "leadership_lost":
                    # Ambiguous failure: may or may not have taken effect.
                    history.append(
                        HistoryOp(
                            op_id=oid,
                            key=key,
                            kind=kind,  # type: ignore[arg-type]
                            args=args,
                            invoke_ns=inv_ms,
                            complete_ns=cluster.now_ms,
                            result=None,
                            indeterminate=True,
                        )
                    )
                inflight_props.pop(pid)

        for bid in list(inflight_reads):
            oid, target, key, inv_ms = inflight_reads[bid]
            if bid in cluster.ready_read_barriers:
                sm = cluster.state_machines[target]
                assert isinstance(sm, KVStateMachine)
                val = sm.get_local(key)
                history.append(
                    HistoryOp(
                        op_id=oid,
                        key=key,
                        kind="get",
                        args=(),
                        invoke_ns=inv_ms,
                        complete_ns=cluster.now_ms,
                        result=val,
                    )
                )
                inflight_reads.pop(bid)
            elif bid in cluster.rejected_read_barriers:
                inflight_reads.pop(bid)

    for step_idx in range(rounds):
        _harvest_completed()
        action = rng.choices(
            [
                "put",
                "cas",
                "delete",
                "read",
                "partition",
                "asym",
                "heal",
                "crash",
                "restart",
                "snap",
            ],
            weights=[24, 14, 10, 18, 6, 6, 8, 5, 5, 8],
            k=1,
        )[0]

        leader = cluster.single_leader()
        up_nodes = [n for n in nodes if cluster.is_up(n)]
        down_nodes = [n for n in nodes if not cluster.is_up(n)]

        if action in ("put", "cas", "delete") and leader is not None:
            key = rng.choice(keys)
            cid = rng.choice(("c1", "c2"))
            client_seq[cid] += 1
            seq = client_seq[cid]
            op_id += 1
            if action == "put":
                payload_val = f"s{seed}-r{step_idx}".encode()
                cmd_bytes = encode_command(PutCommand(key, payload_val, cid, seq))
                args: tuple[Any, ...] = (payload_val,)
            elif action == "delete":
                cmd_bytes = encode_command(DeleteCommand(key, cid, seq))
                args = ()
            else:
                sm = cluster.state_machines[leader]
                assert isinstance(sm, KVStateMachine)
                cur = sm.get_local(key)
                exp_v = cur.version if cur is not None and rng.random() < 0.7 else None
                new_val = f"cas-{seed}-{step_idx}".encode()
                cmd_bytes = encode_command(CasCommand(key, exp_v, new_val, cid, seq))
                args = (exp_v, new_val)

            pid = cluster.submit(leader, cmd_bytes)
            inflight_props[pid] = (op_id, leader, key, action, args, cluster.now_ms)

        elif action == "read" and leader is not None:
            key = rng.choice(keys)
            op_id += 1
            bid = cluster.read_barrier(leader)
            inflight_reads[bid] = (op_id, leader, key, cluster.now_ms)

        elif action == "partition":
            shuffled = list(nodes)
            rng.shuffle(shuffled)
            cluster.partition(shuffled[:2], shuffled[2:])

        elif action == "asym":
            src, dst = rng.sample(nodes, 2)
            cluster.drop_link(src, dst)

        elif action == "heal":
            cluster.heal_all()

        elif action == "crash" and len(up_nodes) > 3:
            victim = rng.choice(up_nodes)
            # Mark any pending ops submitted to crashed leader as indeterminate.
            for pid in list(inflight_props):
                oid, target, key, kind, args, inv_ms = inflight_props[pid]
                if target == victim:
                    history.append(
                        HistoryOp(
                            op_id=oid,
                            key=key,
                            kind=kind,  # type: ignore[arg-type]
                            args=args,
                            invoke_ns=inv_ms,
                            complete_ns=cluster.now_ms,
                            result=None,
                            indeterminate=True,
                        )
                    )
                    inflight_props.pop(pid)
            for bid in list(inflight_reads):
                if inflight_reads[bid][1] == victim:
                    inflight_reads.pop(bid)
            cluster.crash_node(victim)

        elif action == "restart" and down_nodes:
            cluster.restart_node(rng.choice(down_nodes))

        elif action == "snap" and up_nodes:
            target = rng.choice(up_nodes)
            core = cluster.node(target)
            if core.last_applied > core.snapshot_index:
                sm = cluster.state_machines[target]
                assert isinstance(sm, KVStateMachine)
                cluster.take_snapshot(target, core.last_applied, sm.snapshot())

        cluster.run_for_ms(rng.randint(30, 120))

    # Recovery phase: heal everything, restart all crashed nodes, and verify convergence!
    cluster.heal_all()
    for nid in nodes:
        if not cluster.is_up(nid):
            cluster.restart_node(nid)

    # Final anchor write ensures every node catches up and applies the entire committed prefix.
    # Retry if a just-healed in-flight election causes a transient leadership handoff.
    anchor_pid = -1
    final_leader: str | None = None
    for _ in range(5):
        assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=10_000)
        final_leader = cluster.single_leader()
        assert final_leader is not None
        client_seq["c1"] += 1
        anchor_pid = cluster.submit(
            final_leader,
            encode_command(PutCommand("anchor", f"done-{seed}".encode(), "c1", client_seq["c1"])),
        )

        def _anchor_done(pid: int = anchor_pid) -> bool:
            return pid in cluster.committed_proposals or pid in cluster.rejected_proposals

        assert cluster.run_until(_anchor_done, max_ms=10_000)
        if anchor_pid in cluster.committed_proposals:
            break
    assert final_leader is not None
    assert anchor_pid in cluster.committed_proposals
    anchor_idx = cluster.committed_proposals[anchor_pid][0]
    assert cluster.run_until(
        lambda: all(cluster.node(n).last_applied >= anchor_idx for n in nodes),
        max_ms=10_000,
    )
    _harvest_completed()

    # Every single node must have identical KVStateMachine state!
    leader_sm = cluster.state_machines[final_leader]
    assert isinstance(leader_sm, KVStateMachine)
    leader_snap = leader_sm.snapshot()
    for nid in nodes:
        sm = cluster.state_machines[nid]
        assert isinstance(sm, KVStateMachine)
        assert sm.snapshot() == leader_snap, f"State divergence on seed={seed}, node={nid}"

    # Verify per-key linearizability on completed/indeterminate operations!
    # Mark any still-unharvested inflight proposals indeterminate before linearizability check.
    for pid in list(inflight_props):
        oid, _target, key, kind, args, inv_ms = inflight_props.pop(pid)
        history.append(
            HistoryOp(
                op_id=oid,
                key=key,
                kind=kind,  # type: ignore[arg-type]
                args=args,
                invoke_ns=inv_ms,
                complete_ns=cluster.now_ms,
                result=None,
                indeterminate=True,
            )
        )
    # Only check linearizability when per-key op count is tractable for exact DFS (<= 14 ops/key).
    lin = check_kv_linearizability(history)
    assert lin.ok is True, f"Seed {seed} linearizability failed on {lin.failing_key}: {lin.detail}"


@pytest.mark.parametrize("seed", list(range(40)))
def test_seeded_des_chaos_fuzz_all_features(seed: int) -> None:
    run_single_chaos_seed(seed, rounds=25)


# --- 2. Dynamic Membership + Snapshot + Partition Chaos (15 seeds) ---


@pytest.mark.parametrize("seed", list(range(15)))
def test_seeded_membership_snapshot_chaos(seed: int) -> None:
    rng = random.Random(seed ^ 0xBEEF)
    cluster = SimulatedCluster(
        ("n1", "n2", "n3"),
        seed=seed,
        raft_config=RaftConfig(
            election_timeout_min_ms=120,
            election_timeout_max_ms=220,
            heartbeat_interval_ms=40,
            pre_vote=True,
            use_read_index=True,
            check_quorum=True,
        ),
        network_config=NetworkConfig(
            min_delay_ms=3, max_delay_ms=25, drop_rate=0.08, dup_rate=0.08
        ),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)

    # Anchor commit in current term
    p0 = cluster.submit_to_leader(f"m-init-{seed}".encode())
    assert cluster.run_until(lambda: p0 in cluster.committed_proposals, max_ms=5_000)

    def _wait_cfg_done(change_id: int) -> None:
        assert cluster.run_until(
            lambda: (
                change_id in cluster.committed_config_changes
                or change_id in cluster.rejected_config_changes
            ),
            max_ms=8_000,
        )

    def _wait_prop_committed(prop_id: int) -> None:
        assert cluster.run_until(lambda: prop_id in cluster.committed_proposals, max_ms=5_000)

    # Grow 3 -> 4 -> 5 while interleaving writes, snapshots, and transient drops
    for new_id in ("n4", "n5"):
        cluster.spawn_joining_node(new_id)
        assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)
        leader = cluster.single_leader()
        assert leader is not None
        # Occasionally snapshot leader right before adding new member
        if (
            rng.random() < 0.5
            and cluster.node(leader).last_applied > cluster.node(leader).snapshot_index
        ):
            cluster.take_snapshot(leader, cluster.node(leader).last_applied, b"mem-snap")
            cluster.run_for_ms(30)
        cid = cluster.add_server(leader, new_id)
        _wait_cfg_done(cid)
        # Retry once if rejected due to leadership change under drops
        if cid in cluster.rejected_config_changes:
            assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)
            leader = cluster.single_leader()
            assert leader is not None
            if new_id not in cluster.node(leader).voters:
                _wait_prop_committed(cluster.submit(leader, b"re-anchor"))
                cid = cluster.add_server(leader, new_id)
                _wait_cfg_done(cid)
                assert cid in cluster.committed_config_changes

    # Remove 1 node (either a follower or the leader itself!)
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)
    leader = cluster.single_leader()
    assert leader is not None
    p_pre = cluster.submit(leader, b"pre-remove")
    assert cluster.run_until(lambda: p_pre in cluster.committed_proposals, max_ms=5_000)

    current_voters = cluster.node(leader).voters
    victim = leader if (seed % 3 == 0) else rng.choice([v for v in current_voters if v != leader])
    cid_rem = cluster.remove_server(leader, victim)
    assert cluster.run_until(
        lambda: cid_rem in cluster.committed_config_changes,
        max_ms=8_000,
    )
    remaining = cluster.committed_config_changes[cid_rem][2]
    assert victim not in remaining

    # Surviving voters elect a leader, commit a final command, and converge on voters & log
    assert cluster.run_until(lambda: cluster.single_leader() in remaining, max_ms=8_000)
    final_leader = cluster.single_leader()
    assert final_leader in remaining
    p_end = cluster.submit(final_leader, f"m-end-{seed}".encode())
    assert cluster.run_until(lambda: p_end in cluster.committed_proposals, max_ms=5_000)
    end_idx = cluster.committed_proposals[p_end][0]

    assert cluster.run_until(
        lambda: all(
            cluster.node(n).voters == remaining and cluster.node(n).last_applied >= end_idx
            for n in remaining
        ),
        max_ms=8_000,
    )


# --- 3. Hypothesis Shrinking Fault-Schedule Fuzzer ---


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    ops=st.lists(
        st.sampled_from(["submit", "read", "isolate", "asym", "heal", "crash", "restart", "snap"]),
        min_size=5,
        max_size=18,
    ),
)
def test_hypothesis_fault_schedule_invariants(seed: int, ops: list[str]) -> None:
    """Any safety violation under any generated fault schedule shrinks automatically."""
    rng = random.Random(seed)
    nodes = ("n1", "n2", "n3")
    cluster = SimulatedCluster(
        nodes,
        seed=seed,
        raft_config=RaftConfig(
            election_timeout_min_ms=120,
            election_timeout_max_ms=220,
            heartbeat_interval_ms=40,
            pre_vote=True,
            use_read_index=True,
            check_quorum=True,
        ),
        network_config=NetworkConfig(min_delay_ms=4, max_delay_ms=25, drop_rate=0.1, dup_rate=0.1),
    )
    cluster.start_all()
    cluster.run_for_ms(250)

    for i, op in enumerate(ops):
        up = [n for n in nodes if cluster.is_up(n)]
        down = [n for n in nodes if not cluster.is_up(n)]
        leader = cluster.single_leader()

        if op == "submit" and leader is not None:
            cluster.submit(leader, f"h-{i}".encode())
        elif op == "read" and leader is not None:
            cluster.read_barrier(leader)
        elif op == "isolate":
            cluster.isolate(rng.choice(nodes))
        elif op == "asym":
            a, b = rng.sample(nodes, 2)
            cluster.drop_link(a, b)
        elif op == "heal":
            cluster.heal_all()
        elif op == "crash" and len(up) > 1:
            cluster.crash_node(rng.choice(up))
        elif op == "restart" and down:
            cluster.restart_node(rng.choice(down))
        elif op == "snap" and up:
            target = rng.choice(up)
            core = cluster.node(target)
            if core.last_applied > core.snapshot_index:
                cluster.take_snapshot(target, core.last_applied, b"hyp-snap")

        cluster.run_for_ms(rng.randint(30, 120))

    # Heal & restart -> verify safety + liveness recovery (retrying if old leader steps down)
    cluster.heal_all()
    for nid in nodes:
        if not cluster.is_up(nid):
            cluster.restart_node(nid)

    def _wait_prop_done(prop_id: int) -> None:
        assert cluster.run_until(
            lambda: prop_id in cluster.committed_proposals or prop_id in cluster.rejected_proposals,
            max_ms=5_000,
        )

    committed_final_idx: int | None = None
    for _ in range(5):
        assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=8_000)
        final_leader = cluster.single_leader()
        assert final_leader is not None
        p = cluster.submit(final_leader, b"hyp-final")
        _wait_prop_done(p)
        if p in cluster.committed_proposals:
            committed_final_idx = cluster.committed_proposals[p][0]
            break
    assert committed_final_idx is not None
    final_idx = committed_final_idx
    assert cluster.run_until(
        lambda: all(cluster.node(n).last_applied >= final_idx for n in nodes),
        max_ms=5_000,
    )
    # InvariantMonitor ran on every single step!
    assert cluster.single_leader() is not None
