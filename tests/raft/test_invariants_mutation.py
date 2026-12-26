"""Mutation tests proving RaftInvariantMonitor catches every safety violation."""

from __future__ import annotations

import pytest

from raft.core import PersistEffect, RaftEffect, SendRpcEffect
from raft.types import (
    EntryKind,
    HardState,
    LogEntry,
    RequestVoteResponse,
    Role,
)
from tests.harness.invariants import InvariantViolation, NodeSnapshot, RaftInvariantMonitor


def _sentinel() -> LogEntry:
    return LogEntry(index=0, term=0, kind=EntryKind.NOOP)


def _cmd(index: int, term: int, payload: bytes) -> LogEntry:
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=payload)


def test_mutation_catches_election_safety_violation() -> None:
    monitor = RaftInvariantMonitor()
    log = (_sentinel(),)
    n1 = NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, log)
    n2 = NodeSnapshot("n2", Role.LEADER, 2, "n2", 0, 0, log)

    with pytest.raises(InvariantViolation, match="Election Safety"):
        monitor.check_cluster({"n1": n1, "n2": n2})


def test_mutation_catches_leader_append_only_violation() -> None:
    monitor = RaftInvariantMonitor()
    e1 = _cmd(1, 2, b"a")
    e1_mut = _cmd(1, 2, b"b")

    monitor.check_cluster({"n1": NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, (_sentinel(), e1))})

    # Truncation
    with pytest.raises(InvariantViolation, match="Leader Append-Only"):
        monitor.check_cluster(
            {"n1": NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, (_sentinel(),))}
        )

    # Mutation at same index
    with pytest.raises(InvariantViolation, match="Leader Append-Only"):
        monitor.check_cluster(
            {"n1": NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, (_sentinel(), e1_mut))}
        )


def test_mutation_catches_log_matching_violation() -> None:
    monitor = RaftInvariantMonitor()
    n1_log = (_sentinel(), _cmd(1, 1, b"a"), _cmd(2, 2, b"x"))
    n2_log = (_sentinel(), _cmd(1, 1, b"b"), _cmd(2, 2, b"x"))

    with pytest.raises(InvariantViolation, match="Log Matching"):
        monitor.check_cluster(
            {
                "n1": NodeSnapshot("n1", Role.FOLLOWER, 2, None, 0, 0, n1_log),
                "n2": NodeSnapshot("n2", Role.FOLLOWER, 2, None, 0, 0, n2_log),
            }
        )


def test_mutation_catches_leader_completeness_violation() -> None:
    monitor = RaftInvariantMonitor()
    committed_e1 = _cmd(1, 1, b"committed")

    # n1 commits entry in term 1
    monitor.check_cluster(
        {"n1": NodeSnapshot("n1", Role.LEADER, 1, "n1", 1, 1, (_sentinel(), committed_e1))}
    )

    # n2 becomes leader in term 2 without committed_e1
    with pytest.raises(InvariantViolation, match="Leader Completeness"):
        monitor.check_cluster(
            {"n2": NodeSnapshot("n2", Role.LEADER, 2, "n2", 0, 0, (_sentinel(),))}
        )


def test_mutation_catches_state_machine_safety_violation() -> None:
    monitor = RaftInvariantMonitor()
    monitor.record_applied("n1", [_cmd(1, 1, b"alpha")])

    with pytest.raises(InvariantViolation, match="State Machine Safety"):
        monitor.record_applied("n2", [_cmd(1, 1, b"beta")])


def test_mutation_catches_single_vote_per_term_violation() -> None:
    monitor = RaftInvariantMonitor()
    monitor.record_vote_granted("n1", 3, "n2")

    with pytest.raises(InvariantViolation, match="Single-vote violated"):
        monitor.record_vote_granted("n1", 3, "n3")


def test_mutation_catches_persist_before_send_violation() -> None:
    monitor = RaftInvariantMonitor()
    effects: list[RaftEffect] = [
        SendRpcEffect(peer_id="n2", message=RequestVoteResponse(term=1, vote_granted=True)),
        PersistEffect(hard_state=HardState(current_term=1, voted_for="n2")),
    ]

    with pytest.raises(InvariantViolation, match="Persist-before-send violated"):
        monitor.check_step_effects("n1", effects)


def test_valid_cluster_progression_passes_monitor() -> None:
    monitor = RaftInvariantMonitor()
    e1 = _cmd(1, 1, b"x")
    e2 = _cmd(2, 2, b"y")

    monitor.check_step_effects(
        "n1",
        [
            PersistEffect(hard_state=HardState(current_term=1, voted_for="n1")),
            SendRpcEffect(peer_id="n2", message=RequestVoteResponse(term=1, vote_granted=True)),
        ],
    )
    monitor.check_cluster(
        {
            "n1": NodeSnapshot("n1", Role.LEADER, 1, "n1", 1, 1, (_sentinel(), e1)),
            "n2": NodeSnapshot("n2", Role.FOLLOWER, 1, "n1", 1, 1, (_sentinel(), e1)),
        }
    )
    monitor.record_applied("n1", [e1])
    monitor.record_applied("n2", [e1])

    monitor.check_cluster(
        {
            "n1": NodeSnapshot("n1", Role.FOLLOWER, 2, "n2", 1, 1, (_sentinel(), e1)),
            "n2": NodeSnapshot("n2", Role.LEADER, 2, "n2", 2, 2, (_sentinel(), e1, e2)),
        }
    )
    monitor.record_applied("n2", [e2])
