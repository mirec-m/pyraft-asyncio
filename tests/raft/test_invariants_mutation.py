"""Mutation tests proving RaftInvariantMonitor catches every safety violation.

In simulation testing, `RaftInvariantMonitor` acts as our safety oracle -- it
inspects cluster snapshots and effect lists after every step. If the monitor
itself had a bug that made it silently ignore a broken property, thousands of
fuzz tests would appear green even while Raft was broken.

Each test here injects a deliberate ("mutated") violation of one core Raft
safety property (Raft paper Figure 3 plus durability/voting rules) and asserts
that the monitor raises `InvariantViolation`. The final test verifies that a
healthy multi-term progression does not trigger false positives.
"""

from __future__ import annotations

import pytest

from pyraft_asyncio.core import PersistEffect, RaftEffect, SendRpcEffect
from pyraft_asyncio.types import (
    EntryKind,
    HardState,
    LogEntry,
    RequestVoteResponse,
    Role,
)
from tests.harness.invariants import InvariantViolation, NodeSnapshot, RaftInvariantMonitor


def _sentinel() -> LogEntry:
    """Create the dummy index-0, term-0 sentinel entry at the start of a Raft log."""
    return LogEntry(index=0, term=0, kind=EntryKind.NOOP)


def _cmd(index: int, term: int, payload: bytes) -> LogEntry:
    """Create a client COMMAND log entry at the given index and term."""
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=payload)


def test_mutation_catches_election_safety_violation() -> None:
    """Mutation: two nodes both claim to be LEADER in the same term (term 2).

    Why this matters:
    Election Safety states at most one leader can be elected in a given term.
    Two leaders in the same term create split-brain and can commit conflicting
    entries at the same log index.
    """
    monitor = RaftInvariantMonitor()
    log = (_sentinel(),)
    n1 = NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, log)
    n2 = NodeSnapshot("n2", Role.LEADER, 2, "n2", 0, 0, log)

    with pytest.raises(InvariantViolation, match="Election Safety"):
        monitor.check_cluster({"n1": n1, "n2": n2})


def test_mutation_catches_leader_append_only_violation() -> None:
    """Mutation: an active leader truncates or overwrites an entry in its own log.

    Why this matters:
    Leader Append-Only states a leader never deletes or overwrites its own log
    entries -- it only appends new ones. Violating this could silently erase or
    alter entries already replicated to followers.
    """
    monitor = RaftInvariantMonitor()
    e1 = _cmd(1, 2, b"a")
    e1_mut = _cmd(1, 2, b"b")

    # Establish baseline: n1 is leader in term 2 with entry e1 at index 1.
    monitor.check_cluster({"n1": NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, (_sentinel(), e1))})

    # Mutation 1: Leader truncates its own log (entry 1 disappears).
    with pytest.raises(InvariantViolation, match="Leader Append-Only"):
        monitor.check_cluster(
            {"n1": NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, (_sentinel(),))}
        )

    # Mutation 2: Leader overwrites entry 1 in place with a different payload.
    with pytest.raises(InvariantViolation, match="Leader Append-Only"):
        monitor.check_cluster(
            {"n1": NodeSnapshot("n1", Role.LEADER, 2, "n1", 0, 0, (_sentinel(), e1_mut))}
        )


def test_mutation_catches_log_matching_violation() -> None:
    """Mutation: two logs match at index 2 (term 2) yet disagree at earlier index 1.

    Why this matters:
    Log Matching guarantees that if two logs contain an entry with the same
    index and term, then they are identical in all entries up through that
    index. Raft relies on this inductive property to check only a single
    `prev_log_index`/`prev_log_term` pair during `AppendEntries`.
    """
    monitor = RaftInvariantMonitor()
    # Both nodes have identical entry at index 2 (term 2, b"x"),
    # but index 1 has b"a" on n1 and b"b" on n2!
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
    """Mutation: a leader elected in term 2 is missing an entry committed in term 1.

    Why this matters:
    Leader Completeness requires every entry committed in a given term to be
    present in the logs of all leaders for all higher-numbered terms. If a new
    leader lacked a committed entry, client-acknowledged data would be lost on
    failover.
    """
    monitor = RaftInvariantMonitor()
    committed_e1 = _cmd(1, 1, b"committed")

    # n1 commits entry 1 in term 1 (commit_index=1, last_applied=1).
    monitor.check_cluster(
        {"n1": NodeSnapshot("n1", Role.LEADER, 1, "n1", 1, 1, (_sentinel(), committed_e1))}
    )

    # n2 becomes leader in term 2 with an empty log (missing committed_e1).
    with pytest.raises(InvariantViolation, match="Leader Completeness"):
        monitor.check_cluster(
            {"n2": NodeSnapshot("n2", Role.LEADER, 2, "n2", 0, 0, (_sentinel(),))}
        )


def test_mutation_catches_state_machine_safety_violation() -> None:
    """Mutation: two nodes apply different commands at the same log index.

    Why this matters:
    State Machine Safety is the ultimate goal of Raft: if any server applies a
    log entry at a given index to its state machine, no other server may ever
    apply a different command at that same index.
    """
    monitor = RaftInvariantMonitor()
    monitor.record_applied("n1", [_cmd(1, 1, b"alpha")])

    with pytest.raises(InvariantViolation, match="State Machine Safety"):
        monitor.record_applied("n2", [_cmd(1, 1, b"beta")])


def test_mutation_catches_single_vote_per_term_violation() -> None:
    """Mutation: one node grants votes to two different candidates in term 3.

    Why this matters:
    Raft's quorum intersection proof depends on each voter casting at most one
    vote per term. Double-voting in the same term allows two disjoint
    candidates to both reach majority and break Election Safety.
    """
    monitor = RaftInvariantMonitor()
    monitor.record_vote_granted("n1", 3, "n2")

    with pytest.raises(InvariantViolation, match="Single-vote violated"):
        monitor.record_vote_granted("n1", 3, "n3")


def test_mutation_catches_persist_before_send_violation() -> None:
    """Mutation: a node emits SendRpcEffect before PersistEffect in the same step.

    Why this matters:
    In our sans-I/O architecture, `RaftCore.step()` returns effects executed in
    order. If a vote reply were sent on the wire before `voted_for` was fsynced
    to disk, a power failure right after sending could cause the rebooted node
    to forget its vote and vote for a second candidate in the same term.
    """
    monitor = RaftInvariantMonitor()
    effects: list[RaftEffect] = [
        SendRpcEffect(peer_id="n2", message=RequestVoteResponse(term=1, vote_granted=True)),
        PersistEffect(hard_state=HardState(current_term=1, voted_for="n2")),
    ]

    with pytest.raises(InvariantViolation, match="Persist-before-send violated"):
        monitor.check_step_effects("n1", effects)


def test_valid_cluster_progression_passes_monitor() -> None:
    """Sanity check: a legal multi-term failover and replication sequence passes cleanly.

    Why this matters:
    Confirms the monitor does not reject valid Raft transitions (persist before
    send, leader election in term 1, replication of e1, clean failover to n2 in
    term 2 carrying e1 forward and appending e2).
    """
    monitor = RaftInvariantMonitor()
    e1 = _cmd(1, 1, b"x")
    e2 = _cmd(2, 2, b"y")

    # Correct effect ordering: PersistEffect strictly precedes SendRpcEffect.
    monitor.check_step_effects(
        "n1",
        [
            PersistEffect(hard_state=HardState(current_term=1, voted_for="n1")),
            SendRpcEffect(peer_id="n2", message=RequestVoteResponse(term=1, vote_granted=True)),
        ],
    )
    # Term 1: n1 is leader, both n1 and n2 replicate and apply e1.
    monitor.check_cluster(
        {
            "n1": NodeSnapshot("n1", Role.LEADER, 1, "n1", 1, 1, (_sentinel(), e1)),
            "n2": NodeSnapshot("n2", Role.FOLLOWER, 1, "n1", 1, 1, (_sentinel(), e1)),
        }
    )
    monitor.record_applied("n1", [e1])
    monitor.record_applied("n2", [e1])

    # Term 2: n2 takes over as leader (preserving e1) and appends/applies e2.
    monitor.check_cluster(
        {
            "n1": NodeSnapshot("n1", Role.FOLLOWER, 2, "n2", 1, 1, (_sentinel(), e1)),
            "n2": NodeSnapshot("n2", Role.LEADER, 2, "n2", 2, 2, (_sentinel(), e1, e2)),
        }
    )
    monitor.record_applied("n2", [e2])
