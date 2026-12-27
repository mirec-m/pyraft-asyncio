"""Figure 3 Raft safety invariant monitor for DES and cluster tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from raft.core import (
    ApplyEntriesEffect,
    ConfigChangeCommittedEffect,
    InstallSnapshotEffect,
    PersistEffect,
    ProposalCommittedEffect,
    RaftEffect,
    ReadBarrierReadyEffect,
    SendRpcEffect,
)
from raft.types import LogEntry, LogIndex, NodeId, Role, Term


class InvariantViolation(AssertionError):
    """Raised when a Raft safety or durability-ordering invariant is violated."""


@dataclass(frozen=True, slots=True)
class NodeSnapshot:
    """Immutable view of a single node's protocol state for invariant checking."""

    node_id: NodeId
    role: Role
    current_term: Term
    voted_for: NodeId | None
    commit_index: LogIndex
    last_applied: LogIndex
    log: tuple[LogEntry, ...]


class RaftInvariantMonitor:
    """Continuously verifies Raft Figure 3 safety properties and persist-before-send."""

    def __init__(self) -> None:
        self.leaders_by_term: dict[Term, NodeId] = {}
        self.leader_logs: dict[tuple[Term, NodeId], tuple[LogEntry, ...]] = {}
        self.votes_by_node_term: dict[tuple[NodeId, Term], NodeId] = {}
        self.committed_entries: dict[LogIndex, LogEntry] = {}
        self.applied_entries: dict[LogIndex, LogEntry] = {}

    def check_step_effects(self, node_id: NodeId, effects: Sequence[RaftEffect]) -> None:
        """Enforce Persist-Before-Send/Restore and Apply-Before-Notify effect ordering."""
        seen_external = False
        seen_notify = False
        for effect in effects:
            if isinstance(effect, (SendRpcEffect, InstallSnapshotEffect)):
                seen_external = True
            elif isinstance(effect, PersistEffect) and seen_external:
                raise InvariantViolation(
                    f"Persist-before-send violated on {node_id!r}: "
                    "PersistEffect emitted after SendRpcEffect/InstallSnapshotEffect"
                )
            if isinstance(
                effect,
                (ProposalCommittedEffect, ReadBarrierReadyEffect, ConfigChangeCommittedEffect),
            ):
                seen_notify = True
            elif isinstance(effect, ApplyEntriesEffect) and seen_notify:
                raise InvariantViolation(
                    f"Apply-before-notify violated on {node_id!r}: "
                    "ApplyEntriesEffect emitted after client commit/ready effect"
                )

    def record_vote_granted(self, voter_id: NodeId, term: Term, candidate_id: NodeId) -> None:
        """Enforce single real vote per (voter, term)."""
        key = (voter_id, term)
        previous = self.votes_by_node_term.get(key)
        if previous is not None and previous != candidate_id:
            raise InvariantViolation(
                f"Single-vote violated on {voter_id!r} in term {term}: "
                f"already voted for {previous!r}, now voting for {candidate_id!r}"
            )
        self.votes_by_node_term[key] = candidate_id

    def record_applied(self, node_id: NodeId, entries: Sequence[LogEntry]) -> None:
        """Enforce State Machine Safety: identical entry applied at every index."""
        for entry in entries:
            previous = self.applied_entries.get(entry.index)
            if previous is not None and previous != entry:
                raise InvariantViolation(
                    f"State Machine Safety violated on {node_id!r} at index {entry.index}: "
                    f"previously applied {previous!r}, now applying {entry!r}"
                )
            self.applied_entries[entry.index] = entry

    def check_cluster(self, nodes: Mapping[NodeId, NodeSnapshot]) -> None:
        """Verify Election Safety, Leader Append-Only, Log Matching, Leader Completeness, Votes."""
        snapshots = list(nodes.values())

        for snap in snapshots:
            # Vote-state consistency (catches double-vote via corrupt persistence/restart).
            if snap.voted_for is not None:
                self.record_vote_granted(snap.node_id, snap.current_term, snap.voted_for)

            # Election Safety & Leader Append-Only.
            if snap.role is Role.LEADER:
                existing = self.leaders_by_term.get(snap.current_term)
                if existing is not None and existing != snap.node_id:
                    raise InvariantViolation(
                        f"Election Safety violated in term {snap.current_term}: "
                        f"leaders {existing!r} and {snap.node_id!r}"
                    )
                self.leaders_by_term[snap.current_term] = snap.node_id

                key = (snap.current_term, snap.node_id)
                prev_log = self.leader_logs.get(key)
                if prev_log is not None:
                    if snap.log[-1].index < prev_log[-1].index:
                        raise InvariantViolation(
                            f"Leader Append-Only violated by {snap.node_id!r} "
                            f"in term {snap.current_term}: last log index shrank from "
                            f"{prev_log[-1].index} to {snap.log[-1].index}"
                        )
                    prev_base = prev_log[0].index
                    cur_base = snap.log[0].index
                    overlap_start = max(prev_base, cur_base)
                    # Compare all overlapping indices still present (accounting for compaction).
                    for idx in range(overlap_start, prev_log[-1].index + 1):
                        prev_entry = prev_log[idx - prev_base]
                        cur_entry = snap.log[idx - cur_base]
                        if idx == cur_base and prev_entry.index == cur_entry.index:
                            # Sentinel at snapshot boundary only preserves (index, term).
                            if prev_entry.term != cur_entry.term:
                                raise InvariantViolation(
                                    f"Leader Append-Only violated by {snap.node_id!r} "
                                    f"in term {snap.current_term}: snapshot boundary term changed"
                                )
                        elif cur_entry != prev_entry:
                            raise InvariantViolation(
                                f"Leader Append-Only violated by {snap.node_id!r} "
                                f"in term {snap.current_term}: entry at index {idx} modified"
                            )
                self.leader_logs[key] = snap.log

            # Record committed entries present past the snapshot sentinel.
            base = snap.log[0].index
            for idx in range(max(1, base + 1), snap.commit_index + 1):
                entry = snap.log[idx - base]
                prev_committed = self.committed_entries.get(idx)
                if prev_committed is not None and prev_committed != entry:
                    raise InvariantViolation(
                        f"Committed log conflict at index {idx}: "
                        f"{prev_committed!r} vs {entry!r} on {snap.node_id!r}"
                    )
                self.committed_entries[idx] = entry

        # Log Matching: if two logs share (index, term), overlapping prefixes through index match.
        for i, left in enumerate(snapshots):
            left_base = left.log[0].index
            left_last = left.log[-1].index
            for right in snapshots[i + 1 :]:
                right_base = right.log[0].index
                right_last = right.log[-1].index
                lo = max(left_base, right_base) + 1
                hi = min(left_last, right_last)
                for idx in range(hi, lo - 1, -1):
                    if left.log[idx - left_base].term == right.log[idx - right_base].term:
                        for check_idx in range(lo, idx + 1):
                            if left.log[check_idx - left_base] != right.log[check_idx - right_base]:
                                raise InvariantViolation(
                                    f"Log Matching violated between {left.node_id!r} and "
                                    f"{right.node_id!r} at index {idx} "
                                    f"(term {left.log[idx - left_base].term})"
                                )
                        break

        # Leader Completeness: every leader in term T must contain all entries committed in < T.
        for snap in snapshots:
            if snap.role is not Role.LEADER:
                continue
            base = snap.log[0].index
            last = snap.log[-1].index
            for idx, entry in self.committed_entries.items():
                if entry.term >= snap.current_term:
                    continue
                if idx <= base:
                    # Already compacted into this leader's snapshot.
                    continue
                if idx > last or snap.log[idx - base] != entry:
                    raise InvariantViolation(
                        f"Leader Completeness violated by {snap.node_id!r} in term "
                        f"{snap.current_term}: missing committed entry {entry!r} at index {idx}"
                    )
