"""Figure 3 Raft safety invariant monitor for DES and cluster tests.

In distributed systems testing, a **safety property** is a rule stating that
"something bad never happens" -- no matter how badly the network drops,
reorders, or partitions packets, or when machines crash and reboot.

This module continuously verifies all 5 safety properties from Figure 3 of the
Raft paper (Ongaro & Ousterhout), plus critical durability-ordering rules:

1. **Election Safety**: At most one leader can be elected in a given term.
   *Disaster if broken*: "Split-brain" -- two leaders in the same term accept
   conflicting client writes, permanently corrupting or diverging cluster data.
2. **Leader Append-Only**: A leader never overwrites or deletes entries in its
   own log; it only appends new entries (log compaction into a snapshot may trim
   old prefixes, preserving the snapshot boundary's index and term).
   *Disaster if broken*: The leader itself could erase or rewrite history that
   followers or clients already saw.
3. **Log Matching**: If two logs contain an entry with the same index and term,
   then the logs are identical in all entries up through that given index.
   *Disaster if broken*: Two nodes could agree on a recent index/term while
   holding completely different earlier commands, causing replicas to diverge.
4. **Leader Completeness**: If a log entry is committed in a given term, that
   entry will be present in the logs of the leaders for all higher-numbered
   terms.
   *Disaster if broken*: Silent data loss -- a client receives "write
   committed!", a failover happens, and the newly elected leader does not have
   the write, wiping acknowledged data.
5. **State Machine Safety**: If a server has applied a log entry at a given
   index to its state machine, no other server will ever apply a different log
   entry for the same index.
   *Disaster if broken*: Permanent replica divergence -- two copies of the KV
   store end up returning different values for the same key.

We also check two implementation invariants essential for crash safety:
- **Persist-Before-Send**: A node must write `term`/`voted_for`/log/snapshot to
  durable disk *before* sending RPCs or restoring a snapshot, so a crash right
  after sending cannot make the node "forget" a vote or log entry it promised.
- **Apply-Before-Notify**: A node must emit `ApplyEntriesEffect` *before*
  notifying a waiting client that a proposal or read barrier succeeded, so the
  local state machine is guaranteed to reflect the committed state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pyraft_asyncio.core import (
    ApplyEntriesEffect,
    ConfigChangeCommittedEffect,
    InstallSnapshotEffect,
    PersistEffect,
    ProposalCommittedEffect,
    RaftEffect,
    ReadBarrierReadyEffect,
    SendRpcEffect,
)
from pyraft_asyncio.types import LogEntry, LogIndex, NodeId, Role, Term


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
    """Continuously verifies Raft Figure 3 safety properties and persist-before-send.

    The monitor remembers historical facts across the entire run (every leader
    ever elected per term, every vote ever granted per `(node, term)`, every
    entry ever committed or applied at each log index). That lets it detect
    violations even across crashes, restarts, and term changes.
    """

    def __init__(self) -> None:
        # Maps term -> the unique leader ever observed in that term (Election Safety).
        self.leaders_by_term: dict[Term, NodeId] = {}
        # Maps (term, leader_id) -> last observed log tuple (Leader Append-Only).
        self.leader_logs: dict[tuple[Term, NodeId], tuple[LogEntry, ...]] = {}
        # Maps (voter_id, term) -> candidate_id voted for (Single-Vote).
        self.votes_by_node_term: dict[tuple[NodeId, Term], NodeId] = {}
        # Maps log index -> committed LogEntry seen anywhere (Leader Completeness).
        self.committed_entries: dict[LogIndex, LogEntry] = {}
        # Maps log index -> applied LogEntry seen anywhere (State Machine Safety).
        self.applied_entries: dict[LogIndex, LogEntry] = {}

    def check_step_effects(self, node_id: NodeId, effects: Sequence[RaftEffect]) -> None:
        """Enforce Persist-Before-Send/Restore and Apply-Before-Notify effect ordering.

        Why this matters:
        - If a node sends a `RequestVoteResponse(vote_granted=True)` *before*
          persisting `voted_for` to disk, a power failure immediately after the
          send lets it reboot with `voted_for=None` and vote for a *second*
          candidate in the same term, breaking Election Safety!
        - If a node tells a client "read barrier ready" *before* applying
          committed entries to the state machine, the client's read can observe
          stale data.
        """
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
        """Enforce single real vote per (voter, term).

        Raft's Election Safety relies on quorum intersection: because any two
        majorities share at least one node, if no node ever votes for two
        different candidates in the same term, two candidates can never both win
        a majority in that term.
        """
        key = (voter_id, term)
        previous = self.votes_by_node_term.get(key)
        if previous is not None and previous != candidate_id:
            raise InvariantViolation(
                f"Single-vote violated on {voter_id!r} in term {term}: "
                f"already voted for {previous!r}, now voting for {candidate_id!r}"
            )
        self.votes_by_node_term[key] = candidate_id

    def record_applied(self, node_id: NodeId, entries: Sequence[LogEntry]) -> None:
        """Enforce State Machine Safety: identical entry applied at every index.

        Compares every entry `node_id` applies against the entry any other node
        previously applied at the same log index. Any mismatch means two state
        machines have diverged.
        """
        for entry in entries:
            previous = self.applied_entries.get(entry.index)
            if previous is not None and previous != entry:
                raise InvariantViolation(
                    f"State Machine Safety violated on {node_id!r} at index {entry.index}: "
                    f"previously applied {previous!r}, now applying {entry!r}"
                )
            self.applied_entries[entry.index] = entry

    def check_cluster(self, nodes: Mapping[NodeId, NodeSnapshot]) -> None:
        """Verify Election Safety, Leader Append-Only, Log Matching, Leader Completeness, Votes.

        Called after every simulator step with snapshots of all currently live
        nodes. Handles log compaction cleanly: `snap.log[0]` is either the
        initial dummy sentinel (index=0, term=0) or the snapshot boundary
        sentinel (index=last_included_index, term=last_included_term).
        """
        snapshots = list(nodes.values())

        for snap in snapshots:
            # Vote-state consistency (catches double-vote via corrupt persistence/restart).
            if snap.voted_for is not None:
                self.record_vote_granted(snap.node_id, snap.current_term, snap.voted_for)

            # 1. Election Safety (at most one leader per term) &
            # 2. Leader Append-Only (a leader's log only grows and never mutates past entries).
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
                            # Sentinel at snapshot boundary only preserves (index, term);
                            # its payload/kind is replaced by NOOP after compaction.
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

            # Record committed entries present past the snapshot sentinel so we
            # can verify both no two nodes commit different entries at the same
            # index and every future leader still contains them.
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

        # 3. Log Matching: for every pair of nodes, find the highest overlapping
        # index where both have the same term; every overlapping entry up to that
        # index MUST be byte-for-byte identical.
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

        # 4. Leader Completeness: every leader in term T must contain all entries
        # committed in terms < T (either directly in its log or compacted into
        # its snapshot at index <= base).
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
