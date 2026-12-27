"""Internal state-holder dataclasses for RaftCore decomposition.

Separates Raft's log/snapshot storage, leader-only replication/ReadIndex state, follower
snapshot reassembly buffer, and per-step atomic persistence accumulator so role transitions
cannot silently leak stale attributes or forget a PersistEffect before outbound RPCs.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from raft.events import PersistEffect, RaftEffect
from raft.types import (
    EntryKind,
    HardState,
    LogEntry,
    LogIndex,
    NodeId,
    PersistedState,
    Snapshot,
    Term,
)


class _RaftLog:
    """Offset-indexed Raft log with sentinel ``entries[0]`` and optional compacted snapshot.

    ``_entries[0]`` is ALWAYS a placeholder entry whose ``(index, term)`` marks the start of
    the kept log — either ``(0, 0)`` initially or ``(snapshot_index, snapshot_term)`` after
    compaction. Real log entries live in ``_entries[1:]`` at offset ``index - snapshot_index``.
    """

    def __init__(self, persisted: PersistedState | None = None) -> None:
        self.snapshot: Snapshot | None = None
        if persisted is not None and persisted.snapshot is not None:
            snap = persisted.snapshot
            self.snapshot = snap
            self._entries: list[LogEntry] = [
                LogEntry(
                    index=snap.last_included_index,
                    term=snap.last_included_term,
                    kind=EntryKind.NOOP,
                )
            ]
            start_idx = snap.last_included_index + 1
        else:
            self._entries = [LogEntry(index=0, term=0, kind=EntryKind.NOOP)]
            start_idx = 1

        if persisted is not None:
            for expected_idx, entry in enumerate(persisted.entries, start=start_idx):
                if entry.index != expected_idx:
                    raise ValueError(
                        f"Persisted log entries must be contiguous {start_idx}..N; "
                        f"expected index {expected_idx}, got {entry.index}"
                    )
                self._entries.append(entry)

    @property
    def snapshot_index(self) -> LogIndex:
        return self._entries[0].index

    @property
    def snapshot_term(self) -> Term:
        return self._entries[0].term

    @property
    def last_index(self) -> LogIndex:
        return self._entries[-1].index

    @property
    def last_term(self) -> Term:
        return self._entries[-1].term

    def all_entries(self) -> tuple[LogEntry, ...]:
        """Return sentinel + kept log entries as an immutable tuple."""
        return tuple(self._entries)

    def real_entries(self) -> list[LogEntry]:
        """Return kept log entries after the sentinel (``_entries[1:]``)."""
        return self._entries[1:]

    def offset(self, index: LogIndex) -> int:
        return index - self._entries[0].index

    def entry_at(self, index: LogIndex) -> LogEntry:
        return self._entries[index - self._entries[0].index]

    def term_at(self, index: LogIndex) -> Term:
        return self._entries[index - self._entries[0].index].term

    def slice_inclusive(self, start_index: LogIndex, end_index: LogIndex) -> tuple[LogEntry, ...]:
        start_off = self.offset(start_index)
        end_off = self.offset(end_index) + 1
        return tuple(self._entries[start_off:end_off])

    def entries_from(
        self,
        index: LogIndex,
        *,
        max_entries: int | None = None,
        max_bytes: int | None = None,
    ) -> tuple[LogEntry, ...]:
        """Return a bounded slice starting at ``index`` (always at least 1 entry if present)."""
        start_off = self.offset(index)
        total_len = len(self._entries)
        if start_off >= total_len:
            return ()
        if max_entries is None and max_bytes is None:
            return tuple(self._entries[start_off:])
        end_limit = total_len if max_entries is None else min(total_len, start_off + max_entries)
        selected: list[LogEntry] = []
        total_bytes = 0
        for pos in range(start_off, end_limit):
            entry = self._entries[pos]
            entry_bytes = len(entry.command)
            if max_bytes is not None and selected and (total_bytes + entry_bytes) > max_bytes:
                break
            selected.append(entry)
            total_bytes += entry_bytes
        return tuple(selected)

    def append(self, entry: LogEntry) -> None:
        self._entries.append(entry)

    def extend(self, entries: Sequence[LogEntry]) -> None:
        self._entries.extend(entries)

    def truncate_from(self, index: LogIndex) -> None:
        del self._entries[self.offset(index) :]

    def compact(self, snapshot: Snapshot) -> None:
        """Replace log entries up through ``snapshot.last_included_index`` with a sentinel."""
        tail = self._entries[self.offset(snapshot.last_included_index) + 1 :]
        self._entries = [
            LogEntry(
                index=snapshot.last_included_index,
                term=snapshot.last_included_term,
                kind=EntryKind.NOOP,
            ),
            *tail,
        ]
        self.snapshot = snapshot

    def install_snapshot(self, snapshot: Snapshot) -> bool:
        """Install ``snapshot`` per Figure 13 #6/#7; returns True if matching tail was kept."""
        if (
            self.snapshot_index <= snapshot.last_included_index <= self.last_index
            and self.term_at(snapshot.last_included_index) == snapshot.last_included_term
        ):
            tail = self._entries[self.offset(snapshot.last_included_index) + 1 :]
            kept_tail = True
        else:
            tail = []
            kept_tail = False
        self._entries = [
            LogEntry(
                index=snapshot.last_included_index,
                term=snapshot.last_included_term,
                kind=EntryKind.NOOP,
            ),
            *tail,
        ]
        self.snapshot = snapshot
        return kept_tail

    def last_index_with_term(self, term: Term) -> LogIndex | None:
        """Return the highest kept log index (> snapshot_index) whose term matches ``term``."""
        for idx in range(self.last_index, self.snapshot_index, -1):
            if self.term_at(idx) == term:
                return idx
        return None


@dataclass(slots=True)
class _LeaderState:
    """All leader-only replication, pipelining, Check-Quorum, ReadIndex, and client state.

    Created fresh on ``_become_leader()`` and discarded as ``None`` on ``_become_follower()``
    so stale leader progress can never linger after step-down.
    """

    elected_at_ms: int
    next_index: dict[NodeId, LogIndex] = field(default_factory=dict)
    match_index: dict[NodeId, LogIndex] = field(default_factory=dict)
    peer_probing: dict[NodeId, bool] = field(default_factory=dict)
    inflight: dict[NodeId, deque[LogIndex]] = field(default_factory=dict)
    peer_commit_sent: dict[NodeId, LogIndex] = field(default_factory=dict)
    peer_last_ack_ms: dict[NodeId, int] = field(default_factory=dict)
    # Tracks an in-flight chunked InstallSnapshot per peer: peer -> (snapshot_index, offset).
    snapshot_in_flight: dict[NodeId, tuple[LogIndex, int]] = field(default_factory=dict)

    committed_in_current_term: bool = False
    pending_proposals: dict[LogIndex, tuple[Term, int]] = field(default_factory=dict)
    pending_read_barriers: dict[LogIndex, tuple[Term, int]] = field(default_factory=dict)
    pending_config_changes: dict[LogIndex, tuple[Term, int, tuple[NodeId, ...]]] = field(
        default_factory=dict
    )
    read_index_waiting_commit: list[int] = field(default_factory=list)
    read_index_pending: dict[int, tuple[LogIndex, int, set[NodeId]]] = field(default_factory=dict)
    read_index_round_seq: int = 0

    @classmethod
    def initialize(
        cls,
        *,
        peers: Iterable[NodeId],
        next_idx: LogIndex,
        now_ms: int,
    ) -> _LeaderState:
        peer_list = list(peers)
        return cls(
            elected_at_ms=now_ms,
            next_index=dict.fromkeys(peer_list, next_idx),
            match_index=dict.fromkeys(peer_list, 0),
            peer_probing=dict.fromkeys(peer_list, True),
            inflight={peer: deque() for peer in peer_list},
            peer_commit_sent=dict.fromkeys(peer_list, 0),
            peer_last_ack_ms={},
            snapshot_in_flight={},
        )

    def sync_peers(
        self,
        peers: tuple[NodeId, ...],
        voters: tuple[NodeId, ...],
        next_idx: LogIndex,
        *,
        grace_now_ms: int | None = None,
    ) -> None:
        """Add tracking maps for newly added peers and prune all state for removed peers."""
        peer_set = set(peers)
        voter_set = set(voters)
        for peer in peers:
            if peer not in self.next_index:
                self.next_index[peer] = next_idx
                self.match_index[peer] = 0
                self.peer_probing[peer] = True
                self.inflight[peer] = deque()
                self.peer_commit_sent[peer] = 0
                if grace_now_ms is not None:
                    # Grant a newly added peer one full Check-Quorum window to reply so adding
                    # a server never causes the leader to step down before the first RTT.
                    self.peer_last_ack_ms[peer] = grace_now_ms
        for obsolete in list(self.next_index):
            if obsolete not in peer_set:
                del self.next_index[obsolete]
                self.match_index.pop(obsolete, None)
                self.peer_probing.pop(obsolete, None)
                self.inflight.pop(obsolete, None)
                self.peer_commit_sent.pop(obsolete, None)
                self.peer_last_ack_ms.pop(obsolete, None)
                self.snapshot_in_flight.pop(obsolete, None)
        # Prune removed voters from any in-flight ReadIndex ack sets.
        for _, _, acks in self.read_index_pending.values():
            acks.intersection_update(voter_set)


@dataclass(slots=True)
class _SnapshotReceiver:
    """Bounded follower-side chunked ``InstallSnapshot`` reassembly buffer (Figure 13)."""

    max_bytes: int
    meta: tuple[LogIndex, Term] | None = None
    buf: bytearray = field(default_factory=bytearray)

    def reset(self) -> None:
        self.meta = None
        self.buf = bytearray()

    def append_chunk(
        self,
        *,
        last_included_index: LogIndex,
        last_included_term: Term,
        offset: int,
        data: bytes,
    ) -> bool:
        """Accept chunk at ``offset``; returns False if out of sequence or over ``max_bytes``."""
        meta = (last_included_index, last_included_term)
        if offset == 0:
            if len(data) > self.max_bytes:
                self.reset()
                return False
            if self.meta == meta and len(self.buf) >= len(data) and self.buf[: len(data)] == data:
                # Idempotent duplicate of chunk 0 already buffered for this snapshot.
                return True
            self.meta = meta
            self.buf = bytearray(data)
            return True
        if self.meta != meta:
            return False
        if offset < len(self.buf):
            # Idempotent retransmission of an already-received chunk (e.g., heartbeat retry).
            end = offset + len(data)
            return end <= len(self.buf) and self.buf[offset:end] == data
        if offset != len(self.buf):
            return False
        if len(self.buf) + len(data) > self.max_bytes:
            self.reset()
            return False
        self.buf.extend(data)
        return True

    def finish(self) -> bytes:
        data = bytes(self.buf)
        self.reset()
        return data


@dataclass(slots=True)
class _StepContext:
    """Per-step effect & durability accumulator guaranteeing one atomic PersistEffect at index 0.

    Centralizing persistence here eliminates manual ``effects.insert(0, PersistEffect(...))``
    guards across handlers: any mutation to hard state, log, or snapshot is guaranteed to be
    emitted as a single ``PersistEffect`` ahead of all ``SendRpcEffect`` / ``InstallSnapshotEffect``
    items when ``finalize()`` runs at the end of ``RaftCore.step()``.
    """

    effects: list[RaftEffect] = field(default_factory=list)
    hard_state_dirty: bool = False
    truncate_from: LogIndex | None = None
    appended_entries: list[LogEntry] = field(default_factory=list)
    snapshot: Snapshot | None = None

    def emit(self, effect: RaftEffect) -> None:
        self.effects.append(effect)

    def mark_hard_state_dirty(self) -> None:
        self.hard_state_dirty = True

    def record_truncate(self, index: LogIndex) -> None:
        if self.truncate_from is None or index < self.truncate_from:
            self.truncate_from = index
        if self.appended_entries:
            self.appended_entries = [e for e in self.appended_entries if e.index < index]

    def record_entries(self, entries: Sequence[LogEntry]) -> None:
        self.appended_entries.extend(entries)

    def record_snapshot(
        self,
        snapshot: Snapshot,
        *,
        truncate_from: LogIndex | None = None,
    ) -> None:
        self.snapshot = snapshot
        if truncate_from is not None:
            self.record_truncate(truncate_from)

    def finalize(self, hard_state: HardState) -> list[RaftEffect]:
        if (
            self.hard_state_dirty
            or self.truncate_from is not None
            or self.appended_entries
            or self.snapshot is not None
        ):
            self.effects.insert(
                0,
                PersistEffect(
                    hard_state=hard_state if self.hard_state_dirty else None,
                    truncate_from=self.truncate_from,
                    entries=tuple(self.appended_entries),
                    snapshot=self.snapshot,
                ),
            )
        return self.effects
