"""Internal state containers that split RaftCore's memory by lifetime and responsibility.

Why break RaftCore's state into four small helper classes instead of putting 25 attributes
directly on RaftCore?
  1. ``_RaftLog`` encapsulates the log array + optional snapshot and guarantees the 1-based
     Raft index <-> 0-based Python list offset math stays consistent in one place.
  2. ``_LeaderState`` holds *only* state that exists while a node is LEADER. Creating a fresh
     instance on election and setting ``self._leader = None`` on step-down makes it impossible
     for stale replication or read-barrier tracking to leak across terms.
  3. ``_SnapshotReceiver`` isolates the follower's chunked snapshot reassembly buffer and enforces
     the memory cap (``max_bytes``) so partial transfers never corrupt live Raft state.
  4. ``_StepContext`` collects all durable writes and outbound effects during a single
     ``RaftCore.step()`` call and guarantees that disk persistence ALWAYS runs first.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from pyraft_asyncio.events import PersistEffect, RaftEffect
from pyraft_asyncio.types import (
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
    """In-memory Raft log backed by an optional compacted snapshot and a sentinel entry.

    Why snapshots exist (Raft Paper §7):
      A Raft log records every command ever sent to the cluster. Without cleanup, the log would
      grow forever — eating unbounded RAM/disk and making server restarts or slow-follower
      catch-up painfully slow. Snapshotting replaces a prefix of already-applied log entries
      with a single serialized copy of the application's state at ``last_included_index``.

    How the sentinel entry at ``_entries[0]`` works:
      Raft log indices start at 1 (index 0 means "before the first entry"). After a snapshot
      compacts entries ``1..100``, we cannot simply start the list at index 101 with nothing
      before it:
        - When sending entry 101 to a follower, Raft's ``AppendEntries`` RPC MUST include
          ``prev_log_index=100`` and ``prev_log_term=<term of 100>`` so the follower can verify
          its log matches right before entry 101.
      Keeping a dummy placeholder ("sentinel entry") at ``self._entries[0]`` whose
      ``(index, term)`` is ``(0, 0)`` initially — or ``(snapshot_index, snapshot_term)`` after
      compaction — solves two problems at once:
        1. ``term_at(prev_log_index)`` works with zero special cases even at the snapshot boundary.
        2. Converting any Raft ``LogIndex`` to a Python list position is always an ``O(1)``
           subtraction: ``pos = index - self._entries[0].index``. Real log entries live in
           ``self._entries[1:]``.
    """

    def __init__(self, persisted: PersistedState | None = None) -> None:
        self.snapshot: Snapshot | None = None
        if persisted is not None and persisted.snapshot is not None:
            # Start the log at the persisted snapshot boundary: _entries[0] acts as the
            # sentinel holding (last_included_index, last_included_term), and real entries
            # loaded from disk must begin immediately at last_included_index + 1.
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
            # Fresh node (no snapshot yet): sentinel (index=0, term=0) lets index 1 sit at
            # _entries[1] and gives prev_log_index=0, prev_log_term=0 for the very first entry.
            self._entries = [LogEntry(index=0, term=0, kind=EntryKind.NOOP)]
            start_idx = 1

        if persisted is not None:
            # Reject gaps or out-of-order entries on startup rather than silently corrupting
            # our offset math (every entry must satisfy entry.index == start_idx + position).
            for expected_idx, entry in enumerate(persisted.entries, start=start_idx):
                if entry.index != expected_idx:
                    raise ValueError(
                        f"Persisted log entries must be contiguous {start_idx}..N; "
                        f"expected index {expected_idx}, got {entry.index}"
                    )
                self._entries.append(entry)

    @property
    def snapshot_index(self) -> LogIndex:
        """Last log index folded into the snapshot (0 if no snapshot has been taken yet)."""
        return self._entries[0].index

    @property
    def snapshot_term(self) -> Term:
        """Term of the last log entry folded into the snapshot (0 if no snapshot yet)."""
        return self._entries[0].term

    @property
    def last_index(self) -> LogIndex:
        """Highest log index we know about (equals ``snapshot_index`` when only sentinel exists)."""
        return self._entries[-1].index

    @property
    def last_term(self) -> Term:
        """Term of ``last_index`` (equals ``snapshot_term`` when only the sentinel exists)."""
        return self._entries[-1].term

    def all_entries(self) -> tuple[LogEntry, ...]:
        """Return the sentinel entry plus all kept log entries as an immutable tuple."""
        return tuple(self._entries)

    def real_entries(self) -> list[LogEntry]:
        """Return only real (non-sentinel) kept log entries (``_entries[1:]``)."""
        return self._entries[1:]

    def offset(self, index: LogIndex) -> int:
        """Convert a Raft ``LogIndex`` into its ``O(1)`` list position inside ``_entries``."""
        return index - self._entries[0].index

    def entry_at(self, index: LogIndex) -> LogEntry:
        """Fetch the entry at ``index`` (works for ``snapshot_index`` through ``last_index``)."""
        return self._entries[index - self._entries[0].index]

    def term_at(self, index: LogIndex) -> Term:
        """Return the term at ``index`` (including ``snapshot_index`` via the sentinel entry)."""
        return self._entries[index - self._entries[0].index].term

    def slice_inclusive(self, start_index: LogIndex, end_index: LogIndex) -> tuple[LogEntry, ...]:
        """Return all entries from ``start_index`` through ``end_index`` (both inclusive)."""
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
        """Return a size-bounded slice starting at ``index`` for one ``AppendEntries`` RPC.

        Limits both entry count (``max_entries``) and total command payload bytes (``max_bytes``)
        so a single RPC never becomes huge, while ALWAYS including at least one entry if one
        exists at ``index`` (otherwise a single command larger than ``max_bytes`` could never be
        replicated at all).
        """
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
        """Append a single new entry at ``last_index + 1``."""
        self._entries.append(entry)

    def extend(self, entries: Sequence[LogEntry]) -> None:
        """Append a contiguous sequence of entries to the tail of the log."""
        self._entries.extend(entries)

    def truncate_from(self, index: LogIndex) -> None:
        """Discard ``index`` and all following uncommitted entries (used on leader conflict)."""
        del self._entries[self.offset(index) :]

    def compact(self, snapshot: Snapshot) -> None:
        """Locally compact entries ``<= snapshot.last_included_index`` into a new sentinel.

        Called after this node independently snapshots its own ``StateMachine`` up through
        ``last_applied``. Everything up to ``snapshot.last_included_index`` is dropped from RAM
        and replaced by a single sentinel entry at ``_entries[0]`` carrying
        ``(last_included_index, last_included_term)``. Any newer entries after the snapshot
        (committed or not yet committed) are preserved right behind the sentinel in ``*tail``,
        keeping ``offset(idx) == idx - snapshot_index`` valid in ``O(1)`` time.
        """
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
        """Install a leader-sent ``snapshot`` per Raft Figure 13 steps #6 and #7.

        Two cases exist when a follower finishes receiving an ``InstallSnapshot`` RPC:
          - **Figure 13 #6 (matching entry exists -> keep newer suffix, return ``True``)**:
            If our log already contains an entry at ``snapshot.last_included_index`` with the
            exact same ``last_included_term``, our log agrees with the leader up through the
            snapshot. We discard entries up to the snapshot index, replace them with the new
            sentinel, and KEEP any newer entries after that index.
          - **Figure 13 #7 (missing or conflicting entry -> wipe entire log, return ``False``)**:
            Otherwise, our log is either too short or diverged from the leader's history. We
            discard the entire existing log (leaving only the new sentinel) and return ``False``
            so the caller knows to tell disk storage ``truncate_from=1`` to erase all stale
            on-disk log records too.
        """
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
        """Find the highest kept log index (> ``snapshot_index``) whose term equals ``term``.

        Used by fast log backtracking (Students' Guide): when a follower rejects an
        ``AppendEntries`` RPC with ``conflict_term``, the leader looks up the last entry it has
        from that term so it can skip over an entire mismatched term in a single round trip
        instead of decrementing ``next_index`` one entry at a time.
        """
        for idx in range(self.last_index, self.snapshot_index, -1):
            if self.term_at(idx) == term:
                return idx
        return None


@dataclass(slots=True)
class _LeaderState:
    """All leader-only replication, pipelining, Check-Quorum, ReadIndex, and client state.

    Created fresh on ``_become_leader()`` and discarded as ``None`` on ``_become_follower()``
    so stale leader progress can never linger after step-down.

    Key fields explained:
      - ``next_index[peer]`` (Figure 2): next log index the leader plans to send to ``peer``.
        Starts optimistically at ``last_log_index + 1`` and backtracks on conflict.
      - ``match_index[peer]`` (Figure 2): highest log index ``peer`` has *confirmed* storing.
        Starts at 0 and only ever moves forward; used to decide when a majority has an entry.
      - ``peer_probing[peer]``: True while we do NOT yet know if ``peer``'s log matches ours
        (right after election, after a log mismatch, or during snapshot streaming). While
        probing, we wait for a reply before advancing ``next_index``. Once ``peer`` replies
        ``success=True``, probing turns False and we switch to **pipelining** (sending multiple
        batches back-to-back without waiting a full network round-trip between them).
      - ``inflight[peer]``: FIFO queue of the highest log index in each pipelined
        ``AppendEntries`` RPC still awaiting a reply, capped by ``max_inflight_msgs``.
      - ``peer_commit_sent[peer]``: last ``leader_commit`` value we sent to ``peer``, so if
        ``commit_index`` advances while a peer's pipeline is draining we know to send a follow-up.
      - ``peer_last_ack_ms[peer]``: timestamp of the most recent current-term reply from ``peer``
        (used by Check-Quorum to detect when the leader has lost contact with a majority).
      - ``snapshot_in_flight[peer]``: ``(snapshot_index, offset)`` for an active stop-and-wait
        chunked ``InstallSnapshot`` transfer, so heartbeat retries resend only the current chunk.
      - ``committed_in_current_term``: True once at least one entry from our current term has
        committed (required before serving ReadIndex reads or starting membership changes).
      - ``pending_proposals`` / ``pending_read_barriers`` / ``pending_config_changes``: map each
        uncommitted log index to ``(term, request_id, ...)`` so ``_apply_committed()`` can wake
        the waiting client — or reject it if another leader overwrote that index.
      - ``read_index_waiting_commit``: ReadIndex requests queued while a brand-new leader waits
        for its first current-term entry (usually the startup ``NOOP``) to commit.
      - ``read_index_pending``: active ReadIndex rounds mapping ``barrier_id`` to
        ``(read_index, round_id, acked_voters)`` while waiting for a quorum of heartbeat replies.
      - ``read_index_round_seq``: monotonic counter (1, 2, 3...) stamping each ReadIndex
        heartbeat round so replies can be matched to the rounds they confirm.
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
        """Create fresh leader state per Figure 2 (all peers start in cautious probe mode)."""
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
        """Update per-peer tracking maps after a dynamic membership change (add/remove server).

        Adds fresh probe-mode entries for any newly joined peer and deletes all tracking data
        for any removed peer (including removing it from in-flight ReadIndex quorum counts so
        a removed server's old ack can never help satisfy the new cluster's majority).
        """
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
    """Bounded follower-side buffer that reassembles chunked ``InstallSnapshot`` RPCs (Fig 13).

    Because snapshots can be megabytes large, the leader streams them in fixed-size chunks
    using a stop-and-wait protocol (send chunk at ``offset``, wait for follower ack, send next
    chunk). This buffer collects those chunks in memory until ``done=True`` arrives, while:
      - enforcing ``max_bytes`` so a huge or buggy snapshot cannot trigger an out-of-memory
        (OOM) crash,
      - accepting duplicate retransmissions idempotently (handling the same chunk twice has
        the exact same effect as handling it once), and
      - cleanly rejecting ahead-of-order gaps so the leader restarts from offset 0.
    """

    max_bytes: int
    # Identifies which snapshot we are currently assembling: (last_included_index, term).
    meta: tuple[LogIndex, Term] | None = None
    buf: bytearray = field(default_factory=bytearray)

    def reset(self) -> None:
        """Discard any partially assembled snapshot (e.g., on term change or overflow)."""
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
        """Append one chunk at byte ``offset``; return False on gap, mismatch, or OOM cap.

        Handles four network edge cases:
          1. **Chunk 0 (``offset == 0``)**:
             - If it exceeds ``max_bytes``, reset and reject (OOM protection).
             - If it is a late duplicate of chunk 0 for the *same* snapshot we are already
               buffering (and the bytes match), return ``True`` WITHOUT wiping chunks 1..k
               that already arrived (idempotent duplicate handling).
             - Otherwise, start assembling this new snapshot fresh from byte 0.
          2. **Mismatched snapshot metadata (``self.meta != meta``)**:
             Non-zero chunk arrived for a different snapshot (or before chunk 0) -> reject so
             the leader restarts from offset 0.
          3. **Duplicate earlier chunk (``offset < len(self.buf)``)**:
             A network retry re-delivered a chunk we already buffered (e.g., leader heartbeat
             retried while our ack was in flight). Verify the bytes match and return ``True``
             idempotently without duplicating them in ``buf``.
          4. **Ahead-of-order gap (``offset > len(self.buf)``)**:
             We are missing bytes between ``len(self.buf)`` and ``offset`` -> reject so the
             leader clears its in-flight state and restarts cleanly from offset 0.
        """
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
        """Return the complete reassembled snapshot bytes and clear the temporary buffer."""
        data = bytes(self.buf)
        self.reset()
        return data


@dataclass(slots=True)
class _StepContext:
    """Per-step mutation collector that guarantees ONE atomic ``PersistEffect`` at index 0.

    Why this exists (Sans-I/O durability rule, Raft Paper Figure 2):
      ``RaftCore.step()`` never writes to disk or sends network packets directly — instead it
      builds a list of ``RaftEffect`` instructions for the caller (``RaftNode``) to execute in
      order. Raft's most critical safety rule is **Disk Before Network / Disk Before Memory**:
      changes to ``current_term``, ``voted_for``, log entries, or snapshots MUST be durably
      flushed to disk (via ``fsync``) *before* sending any RPC reply or calling
      ``StateMachine.restore()``. Otherwise, a server could crash right after replying "yes, I
      vote for Alice", reboot having forgotten that vote, and vote for Bob in the same term —
      producing two leaders at once (split-brain!).

      Instead of making every handler manually insert ``PersistEffect`` at index 0 (and risking
      forgetting it on some code path), handlers simply call ``mark_hard_state_dirty()``,
      ``record_truncate()``, ``record_entries()``, or ``record_snapshot()``. At the very end of
      ``RaftCore.step()``, ``ctx.finalize()`` bundles all recorded mutations into ONE atomic
      ``PersistEffect`` and inserts it at ``effects[0]`` — ahead of every ``SendRpcEffect`` and
      ``InstallSnapshotEffect``.
    """

    effects: list[RaftEffect] = field(default_factory=list)
    hard_state_dirty: bool = False
    truncate_from: LogIndex | None = None
    appended_entries: list[LogEntry] = field(default_factory=list)
    snapshot: Snapshot | None = None

    def emit(self, effect: RaftEffect) -> None:
        """Queue a non-persistence side effect (RPC, timer, apply, client wakeup, etc.)."""
        self.effects.append(effect)

    def mark_hard_state_dirty(self) -> None:
        """Flag that ``current_term`` or ``voted_for`` changed and must be persisted to disk."""
        self.hard_state_dirty = True

    def record_truncate(self, index: LogIndex) -> None:
        """Record that disk storage must delete log entries from ``index`` onward.

        Keeps the earliest (smallest) truncation index if called more than once in a step, and
        drops any previously buffered ``appended_entries`` at or after ``index`` so storage
        never receives contradictory delete-and-append instructions.
        """
        if self.truncate_from is None or index < self.truncate_from:
            self.truncate_from = index
        if self.appended_entries:
            self.appended_entries = [e for e in self.appended_entries if e.index < index]

    def record_entries(self, entries: Sequence[LogEntry]) -> None:
        """Record newly appended log entries that must be written to the WAL before RPCs."""
        self.appended_entries.extend(entries)

    def record_snapshot(
        self,
        snapshot: Snapshot,
        *,
        truncate_from: LogIndex | None = None,
    ) -> None:
        """Record a snapshot to save atomically (optionally wiping stale log entries too)."""
        self.snapshot = snapshot
        if truncate_from is not None:
            self.record_truncate(truncate_from)

    def finalize(self, hard_state: HardState) -> list[RaftEffect]:
        """Build the final effect list, inserting one atomic ``PersistEffect`` at index 0.

        If nothing durable changed during this ``step()`` (for example, a heartbeat that only
        reset the election timer), no ``PersistEffect`` is emitted so we skip unnecessary
        disk ``fsync`` calls.
        """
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
