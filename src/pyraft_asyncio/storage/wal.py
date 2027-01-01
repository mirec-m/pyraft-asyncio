"""Crash-safe disk storage using a single-file Write-Ahead Log (WAL) and snapshots.

What is a WAL, and why append instead of rewriting in place?
  Every time Raft changes its ``HardState`` (term/vote) or appends log entries, those changes
  must survive a sudden power cut. Rewriting an existing file in place is dangerous — a crash
  mid-write leaves half-old, half-new garbage. Instead, ``FileWalStorage`` appends each batch
  of changes as a new checksummed record at the end of ``raft.wal`` and calls ``os.fsync()``
  before returning. Previously committed bytes are never touched during normal operation.

What lives in the node's data folder:
  - ``raft.wal``: append-only log file holding CRC32-framed mutation records (updated
    ``HardState``, optional ``truncate_from`` rollback index, and newly appended log entries).
  - ``snapshot.dat``: a single file holding a full copy of the app's state and cluster voter
    list at ``last_included_index``, so older entries in ``raft.wal`` can be compacted away.

How each record (and ``snapshot.dat``) is laid out on disk:

    +--------------------+--------------------+---------------------------+
    | payload_len (4B)   |  CRC32 checksum    |     UTF-8 JSON payload    |
    | (big-endian uint)  |  (4B big-endian)   |   (payload_len bytes)     |
    +--------------------+--------------------+---------------------------+

How this protects against crashes and disk errors:
  1. **Half-written (torn) tail vs. real corruption**:
     If power fails halfway through appending a record to the end of ``raft.wal``, the last
     frame on disk is cut off mid-write. Because ``persist()`` had not returned yet, Raft never
     promised that record to any peer, so ``load()`` simply trims the incomplete tail back to
     the last complete frame. By contrast, if a *complete* record fails its CRC32 checksum, its
     bytes were corrupted on disk — ``load()`` raises ``WalCorruptionError``.
  2. **Safe two-step log compaction (order is mandatory!)**:
     When saving a snapshot, we MUST write ``snapshot.tmp``, ``fsync`` it, and atomically
     rename (``os.replace``) it to ``snapshot.dat`` *before* shrinking ``raft.wal``:
       - If we shrunk ``raft.wal`` first and crashed before saving ``snapshot.dat``, the
         compacted log entries would be permanently lost!
       - Writing ``snapshot.dat`` first makes a crash between Step 1 and Step 2 completely
         safe: on restart, ``snapshot.dat`` already holds the newer state, and ``load()``
         ignores older duplicate entries in ``raft.wal`` (via ``reconcile_snapshot_entries``).
  3. **Dedicated single-thread executor for disk I/O**:
     Disk writes with ``fsync`` can block for several milliseconds. All file I/O runs on a
     single background thread (inherited from ``BaseAsyncWalStorage``) so ``asyncio`` stays
     responsive while writes still hit disk in strict FIFO order.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

from pyraft_asyncio.interfaces import Storage
from pyraft_asyncio.storage._wal_common import (
    DEFAULT_MAX_RECORD_BYTES,
    DEFAULT_MAX_SNAPSHOT_BYTES,
    SEGMENT_RE,
    WAL_FILENAME,
    WAL_TMP_FILENAME,
    BaseAsyncWalStorage,
    WalCorruptionError,
    atomic_write_file,
    decode_record,
    decode_snapshot,
    encode_record,
    encode_snapshot,
    fsync_dir,
    load_snapshot_file,
    reconcile_snapshot_entries,
    scan_wal_file,
    sweep_tmp_files,
)
from pyraft_asyncio.types import HardState, LogEntry, LogIndex, PersistedState, Snapshot

# Backward-compatible internal aliases used by tests.
_encode_record = encode_record
_decode_record = decode_record
_encode_snapshot = encode_snapshot
_decode_snapshot = decode_snapshot

__all__ = ["FileWalStorage", "InMemoryStorage", "WalCorruptionError"]


class InMemoryStorage(Storage):
    """Atomic in-memory ``Storage`` implementation with snapshot compaction.

    Intended for unit tests, benchmarks, and ephemeral clusters where disk durability is not
    needed. Supports ``close()`` and ``async with`` for drop-in parity with WAL backends.
    """

    def __init__(self, initial: PersistedState | None = None) -> None:
        if initial is not None:
            self._hard_state = initial.hard_state
            self._entries: list[LogEntry] = list(initial.entries)
            self._snapshot: Snapshot | None = initial.snapshot
        else:
            self._hard_state = HardState()
            self._entries = []
            self._snapshot = None

    async def load(self) -> PersistedState:
        """Return a snapshot of the current in-memory ``PersistedState``."""
        return PersistedState(
            hard_state=self._hard_state,
            entries=tuple(self._entries),
            snapshot=self._snapshot,
        )

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
        snapshot: Snapshot | None = None,
    ) -> None:
        """Apply hard state, snapshot, truncation, and log appends atomically in memory."""
        if hard_state is not None:
            self._hard_state = hard_state
        if snapshot is not None:
            self._snapshot = snapshot
            self._entries = [e for e in self._entries if e.index > snapshot.last_included_index]
        if truncate_from is not None:
            self._entries = [e for e in self._entries if e.index < truncate_from]
        if entries:
            self._entries.extend(entries)

    async def close(self) -> None:
        """No-op close for interface parity with disk-backed WAL storage."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()


class FileWalStorage(BaseAsyncWalStorage):
    """Single-file CRC32 WAL and atomic snapshot storage on a dedicated background thread.

    Callers should call ``await storage.load()`` before ``persist()`` on an existing directory
    and ``await storage.close()`` (or ``async with FileWalStorage(...)``) to release resources.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        fsync: bool = True,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    ) -> None:
        super().__init__(
            directory,
            fsync=fsync,
            thread_name_prefix="raft-wal",
            max_record_bytes=max_record_bytes,
            max_snapshot_bytes=max_snapshot_bytes,
        )
        self._wal_path = self._dir / WAL_FILENAME
        self._wal_tmp_path = self._dir / WAL_TMP_FILENAME
        # Cached mirror of durable state on the single worker thread for fast WAL compaction.
        self._cached_hard_state: HardState = HardState()
        self._cached_entries: list[LogEntry] = []
        self._cached_snapshot: Snapshot | None = None

    def _check_format_collision(self) -> None:
        """Fail loudly if the directory already holds SegmentedWalStorage segment files."""
        if not self._dir.exists():
            return
        for entry in self._dir.iterdir():
            if SEGMENT_RE.match(entry.name) is not None and entry.is_file():
                raise WalCorruptionError(
                    f"Storage format mismatch in {self._dir}: found SegmentedWalStorage file "
                    f"{entry.name!r} while opening FileWalStorage"
                )

    def _load_sync(self) -> PersistedState:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._check_format_collision()
        sweep_tmp_files(self._dir)

        created = not self._wal_path.exists()
        if created:
            # Create an empty log file and flush the folder so the file name is durable.
            with self._wal_path.open("ab"):
                pass
            if self._fsync:
                fsync_dir(self._dir)

        snapshot: Snapshot | None = None
        if self._snap_path.exists():
            # snapshot.dat is always replaced all at once via os.replace, so it can never be
            # "half-appended". Any cut-off bytes or bad checksum here means real corruption.
            snapshot = load_snapshot_file(
                self._snap_path,
                max_snapshot_bytes=self._max_snapshot_bytes,
            )

        records, _, _ = scan_wal_file(
            self._wal_path,
            allow_torn_tail=True,
            max_record_bytes=self._max_record_bytes,
            fsync=self._fsync,
        )
        hard_state = HardState()
        entries: list[LogEntry] = []
        for hs, truncate_from, rec_entries in records:
            if hs is not None:
                hard_state = hs
            if truncate_from is not None:
                entries = [e for e in entries if e.index < truncate_from]
            if rec_entries:
                entries.extend(rec_entries)

        entries, hard_state = reconcile_snapshot_entries(snapshot, entries, hard_state)

        self._cached_hard_state = hard_state
        self._cached_entries = list(entries)
        self._cached_snapshot = snapshot
        self._loaded = True

        if self._file is not None:
            self._file.close()
        self._file = self._wal_path.open("ab")
        return PersistedState(
            hard_state=hard_state,
            entries=tuple(entries),
            snapshot=snapshot,
        )

    def _persist_sync(
        self,
        hard_state: HardState | None,
        truncate_from: LogIndex | None,
        entries: tuple[LogEntry, ...],
        snapshot: Snapshot | None,
    ) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        if not self._loaded:
            self._check_format_collision()
            if self._wal_path.exists() or self._snap_path.exists():
                raise RuntimeError(
                    "FileWalStorage.load() must be called before persist() on an existing "
                    "WAL directory"
                )

        # Compute next cache state locally and commit to self._cached_* ONLY after disk writes
        # and fsync succeed, so an I/O error never leaves memory diverged from disk.
        next_hs = hard_state if hard_state is not None else self._cached_hard_state
        next_snap = snapshot if snapshot is not None else self._cached_snapshot
        next_entries = list(self._cached_entries)
        if snapshot is not None:
            next_entries = [e for e in next_entries if e.index > snapshot.last_included_index]
        if truncate_from is not None:
            next_entries = [e for e in next_entries if e.index < truncate_from]
        if entries:
            next_entries.extend(entries)

        if snapshot is not None:
            # Safe two-step compaction (the order is strictly mandatory!):
            # Step 1: Write snapshot.tmp -> fsync -> atomic os.replace -> snapshot.dat FIRST.
            # Why first? If power fails between Step 1 and Step 2, snapshot.dat is already
            # durable on disk and _load_sync() + reconcile_snapshot_entries() will safely
            # discard the old duplicate entries still sitting in raft.wal. Doing Step 2 first
            # would risk losing entries permanently if we crashed before Step 1 completed.
            atomic_write_file(
                self._dir,
                self._snap_tmp_path,
                self._snap_path,
                encode_snapshot(snapshot),
                fsync=self._fsync,
            )
            # Step 2: Close the active WAL handle and atomically swap in a freshly compacted
            # raft.wal containing ONLY the current HardState plus log entries strictly *after*
            # snapshot.last_included_index, then reopen it in append mode.
            if self._file is not None:
                self._file.close()
                self._file = None
            compacted_record = encode_record(next_hs, None, next_entries)
            atomic_write_file(
                self._dir,
                self._wal_tmp_path,
                self._wal_path,
                compacted_record,
                fsync=self._fsync,
            )
            self._file = self._wal_path.open("ab")
            self._cached_hard_state = next_hs
            self._cached_snapshot = next_snap
            self._cached_entries = next_entries
            self._loaded = True
            return

        # Normal (non-compacting) write path: append one CRC32-framed record to raft.wal and
        # fsync it before updating in-memory caches and returning to RaftNode.
        if self._file is None:
            created = not self._wal_path.exists()
            self._file = self._wal_path.open("ab")
            if created and self._fsync:
                fsync_dir(self._dir)
        frame_bytes = encode_record(hard_state, truncate_from, entries)
        self._file.write(frame_bytes)
        self._file.flush()
        if self._fsync:
            os.fsync(self._file.fileno())
        self._cached_hard_state = next_hs
        self._cached_snapshot = next_snap
        self._cached_entries = next_entries
        self._loaded = True
