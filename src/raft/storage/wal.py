"""Crash-safe disk storage using a write-ahead log (WAL) and snapshots.

What lives in the node's data folder:
  - ``raft.wal``: a log file where every new save is appended to the end. Each record stores
    one batch of changes (updated term/vote, optional log rollback point, and new log entries).
  - ``snapshot.dat``: a single file holding a full copy of the app's state and cluster voter
    list at a specific log index, so older entries in ``raft.wal`` can be thrown away.

How each record (and ``snapshot.dat``) is laid out on disk:

    +--------------------+--------------------+---------------------------+
    | payload_len (4B)   |  CRC32 checksum    |     UTF-8 JSON payload    |
    | (big-endian uint)  |  (4B big-endian)   |   (payload_len bytes)     |
    +--------------------+--------------------+---------------------------+

How this protects against crashes and disk errors:
  1. **Half-written record at the end vs. real corruption**:
     If the machine loses power halfway through appending a new record to the end of
     ``raft.wal``, the last record on disk will be incomplete (cut off mid-write). On startup,
     ``load()`` simply trims that incomplete tail back to the last complete record.
     By contrast, if a *complete* record fails its CRC32 checksum, its bytes were corrupted on
     disk — ``load()`` raises ``WalCorruptionError`` instead of silently starting with bad data.
  2. **Safe two-step log cleanup (compaction)**:
     When saving a snapshot, we write ``snapshot.tmp``, flush it to disk, and atomically rename
     it to ``snapshot.dat`` *before* we shrink ``raft.wal``. If power fails between step 1 and
     step 2, ``snapshot.dat`` already has the newer state, and ``load()`` simply ignores any
     older duplicate entries left over in ``raft.wal``.
  3. **Background thread for disk writes**:
     Disk writes can pause for several milliseconds (especially with ``fsync``). All file I/O
     runs on a single dedicated background thread so ``asyncio`` stays responsive while writes
     still finish in the exact order they were requested.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import struct
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

from raft.interfaces import Storage
from raft.types import EntryKind, HardState, LogEntry, LogIndex, PersistedState, RaftError, Snapshot

_HEADER_STRUCT = struct.Struct(">II")  # (payload_length, crc32)
_WAL_FILENAME = "raft.wal"
_WAL_TMP_FILENAME = "raft.wal.tmp"
_SNAP_FILENAME = "snapshot.dat"
_SNAP_TMP_FILENAME = "snapshot.tmp"


class WalCorruptionError(RaftError):
    """Raised when a complete WAL or snapshot record fails CRC32 or structural validation."""


def _frame(payload: bytes) -> bytes:
    # Mask with 0xFFFFFFFF so the CRC32 checksum is always a positive 32-bit number.
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return _HEADER_STRUCT.pack(len(payload), crc) + payload


def _encode_record(
    hard_state: HardState | None,
    truncate_from: LogIndex | None,
    entries: Sequence[LogEntry],
) -> bytes:
    payload_obj: dict[str, Any] = {
        "hard_state": (
            {"current_term": hard_state.current_term, "voted_for": hard_state.voted_for}
            if hard_state is not None
            else None
        ),
        "truncate_from": truncate_from,
        "entries": [
            {
                "index": e.index,
                "term": e.term,
                "kind": e.kind.value,
                "command": base64.b64encode(e.command).decode("ascii"),
            }
            for e in entries
        ],
    }
    payload = json.dumps(payload_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _frame(payload)


def _decode_record(payload: bytes) -> tuple[HardState | None, LogIndex | None, list[LogEntry]]:
    try:
        obj = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise WalCorruptionError("WAL record is not valid UTF-8 JSON") from exc
    if not isinstance(obj, dict):
        raise WalCorruptionError("WAL record JSON must be an object")

    raw_hs = obj.get("hard_state")
    hs: HardState | None = None
    if raw_hs is not None:
        if not isinstance(raw_hs, dict):
            raise WalCorruptionError("WAL hard_state must be an object or null")
        term = raw_hs.get("current_term")
        voted_for = raw_hs.get("voted_for")
        if type(term) is not int or (voted_for is not None and not isinstance(voted_for, str)):
            raise WalCorruptionError("WAL hard_state fields have invalid types")
        hs = HardState(current_term=term, voted_for=voted_for)

    truncate_from = obj.get("truncate_from")
    if truncate_from is not None and type(truncate_from) is not int:
        raise WalCorruptionError("WAL truncate_from must be an int or null")

    raw_entries = obj.get("entries")
    if not isinstance(raw_entries, list):
        raise WalCorruptionError("WAL entries must be a list")
    entries: list[LogEntry] = []
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, dict):
            raise WalCorruptionError("WAL entry must be an object")
        try:
            idx = raw_entry["index"]
            entry_term = raw_entry["term"]
            kind = EntryKind(raw_entry["kind"])
            cmd = base64.b64decode(raw_entry["command"].encode("ascii"), validate=True)
        except (KeyError, ValueError, TypeError, AttributeError, binascii.Error) as exc:
            raise WalCorruptionError("WAL entry is malformed") from exc
        if type(idx) is not int or type(entry_term) is not int:
            raise WalCorruptionError("WAL entry index/term must be ints")
        entries.append(LogEntry(index=idx, term=entry_term, kind=kind, command=cmd))

    return hs, truncate_from, entries


def _encode_snapshot(snap: Snapshot) -> bytes:
    payload = json.dumps(
        {
            "last_included_index": snap.last_included_index,
            "last_included_term": snap.last_included_term,
            "data": base64.b64encode(snap.data).decode("ascii"),
            "voters": list(snap.voters),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _frame(payload)


def _decode_snapshot(raw: bytes) -> Snapshot:
    if len(raw) < _HEADER_STRUCT.size:
        raise WalCorruptionError("Snapshot file is truncated")
    payload_len, expected_crc = _HEADER_STRUCT.unpack(raw[: _HEADER_STRUCT.size])
    if len(raw) != _HEADER_STRUCT.size + payload_len:
        raise WalCorruptionError("Snapshot file length mismatch")
    payload = raw[_HEADER_STRUCT.size :]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise WalCorruptionError(
            f"Snapshot CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )
    try:
        obj = json.loads(payload.decode("utf-8"))
        idx = obj["last_included_index"]
        term = obj["last_included_term"]
        data = base64.b64decode(obj["data"].encode("ascii"), validate=True)
        raw_voters = obj.get("voters", [])
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        AttributeError,
        binascii.Error,
        ValueError,
    ) as exc:
        raise WalCorruptionError("Snapshot payload is malformed") from exc
    if type(idx) is not int or type(term) is not int:
        raise WalCorruptionError("Snapshot index/term must be ints")
    if not isinstance(raw_voters, list) or not all(isinstance(v, str) for v in raw_voters):
        raise WalCorruptionError("Snapshot voters must be a list of str")
    return Snapshot(
        last_included_index=idx,
        last_included_term=term,
        data=data,
        voters=tuple(raw_voters),
    )


def _fsync_dir(directory: Path) -> None:
    """Flush the folder itself to disk so newly created or renamed files survive power loss."""
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


class InMemoryStorage(Storage):
    """Atomic in-memory Storage implementation with snapshot compaction."""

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
        if hard_state is not None:
            self._hard_state = hard_state
        if snapshot is not None:
            self._snapshot = snapshot
            self._entries = [e for e in self._entries if e.index > snapshot.last_included_index]
        if truncate_from is not None:
            self._entries = [e for e in self._entries if e.index < truncate_from]
        if entries:
            self._entries.extend(entries)


class FileWalStorage(Storage):
    """Disk-backed WAL and snapshot storage running on a single background thread.

    Using a 1-worker thread pool (instead of multiple worker threads) guarantees two things:
    back-to-back ``persist()`` calls always run in exact order, and the in-memory copy of the
    log (``_cached_*``) is only ever touched by one thread so no locks are needed.
    """

    def __init__(self, directory: Path | str, *, fsync: bool = True) -> None:
        self._dir = Path(directory)
        self._wal_path = self._dir / _WAL_FILENAME
        self._wal_tmp_path = self._dir / _WAL_TMP_FILENAME
        self._snap_path = self._dir / _SNAP_FILENAME
        self._snap_tmp_path = self._dir / _SNAP_TMP_FILENAME
        self._fsync = fsync
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="raft-wal")
        self._file: BinaryIO | None = None
        self._closed = False
        # Cached mirror of durable state on the single worker thread for fast WAL compaction.
        self._cached_hard_state: HardState = HardState()
        self._cached_entries: list[LogEntry] = []
        self._cached_snapshot: Snapshot | None = None

    def _load_sync(self) -> PersistedState:
        self._dir.mkdir(parents=True, exist_ok=True)
        created = not self._wal_path.exists()
        if created:
            # Create an empty log file and flush the folder so the file name is durable.
            with self._wal_path.open("ab"):
                pass
            if self._fsync:
                _fsync_dir(self._dir)

        snapshot: Snapshot | None = None
        if self._snap_path.exists():
            # snapshot.dat is always replaced all at once via os.replace, so it can never be
            # "half-appended". Any cut-off bytes or bad checksum here means real corruption.
            snapshot = _decode_snapshot(self._snap_path.read_bytes())

        hard_state = HardState()
        entries: list[LogEntry] = []
        valid_offset = 0
        torn_tail = False

        with self._wal_path.open("rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            while valid_offset < file_size:
                header = f.read(_HEADER_STRUCT.size)
                if len(header) < _HEADER_STRUCT.size:
                    # Cut-off header at the end of the file (crash mid-write); safe to trim.
                    torn_tail = True
                    break
                payload_len, expected_crc = _HEADER_STRUCT.unpack(header)
                if valid_offset + _HEADER_STRUCT.size + payload_len > file_size:
                    # Cut-off payload at the end of the file (crash mid-write); safe to trim.
                    torn_tail = True
                    break
                payload = f.read(payload_len)
                actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
                if actual_crc != expected_crc:
                    # The full record is present, yet its checksum is wrong -> real disk
                    # corruption. Fail loudly instead of guessing or skipping data.
                    raise WalCorruptionError(
                        f"CRC32 mismatch at offset {valid_offset}: "
                        f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
                    )
                hs, truncate_from, rec_entries = _decode_record(payload)
                if hs is not None:
                    hard_state = hs
                if truncate_from is not None:
                    entries = [e for e in entries if e.index < truncate_from]
                if rec_entries:
                    entries.extend(rec_entries)
                valid_offset += _HEADER_STRUCT.size + payload_len

        if torn_tail:
            # Chop off the incomplete final record so future appends start cleanly.
            with self._wal_path.open("r+b") as f:
                f.truncate(valid_offset)
                f.flush()
                if self._fsync:
                    os.fsync(f.fileno())

        # Recovery if a crash happened mid-compaction: if we saved the new snapshot.dat
        # (step 1) and crashed before shrinking raft.wal (step 2), the old WAL still contains
        # entries already covered by the snapshot. Drop those duplicates and make sure
        # current_term never goes backwards below the snapshot's term.
        if snapshot is not None:
            entries = [e for e in entries if e.index > snapshot.last_included_index]
            if snapshot.last_included_term > hard_state.current_term:
                hard_state = HardState(current_term=snapshot.last_included_term, voted_for=None)

        self._cached_hard_state = hard_state
        self._cached_entries = list(entries)
        self._cached_snapshot = snapshot

        if self._file is not None:
            self._file.close()
        self._file = self._wal_path.open("ab")
        return PersistedState(
            hard_state=hard_state,
            entries=tuple(entries),
            snapshot=snapshot,
        )

    def _atomic_write_file(self, tmp_path: Path, target_path: Path, data: bytes) -> None:
        """Write to a temp file, flush to disk, swap it over target, then flush the folder."""
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            if self._fsync:
                os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        if self._fsync:
            _fsync_dir(self._dir)

    def _persist_sync(
        self,
        hard_state: HardState | None,
        truncate_from: LogIndex | None,
        entries: tuple[LogEntry, ...],
        snapshot: Snapshot | None,
    ) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)

        if hard_state is not None:
            self._cached_hard_state = hard_state
        if snapshot is not None:
            self._cached_snapshot = snapshot
            self._cached_entries = [
                e for e in self._cached_entries if e.index > snapshot.last_included_index
            ]
        if truncate_from is not None:
            self._cached_entries = [e for e in self._cached_entries if e.index < truncate_from]
        if entries:
            self._cached_entries.extend(entries)

        if snapshot is not None:
            # Safe two-step compaction (the order matters!):
            # Step 1: Save and swap in snapshot.dat FIRST. If we crash before Step 2, the new
            # snapshot is already safely on disk and _load_sync() will skip old WAL duplicates.
            # Doing Step 2 first would risk losing committed data if a crash happened after
            # shrinking raft.wal but before snapshot.dat was saved.
            self._atomic_write_file(
                self._snap_tmp_path, self._snap_path, _encode_snapshot(snapshot)
            )
            # Step 2: Close the open log file, swap in a freshly shrunk raft.wal containing
            # only the current term/vote plus entries *after* the snapshot, then reopen it
            # for fast appending.
            if self._file is not None:
                self._file.close()
                self._file = None
            compacted_record = _encode_record(self._cached_hard_state, None, self._cached_entries)
            self._atomic_write_file(self._wal_tmp_path, self._wal_path, compacted_record)
            self._file = self._wal_path.open("ab")
            return

        if self._file is None:
            created = not self._wal_path.exists()
            self._file = self._wal_path.open("ab")
            if created and self._fsync:
                _fsync_dir(self._dir)
        frame = _encode_record(hard_state, truncate_from, entries)
        self._file.write(frame)
        self._file.flush()
        if self._fsync:
            os.fsync(self._file.fileno())

    def _close_sync(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    async def load(self) -> PersistedState:
        if self._closed:
            raise RuntimeError("FileWalStorage is closed")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._load_sync)

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
        snapshot: Snapshot | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("FileWalStorage is closed")
        if hard_state is None and truncate_from is None and not entries and snapshot is None:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._executor,
            self._persist_sync,
            hard_state,
            truncate_from,
            tuple(entries),
            snapshot,
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._close_sync)
        self._executor.shutdown(wait=True)
