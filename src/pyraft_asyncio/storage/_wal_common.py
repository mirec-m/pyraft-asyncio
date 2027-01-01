"""Shared WAL framing, CRC32 recovery, atomic writes, and async executor base class.

What is a Write-Ahead Log (WAL), and why append instead of rewriting in place?
    If a database overwrites a file in place and the machine loses power halfway through, the
    file ends up half-old and half-new — corrupted beyond repair. A **Write-Ahead Log (WAL)**
    avoids this by appending each new state change as a self-contained record at the end of
    the file and flushing it to disk *before* telling Raft the operation succeeded. Earlier
    records are never modified, and sequential appends are also much faster on disk.

Binary record frame layout (used for every WAL record and for ``snapshot.dat``):

    +--------------------+--------------------+---------------------------+
    | payload_len (4B)   |  CRC32 checksum    |     UTF-8 JSON payload    |
    | (big-endian uint)  |  (4B big-endian)   |   (payload_len bytes)     |
    +--------------------+--------------------+---------------------------+

How framing + CRC32 separates a power-cut tail from real disk corruption:
    - A **CRC32 checksum** is a fast 32-bit mathematical fingerprint of the payload bytes. If
      even a single bit flips on disk, recomputing CRC32 will not match the stored header.
    - If power fails mid-append at the end of the active WAL, the final record is cut off
      (truncated header, truncated payload, or trailing all-zero preallocated bytes). Because
      ``persist()`` never returned, Raft never sent an RPC promising that record — trimming
      the incomplete tail back to the last complete record recovers cleanly.
    - By contrast, if a *complete* record fails its CRC32 check (or an older sealed segment is
      truncated), bytes already promised to Raft were corrupted, so we raise
      ``WalCorruptionError`` rather than starting silently with corrupt consensus state.

Why ``fsync`` on BOTH the file and its parent directory matters:
    - ``file.flush()`` only moves bytes from Python's buffer into the OS kernel's RAM cache.
    - ``os.fsync(file_fd)`` forces the OS and disk to flush the file's *contents* to physical
      non-volatile storage so they survive power loss.
    - On POSIX filesystems (ext4, XFS, APFS), creating a file or renaming a temp file over a
      target (``os.replace``) modifies the *parent directory's* metadata separately. Calling
      ``fsync_dir()`` ensures that directory entry update also survives a sudden power cut.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import os
import re
import struct
import zlib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from pyraft_asyncio._serde import (
    MAX_PROTOCOL_INT,
    decode_log_entry_dict,
    encode_log_entry_dict,
)
from pyraft_asyncio.interfaces import Storage
from pyraft_asyncio.types import (
    HardState,
    LogEntry,
    LogIndex,
    PersistedState,
    RaftError,
    Snapshot,
    StorageClosedError,
)

# 8-byte binary header before every WAL record and snapshot payload:
# ">II" = big-endian (4-byte unsigned payload_length, 4-byte unsigned CRC32 checksum).
HEADER_STRUCT = struct.Struct(">II")  # (payload_length, crc32)
WAL_FILENAME = "raft.wal"
WAL_TMP_FILENAME = "raft.wal.tmp"
SNAP_FILENAME = "snapshot.dat"
SNAP_TMP_FILENAME = "snapshot.tmp"
SEGMENT_RE = re.compile(r"^wal-(\d{8,})\.seg$")

# Safety caps preventing corrupt length headers from allocating gigabytes of RAM on startup.
DEFAULT_MAX_RECORD_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_SNAPSHOT_BYTES = 256 * 1024 * 1024


class WalCorruptionError(RaftError):
    """Raised when a complete WAL or snapshot record fails CRC32 or structural validation."""


def frame(payload: bytes) -> bytes:
    """Wrap ``payload`` with its 8-byte ``[payload_len][crc32]`` binary framing header."""
    crc = zlib.crc32(payload)
    return HEADER_STRUCT.pack(len(payload), crc) + payload


def encode_record(
    hard_state: HardState | None,
    truncate_from: LogIndex | None,
    entries: Sequence[LogEntry],
) -> bytes:
    """Serialize one atomic Raft persistence batch into a CRC32-framed WAL record.

    One record captures a single ``PersistEffect``: an optional ``HardState`` update, an
    optional ``truncate_from`` rollback index (when a follower overwrites conflicting entries),
    and zero or more new ``LogEntry`` items.
    """
    payload_obj: dict[str, Any] = {
        "hard_state": (
            {"current_term": hard_state.current_term, "voted_for": hard_state.voted_for}
            if hard_state is not None
            else None
        ),
        "truncate_from": truncate_from,
        "entries": [encode_log_entry_dict(e) for e in entries],
    }
    payload = json.dumps(payload_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return frame(payload)


def decode_record(
    payload: bytes,
    *,
    source: str = "WAL",
) -> tuple[HardState | None, LogIndex | None, list[LogEntry]]:
    """Deserialize and validate a WAL record payload."""
    try:
        obj = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise WalCorruptionError(f"{source}: record is not valid UTF-8 JSON") from exc
    if not isinstance(obj, dict):
        raise WalCorruptionError(f"{source}: record JSON must be an object")

    raw_hs = obj.get("hard_state")
    hs: HardState | None = None
    if raw_hs is not None:
        if not isinstance(raw_hs, dict):
            raise WalCorruptionError(f"{source}: hard_state must be an object or null")
        term = raw_hs.get("current_term")
        voted_for = raw_hs.get("voted_for")
        # Use exact type check (not isinstance) because bool subclasses int in Python.
        if (
            type(term) is not int
            or not (0 <= term <= MAX_PROTOCOL_INT)
            or (voted_for is not None and not isinstance(voted_for, str))
        ):
            raise WalCorruptionError(f"{source}: hard_state fields have invalid types or range")
        hs = HardState(current_term=term, voted_for=voted_for)

    truncate_from = obj.get("truncate_from")
    if truncate_from is not None and (
        type(truncate_from) is not int or not (0 <= truncate_from <= MAX_PROTOCOL_INT)
    ):
        raise WalCorruptionError(f"{source}: truncate_from must be a non-negative int or null")

    raw_entries = obj.get("entries")
    if not isinstance(raw_entries, list):
        raise WalCorruptionError(f"{source}: entries must be a list")
    entries = [
        decode_log_entry_dict(
            raw_entry,
            error_cls=WalCorruptionError,
            context=f"{source}: WAL entry",
        )
        for raw_entry in raw_entries
    ]
    return hs, truncate_from, entries


def encode_snapshot(snap: Snapshot) -> bytes:
    """Serialize a ``Snapshot`` into a CRC32-framed binary blob."""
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
    return frame(payload)


def decode_snapshot(
    raw: bytes,
    *,
    source: str = "snapshot.dat",
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
) -> Snapshot:
    """Validate framing, CRC32, and structure of a persisted snapshot file."""
    if len(raw) > max_snapshot_bytes:
        raise WalCorruptionError(
            f"{source}: snapshot size {len(raw)} exceeds max_snapshot_bytes={max_snapshot_bytes}"
        )
    if len(raw) < HEADER_STRUCT.size:
        raise WalCorruptionError(f"{source}: Snapshot file is truncated")
    payload_len, expected_crc = HEADER_STRUCT.unpack(raw[: HEADER_STRUCT.size])
    if payload_len == 0 or len(raw) != HEADER_STRUCT.size + payload_len:
        raise WalCorruptionError(f"{source}: Snapshot file length mismatch")
    payload = raw[HEADER_STRUCT.size :]
    actual_crc = zlib.crc32(payload)
    if actual_crc != expected_crc:
        raise WalCorruptionError(
            f"{source}: Snapshot CRC32 mismatch: "
            f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
        )
    try:
        obj = json.loads(payload.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Snapshot JSON must be an object")
        idx = obj["last_included_index"]
        term = obj["last_included_term"]
        raw_data = obj["data"]
        if not isinstance(raw_data, str):
            raise TypeError("Snapshot data must be base64 str")
        data = base64.b64decode(raw_data.encode("ascii"), validate=True)
        raw_voters = obj.get("voters", [])
    except (
        UnicodeDecodeError,
        UnicodeEncodeError,
        json.JSONDecodeError,
        RecursionError,
        KeyError,
        TypeError,
        AttributeError,
        binascii.Error,
        ValueError,
    ) as exc:
        raise WalCorruptionError(f"{source}: Snapshot payload is malformed") from exc
    if type(idx) is not int or type(term) is not int:
        raise WalCorruptionError(f"{source}: Snapshot index/term must be ints")
    if not (0 <= idx <= MAX_PROTOCOL_INT) or not (0 <= term <= MAX_PROTOCOL_INT):
        raise WalCorruptionError(f"{source}: Snapshot index/term out of valid range")
    if not isinstance(raw_voters, list) or not all(isinstance(v, str) and v for v in raw_voters):
        raise WalCorruptionError(f"{source}: Snapshot voters must be a list of non-empty str")
    if len(set(raw_voters)) != len(raw_voters):
        raise WalCorruptionError(f"{source}: Snapshot voters must not contain duplicates")
    return Snapshot(
        last_included_index=idx,
        last_included_term=term,
        data=data,
        voters=tuple(sorted(raw_voters)),
    )


def load_snapshot_file(
    snap_path: Path,
    *,
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
) -> Snapshot:
    """Read and decode ``snapshot.dat`` while enforcing ``max_snapshot_bytes`` before reading."""
    size = snap_path.stat().st_size
    if size > max_snapshot_bytes:
        raise WalCorruptionError(
            f"{snap_path}: snapshot size {size} exceeds max_snapshot_bytes={max_snapshot_bytes}"
        )
    return decode_snapshot(
        snap_path.read_bytes(),
        source=str(snap_path),
        max_snapshot_bytes=max_snapshot_bytes,
    )


def scan_wal_file(
    path: Path,
    *,
    allow_torn_tail: bool,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    fsync: bool = True,
) -> tuple[
    list[tuple[HardState | None, LogIndex | None, list[LogEntry]]],
    int,
    bool,
]:
    """Read and verify every CRC32-framed record in ``path``, optionally trimming a torn tail.

    A **torn (incomplete) tail frame** happens when power is cut mid-append so the final record
    at EOF is missing bytes (or ends in OS-zeroed blocks). When ``allow_torn_tail=True`` (the
    active WAL file), we truncate the file back to ``valid_offset`` so future appends start on
    a clean record boundary. When ``allow_torn_tail=False`` (older sealed segments that were
    completely written and closed), any truncation is treated as corruption.

    Returns ``(decoded_records, valid_offset, had_hard_state)``.
    """
    records: list[tuple[HardState | None, LogIndex | None, list[LogEntry]]] = []
    valid_offset = 0
    torn_tail = False
    had_hard_state = False
    label = f"Sealed segment {path.name}" if not allow_torn_tail else str(path)

    with path.open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        while valid_offset < file_size:
            header = f.read(HEADER_STRUCT.size)
            if len(header) < HEADER_STRUCT.size:
                # Fewer than 8 bytes remain at EOF: crash cut off the header mid-write.
                if not allow_torn_tail:
                    raise WalCorruptionError(f"{label} is truncated at offset {valid_offset}")
                torn_tail = True
                break
            payload_len, expected_crc = HEADER_STRUCT.unpack(header)
            if payload_len == 0:
                if allow_torn_tail and expected_crc == 0:
                    # Only trim a zeroed header if every remaining byte through EOF is also
                    # NUL (preallocated/crash-zeroed tail); non-zero trailing data indicates
                    # mid-file corruption rather than an EOF torn write.
                    trailing = f.read()
                    if not any(trailing):
                        torn_tail = True
                        break
                    raise WalCorruptionError(
                        f"{label}: mid-file zeroed header at offset {valid_offset}"
                    )
                raise WalCorruptionError(f"{label}: zero-length record at offset {valid_offset}")
            if payload_len > max_record_bytes:
                raise WalCorruptionError(
                    f"{label}: record length {payload_len} at offset {valid_offset} "
                    f"exceeds max_record_bytes={max_record_bytes}"
                )
            if valid_offset + HEADER_STRUCT.size + payload_len > file_size:
                # Header claims more payload bytes than exist before EOF: crash mid-payload.
                if not allow_torn_tail:
                    raise WalCorruptionError(
                        f"{label} has truncated payload at offset {valid_offset}"
                    )
                torn_tail = True
                break
            payload = f.read(payload_len)
            if len(payload) != payload_len:
                if not allow_torn_tail:
                    raise WalCorruptionError(f"{label} short read at offset {valid_offset}")
                torn_tail = True
                break
            actual_crc = zlib.crc32(payload)
            if actual_crc != expected_crc:
                # Full record is present yet checksum mismatches -> real disk corruption.
                raise WalCorruptionError(
                    f"CRC32 mismatch in {path.name} at offset {valid_offset}: "
                    f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
                )
            rec = decode_record(payload, source=f"{path.name}@{valid_offset}")
            if rec[0] is not None:
                had_hard_state = True
            records.append(rec)
            valid_offset += HEADER_STRUCT.size + payload_len

    if torn_tail:
        # Chop off the incomplete final record and fsync so future appends start cleanly.
        with path.open("r+b") as f:
            f.truncate(valid_offset)
            f.flush()
            if fsync:
                os.fsync(f.fileno())

    return records, valid_offset, had_hard_state


def reconcile_snapshot_entries(
    snapshot: Snapshot | None,
    entries: list[LogEntry],
    hard_state: HardState,
) -> tuple[list[LogEntry], HardState]:
    """Reconcile replayed WAL entries with ``snapshot.dat`` after a mid-compaction crash.

    Because compaction writes ``snapshot.dat`` *before* shrinking the WAL or unlinking older
    segments, a crash between Step 1 and Step 2 leaves both the new snapshot and old WAL
    entries on disk. On restart, this function cleanly drops any entries already covered by
    the snapshot (``index <= snapshot.last_included_index``).

    Edge case (Raft Paper Figure 13, step 7): if a follower installs a leader's snapshot while
    its old WAL still holds a *conflicting* uncommitted entry at ``last_included_index`` (same
    index, different term) or suffix entries from an older term, we discard the entire suffix.
    We also ensure ``hard_state.current_term`` never regresses below ``last_included_term``.
    """
    if snapshot is None:
        return entries, hard_state
    conflict_at_snap = any(
        e.index == snapshot.last_included_index and e.term != snapshot.last_included_term
        for e in entries
    )
    if conflict_at_snap:
        entries = []
    else:
        entries = [e for e in entries if e.index > snapshot.last_included_index]
        if any(e.term < snapshot.last_included_term for e in entries):
            entries = []
    if snapshot.last_included_term > hard_state.current_term:
        hard_state = HardState(current_term=snapshot.last_included_term, voted_for=None)
    return entries, hard_state


def fsync_dir(directory: Path) -> None:
    """Flush the parent directory metadata to disk so file creates/renames survive power loss.

    On Linux/macOS filesystems, ``fsync``ing a file guarantees its *data blocks* hit disk, but
    the filename pointer inside its containing folder is stored separately. Opening the
    directory read-only and calling ``os.fsync()`` makes newly created, renamed, or unlinked
    filenames durable across sudden power cuts.
    """
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_file(
    directory: Path,
    tmp_path: Path,
    target_path: Path,
    data: bytes,
    *,
    fsync: bool,
) -> None:
    """Atomically replace ``target_path`` using write-temp -> fsync -> ``os.replace`` -> fsync_dir.

    Why we never overwrite ``target_path`` directly:
        A power cut halfway through overwriting ``snapshot.dat`` or ``raft.wal`` would leave a
        corrupted half-written file. Instead, we write the entire new contents to ``tmp_path``,
        flush it to physical disk, and call ``os.replace(tmp_path, target_path)``. On POSIX
        filesystems, renaming within the same directory is atomic: after a crash at any point,
        ``target_path`` points to either the complete old file or the complete new file — never
        a half-written mix.
    """
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        if fsync:
            fsync_dir(directory)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def sweep_tmp_files(directory: Path) -> None:
    """Remove leftover ``*.tmp`` files abandoned if power failed before ``os.replace()``."""
    for name in (WAL_TMP_FILENAME, SNAP_TMP_FILENAME):
        tmp_path = directory / name
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class BaseAsyncWalStorage(Storage, ABC):
    """Single-worker-thread async wrapper shared by ``FileWalStorage`` and ``SegmentedWalStorage``.

    Why a dedicated 1-thread ``ThreadPoolExecutor``?
      1. **Never block asyncio**: Disk writes with ``os.fsync()`` routinely pause for 1-20 ms.
         Running them directly inside an ``async def`` would freeze the entire event loop,
         stalling heartbeats, network reads, and timers. Offloading to a worker thread keeps
         ``asyncio`` responsive while awaiting disk completion.
      2. **Strict FIFO ordering without locks**: Setting ``max_workers=1`` guarantees that
         back-to-back ``persist()`` calls always hit disk in the exact order Raft requested
         them, and only one thread ever touches the open file handle or in-memory caches.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        fsync: bool = True,
        thread_name_prefix: str = "raft-wal",
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    ) -> None:
        if max_record_bytes <= 0:
            raise ValueError("max_record_bytes must be > 0")
        if max_snapshot_bytes <= 0:
            raise ValueError("max_snapshot_bytes must be > 0")
        self._dir = Path(directory)
        self._snap_path = self._dir / SNAP_FILENAME
        self._snap_tmp_path = self._dir / SNAP_TMP_FILENAME
        self._fsync = fsync
        self._max_record_bytes = max_record_bytes
        self._max_snapshot_bytes = max_snapshot_bytes
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_name_prefix)
        self._file: BinaryIO | None = None
        self._closed = False
        self._loaded = False

    @abstractmethod
    def _load_sync(self) -> PersistedState: ...

    @abstractmethod
    def _persist_sync(
        self,
        hard_state: HardState | None,
        truncate_from: LogIndex | None,
        entries: tuple[LogEntry, ...],
        snapshot: Snapshot | None,
    ) -> None: ...

    def _close_sync(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    async def load(self) -> PersistedState:
        """Load durable hard state, snapshot, and log entries from disk."""
        if self._closed:
            raise StorageClosedError(f"{type(self).__name__} is closed")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._load_sync)

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
        snapshot: Snapshot | None = None,
    ) -> None:
        """Atomically persist Raft state changes to disk on the single I/O worker thread."""
        if self._closed:
            raise StorageClosedError(f"{type(self).__name__} is closed")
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
        """Close open WAL files and shut down the background worker thread (idempotent)."""
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._close_sync)
        self._executor.shutdown(wait=True)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
