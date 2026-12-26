"""Atomic CRC32-framed append-only WAL storage and crash-safe in-memory storage."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

from raft.interfaces import Storage
from raft.types import EntryKind, HardState, LogEntry, LogIndex, PersistedState, RaftError

_HEADER_STRUCT = struct.Struct(">II")  # (payload_length, crc32)
_WAL_FILENAME = "raft.wal"


class WalCorruptionError(RaftError):
    """Raised when a complete WAL record fails CRC32 or structural validation."""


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
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return _HEADER_STRUCT.pack(len(payload), crc) + payload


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
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise WalCorruptionError("WAL entry is malformed") from exc
        if type(idx) is not int or type(entry_term) is not int:
            raise WalCorruptionError("WAL entry index/term must be ints")
        entries.append(LogEntry(index=idx, term=entry_term, kind=kind, command=cmd))

    return hs, truncate_from, entries


def _fsync_dir(directory: Path) -> None:
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


class InMemoryStorage(Storage):
    """Atomic in-memory Storage implementation (useful for fast unit/runtime tests)."""

    def __init__(self, initial: PersistedState | None = None) -> None:
        if initial is not None:
            self._hard_state = initial.hard_state
            self._entries: list[LogEntry] = list(initial.entries)
        else:
            self._hard_state = HardState()
            self._entries = []

    async def load(self) -> PersistedState:
        return PersistedState(hard_state=self._hard_state, entries=tuple(self._entries))

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
    ) -> None:
        if hard_state is not None:
            self._hard_state = hard_state
        if truncate_from is not None:
            self._entries = [e for e in self._entries if e.index < truncate_from]
        if entries:
            self._entries.extend(entries)


class FileWalStorage(Storage):
    """Append-only CRC32-framed WAL executed on a dedicated single-worker thread."""

    def __init__(self, directory: Path | str, *, fsync: bool = True) -> None:
        self._dir = Path(directory)
        self._wal_path = self._dir / _WAL_FILENAME
        self._fsync = fsync
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="raft-wal")
        self._file: BinaryIO | None = None
        self._closed = False

    def _load_sync(self) -> PersistedState:
        self._dir.mkdir(parents=True, exist_ok=True)
        created = not self._wal_path.exists()
        if created:
            with self._wal_path.open("ab"):
                pass
            if self._fsync:
                _fsync_dir(self._dir)

        hard_state = HardState()
        entries: list[LogEntry] = []
        valid_offset = 0
        torn_tail = False

        with self._wal_path.open("rb") as f:
            file_size = os.fstat(f.fileno()).st_size
            while valid_offset < file_size:
                header = f.read(_HEADER_STRUCT.size)
                if len(header) < _HEADER_STRUCT.size:
                    torn_tail = True
                    break
                payload_len, expected_crc = _HEADER_STRUCT.unpack(header)
                if valid_offset + _HEADER_STRUCT.size + payload_len > file_size:
                    torn_tail = True
                    break
                payload = f.read(payload_len)
                actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
                if actual_crc != expected_crc:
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
            with self._wal_path.open("r+b") as f:
                f.truncate(valid_offset)
                f.flush()
                if self._fsync:
                    os.fsync(f.fileno())

        if self._file is not None:
            self._file.close()
        self._file = self._wal_path.open("ab")
        return PersistedState(hard_state=hard_state, entries=tuple(entries))

    def _persist_sync(self, frame: bytes) -> None:
        if self._file is None:
            self._dir.mkdir(parents=True, exist_ok=True)
            created = not self._wal_path.exists()
            self._file = self._wal_path.open("ab")
            if created and self._fsync:
                _fsync_dir(self._dir)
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
    ) -> None:
        if self._closed:
            raise RuntimeError("FileWalStorage is closed")
        if hard_state is None and truncate_from is None and not entries:
            return
        frame = _encode_record(hard_state, truncate_from, entries)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._persist_sync, frame)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._close_sync)
        self._executor.shutdown(wait=True)
