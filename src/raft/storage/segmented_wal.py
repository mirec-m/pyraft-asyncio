"""Segmented append-only WAL storage with fast O(1) old-segment deletion on compaction.

How this differs from single-file ``FileWalStorage``:
  Instead of growing one ``raft.wal`` file forever and rewriting all remaining entries on every
  snapshot, ``SegmentedWalStorage`` splits the log into fixed-size numbered segment files:

      data_dir/
      ├── snapshot.dat          # Atomic snapshot (written via snapshot.tmp -> os.replace)
      ├── wal-00000001.seg      # Sealed older segment (read-only once rolled)
      ├── wal-00000002.seg      # Sealed older segment
      └── wal-00000003.seg      # Active segment (new records append here)

  Every record inside each ``.seg`` file uses the exact same CRC32-framed binary format as
  ``FileWalStorage``: ``[4B length][4B CRC32][UTF-8 JSON]``.

Crash-safety rules:
  1. **Every new segment starts with the current HardState**: when rolling over to a fresh
     segment file, we immediately write the node's current ``(current_term, voted_for)`` as the
     first record and flush it to disk. That way, deleting older sealed segments can NEVER make
     a restarted node forget its current term or who it voted for.
  2. **Snapshot first, delete prefix second**: on compaction, ``snapshot.dat`` is atomically
     replaced first. Only then do we unlink a contiguous prefix of older sealed segments whose
     entries are all at or below ``snapshot.last_included_index``. Deleting only a contiguous
     prefix guarantees we never remove a later ``truncate_from`` record while an earlier
     segment it truncated is still on disk.
  3. **Half-written tail vs. corruption**: only the *last* (active) segment is allowed to have
     a cut-off record at the end of the file (from a power cut mid-append). Any cut-off record
     in an older sealed segment — or any CRC32 mismatch in any segment — raises
     ``WalCorruptionError``.
"""

from __future__ import annotations

import asyncio
import os
import re
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from raft.interfaces import Storage
from raft.storage.wal import (
    _HEADER_STRUCT,
    _SNAP_FILENAME,
    _SNAP_TMP_FILENAME,
    WalCorruptionError,
    _decode_record,
    _decode_snapshot,
    _encode_record,
    _encode_snapshot,
    _fsync_dir,
)
from raft.types import HardState, LogEntry, LogIndex, PersistedState, Snapshot

_SEGMENT_RE = re.compile(r"^wal-(\d{8})\.seg$")


def _segment_filename(seq: int) -> str:
    return f"wal-{seq:08d}.seg"


class SegmentedWalStorage(Storage):
    """Rolling segmented CRC32 WAL with snapshot compaction on a single background thread."""

    def __init__(
        self,
        directory: Path | str,
        *,
        max_segment_bytes: int = 4 * 1024 * 1024,
        fsync: bool = True,
    ) -> None:
        if max_segment_bytes <= 0:
            raise ValueError("max_segment_bytes must be > 0")
        self._dir = Path(directory)
        self._max_segment_bytes = max_segment_bytes
        self._fsync = fsync
        self._snap_path = self._dir / _SNAP_FILENAME
        self._snap_tmp_path = self._dir / _SNAP_TMP_FILENAME
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="raft-segwal")

        self._closed = False
        self._file: BinaryIO | None = None
        self._active_seq: int = 0
        self._active_size: int = 0
        # Highest log index written into each segment seq (0 if the segment has only HardState).
        self._segment_max_index: dict[int, LogIndex] = {}
        self._cached_hard_state: HardState = HardState()
        self._cached_snapshot: Snapshot | None = None

    def segment_files(self) -> list[Path]:
        """Return existing WAL segment files in ascending sequence order (diagnostic helper)."""
        return [path for _, path in self._discover_segments()]

    def _discover_segments(self) -> list[tuple[int, Path]]:
        if not self._dir.exists():
            return []
        found: list[tuple[int, Path]] = []
        for entry in self._dir.iterdir():
            match = _SEGMENT_RE.match(entry.name)
            if match is not None and entry.is_file():
                found.append((int(match.group(1)), entry))
        found.sort(key=lambda pair: pair[0])
        return found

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

    def _open_new_segment(self, seq: int, *, write_hard_state: bool) -> None:
        """Close the previous active segment and open a fresh numbered segment file."""
        if self._file is not None:
            self._file.close()
            self._file = None

        seg_path = self._dir / _segment_filename(seq)
        f = seg_path.open("ab")
        size = 0
        if write_hard_state:
            # Seed every newly rolled segment with the latest (current_term, voted_for) so
            # deleting older segments during compaction can never lose HardState.
            hs_frame = _encode_record(self._cached_hard_state, None, ())
            f.write(hs_frame)
            f.flush()
            if self._fsync:
                os.fsync(f.fileno())
            size = len(hs_frame)
        if self._fsync:
            _fsync_dir(self._dir)

        self._file = f
        self._active_seq = seq
        self._active_size = size
        self._segment_max_index[seq] = 0

    def _load_sync(self) -> PersistedState:
        self._dir.mkdir(parents=True, exist_ok=True)
        segments = self._discover_segments()
        if not segments:
            seg_path = self._dir / _segment_filename(1)
            with seg_path.open("ab"):
                pass
            if self._fsync:
                _fsync_dir(self._dir)
            segments = [(1, seg_path)]

        snapshot: Snapshot | None = None
        if self._snap_path.exists():
            snapshot = _decode_snapshot(self._snap_path.read_bytes())

        hard_state = HardState()
        entries: list[LogEntry] = []
        seg_max_index: dict[int, LogIndex] = {}
        last_pos = len(segments) - 1
        last_valid_size = 0

        for pos, (seq, seg_path) in enumerate(segments):
            is_last_segment = pos == last_pos
            valid_offset = 0
            torn_tail = False
            max_idx_in_seg: LogIndex = 0

            with seg_path.open("rb") as f:
                file_size = os.fstat(f.fileno()).st_size
                while valid_offset < file_size:
                    header = f.read(_HEADER_STRUCT.size)
                    if len(header) < _HEADER_STRUCT.size:
                        if not is_last_segment:
                            raise WalCorruptionError(
                                f"Sealed segment {seg_path.name} is truncated at offset "
                                f"{valid_offset}"
                            )
                        torn_tail = True
                        break
                    payload_len, expected_crc = _HEADER_STRUCT.unpack(header)
                    if valid_offset + _HEADER_STRUCT.size + payload_len > file_size:
                        if not is_last_segment:
                            raise WalCorruptionError(
                                f"Sealed segment {seg_path.name} has truncated payload at offset "
                                f"{valid_offset}"
                            )
                        torn_tail = True
                        break
                    payload = f.read(payload_len)
                    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
                    if actual_crc != expected_crc:
                        raise WalCorruptionError(
                            f"CRC32 mismatch in {seg_path.name} at offset {valid_offset}: "
                            f"expected {expected_crc:#010x}, got {actual_crc:#010x}"
                        )
                    hs, truncate_from, rec_entries = _decode_record(payload)
                    if hs is not None:
                        hard_state = hs
                    if truncate_from is not None:
                        entries = [e for e in entries if e.index < truncate_from]
                    if rec_entries:
                        entries.extend(rec_entries)
                        rec_max = max(e.index for e in rec_entries)
                        if rec_max > max_idx_in_seg:
                            max_idx_in_seg = rec_max
                    valid_offset += _HEADER_STRUCT.size + payload_len

            if torn_tail:
                # Only the active (last) segment can have a half-written record from a crash.
                with seg_path.open("r+b") as f:
                    f.truncate(valid_offset)
                    f.flush()
                    if self._fsync:
                        os.fsync(f.fileno())

            seg_max_index[seq] = max_idx_in_seg
            if is_last_segment:
                last_valid_size = valid_offset

        # If a crash happened right after writing snapshot.dat and before deleting old segments,
        # ignore any entries already covered by the snapshot and keep current_term monotonic.
        if snapshot is not None:
            entries = [e for e in entries if e.index > snapshot.last_included_index]
            if snapshot.last_included_term > hard_state.current_term:
                hard_state = HardState(current_term=snapshot.last_included_term, voted_for=None)

        self._cached_hard_state = hard_state
        self._cached_snapshot = snapshot
        self._segment_max_index = seg_max_index
        self._active_seq = segments[-1][0]
        self._active_size = last_valid_size

        if self._file is not None:
            self._file.close()
        self._file = segments[-1][1].open("ab")

        return PersistedState(
            hard_state=hard_state,
            entries=tuple(entries),
            snapshot=snapshot,
        )

    def _delete_obsolete_segments(self, snapshot_index: LogIndex) -> None:
        """Unlink a contiguous prefix of older sealed segments fully covered by the snapshot."""
        deleted_any = False
        for seq in sorted(self._segment_max_index):
            if seq >= self._active_seq:
                break
            if self._segment_max_index[seq] > snapshot_index:
                # Stop at the first segment containing entries after the snapshot so we never
                # delete a later truncate_from record while an earlier segment still exists.
                break
            seg_path = self._dir / _segment_filename(seq)
            if seg_path.exists():
                seg_path.unlink()
                deleted_any = True
            del self._segment_max_index[seq]
        if deleted_any and self._fsync:
            _fsync_dir(self._dir)

    def _append_frame(
        self,
        hard_state: HardState | None,
        truncate_from: LogIndex | None,
        entries: tuple[LogEntry, ...],
    ) -> None:
        if self._file is None:
            self._open_new_segment(self._active_seq or 1, write_hard_state=False)
        assert self._file is not None

        frame = _encode_record(hard_state, truncate_from, entries)
        # Roll before writing if the current segment already holds data and adding this frame
        # would push it past max_segment_bytes.
        if self._active_size > 0 and (self._active_size + len(frame)) > self._max_segment_bytes:
            self._open_new_segment(self._active_seq + 1, write_hard_state=True)
            assert self._file is not None

        self._file.write(frame)
        self._file.flush()
        if self._fsync:
            os.fsync(self._file.fileno())
        self._active_size += len(frame)
        if entries:
            rec_max = max(e.index for e in entries)
            prev_max = self._segment_max_index.get(self._active_seq, 0)
            if rec_max > prev_max:
                self._segment_max_index[self._active_seq] = rec_max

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
            # Step 1: Atomically save snapshot.dat FIRST so a crash before segment deletion
            # still recovers cleanly on restart.
            self._atomic_write_file(
                self._snap_tmp_path, self._snap_path, _encode_snapshot(snapshot)
            )
            # Step 2: If the active segment itself holds only entries covered by the snapshot
            # (the common case when compacting at last_applied == last_log_index), roll to a
            # fresh segment seeded with HardState so the old active segment can be unlinked too!
            active_max = self._segment_max_index.get(self._active_seq, 0)
            rolled = False
            if self._active_size > 0 and active_max <= snapshot.last_included_index:
                self._open_new_segment(self._active_seq + 1, write_hard_state=True)
                rolled = True
            if rolled:
                if truncate_from is not None or entries:
                    self._append_frame(None, truncate_from, entries)
            elif hard_state is not None or truncate_from is not None or entries:
                self._append_frame(hard_state, truncate_from, entries)
            # Step 3: Unlink obsolete sealed segments in O(1) without rewriting log entries.
            self._delete_obsolete_segments(snapshot.last_included_index)
            return

        self._append_frame(hard_state, truncate_from, entries)

    def _close_sync(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    async def load(self) -> PersistedState:
        if self._closed:
            raise RuntimeError("SegmentedWalStorage is closed")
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
            raise RuntimeError("SegmentedWalStorage is closed")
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
