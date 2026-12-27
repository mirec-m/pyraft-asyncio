"""Segmented append-only WAL storage with fast prefix-segment deletion on compaction.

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
  1. **Active segment must hold HardState before deleting older segments**: when rolling over
     to a fresh segment file, we immediately write the node's current ``(current_term,
     voted_for)`` as the first record and flush it to disk. If a crash truncates that first
     record back to 0 bytes, compaction explicitly seeds ``HardState`` into the active segment
     before unlinking any older sealed segment, so deleting older segments can NEVER regress
     term or lose a vote.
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

import os
from pathlib import Path

from raft.storage._wal_common import (
    DEFAULT_MAX_RECORD_BYTES,
    DEFAULT_MAX_SNAPSHOT_BYTES,
    SEGMENT_RE,
    WAL_FILENAME,
    BaseAsyncWalStorage,
    WalCorruptionError,
    atomic_write_file,
    encode_record,
    encode_snapshot,
    fsync_dir,
    load_snapshot_file,
    reconcile_snapshot_entries,
    scan_wal_file,
    sweep_tmp_files,
)
from raft.types import HardState, LogEntry, LogIndex, PersistedState, Snapshot

__all__ = ["SegmentedWalStorage"]


def _segment_filename(seq: int) -> str:
    return f"wal-{seq:08d}.seg"


class SegmentedWalStorage(BaseAsyncWalStorage):
    """Rolling segmented CRC32 WAL with snapshot compaction on a single background thread.

    Callers should call ``await storage.load()`` before ``persist()`` on an existing directory
    and ``await storage.close()`` (or ``async with SegmentedWalStorage(...)``) to release
    resources.
    """

    def __init__(
        self,
        directory: Path | str,
        *,
        max_segment_bytes: int = 4 * 1024 * 1024,
        fsync: bool = True,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    ) -> None:
        if max_segment_bytes <= 0:
            raise ValueError("max_segment_bytes must be > 0")
        super().__init__(
            directory,
            fsync=fsync,
            thread_name_prefix="raft-segwal",
            max_record_bytes=max_record_bytes,
            max_snapshot_bytes=max_snapshot_bytes,
        )
        self._max_segment_bytes = max_segment_bytes
        self._active_seq: int = 0
        self._active_size: int = 0
        self._active_has_hard_state: bool = False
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
            match = SEGMENT_RE.match(entry.name)
            if match is not None and entry.is_file():
                found.append((int(match.group(1)), entry))
        found.sort(key=lambda pair: pair[0])
        return found

    def _check_format_collision(self) -> None:
        """Fail loudly if the directory already holds a single-file ``FileWalStorage`` WAL."""
        wal_path = self._dir / WAL_FILENAME
        if wal_path.exists():
            raise WalCorruptionError(
                f"Storage format mismatch in {self._dir}: found FileWalStorage file "
                f"{WAL_FILENAME!r} while opening SegmentedWalStorage"
            )

    def _open_new_segment(
        self,
        seq: int,
        *,
        hard_state_seed: HardState | None,
    ) -> None:
        """Close the previous active segment and open a fresh numbered segment file."""
        if self._file is not None:
            self._file.close()
            self._file = None

        seg_path = self._dir / _segment_filename(seq)
        f = seg_path.open("ab")
        try:
            size = 0
            if hard_state_seed is not None:
                # Seed every newly rolled segment with the latest (current_term, voted_for) so
                # deleting older segments during compaction can never lose HardState.
                hs_frame = encode_record(hard_state_seed, None, ())
                f.write(hs_frame)
                f.flush()
                if self._fsync:
                    os.fsync(f.fileno())
                size = len(hs_frame)
            if self._fsync:
                fsync_dir(self._dir)
        except BaseException:
            f.close()
            raise

        self._file = f
        self._active_seq = seq
        self._active_size = size
        self._active_has_hard_state = hard_state_seed is not None
        self._segment_max_index[seq] = 0

    def _load_sync(self) -> PersistedState:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._check_format_collision()
        sweep_tmp_files(self._dir)

        segments = self._discover_segments()
        if not segments:
            seg_path = self._dir / _segment_filename(1)
            with seg_path.open("ab"):
                pass
            if self._fsync:
                fsync_dir(self._dir)
            segments = [(1, seg_path)]

        snapshot: Snapshot | None = None
        if self._snap_path.exists():
            snapshot = load_snapshot_file(
                self._snap_path,
                max_snapshot_bytes=self._max_snapshot_bytes,
            )

        hard_state = HardState()
        entries: list[LogEntry] = []
        seg_max_index: dict[int, LogIndex] = {}
        last_pos = len(segments) - 1
        last_valid_size = 0
        last_has_hard_state = False

        for pos, (seq, seg_path) in enumerate(segments):
            is_last_segment = pos == last_pos
            records, valid_offset, seg_has_hs = scan_wal_file(
                seg_path,
                allow_torn_tail=is_last_segment,
                max_record_bytes=self._max_record_bytes,
                fsync=self._fsync,
            )
            max_idx_in_seg: LogIndex = 0
            for hs, truncate_from, rec_entries in records:
                if hs is not None:
                    hard_state = hs
                if truncate_from is not None:
                    entries = [e for e in entries if e.index < truncate_from]
                if rec_entries:
                    entries.extend(rec_entries)
                    rec_max = max(e.index for e in rec_entries)
                    if rec_max > max_idx_in_seg:
                        max_idx_in_seg = rec_max

            seg_max_index[seq] = max_idx_in_seg
            if is_last_segment:
                last_valid_size = valid_offset
                last_has_hard_state = seg_has_hs

        entries, hard_state = reconcile_snapshot_entries(snapshot, entries, hard_state)

        self._cached_hard_state = hard_state
        self._cached_snapshot = snapshot
        self._segment_max_index = seg_max_index
        self._active_seq = segments[-1][0]
        self._active_size = last_valid_size
        self._active_has_hard_state = last_has_hard_state
        self._loaded = True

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
            fsync_dir(self._dir)

    def _append_frame(
        self,
        hard_state: HardState | None,
        truncate_from: LogIndex | None,
        entries: tuple[LogEntry, ...],
        *,
        effective_hard_state: HardState,
    ) -> None:
        if self._file is None:
            self._open_new_segment(self._active_seq or 1, hard_state_seed=None)
        if self._file is None:
            raise RuntimeError("SegmentedWalStorage failed to open active segment")

        frame_bytes = encode_record(hard_state, truncate_from, entries)
        # Roll before writing if the current segment already holds data and adding this frame
        # would push it past max_segment_bytes.
        if (
            self._active_size > 0
            and (self._active_size + len(frame_bytes)) > self._max_segment_bytes
        ):
            self._open_new_segment(self._active_seq + 1, hard_state_seed=effective_hard_state)
            if self._file is None:
                raise RuntimeError("SegmentedWalStorage failed to open rolled segment")

        self._file.write(frame_bytes)
        self._file.flush()
        if self._fsync:
            os.fsync(self._file.fileno())
        self._active_size += len(frame_bytes)
        if hard_state is not None:
            self._active_has_hard_state = True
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
        if not self._loaded:
            self._check_format_collision()
            if self._discover_segments() or self._snap_path.exists():
                raise RuntimeError(
                    "SegmentedWalStorage.load() must be called before persist() on an "
                    "existing directory"
                )

        next_hs = hard_state if hard_state is not None else self._cached_hard_state
        next_snap = snapshot if snapshot is not None else self._cached_snapshot

        if snapshot is not None:
            # Step 1: Atomically save snapshot.dat FIRST so a crash before segment deletion
            # still recovers cleanly on restart.
            atomic_write_file(
                self._dir,
                self._snap_tmp_path,
                self._snap_path,
                encode_snapshot(snapshot),
                fsync=self._fsync,
            )
            # Step 2: Guarantee the surviving active segment holds a durable HardState record
            # before deleting any older sealed segments (even if a crash truncated a fresh
            # active segment to 0 bytes). If the active segment itself holds only entries
            # covered by the snapshot, roll to a fresh seeded segment so it can be unlinked too.
            active_max = self._segment_max_index.get(self._active_seq, 0)
            rolled = False
            if self._active_size > 0 and active_max <= snapshot.last_included_index:
                self._open_new_segment(self._active_seq + 1, hard_state_seed=next_hs)
                rolled = True
            if rolled:
                if truncate_from is not None or entries:
                    self._append_frame(
                        None,
                        truncate_from,
                        entries,
                        effective_hard_state=next_hs,
                    )
            else:
                hs_to_write = (
                    hard_state
                    if hard_state is not None
                    else (None if self._active_has_hard_state else next_hs)
                )
                if hs_to_write is not None or truncate_from is not None or entries:
                    self._append_frame(
                        hs_to_write,
                        truncate_from,
                        entries,
                        effective_hard_state=next_hs,
                    )
            # Step 3: Unlink obsolete sealed segments without rewriting remaining log entries.
            self._delete_obsolete_segments(snapshot.last_included_index)
            self._cached_hard_state = next_hs
            self._cached_snapshot = next_snap
            self._loaded = True
            return

        self._append_frame(
            hard_state,
            truncate_from,
            entries,
            effective_hard_state=next_hs,
        )
        self._cached_hard_state = next_hs
        self._cached_snapshot = next_snap
        self._loaded = True
