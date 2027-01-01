"""Durability, torn-tail recovery, CRC corruption, and concurrency tests for FileWalStorage.

A Raft server must durably store `current_term`, `voted_for` (together called
`HardState`), and its replicated log before replying to RPCs. `FileWalStorage`
appends framed records `[4-byte length][4-byte CRC32][JSON payload]` to
`raft.wal` and calls `fsync()` when enabled.

This suite verifies the four essential storage guarantees:
1. Atomic multi-field persists (hard state + truncation + appends) survive restart.
2. Power loss mid-write (torn header or torn payload at EOF) truncates cleanly.
3. Silent disk corruption (bit flips in a complete frame) raises `WalCorruptionError`.
4. Concurrent async callers are serialized cleanly in FIFO order.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from pyraft_asyncio.storage import FileWalStorage, InMemoryStorage, WalCorruptionError
from pyraft_asyncio.types import EntryKind, HardState, LogEntry, PersistedState


def _cmd(index: int, term: int, data: bytes) -> LogEntry:
    """Create a client COMMAND log entry for WAL persistence tests."""
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=data)


async def test_wal_atomic_persist_truncate_and_reopen(tmp_path: Path) -> None:
    """Verify atomic hard-state + log truncation + append persists cleanly across reopen.

    Why this matters:
    When a follower resolves a log conflict from a new leader, it must truncate
    conflicting suffix entries, append the leader's replacement entries, and
    update its term in one atomic WAL frame. If those steps were written in
    separate frames and crashed halfway, replay could leave mismatched entries.
    """
    wal = FileWalStorage(tmp_path, fsync=True)
    try:
        # Fresh directory loads default empty Raft state.
        state0 = await wal.load()
        assert state0 == PersistedState(HardState(0, None), ())

        # Persist initial term 1 hard state and three entries (indices 1, 2, 3).
        await wal.persist(
            hard_state=HardState(current_term=1, voted_for="n1"),
            entries=(_cmd(1, 1, b"a"), _cmd(2, 1, b"b"), _cmd(3, 1, b"c")),
        )
        # Simulate conflict resolution: drop entries >= 2, append term-2 entry 2, and bump term.
        await wal.persist(
            hard_state=HardState(current_term=2, voted_for="n2"),
            truncate_from=2,
            entries=(_cmd(2, 2, b"x"),),
        )
        # Empty persist is a safe no-op (writes nothing to disk).
        await wal.persist()
    finally:
        await wal.close()

    # Reopen from scratch (simulating process restart) and confirm replay matches.
    wal2 = FileWalStorage(tmp_path, fsync=True)
    try:
        loaded = await wal2.load()
        assert loaded.hard_state == HardState(current_term=2, voted_for="n2")
        assert loaded.entries == (_cmd(1, 1, b"a"), _cmd(2, 2, b"x"))
    finally:
        await wal2.close()


async def test_wal_recovers_from_torn_tail_header_and_payload(tmp_path: Path) -> None:
    """Verify power loss mid-write at EOF trims the incomplete frame without data loss.

    Why this matters:
    If the OS or power fails while appending a new WAL record, the file tail
    can end with a partial 8-byte header or a header whose payload was only
    partly flushed. Because Raft never acknowledges an RPC until `persist()`
    returns, discarding an incomplete EOF tail is completely safe and prevents
    a node from failing to boot after a crash.
    """
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    await wal.persist(
        hard_state=HardState(current_term=3, voted_for="n1"), entries=(_cmd(1, 3, b"ok"),)
    )
    await wal.close()

    wal_path = tmp_path / "raft.wal"
    original_bytes = wal_path.read_bytes()

    # Case 1: Torn header (only 3 of 8 header bytes written before power loss).
    wal_path.write_bytes(original_bytes + b"\x00\x01\x02")
    wal2 = FileWalStorage(tmp_path, fsync=True)
    loaded = await wal2.load()
    assert loaded.hard_state == HardState(current_term=3, voted_for="n1")
    assert loaded.entries == (_cmd(1, 3, b"ok"),)
    await wal2.close()
    # Recovery must also physically truncate the torn bytes off the file tail.
    assert wal_path.read_bytes() == original_bytes

    # Case 2: Complete header claiming a 100-byte payload, but only 10 bytes made it to disk.
    wal_path.write_bytes(
        original_bytes + (100).to_bytes(4, "big") + b"\xde\xad\xbe\xef" + b"0" * 10
    )
    wal3 = FileWalStorage(tmp_path, fsync=True)
    loaded3 = await wal3.load()
    assert loaded3.entries == (_cmd(1, 3, b"ok"),)
    await wal3.close()
    assert wal_path.read_bytes() == original_bytes


async def test_wal_detects_crc32_corruption(tmp_path: Path) -> None:
    """Verify bit-rot inside a complete WAL frame raises WalCorruptionError.

    Why this matters:
    Unlike a truncated EOF tail (an expected power-loss artifact), a complete
    frame with a bad CRC32 means disk corruption damaged already-acknowledged
    Raft state. Silently skipping it could lose a vote or committed command, so
    startup must fail loudly.
    """
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    await wal.persist(entries=(_cmd(1, 1, b"important"),))
    await wal.close()

    wal_path = tmp_path / "raft.wal"
    data = bytearray(wal_path.read_bytes())
    data[-2] ^= 0xFF  # Flip bits inside the committed payload.
    wal_path.write_bytes(bytes(data))

    wal2 = FileWalStorage(tmp_path, fsync=True)
    try:
        with pytest.raises(WalCorruptionError, match="CRC32 mismatch"):
            await wal2.load()
    finally:
        await wal2.close()


async def test_wal_concurrent_persists_preserve_fifo_order(tmp_path: Path) -> None:
    """Verify concurrent persist() coroutines serialize cleanly in FIFO order.

    Why this matters:
    `FileWalStorage` runs blocking file I/O in a thread pool behind an async
    lock. If callers raced without locking, frame writes could interleave bytes
    or land out of index order on disk.
    """
    wal = FileWalStorage(tmp_path, fsync=False)
    await wal.load()
    await asyncio.gather(
        *(wal.persist(entries=(_cmd(i, 1, f"v{i}".encode()),)) for i in range(1, 21))
    )
    await wal.close()

    wal2 = FileWalStorage(tmp_path, fsync=False)
    loaded = await wal2.load()
    await wal2.close()
    assert [e.index for e in loaded.entries] == list(range(1, 21))


async def test_in_memory_storage_atomic_persist() -> None:
    """Verify InMemoryStorage implements the same atomic truncate+append semantics as disk WAL.

    Why this matters:
    Unit tests and fast simulations use `InMemoryStorage` as a drop-in
    replacement for `FileWalStorage`, so both backends must follow identical
    load/truncate/append rules.
    """
    mem = InMemoryStorage()
    assert await mem.load() == PersistedState(HardState(), ())
    await mem.persist(hard_state=HardState(1, "n1"), entries=(_cmd(1, 1, b"a"), _cmd(2, 1, b"b")))
    await mem.persist(truncate_from=2, entries=(_cmd(2, 2, b"c"),))
    loaded = await mem.load()
    assert loaded == PersistedState(HardState(1, "n1"), (_cmd(1, 1, b"a"), _cmd(2, 2, b"c")))
