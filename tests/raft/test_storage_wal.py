"""Durability, torn-tail recovery, CRC corruption, and concurrency tests for FileWalStorage."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from raft.storage import FileWalStorage, InMemoryStorage, WalCorruptionError
from raft.types import EntryKind, HardState, LogEntry, PersistedState


def _cmd(index: int, term: int, data: bytes) -> LogEntry:
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=data)


async def test_wal_atomic_persist_truncate_and_reopen(tmp_path: Path) -> None:
    wal = FileWalStorage(tmp_path, fsync=True)
    try:
        state0 = await wal.load()
        assert state0 == PersistedState(HardState(0, None), ())

        await wal.persist(
            hard_state=HardState(current_term=1, voted_for="n1"),
            entries=(_cmd(1, 1, b"a"), _cmd(2, 1, b"b"), _cmd(3, 1, b"c")),
        )
        # Atomic truncation + replacement + term bump
        await wal.persist(
            hard_state=HardState(current_term=2, voted_for="n2"),
            truncate_from=2,
            entries=(_cmd(2, 2, b"x"),),
        )
        # Empty persist is a safe no-op
        await wal.persist()
    finally:
        await wal.close()

    wal2 = FileWalStorage(tmp_path, fsync=True)
    try:
        loaded = await wal2.load()
        assert loaded.hard_state == HardState(current_term=2, voted_for="n2")
        assert loaded.entries == (_cmd(1, 1, b"a"), _cmd(2, 2, b"x"))
    finally:
        await wal2.close()


async def test_wal_recovers_from_torn_tail_header_and_payload(tmp_path: Path) -> None:
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    await wal.persist(
        hard_state=HardState(current_term=3, voted_for="n1"), entries=(_cmd(1, 3, b"ok"),)
    )
    await wal.close()

    wal_path = tmp_path / "raft.wal"
    original_bytes = wal_path.read_bytes()

    # Case 1: partial header (3 bytes) at EOF
    wal_path.write_bytes(original_bytes + b"\x00\x01\x02")
    wal2 = FileWalStorage(tmp_path, fsync=True)
    loaded = await wal2.load()
    assert loaded.hard_state == HardState(current_term=3, voted_for="n1")
    assert loaded.entries == (_cmd(1, 3, b"ok"),)
    await wal2.close()
    assert wal_path.read_bytes() == original_bytes

    # Case 2: complete header claiming 100 bytes, only 10 bytes present
    wal_path.write_bytes(
        original_bytes + (100).to_bytes(4, "big") + b"\xde\xad\xbe\xef" + b"0" * 10
    )
    wal3 = FileWalStorage(tmp_path, fsync=True)
    loaded3 = await wal3.load()
    assert loaded3.entries == (_cmd(1, 3, b"ok"),)
    await wal3.close()
    assert wal_path.read_bytes() == original_bytes


async def test_wal_detects_crc32_corruption(tmp_path: Path) -> None:
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    await wal.persist(entries=(_cmd(1, 1, b"important"),))
    await wal.close()

    wal_path = tmp_path / "raft.wal"
    data = bytearray(wal_path.read_bytes())
    data[-2] ^= 0xFF  # Flip bits inside payload
    wal_path.write_bytes(bytes(data))

    wal2 = FileWalStorage(tmp_path, fsync=True)
    try:
        with pytest.raises(WalCorruptionError, match="CRC32 mismatch"):
            await wal2.load()
    finally:
        await wal2.close()


async def test_wal_concurrent_persists_preserve_fifo_order(tmp_path: Path) -> None:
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
    mem = InMemoryStorage()
    assert await mem.load() == PersistedState(HardState(), ())
    await mem.persist(hard_state=HardState(1, "n1"), entries=(_cmd(1, 1, b"a"), _cmd(2, 1, b"b")))
    await mem.persist(truncate_from=2, entries=(_cmd(2, 2, b"c"),))
    loaded = await mem.load()
    assert loaded == PersistedState(HardState(1, "n1"), (_cmd(1, 1, b"a"), _cmd(2, 2, b"c")))
