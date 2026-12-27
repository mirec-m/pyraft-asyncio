"""Durability, rolling, compaction, truncation, and crash-recovery tests for SegmentedWalStorage."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kv_app import KVClient, KVNode, KVStateMachine
from raft import (
    AsyncioTcpTransport,
    EntryKind,
    HardState,
    LogEntry,
    NodeId,
    PersistedState,
    RaftConfig,
    RaftNode,
    SegmentedWalStorage,
    Snapshot,
    WalCorruptionError,
)
from raft.storage.wal import _encode_snapshot


def _cmd(index: int, term: int, payload: bytes) -> LogEntry:
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=payload)


async def test_segmented_wal_validation_and_closed_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_segment_bytes"):
        SegmentedWalStorage(tmp_path, max_segment_bytes=0)

    wal = SegmentedWalStorage(tmp_path, max_segment_bytes=256, fsync=False)
    await wal.load()
    await wal.close()
    await wal.close()  # Idempotent close.
    with pytest.raises(RuntimeError, match="closed"):
        await wal.load()
    with pytest.raises(RuntimeError, match="closed"):
        await wal.persist(hard_state=HardState(1, "n1"))


async def test_segmented_wal_rolls_segments_and_preserves_hard_state_after_compaction(
    tmp_path: Path,
) -> None:
    """HardState written in segment 1 must survive after segments 1..k are unlinked."""
    wal = SegmentedWalStorage(tmp_path, max_segment_bytes=256, fsync=True)
    try:
        assert await wal.load() == PersistedState(HardState(0, None), ())
        await wal.persist(
            hard_state=HardState(current_term=7, voted_for="n2"),
            entries=(_cmd(1, 7, b"a" * 80),),
        )
        # Write 14 more entries (no HardState change) -> forces multiple segment rolls.
        for i in range(2, 16):
            await wal.persist(entries=(_cmd(i, 7, f"v-{i}-".encode() + b"x" * 80),))
        await wal.persist()  # Empty persist is a safe no-op.

        segs_before = wal.segment_files()
        assert len(segs_before) >= 4

        # Compact up to index 10 (leaving tail entries 11..15 in the later segment(s)).
        snap_mid = Snapshot(
            last_included_index=10,
            last_included_term=7,
            data=b"snap-10",
            voters=("n1", "n2", "n3"),
        )
        await wal.persist(snapshot=snap_mid)
        segs_after_mid = wal.segment_files()
        assert len(segs_after_mid) < len(segs_before)

        # Compact all the way to the tip (index 15) -> rolls fresh segment and unlinks all old ones.
        snap_tip = Snapshot(
            last_included_index=15,
            last_included_term=7,
            data=b"snap-15",
            voters=("n1", "n2", "n3"),
        )
        await wal.persist(snapshot=snap_tip)
        segs_after_tip = wal.segment_files()
        assert len(segs_after_tip) == 1
    finally:
        await wal.close()

    # Reopen from disk: HardState(7, "n2") MUST still be intact even though segment 1 is gone!
    wal2 = SegmentedWalStorage(tmp_path, max_segment_bytes=256, fsync=True)
    try:
        loaded = await wal2.load()
        assert loaded.hard_state == HardState(current_term=7, voted_for="n2")
        assert loaded.snapshot == snap_tip
        assert loaded.entries == ()
    finally:
        await wal2.close()


async def test_segmented_wal_contiguous_prefix_deletion_protects_cross_segment_truncation(
    tmp_path: Path,
) -> None:
    """Never delete a later segment containing truncate_from while an older segment stays."""
    wal = SegmentedWalStorage(tmp_path, max_segment_bytes=200, fsync=False)
    try:
        await wal.load()
        # Segment 1 gets entries 1..5 (max_index = 5).
        await wal.persist(
            hard_state=HardState(1, "n1"),
            entries=tuple(_cmd(i, 1, b"old-" + b"a" * 30) for i in range(1, 6)),
        )
        # Force roll into Segment 2 with truncate_from=3 + replacement entry 3 (max_index = 3).
        await wal.persist(
            hard_state=HardState(2, "n2"),
            truncate_from=3,
            entries=(_cmd(3, 2, b"new-" + b"b" * 30),),
        )
        assert len(wal.segment_files()) == 2

        # Snapshot at index 3: Segment 1 has max_index=5 > 3, so Segment 1 CANNOT be deleted,
        # and therefore Segment 2 (holding truncate_from=3) must NOT be deleted either!
        snap3 = Snapshot(last_included_index=3, last_included_term=2, data=b"s3")
        await wal.persist(snapshot=snap3)
    finally:
        await wal.close()

    # Reopen: old entries 4 and 5 from Segment 1 MUST NOT resurrect!
    wal2 = SegmentedWalStorage(tmp_path, max_segment_bytes=200, fsync=False)
    try:
        loaded = await wal2.load()
        assert loaded.hard_state == HardState(2, "n2")
        assert loaded.snapshot == snap3
        assert loaded.entries == ()

        # Now append 4, 5 in term 2 and snapshot at 5 -> all older segments become deletable.
        await wal2.persist(entries=(_cmd(4, 2, b"c" * 30), _cmd(5, 2, b"d" * 30)))
        snap5 = Snapshot(last_included_index=5, last_included_term=2, data=b"s5")
        await wal2.persist(snapshot=snap5)
        assert len(wal2.segment_files()) == 1
    finally:
        await wal2.close()


async def test_segmented_wal_active_torn_tail_vs_sealed_corruption(tmp_path: Path) -> None:
    """Active segment trims torn EOF tail; sealed truncation or CRC bit-flip raises."""
    wal = SegmentedWalStorage(tmp_path, max_segment_bytes=180, fsync=False)
    await wal.load()
    await wal.persist(hard_state=HardState(2, "n1"), entries=(_cmd(1, 2, b"x" * 100),))
    await wal.persist(entries=(_cmd(2, 2, b"y" * 100),))
    segs = wal.segment_files()
    assert len(segs) == 2
    await wal.close()

    # 1. Torn header + torn payload on the ACTIVE (last) segment recover cleanly.
    active_seg = segs[-1]
    clean_active = active_seg.read_bytes()
    active_seg.write_bytes(clean_active + b"\x00\x01")
    w_rec1 = SegmentedWalStorage(tmp_path, max_segment_bytes=180, fsync=False)
    loaded1 = await w_rec1.load()
    await w_rec1.close()
    assert [e.index for e in loaded1.entries] == [1, 2]
    assert active_seg.read_bytes() == clean_active

    active_seg.write_bytes(clean_active + (500).to_bytes(4, "big") + b"\xaa\xbb\xcc\xdd" + b"1234")
    w_rec2 = SegmentedWalStorage(tmp_path, max_segment_bytes=180, fsync=False)
    loaded2 = await w_rec2.load()
    await w_rec2.close()
    assert [e.index for e in loaded2.entries] == [1, 2]

    # 2. Bit-flip CRC corruption in active segment raises WalCorruptionError.
    bad_active = bytearray(clean_active)
    bad_active[-2] ^= 0xFF
    active_seg.write_bytes(bytes(bad_active))
    w_crc = SegmentedWalStorage(tmp_path, max_segment_bytes=180, fsync=False)
    try:
        with pytest.raises(WalCorruptionError, match="CRC32 mismatch"):
            await w_crc.load()
    finally:
        await w_crc.close()
    active_seg.write_bytes(clean_active)

    # 3. Truncation in a SEALED (older) segment raises WalCorruptionError (never silently trimmed).
    sealed_seg = segs[0]
    sealed_seg.write_bytes(sealed_seg.read_bytes() + b"\x00\x01")
    w_sealed = SegmentedWalStorage(tmp_path, max_segment_bytes=180, fsync=False)
    try:
        with pytest.raises(WalCorruptionError, match="Sealed segment"):
            await w_sealed.load()
    finally:
        await w_sealed.close()


async def test_segmented_wal_mid_compaction_crash_recovery(tmp_path: Path) -> None:
    """Mid-compaction crash recovery keeps matching suffixes and discards conflicting suffixes."""
    # Case 1: Matching suffix (entry 2 has term 3 == snapshot term 3) -> entry 3 is preserved.
    match_dir = tmp_path / "matching"
    wal = SegmentedWalStorage(match_dir, max_segment_bytes=200, fsync=False)
    await wal.load()
    await wal.persist(
        hard_state=HardState(3, "n1"),
        entries=(_cmd(1, 1, b"a" * 60), _cmd(2, 3, b"b" * 60), _cmd(3, 3, b"c" * 60)),
    )
    await wal.close()

    snap = Snapshot(last_included_index=2, last_included_term=3, data=b"snap-2")
    (match_dir / "snapshot.dat").write_bytes(_encode_snapshot(snap))

    wal2 = SegmentedWalStorage(match_dir, max_segment_bytes=200, fsync=False)
    try:
        loaded = await wal2.load()
        assert loaded.snapshot == snap
        assert loaded.hard_state == HardState(current_term=3, voted_for="n1")
        assert [e.index for e in loaded.entries] == [3]
    finally:
        await wal2.close()

    # Case 2: Conflicting suffix (Figure 13 #7 crash: entry 2 had term 1 != snapshot term 3)
    # -> conflicting entry 3 MUST be discarded so last_log_term never regresses.
    conflict_dir = tmp_path / "conflict"
    wal_c = SegmentedWalStorage(conflict_dir, max_segment_bytes=200, fsync=False)
    await wal_c.load()
    await wal_c.persist(
        hard_state=HardState(1, "n1"),
        entries=(_cmd(1, 1, b"a" * 60), _cmd(2, 1, b"b" * 60), _cmd(3, 1, b"c" * 60)),
    )
    await wal_c.close()

    (conflict_dir / "snapshot.dat").write_bytes(_encode_snapshot(snap))

    wal_c2 = SegmentedWalStorage(conflict_dir, max_segment_bytes=200, fsync=False)
    try:
        loaded_c = await wal_c2.load()
        assert loaded_c.snapshot == snap
        assert loaded_c.hard_state == HardState(current_term=3, voted_for=None)
        assert loaded_c.entries == ()
    finally:
        await wal_c2.close()


async def test_segmented_wal_preserves_hard_state_after_torn_roll_and_compaction(
    tmp_path: Path,
) -> None:
    """If a crash truncates a fresh active segment to 0 bytes, compaction still keeps HardState."""
    wal = SegmentedWalStorage(tmp_path, max_segment_bytes=256, fsync=False)
    await wal.load()
    await wal.persist(
        hard_state=HardState(current_term=5, voted_for="n1"),
        entries=(_cmd(1, 3, b"a" * 40), _cmd(2, 3, b"b" * 40)),
    )
    await wal.close()

    # Simulate a crash mid-roll: wal-00000002.seg exists with a 3-byte torn header.
    (tmp_path / "wal-00000002.seg").write_bytes(b"\x00\x00\x01")

    wal2 = SegmentedWalStorage(tmp_path, max_segment_bytes=256, fsync=False)
    try:
        loaded = await wal2.load()
        assert loaded.hard_state == HardState(current_term=5, voted_for="n1")
        # Compact with hard_state=None -> must seed HardState before unlinking wal-00000001.seg.
        snap = Snapshot(last_included_index=2, last_included_term=3, data=b"s2")
        await wal2.persist(snapshot=snap)
        assert len(wal2.segment_files()) == 1
    finally:
        await wal2.close()

    wal3 = SegmentedWalStorage(tmp_path, max_segment_bytes=256, fsync=False)
    try:
        reloaded = await wal3.load()
        assert reloaded.hard_state == HardState(current_term=5, voted_for="n1")
        assert reloaded.snapshot == snap
        assert reloaded.entries == ()
    finally:
        await wal3.close()


async def test_segmented_wal_e2e_raft_kv_cluster_compaction_and_restart(tmp_path: Path) -> None:
    """3-node live Raft + KV cluster backed by SegmentedWalStorage handles compaction & restart."""
    node_ids: tuple[NodeId, ...] = ("n1", "n2", "n3")
    cfg = RaftConfig(
        heartbeat_interval_ms=30,
        election_timeout_min_ms=100,
        election_timeout_max_ms=200,
        snapshot_threshold_entries=10,
    )
    transports = {nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}) for nid in node_ids}
    storages = {
        nid: SegmentedWalStorage(tmp_path / nid, max_segment_bytes=512, fsync=False)
        for nid in node_ids
    }
    sms = {nid: KVStateMachine() for nid in node_ids}
    raft_nodes: dict[NodeId, RaftNode] = {}
    kv_nodes: dict[NodeId, KVNode] = {}

    for t in transports.values():
        await t.start()
    try:
        for nid, t in transports.items():
            for peer_id, peer_t in transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for nid in node_ids:
            peers = [p for p in node_ids if p != nid]
            rn = RaftNode(nid, peers, sms[nid], storages[nid], transports[nid], config=cfg)
            await rn.start()
            raft_nodes[nid] = rn
            kv_nodes[nid] = KVNode(nid, rn, sms[nid])

        client = KVClient(kv_nodes, max_retries=25, retry_delay=0.05, request_timeout=2.0)
        for i in range(25):
            await client.put(f"k-{i}", f"val-{i}-".encode() + b"z" * 60)

        # Wait until leader has auto-compacted past index 20 (avoid fixed sleep).
        deadline = asyncio.get_running_loop().time() + 3.0
        leader_id: NodeId | None = None
        while asyncio.get_running_loop().time() < deadline:
            leaders = [nid for nid, rn in raft_nodes.items() if rn.is_leader]
            if len(leaders) == 1 and raft_nodes[leaders[0]].status().snapshot_index >= 20:
                leader_id = leaders[0]
                break
            await asyncio.sleep(0.01)
        assert leader_id is not None
        assert raft_nodes[leader_id].status().snapshot_index >= 20
        # Auto-compaction must have unlinked obsolete sealed segments (wal-00000001..20 gone).
        segs_after_auto = storages[leader_id].segment_files()
        assert segs_after_auto[0].name > "wal-00000015.seg"
        assert len(segs_after_auto) <= 8

        # Compacting the remaining tail leaves exactly 1 active segment on disk.
        await raft_nodes[leader_id].compact_log()
        assert len(storages[leader_id].segment_files()) == 1

        # Stop and restart the leader from its SegmentedWalStorage directory -> state preserved!
        await raft_nodes[leader_id].stop()
        await transports[leader_id].stop()
        await storages[leader_id].close()

        t_new = AsyncioTcpTransport(leader_id, "127.0.0.1", 0, {})
        await t_new.start()
        transports[leader_id] = t_new
        for nid, t in transports.items():
            if nid != leader_id:
                t.update_peer_addr(leader_id, ("127.0.0.1", t_new.bound_port))
                t_new.update_peer_addr(nid, ("127.0.0.1", t.bound_port))

        s_new = SegmentedWalStorage(tmp_path / leader_id, max_segment_bytes=512, fsync=False)
        sm_new = KVStateMachine()
        rn_new = RaftNode(
            leader_id,
            [p for p in node_ids if p != leader_id],
            sm_new,
            s_new,
            t_new,
            config=cfg,
        )
        await rn_new.start()
        storages[leader_id] = s_new
        sms[leader_id] = sm_new
        raft_nodes[leader_id] = rn_new
        kv_nodes[leader_id] = KVNode(leader_id, rn_new, sm_new)

        client2 = KVClient(kv_nodes, max_retries=30, retry_delay=0.05, request_timeout=2.0)
        v24 = await client2.get("k-24")
        assert v24 is not None and v24.value.startswith(b"val-24-")
        assert sm_new.get_local("k-0") is not None
    finally:
        for rn in raft_nodes.values():
            await rn.stop()
        for t in transports.values():
            await t.stop()
        for s in storages.values():
            await s.close()
