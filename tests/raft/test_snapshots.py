"""Phase 4A tests: Log Compaction & Snapshotting (Raft §7 / Figure 13).

Tests bounded-log snapshotting across every layer of the stack:
1. `KVStateMachine` snapshot serialization (data, version counters, and deduplication sessions).
2. `FileWalStorage` atomic disk compaction, mid-compaction crash recovery, and CRC32 checks.
3. `InstallSnapshot` RPC binary encoding/decoding.
4. `RaftCore` local compaction, lagging-follower catch-up, and all Figure 13 edge cases.
5. Full asyncio TCP + WAL auto-compaction and on-disk conflicting-suffix truncation.
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kv_app import (
    CasCommand,
    CasResult,
    CodecError,
    KVClient,
    KVNode,
    KVStateMachine,
    PutCommand,
    VersionedValue,
    decode_result,
    encode_command,
)
from pyraft_asyncio import (
    AsyncioTcpTransport,
    FileWalStorage,
    HardState,
    InstallSnapshotEffect,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LogEntry,
    NodeId,
    PersistedState,
    PersistEffect,
    RaftConfig,
    RaftCore,
    Role,
    RpcReceivedEvent,
    SendRpcEffect,
    Snapshot,
    TakeSnapshotEvent,
    WalCorruptionError,
)
from pyraft_asyncio.transport import decode_rpc, encode_rpc
from pyraft_asyncio.types import AppendEntriesRequest, AppendEntriesResponse, EntryKind
from tests.harness.des import NetworkConfig, SimulatedCluster


def _cmd(index: int, term: int, payload: bytes) -> LogEntry:
    """Create a COMMAND LogEntry for snapshot and WAL compaction tests."""
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=payload)


# --- 1. KVStateMachine Snapshot & Restore ---


def test_kv_state_machine_snapshot_preserves_store_versions_and_sessions() -> None:
    """Ensure KV snapshots preserve key values, monotonic version numbers, and client sessions.

    Why it matters: If a snapshot omitted client deduplication sessions, a retried CAS after a
    snapshot restore would execute twice and corrupt the key. If `next_version` reset to 1,
    optimistic compare-and-swap (CAS) version guards would break.
    """
    sm1 = KVStateMachine()
    sm1.apply(1, encode_command(PutCommand("a", b"v1", "c1", 1)))
    cas_cmd = encode_command(CasCommand("a", 1, b"v2", "c2", 1))
    r_cas = decode_result(sm1.apply(2, cas_cmd))
    assert r_cas == CasResult(swapped=True, current=VersionedValue(b"v2", 2))
    sm1.apply(3, encode_command(PutCommand("a", b"v3", "c1", 2)))

    snap_bytes = sm1.snapshot()

    sm2 = KVStateMachine()
    sm2.restore(3, snap_bytes)
    assert sm2.last_applied == 3
    assert sm2.get_local("a") == VersionedValue(b"v3", 3)

    # Retried CAS from c2 MUST return cached swapped=True (version=2) without overwriting v3.
    r_cas_dup = decode_result(sm2.apply(4, cas_cmd))
    assert r_cas_dup == CasResult(swapped=True, current=VersionedValue(b"v2", 2))
    assert sm2.get_local("a") == VersionedValue(b"v3", 3)

    # Next version continues monotonically from 4 (never resets to 1).
    r_next = decode_result(sm2.apply(5, encode_command(PutCommand("b", b"x", "c1", 3))))
    assert r_next.version == 4  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "bad_snap",
    [
        b"\xff\xfe",
        b"[]",
        b'{"next_version": 0, "store": {}, "sessions": {}}',
        b'{"next_version": 1, "store": [], "sessions": {}}',
        b'{"next_version": 1, "store": {"k": "bad"}, "sessions": {}}',
        b'{"next_version": 1, "store": {"k": {"value": "!!!", "version": 1}}, "sessions": {}}',
        b'{"next_version": 1, "store": {}, "sessions": {"c1": "bad"}}',
        b'{"next_version": 1, "store": {}, "sessions": {"c1": [1, "!!!"]}}',
    ],
)
def test_kv_state_machine_restore_rejects_corrupt(bad_snap: bytes) -> None:
    """Reject malformed JSON, wrong types, and invalid base64 in snapshot payloads.

    Why it matters: Corrupted snapshot data must raise `CodecError` immediately instead of silently
    loading partial or inconsistent state into the key-value store.
    """
    sm = KVStateMachine()
    with pytest.raises(CodecError):
        sm.restore(1, bad_snap)


@given(
    pairs=st.lists(
        st.tuples(
            st.text(alphabet="abcde", min_size=1, max_size=4),
            st.binary(max_size=16),
        ),
        min_size=1,
        max_size=15,
    )
)
def test_hypothesis_kv_snapshot_round_trip(pairs: list[tuple[str, bytes]]) -> None:
    """Property-test that arbitrary key/value write histories round-trip losslessly via snapshots.

    Why it matters: Catches encoding edge cases (empty values, arbitrary binary bytes, repeated
    overwrites) that hand-picked examples might miss.
    """
    sm1 = KVStateMachine()
    for i, (k, v) in enumerate(pairs, start=1):
        sm1.apply(i, encode_command(PutCommand(k, v, "c1", i)))

    sm2 = KVStateMachine()
    sm2.restore(len(pairs), sm1.snapshot())
    assert sm2.last_applied == sm1.last_applied
    for k, _ in pairs:
        assert sm2.get_local(k) == sm1.get_local(k)
    assert sm2.snapshot() == sm1.snapshot()


# --- 2. FileWalStorage Atomic Compaction & Crash Recovery ---


async def test_wal_snapshot_compacts_disk_and_survives_reopen(tmp_path: Path) -> None:
    """Verify persisting a snapshot shrinks `raft.wal` on disk and preserves tail entries on reload.

    Why it matters: Without actually rewriting/truncating the WAL, disk usage would grow forever
    even if in-memory logs were compacted. Entries past the snapshot (16..20) must remain intact.
    """
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    for i in range(1, 21):
        await wal.persist(
            hard_state=HardState(current_term=2, voted_for="n1"),
            entries=(_cmd(i, 2, b"payload-" + bytes([i]) * 64),),
        )
    wal_size_before = (tmp_path / "raft.wal").stat().st_size

    snap = Snapshot(last_included_index=15, last_included_term=2, data=b"snap-at-15")
    await wal.persist(snapshot=snap)
    wal_size_after = (tmp_path / "raft.wal").stat().st_size
    await wal.close()

    # Compaction actually shrank raft.wal on disk and created snapshot.dat.
    assert (tmp_path / "snapshot.dat").exists()
    assert wal_size_after < wal_size_before

    wal2 = FileWalStorage(tmp_path, fsync=True)
    loaded = await wal2.load()
    await wal2.close()
    assert loaded.snapshot == snap
    assert loaded.hard_state == HardState(current_term=2, voted_for="n1")
    assert [e.index for e in loaded.entries] == [16, 17, 18, 19, 20]


async def test_wal_crash_between_snapshot_replace_and_wal_rewrite(tmp_path: Path) -> None:
    """Recover cleanly from a crash after writing `snapshot.dat` but before rewriting `raft.wal`.

    Scenario: Write entries 1..10, compact at index 6, then put the old uncompacted WAL back on
    disk alongside the new `snapshot.dat` to simulate a sudden power cut between the two steps.

    Why it matters: On restart, `FileWalStorage` must ignore WAL entries already covered by the
    snapshot (1..6) and return only the uncompacted suffix (7..10) so recovery is crash-atomic.
    """
    # Write 10 uncompacted WAL entries.
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    for i in range(1, 11):
        await wal.persist(hard_state=HardState(1, "n1"), entries=(_cmd(i, 1, f"v{i}".encode()),))
    old_wal_bytes = (tmp_path / "raft.wal").read_bytes()

    # Perform compaction to produce a valid snapshot.dat, then restore the OLD uncompacted raft.wal
    # to simulate a crash right after os.replace(snapshot.tmp -> snapshot.dat) before WAL rewrite.
    snap = Snapshot(last_included_index=6, last_included_term=1, data=b"snap-6")
    await wal.persist(snapshot=snap)
    await wal.close()
    (tmp_path / "raft.wal").write_bytes(old_wal_bytes)

    wal2 = FileWalStorage(tmp_path, fsync=True)
    loaded = await wal2.load()
    await wal2.close()
    assert loaded.snapshot == snap
    assert [e.index for e in loaded.entries] == [7, 8, 9, 10]


async def test_wal_corrupt_snapshot_raises(tmp_path: Path) -> None:
    """Detect silent bit-rot in `snapshot.dat` via CRC32 verification on load.

    Why it matters: Flipping a single byte in a stored snapshot must raise `WalCorruptionError`
    rather than quietly restoring corrupted application state.
    """
    wal = FileWalStorage(tmp_path, fsync=True)
    await wal.load()
    await wal.persist(snapshot=Snapshot(1, 1, b"abc"))
    await wal.close()

    snap_path = tmp_path / "snapshot.dat"
    raw = bytearray(snap_path.read_bytes())
    raw[-1] ^= 0xFF
    snap_path.write_bytes(bytes(raw))

    wal2 = FileWalStorage(tmp_path, fsync=True)
    try:
        with pytest.raises(WalCorruptionError, match="Snapshot CRC32 mismatch"):
            await wal2.load()
    finally:
        await wal2.close()


# --- 3. RPC Codec for InstallSnapshot ---


def test_rpc_codec_install_snapshot_round_trip() -> None:
    """Verify binary wire serialization/deserialization for InstallSnapshot requests and replies.

    Why it matters: Snapshot chunks carry arbitrary binary bytes, offsets, and `done` flags that
    must round-trip without corruption over TCP.
    """
    req = InstallSnapshotRequest(
        term=3,
        leader_id="n1",
        last_included_index=42,
        last_included_term=2,
        offset=128,
        data=b"\x00\x01snapshot-chunk\xff",
        done=False,
    )
    resp = InstallSnapshotResponse(term=3, last_included_index=42)
    assert decode_rpc(encode_rpc("n1", req)) == ("n1", req)
    assert decode_rpc(encode_rpc("n2", resp)) == ("n2", resp)


# --- 4. DES RaftCore Snapshotting & InstallSnapshot (Figure 13) ---


def test_local_snapshot_compaction_validation_and_tail() -> None:
    """Verify local snapshot bounds checks, log-tail retention, and stale-snapshot no-op handling.

    Why it matters: Snapshotting beyond `last_applied` would freeze uncommitted or unapplied state,
    dropping entries after `last_included_index` would lose committed tail commands, and stale
    snapshot requests must never roll `snapshot_index` backward.
    """
    with pytest.raises(ValueError, match="snapshot_threshold_entries"):
        RaftConfig(snapshot_threshold_entries=0)

    cluster = SimulatedCluster(("n1",), seed=1)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() == "n1", max_ms=1_000)

    for i in range(5):
        p = cluster.submit("n1", f"c{i}".encode())
        assert cluster.run_until(lambda p=p: p in cluster.committed_proposals, max_ms=1_000)  # type: ignore[misc]

    node = cluster.node("n1")
    last_idx = node.last_applied
    assert last_idx == 6  # index 1 NOOP + 5 commands

    # Reject snapshotting beyond last_applied.
    with pytest.raises(ValueError, match="beyond last_applied"):
        node.step(
            TakeSnapshotEvent(now_ms=cluster.now_ms, last_included_index=last_idx + 1, data=b"x")
        )

    # Compact at index 4: in-memory log keeps sentinel at 4 plus tail [5, 6]; WAL keeps [5, 6].
    cluster.take_snapshot("n1", last_included_index=4, data=b"snap-4")
    cluster.run_for_ms(50)
    assert node.snapshot_index == 4
    assert node.status().snapshot_index == 4
    assert [e.index for e in node.log] == [4, 5, 6]
    assert [e.index for e in cluster.storage("n1").entries] == [5, 6]

    # Stale snapshot <= snapshot_index is a clean no-op.
    assert (
        node.step(TakeSnapshotEvent(now_ms=cluster.now_ms, last_included_index=3, data=b"old"))
        == []
    )


def test_lagged_follower_catches_up_via_install_snapshot_and_tail() -> None:
    """Bring an isolated follower up to date after the leader has compacted away the missed entries.

    Scenario: Isolate one follower, commit 10 entries, compact the leader at index 8 (discarding
    entries 1..8), commit 4 more entries, then heal the follower.

    Why it matters: Once entries 1..8 are gone from the leader's log, normal `AppendEntries` can
    never repair the follower. The leader must send `InstallSnapshotRequest` for indices 1..8 and
    follow up with `AppendEntries` for the post-snapshot tail.
    """
    nodes = ("n1", "n2", "n3")
    cluster = SimulatedCluster(nodes, seed=55)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    lagged = next(n for n in nodes if n != leader)

    # Isolate lagged follower while leader + other peer commit 10 commands.
    cluster.isolate(lagged)
    for i in range(10):
        pid = cluster.submit(leader, f"pre-{i}".encode())
        assert cluster.run_until(lambda pid=pid: pid in cluster.committed_proposals, max_ms=2_000)  # type: ignore[misc]

    # Compact leader at index 8 (dropping indices 1..8 from leader's log).
    snap_idx = 8
    cluster.take_snapshot(leader, last_included_index=snap_idx, data=b"kv-state-at-8")
    cluster.run_for_ms(50)
    assert cluster.node(leader).snapshot_index == snap_idx

    # Commit 4 more commands AFTER the snapshot so catch-up requires snapshot + tail AppendEntries.
    for i in range(4):
        pid = cluster.submit(leader, f"post-{i}".encode())
        assert cluster.run_until(lambda pid=pid: pid in cluster.committed_proposals, max_ms=2_000)  # type: ignore[misc]

    # Heal lagged follower -> MUST receive InstallSnapshotRequest, then tail AppendEntries.
    cluster.heal_all()
    assert cluster.run_until(
        lambda: (
            len(cluster.installed_snapshots[lagged]) >= 1
            and cluster.node(lagged).last_applied == cluster.node(leader).commit_index
        ),
        max_ms=5_000,
    )

    assert any(
        m.src == leader and m.dst == lagged and isinstance(m.message, InstallSnapshotRequest)
        for m in cluster.sent_messages
    )
    assert cluster.installed_snapshots[lagged][-1].last_included_index == snap_idx
    assert cluster.installed_snapshots[lagged][-1].data == b"kv-state-at-8"
    assert cluster.node(lagged).log == cluster.node(leader).log
    assert cluster.storage(lagged).snapshot == cluster.installed_snapshots[lagged][-1]


def test_compacted_node_restarts_and_wins_election() -> None:
    """Verify §5.4.1 log checks use `snapshot_index`/`snapshot_term` when the log tail is empty.

    Scenario: `n1` and `n2` reboot with a snapshot at `(index=20, term=3)` and zero tail entries,
    while `n3` has uncompacted entries 1..5 (term 3).

    Why it matters: If election up-to-dateness only checked the in-memory tail length instead of
    `last_log_index` (20), stale `n3` could win election and wipe out entries 6..20!
    """
    # n1 & n2 compacted up to index 20 (term 3) with empty tail; n3 has stale uncompacted log to 5.
    snap = Snapshot(last_included_index=20, last_included_term=3, data=b"state-20")
    initial = {
        "n1": PersistedState(HardState(current_term=3), (), snapshot=snap),
        "n2": PersistedState(HardState(current_term=3), (), snapshot=snap),
        "n3": PersistedState(
            HardState(current_term=3),
            tuple(_cmd(i, 3, b"old") for i in range(1, 6)),
        ),
    }
    cluster = SimulatedCluster(("n1", "n2", "n3"), seed=19, initial_storage=initial)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader in ("n1", "n2")  # n3 cannot win (§5.4.1)

    # n3 catches up via InstallSnapshot + leader's new NOOP at index 21.
    assert cluster.run_until(
        lambda: cluster.node("n3").snapshot_index == 20 and cluster.node("n3").commit_index >= 21,
        max_ms=3_000,
    )


def test_figure_13_stale_suffix_retention_discard_chunking_and_overlap_ae() -> None:
    """Unit-test all Figure 13 InstallSnapshot edge cases and snapshot-boundary AppendEntries rules.

    Covers:
    1. Multi-chunk reassembly (`offset`, `done`) and Figure 13 #6 (retaining matching suffix).
    2. Ignoring stale snapshots whose `last_included_index <= commit_index`.
    3. Overlapping `AppendEntries` starting behind `snapshot_index` (trim prefix, apply new tail).
    4. Figure 13 #7 (discarding the entire conflicting log when a higher snapshot arrives).
    5. Completely behind-snapshot `AppendEntries` replying safely with `match_index=snapshot_index`.
    6. Rejecting stale-term and out-of-order/bad-offset snapshot chunks.
    7. Leader step-down on higher-term `InstallSnapshotResponse` while ignoring stale replies.

    Why it matters: Off-by-one bugs at the snapshot boundary cause index crashes, lost committed
    suffixes, or stale state resurrection after delayed network packets.
    """
    # 1. Multi-chunk InstallSnapshot reassembly + Figure 13 #6 (retain matching suffix).
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(
            HardState(current_term=2),
            (_cmd(1, 1, b"a"), _cmd(2, 2, b"b"), _cmd(3, 2, b"c")),
        ),
    )
    eff_c1 = follower.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=2,
                last_included_term=2,
                offset=0,
                data=b"part1-",
                done=False,
            ),
        )
    )
    # Chunk 1 has done=False, so nothing is installed yet.
    assert not any(isinstance(e, InstallSnapshotEffect) for e in eff_c1)

    eff_c2 = follower.step(
        RpcReceivedEvent(
            now_ms=20,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=2,
                last_included_term=2,
                offset=6,
                data=b"part2",
                done=True,
            ),
        )
    )
    assert isinstance(eff_c2[0], PersistEffect)
    assert eff_c2[0].snapshot == Snapshot(2, 2, b"part1-part2")
    assert any(isinstance(e, InstallSnapshotEffect) for e in eff_c2)
    # Matching suffix entry at index 3 was RETAINED (Figure 13 #6).
    assert [e.index for e in follower.log] == [2, 3]
    assert follower.log[1] == _cmd(3, 2, b"c")
    assert follower.commit_index == 2

    # 2. Stale InstallSnapshot (last_included_index <= commit_index) ignored cleanly.
    eff_stale = follower.step(
        RpcReceivedEvent(
            now_ms=30,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=1,
                last_included_term=1,
                offset=0,
                data=b"old",
                done=True,
            ),
        )
    )
    assert not any(isinstance(e, InstallSnapshotEffect) for e in eff_stale)
    assert follower.snapshot_index == 2

    # 3. Stale overlapping AppendEntries behind snapshot boundary trims prefix and appends index 4.
    eff_ae = follower.step(
        RpcReceivedEvent(
            now_ms=40,
            sender="n1",
            message=AppendEntriesRequest(
                term=2,
                leader_id="n1",
                prev_log_index=0,
                prev_log_term=0,
                entries=(_cmd(1, 1, b"a"), _cmd(2, 2, b"b"), _cmd(3, 2, b"c"), _cmd(4, 2, b"d")),
                leader_commit=4,
            ),
        )
    )
    resp_ae = next(e.message for e in eff_ae if isinstance(e, SendRpcEffect))
    assert resp_ae == AppendEntriesResponse(term=2, success=True, match_index=4)
    assert [e.index for e in follower.log] == [2, 3, 4]

    # 4. Figure 13 #7: conflicting log discarded entirely on higher snapshot.
    eff_discard = follower.step(
        RpcReceivedEvent(
            now_ms=50,
            sender="n1",
            message=InstallSnapshotRequest(
                term=5,
                leader_id="n1",
                last_included_index=10,
                last_included_term=5,
                offset=0,
                data=b"fresh-10",
                done=True,
            ),
        )
    )
    assert any(isinstance(e, InstallSnapshotEffect) for e in eff_discard)
    assert [e.index for e in follower.log] == [10]
    assert follower.commit_index == 10

    # 5. Completely behind-snapshot AppendEntriesRequest returns success with snapshot_index.
    eff_behind = follower.step(
        RpcReceivedEvent(
            now_ms=55,
            sender="n1",
            message=AppendEntriesRequest(
                term=5,
                leader_id="n1",
                prev_log_index=0,
                prev_log_term=0,
                entries=(_cmd(1, 1, b"old"),),
                leader_commit=1,
            ),
        )
    )
    resp_behind = next(e.message for e in eff_behind if isinstance(e, SendRpcEffect))
    assert resp_behind == AppendEntriesResponse(term=5, success=True, match_index=10)

    # 6. Stale-term InstallSnapshotRequest rejected & bad-offset chunk rejected.
    eff_old_term = follower.step(
        RpcReceivedEvent(
            now_ms=60,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=12,
                last_included_term=2,
                offset=0,
                data=b"old",
                done=True,
            ),
        )
    )
    resp_old = next(e.message for e in eff_old_term if isinstance(e, SendRpcEffect))
    assert resp_old == InstallSnapshotResponse(term=5, last_included_index=0)

    eff_bad_off = follower.step(
        RpcReceivedEvent(
            now_ms=65,
            sender="n1",
            message=InstallSnapshotRequest(
                term=5,
                leader_id="n1",
                last_included_index=15,
                last_included_term=5,
                offset=99,
                data=b"bad",
                done=True,
            ),
        )
    )
    resp_bad = next(e.message for e in eff_bad_off if isinstance(e, SendRpcEffect))
    assert resp_bad == InstallSnapshotResponse(term=5, last_included_index=0)

    # 7. Leader steps down on higher-term InstallSnapshotResponse and ignores stale-term reply.
    from pyraft_asyncio import (
        ElectionTimeoutEvent,
        RequestVoteResponse,
        ResetElectionTimerEffect,
        StartEvent,
    )

    leader = RaftCore(
        "n1",
        ["n2", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=2), ()),
    )
    s_eff = leader.step(StartEvent(now_ms=0))
    t_gen = next(e.timer_generation for e in s_eff if isinstance(e, ResetElectionTimerEffect))
    leader.step(ElectionTimeoutEvent(now_ms=200, timer_generation=t_gen))
    leader.step(
        RpcReceivedEvent(
            now_ms=205,
            sender="n2",
            message=RequestVoteResponse(term=3, vote_granted=True, pre_vote=False),
        )
    )
    assert leader.role is Role.LEADER
    assert leader.current_term == 3
    # Lower-term response (term 2) is ignored; higher-term response (term 6) triggers step-down.
    assert (
        leader.step(
            RpcReceivedEvent(
                now_ms=70,
                sender="n2",
                message=InstallSnapshotResponse(term=2, last_included_index=1),
            )
        )
        == []
    )
    eff_stepdown = leader.step(
        RpcReceivedEvent(
            now_ms=75,
            sender="n2",
            message=InstallSnapshotResponse(term=6, last_included_index=0),
        )
    )
    assert leader.status().role is Role.FOLLOWER
    assert leader.current_term == 6
    assert isinstance(eff_stepdown[0], PersistEffect)


# --- 5. Real Asyncio E2E Auto-Compaction + InstallSnapshot over TCP + WAL ---


async def test_e2e_kv_auto_compaction_and_install_snapshot_catch_up(tmp_path: Path) -> None:
    """End-to-end TCP + WAL test: auto-compaction, lagging follower catch-up, and leader failover.

    Scenario: Stop one follower in a real 3-node TCP cluster, write 10 KV keys (exceeding
    `snapshot_threshold_entries=5` so the leader auto-compacts to `snapshot.dat`), restart the
    stopped follower so it catches up via `InstallSnapshot`, then kill the leader and verify the
    remaining two nodes serve linearizable `get` and `cas` operations.

    Why it matters: Validates the full production wiring (`RaftNode`, `AsyncioTcpTransport`,
    `FileWalStorage`, and `KVStateMachine`) across compaction and failover.
    """
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(
        election_timeout_min_ms=100,
        election_timeout_max_ms=180,
        heartbeat_interval_ms=30,
        pre_vote=True,
        snapshot_threshold_entries=5,
    )
    transports: dict[NodeId, AsyncioTcpTransport] = {
        nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
        for nid in node_ids
    }
    storages: dict[NodeId, FileWalStorage] = {
        nid: FileWalStorage(tmp_path / nid, fsync=False) for nid in node_ids
    }
    sms: dict[NodeId, KVStateMachine] = {nid: KVStateMachine() for nid in node_ids}
    raft_nodes: dict[NodeId, object] = {}
    kv_nodes: dict[NodeId, KVNode] = {}

    from pyraft_asyncio import RaftNode

    typed_raft: dict[NodeId, RaftNode] = {}

    for t in transports.values():
        await t.start()
    try:
        for nid, t in transports.items():
            for peer_id, peer_t in transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for i, nid in enumerate(node_ids):
            rn = RaftNode(
                nid,
                [p for p in node_ids if p != nid],
                sms[nid],
                storages[nid],
                transports[nid],
                config=cfg,
                rng=random.Random(30 + i),
            )
            await rn.start()
            typed_raft[nid] = rn
            raft_nodes[nid] = rn
            kv_nodes[nid] = KVNode(nid, rn, sms[nid])

        # Wait for initial leader
        deadline = asyncio.get_running_loop().time() + 3.0
        leader: NodeId | None = None
        while asyncio.get_running_loop().time() < deadline:
            leaders = [nid for nid, rn in typed_raft.items() if rn.status().role is Role.LEADER]
            if len(leaders) == 1:
                leader = leaders[0]
                break
            await asyncio.sleep(0.01)
        assert leader is not None

        # Stop one follower completely before writing 10 KV keys
        lagged = next(n for n in node_ids if n != leader)
        lagged_port = transports[lagged].bound_port
        await typed_raft[lagged].stop()
        await transports[lagged].stop()
        await storages[lagged].close()

        client = KVClient(kv_nodes, client_id="snap-c1", max_retries=10, retry_delay=0.03)
        for i in range(10):
            await client.put(f"k{i}", f"val-{i}".encode())

        # Auto-compaction MUST have triggered on the leader!
        assert typed_raft[leader].status().snapshot_index >= 5
        assert (tmp_path / leader / "snapshot.dat").exists()

        # On-demand compact_log() also works cleanly
        snap = await typed_raft[leader].compact_log()
        assert snap is None or snap.last_included_index >= 5

        # Bring lagged follower back online -> catches up via InstallSnapshot over TCP!
        transports[lagged] = AsyncioTcpTransport(
            lagged, "127.0.0.1", lagged_port, {}, reconnect_delay_s=0.02
        )
        await transports[lagged].start()
        for peer_id in node_ids:
            if peer_id != lagged:
                transports[lagged].update_peer_addr(
                    peer_id, ("127.0.0.1", transports[peer_id].bound_port)
                )
        storages[lagged] = FileWalStorage(tmp_path / lagged, fsync=False)
        sms[lagged] = KVStateMachine()
        typed_raft[lagged] = RaftNode(
            lagged,
            [p for p in node_ids if p != lagged],
            sms[lagged],
            storages[lagged],
            transports[lagged],
            config=cfg,
            rng=random.Random(99),
        )
        kv_nodes[lagged] = KVNode(lagged, typed_raft[lagged], sms[lagged])
        await typed_raft[lagged].start()

        # Wait for lagged follower to restore snapshot and catch up all 10 keys
        deadline = asyncio.get_running_loop().time() + 3.0
        while asyncio.get_running_loop().time() < deadline:
            if typed_raft[lagged].status().snapshot_index >= 5 and sms[lagged].get_local(
                "k9"
            ) == VersionedValue(b"val-9", 10):
                break
            await asyncio.sleep(0.02)
        assert typed_raft[lagged].status().snapshot_index >= 5
        for i in range(10):
            assert sms[lagged].get_local(f"k{i}") == VersionedValue(f"val-{i}".encode(), i + 1)

        # Kill old leader -> remaining nodes (including snapshot-restored lagged) serve reads & CAS!
        await typed_raft[leader].stop()
        await transports[leader].stop()
        await storages[leader].close()

        client2 = KVClient(kv_nodes, client_id="snap-c2", max_retries=20, retry_delay=0.03)
        assert await client2.get("k9") == VersionedValue(b"val-9", 10)
        cas_res = await client2.cas("k9", expected_version=10, new_value=b"val-9-updated")
        assert cas_res == CasResult(swapped=True, current=VersionedValue(b"val-9-updated", 11))
    finally:
        for rn in typed_raft.values():
            await rn.stop()
        for t in transports.values():
            await t.stop()
        for s in storages.values():
            await s.close()


async def test_figure_13_rule_7_truncates_conflicting_suffix_on_disk(tmp_path: Path) -> None:
    """R1-PROTO-1: InstallSnapshot with conflicting log must truncate suffix on disk too.

    Scenario: Follower holds conflicting uncommitted entries 1..5 (term 1). Leader in term 3 sends
    a snapshot at index 3 (term 3), followed by entry 4 (term 3). Then the follower reboots from
    both FileWalStorage and SegmentedWalStorage.

    Why it matters: If `InstallSnapshot` did not emit `truncate_from=1` to disk, stale entries 4..5
    (term 1) would survive in the WAL and collide with the new term-3 log on restart.
    """
    from pyraft_asyncio import (
        AppendEntriesRequest,
        PersistEffect,
        RaftCore,
        RpcReceivedEvent,
        SegmentedWalStorage,
    )

    for backend_name in ("file", "segmented"):
        bdir = tmp_path / backend_name
        storage = (
            FileWalStorage(bdir, fsync=False)
            if backend_name == "file"
            else SegmentedWalStorage(bdir, max_segment_bytes=256, fsync=False)
        )
        try:
            persisted = await storage.load()
            # Pre-populate follower with conflicting uncommitted entries 1..5 in term 1.
            conflict_entries = tuple(_cmd(i, 1, f"old-{i}".encode()) for i in range(1, 6))
            await storage.persist(hard_state=HardState(1, "n1"), entries=conflict_entries)
            persisted = await storage.load()
            core = RaftCore("n2", ["n1", "n3"], persisted=persisted)

            # Leader in term 3 sends InstallSnapshot at (index=3, term=3) -> conflicts with (3, 1).
            snap_req = InstallSnapshotRequest(
                term=3,
                leader_id="n1",
                last_included_index=3,
                last_included_term=3,
                offset=0,
                data=b"snap-3",
                done=True,
                voters=("n1", "n2", "n3"),
            )
            effects = core.step(RpcReceivedEvent(now_ms=10, sender="n1", message=snap_req))
            persist_effs = [e for e in effects if isinstance(e, PersistEffect)]
            assert len(persist_effs) == 1
            assert persist_effs[0].truncate_from == 1
            await storage.persist(
                hard_state=persist_effs[0].hard_state,
                truncate_from=persist_effs[0].truncate_from,
                entries=persist_effs[0].entries,
                snapshot=persist_effs[0].snapshot,
            )

            # Leader follows up with AppendEntries for entry 4 in term 3.
            ae_req = AppendEntriesRequest(
                term=3,
                leader_id="n1",
                prev_log_index=3,
                prev_log_term=3,
                entries=(_cmd(4, 3, b"new-4"),),
                leader_commit=4,
            )
            ae_effects = core.step(RpcReceivedEvent(now_ms=20, sender="n1", message=ae_req))
            for eff in ae_effects:
                if isinstance(eff, PersistEffect):
                    await storage.persist(
                        hard_state=eff.hard_state,
                        truncate_from=eff.truncate_from,
                        entries=eff.entries,
                        snapshot=eff.snapshot,
                    )
        finally:
            await storage.close()

        # Restart from disk: MUST load cleanly without non-contiguous ValueError or term regression!
        storage2 = (
            FileWalStorage(bdir, fsync=False)
            if backend_name == "file"
            else SegmentedWalStorage(bdir, max_segment_bytes=256, fsync=False)
        )
        try:
            reloaded = await storage2.load()
            assert reloaded.snapshot is not None
            assert reloaded.snapshot.last_included_index == 3
            assert [e.index for e in reloaded.entries] == [4]
            assert reloaded.entries[0].term == 3
            restarted = RaftCore("n2", ["n1", "n3"], persisted=reloaded)
            assert restarted.status().last_log_index == 4
            assert restarted.status().last_log_term == 3
        finally:
            await storage2.close()


# --- 6. Out-of-Order & Duplicate Snapshot Chunks (Raft Stop-and-Wait & Hostile Networks) ---


def test_install_snapshot_late_duplicate_chunk_zero_and_mismatched_duplicate() -> None:
    """Verify follower `_SnapshotReceiver` handles late duplicate chunk 0 and corrupt duplicates.

    Scenario:
    1. Follower receives chunk 0 (`offset=0`, 8 B) and chunk 1 (`offset=8`, 8 B).
    2. A delayed duplicate of chunk 0 arrives *after* chunk 1 (common on UDP or heartbeat retries).
       The receiver must treat it as idempotent and keep its 16-byte progress (`next_offset=16`)
       rather than wiping the buffer back to 8 bytes.
    3. A corrupted/mismatched duplicate of chunk 1 (`offset=8`, different bytes) arrives.
       The receiver must reject it (`next_offset=None`) instead of silently overwriting or ignoring.
    4. Final chunk 2 (`offset=16`, `done=True`) arrives and completes the exact 24-byte snapshot.

    Why it matters: Prevents silent snapshot corruption and livelock when delayed duplicates of
    earlier chunks arrive out of order during a multi-chunk transfer.
    """
    follower = RaftCore("n2", ["n1", "n3"])
    c0, c1, c2 = b"AAAAAAAA", b"BBBBBBBB", b"CCCCCCCC"

    # Receive chunk 0 and chunk 1 sequentially -> 16 bytes buffered.
    eff0 = follower.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=10,
                last_included_term=2,
                offset=0,
                data=c0,
                done=False,
                voters=("n1", "n2", "n3"),
            ),
        )
    )
    resp0 = next(e.message for e in eff0 if isinstance(e, SendRpcEffect))
    assert resp0 == InstallSnapshotResponse(term=2, last_included_index=0, next_offset=8)

    eff1 = follower.step(
        RpcReceivedEvent(
            now_ms=20,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=10,
                last_included_term=2,
                offset=8,
                data=c1,
                done=False,
                voters=("n1", "n2", "n3"),
            ),
        )
    )
    resp1 = next(e.message for e in eff1 if isinstance(e, SendRpcEffect))
    assert resp1 == InstallSnapshotResponse(term=2, last_included_index=0, next_offset=16)

    # Late duplicate of chunk 0 after chunk 1 -> must preserve 16B progress (next_offset=16).
    eff_dup0 = follower.step(
        RpcReceivedEvent(
            now_ms=25,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=10,
                last_included_term=2,
                offset=0,
                data=c0,
                done=False,
                voters=("n1", "n2", "n3"),
            ),
        )
    )
    resp_dup0 = next(e.message for e in eff_dup0 if isinstance(e, SendRpcEffect))
    assert resp_dup0 == InstallSnapshotResponse(term=2, last_included_index=0, next_offset=16)

    # Mismatched/corrupted duplicate at offset=8 -> must be rejected (next_offset=None).
    eff_bad_dup = follower.step(
        RpcReceivedEvent(
            now_ms=28,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=10,
                last_included_term=2,
                offset=8,
                data=b"XXXXXXXX",
                done=False,
                voters=("n1", "n2", "n3"),
            ),
        )
    )
    resp_bad_dup = next(e.message for e in eff_bad_dup if isinstance(e, SendRpcEffect))
    assert resp_bad_dup == InstallSnapshotResponse(term=2, last_included_index=0, next_offset=None)

    # Final chunk 2 arrives -> follower installs the exact intact 24-byte snapshot.
    eff2 = follower.step(
        RpcReceivedEvent(
            now_ms=30,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=10,
                last_included_term=2,
                offset=16,
                data=c2,
                done=True,
                voters=("n1", "n2", "n3"),
            ),
        )
    )
    assert any(
        isinstance(e, InstallSnapshotEffect) and e.snapshot.data == c0 + c1 + c2 for e in eff2
    )
    resp2 = next(e.message for e in eff2 if isinstance(e, SendRpcEffect))
    assert resp2 == InstallSnapshotResponse(term=2, last_included_index=10)


def test_install_snapshot_out_of_order_gap_triggers_clean_leader_restart() -> None:
    """Verify an ahead-of-order chunk gap is rejected and the leader cleanly recovers on heartbeat.

    Scenario:
    1. Leader (`n1`) compacts a 24-byte snapshot with `snapshot_chunk_bytes=8` (3 chunks) and
       streams chunk 0 (`offset=0`) to a lagging follower (`n2`).
    2. Follower buffers chunk 0 (`next_offset=8`), and leader sends chunk 1 (`offset=8`).
    3. Suppose chunk 2 (`offset=16`, `done=True`) arrives at the follower *ahead* of chunk 1.
       The follower rejects the gap (`last_included_index=0, next_offset=None`) without installing.
    4. Leader receives the rejection, clears `snapshot_in_flight["n2"]`, and on the next heartbeat
       restarts from `offset=0` (follower matches it idempotently and replies `next_offset=8`),
       then finishes chunk 1 and chunk 2 cleanly.

    Why it matters: Proves the stop-and-wait leader/follower handshake recovers cleanly from
    out-of-order gaps without installing truncated bytes or stalling permanently.
    """
    from pyraft_asyncio import (
        ClientProposalEvent,
        ElectionTimeoutEvent,
        HeartbeatTimeoutEvent,
        RequestVoteResponse,
        ResetElectionTimerEffect,
        ResetHeartbeatTimerEffect,
        StartEvent,
    )

    cfg = RaftConfig(pre_vote=False, snapshot_chunk_bytes=8, append_noop_on_election=False)
    leader = RaftCore("n1", ["n2", "n3"], config=cfg)
    follower = RaftCore("n2", ["n1", "n3"], config=cfg)

    # Elect n1 in term 1 with n3's vote while n2 lags behind at index 0.
    start_eff = leader.step(StartEvent(now_ms=0))
    el_gen = next(e.timer_generation for e in start_eff if isinstance(e, ResetElectionTimerEffect))
    leader.step(ElectionTimeoutEvent(now_ms=200, timer_generation=el_gen))
    win_eff = leader.step(
        RpcReceivedEvent(
            now_ms=205,
            sender="n3",
            message=RequestVoteResponse(term=1, vote_granted=True, pre_vote=False),
        )
    )
    hb_gen = next(e.timer_generation for e in win_eff if isinstance(e, ResetHeartbeatTimerEffect))
    assert leader.role is Role.LEADER

    # Commit entry 1 via n3 and take a 24-byte (3-chunk) snapshot on the leader.
    leader.step(ClientProposalEvent(now_ms=210, proposal_id=1, command=b"x"))
    leader.step(
        RpcReceivedEvent(
            now_ms=215,
            sender="n3",
            message=AppendEntriesResponse(term=1, success=True, match_index=1),
        )
    )
    snap_data = b"0123456789abcdefGHIJKLMN"
    assert len(snap_data) == 24
    leader.step(TakeSnapshotEvent(now_ms=220, last_included_index=1, data=snap_data))

    # Heartbeat triggers chunk 0 (offset=0) to lagging follower n2.
    hb_eff = leader.step(HeartbeatTimeoutEvent(now_ms=270, timer_generation=hb_gen))
    hb_gen = next(e.timer_generation for e in hb_eff if isinstance(e, ResetHeartbeatTimerEffect))
    chunk0_req = next(
        e.message
        for e in hb_eff
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n2"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert chunk0_req.offset == 0 and chunk0_req.done is False

    # Follower buffers chunk 0 -> replies next_offset=8 -> leader advances to chunk 1.
    f0_eff = follower.step(RpcReceivedEvent(now_ms=275, sender="n1", message=chunk0_req))
    resp0 = next(e.message for e in f0_eff if isinstance(e, SendRpcEffect))
    assert resp0 == InstallSnapshotResponse(term=1, last_included_index=0, next_offset=8)
    l1_eff = leader.step(RpcReceivedEvent(now_ms=280, sender="n2", message=resp0))
    chunk1_req = next(
        e.message
        for e in l1_eff
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n2"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert chunk1_req.offset == 8

    # Simulate an out-of-order gap: chunk 2 (offset=16, done=True) arrives before chunk 1.
    out_of_order_chunk2 = InstallSnapshotRequest(
        term=1,
        leader_id="n1",
        last_included_index=1,
        last_included_term=1,
        offset=16,
        data=snap_data[16:],
        done=True,
        voters=("n1", "n2", "n3"),
    )
    f_gap_eff = follower.step(
        RpcReceivedEvent(now_ms=285, sender="n1", message=out_of_order_chunk2)
    )
    assert not any(isinstance(e, InstallSnapshotEffect) for e in f_gap_eff)
    gap_reject = next(e.message for e in f_gap_eff if isinstance(e, SendRpcEffect))
    assert gap_reject == InstallSnapshotResponse(term=1, last_included_index=0, next_offset=None)

    # Leader sees next_offset=None -> clears in-flight state; next heartbeat restarts from offset=0.
    leader.step(RpcReceivedEvent(now_ms=290, sender="n2", message=gap_reject))
    hb2_eff = leader.step(HeartbeatTimeoutEvent(now_ms=340, timer_generation=hb_gen))
    restart_req = next(
        e.message
        for e in hb2_eff
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n2"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert restart_req.offset == 0

    # Complete the restarted handshake: chunk 0 (idempotent) -> chunk 1 -> chunk 2 -> installed!
    msg: InstallSnapshotRequest | InstallSnapshotResponse = restart_req
    for t in range(345, 400, 5):
        if isinstance(msg, InstallSnapshotRequest):
            f_eff = follower.step(RpcReceivedEvent(now_ms=t, sender="n1", message=msg))
            msg = next(
                e.message
                for e in f_eff
                if isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotResponse)
            )
            if any(isinstance(e, InstallSnapshotEffect) for e in f_eff):
                break
        else:
            l_eff = leader.step(RpcReceivedEvent(now_ms=t, sender="n2", message=msg))
            msg = next(
                e.message
                for e in l_eff
                if isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotRequest)
            )

    assert follower.snapshot is not None
    assert follower.snapshot.data == snap_data
    assert follower.snapshot_index == 1


def test_des_multi_chunk_snapshot_under_reordering_duplication_and_loss() -> None:
    """Verify multi-chunk `InstallSnapshot` converges under UDP-like drops, duplicates, and jitter.

    Scenario: Partition `n3` off while the leader commits 10 entries and compacts a ~208-byte
    snapshot with tiny `snapshot_chunk_bytes=16` (13 Raft chunks). Heal the partition under a
    hostile network (`drop_rate=0.15`, `dup_rate=0.25`, wide 2-30 ms latency jitter causing heavy
    reordering) and verify `n3` installs the exact snapshot bytes and catches up post-snapshot
    entries with zero Figure 3 safety violations.

    Why it matters: Proves stop-and-wait chunking + heartbeat retries + `_SnapshotReceiver`
    idempotency work end-to-end when packets are routinely dropped, duplicated, and reordered.
    """
    cfg = RaftConfig(
        election_timeout_min_ms=150,
        election_timeout_max_ms=300,
        heartbeat_interval_ms=40,
        pre_vote=True,
        snapshot_chunk_bytes=16,
    )
    cluster = SimulatedCluster(
        ["n1", "n2", "n3"],
        seed=4242,
        raft_config=cfg,
        network_config=NetworkConfig(min_delay_ms=2, max_delay_ms=8),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    leader = cluster.single_leader()
    assert leader is not None

    # Isolate one follower while the majority commits 10 entries and compacts a 13-chunk snapshot.
    lagged = next(n for n in ("n1", "n2", "n3") if n != leader)
    cluster.isolate(lagged)

    for i in range(10):
        pid = cluster.submit(leader, f"cmd-{i}".encode())
        assert cluster.run_until(lambda p=pid: p in cluster.committed_proposals, max_ms=2_000)  # type: ignore[misc]

    leader_core = cluster.node(leader)
    snap_idx = leader_core.last_applied
    # 208 bytes / 16-byte chunks = 13 separate InstallSnapshotRequest chunks.
    snap_payload = bytes((i * 37) % 256 for i in range(208))
    cluster.take_snapshot(leader, last_included_index=snap_idx, data=snap_payload)

    # Commit 3 more entries after the snapshot so lagged must resume AppendEntries afterwards.
    for i in range(10, 13):
        pid = cluster.submit(leader, f"cmd-{i}".encode())
        assert cluster.run_until(lambda p=pid: p in cluster.committed_proposals, max_ms=2_000)  # type: ignore[misc]
    final_idx = leader_core.last_applied

    # Heal the partition under heavy UDP-like drops, duplicates, and reordering jitter!
    cluster.network_config = NetworkConfig(
        min_delay_ms=2,
        max_delay_ms=30,
        drop_rate=0.15,
        dup_rate=0.25,
    )
    cluster.heal_all()

    caught_up = cluster.run_until(
        lambda: (
            cluster.node(lagged).snapshot_index >= snap_idx
            and cluster.node(lagged).last_applied >= final_idx
        ),
        max_ms=20_000,
    )
    assert caught_up, (
        f"Lagged node {lagged} failed to install multi-chunk snapshot under hostile network: "
        f"snapshot_index={cluster.node(lagged).snapshot_index}, "
        f"last_applied={cluster.node(lagged).last_applied}"
    )
    lagged_snap = cluster.node(lagged).snapshot
    assert lagged_snap is not None
    assert lagged_snap.data == snap_payload
    assert cluster.storage(lagged).snapshot == lagged_snap
