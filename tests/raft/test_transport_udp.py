"""Unit and end-to-end Raft cluster tests for AsyncioUdpTransport."""

from __future__ import annotations

import asyncio
import socket
import struct
import zlib
from pathlib import Path

import pytest

from kv_app import KVClient, KVNode, KVStateMachine
from raft import (
    AppendEntriesRequest,
    AsyncioUdpTransport,
    EntryKind,
    FileWalStorage,
    InstallSnapshotRequest,
    LogEntry,
    NodeId,
    RaftConfig,
    RaftNode,
    RequestVoteRequest,
    Role,
    RpcMessage,
)


def test_udp_transport_validation_and_bound_port_before_start() -> None:
    with pytest.raises(ValueError, match="max_datagram_bytes"):
        AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, max_datagram_bytes=14)
    with pytest.raises(ValueError, match="max_message_bytes"):
        AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, max_message_bytes=0)
    with pytest.raises(ValueError, match="max_recv_queue_size"):
        AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, max_recv_queue_size=0)
    with pytest.raises(ValueError, match="reassembly_timeout_s"):
        AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, reassembly_timeout_s=0.0)
    with pytest.raises(ValueError, match="max_inflight_reassemblies"):
        AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, max_inflight_reassemblies=0)

    t = AsyncioUdpTransport("n1", "127.0.0.1", 0, {})
    with pytest.raises(RuntimeError, match="not been started"):
        _ = t.bound_port


async def test_udp_roundtrip_and_large_message_fragmentation() -> None:
    """Small RPCs go in 1 packet; large snapshots fragment across many UDP packets cleanly."""
    t1 = AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, max_datagram_bytes=512)
    t2 = AsyncioUdpTransport("n2", "127.0.0.1", 0, {}, max_datagram_bytes=512)
    received: list[tuple[NodeId, RpcMessage]] = []
    got_two = asyncio.Event()

    async def on_rpc(sender: NodeId, msg: RpcMessage) -> None:
        received.append((sender, msg))
        if len(received) >= 2:
            got_two.set()

    t2.set_handler(on_rpc)
    await t1.start()
    await t2.start()
    try:
        t1.update_peer_addr("n2", ("127.0.0.1", t2.bound_port))

        # 1. Small single-datagram RPC.
        rv = RequestVoteRequest(
            term=3,
            candidate_id="n1",
            last_log_index=5,
            last_log_term=2,
            pre_vote=True,
        )
        t1.send("n2", rv)
        assert t1.fragmented_count == 0

        # 2. Large snapshot (~18 KB raw -> ~24 KB base64 JSON -> ~50 UDP fragments at 512 B).
        big_data = bytes(range(256)) * 72
        snap_req = InstallSnapshotRequest(
            term=3,
            leader_id="n1",
            last_included_index=100,
            last_included_term=3,
            offset=0,
            data=big_data,
            done=True,
            voters=("n1", "n2", "n3"),
        )
        t1.send("n2", snap_req)
        assert t1.fragmented_count == 1

        await asyncio.wait_for(got_two.wait(), timeout=2.0)
        assert received[0] == ("n1", rv)
        assert received[1] == ("n1", snap_req)
    finally:
        await t1.stop()
        await t2.stop()


async def test_udp_drops_corrupt_packets_and_evicts_stale_fragments() -> None:
    """Corrupt headers/CRCs are ignored; incomplete multi-part messages expire cleanly."""
    t_recv = AsyncioUdpTransport(
        "n2",
        "127.0.0.1",
        0,
        {},
        max_datagram_bytes=256,
        reassembly_timeout_s=0.05,
        max_inflight_reassemblies=2,
    )
    t_send = AsyncioUdpTransport("n1", "127.0.0.1", 0, {}, max_datagram_bytes=256)
    received: list[tuple[NodeId, RpcMessage]] = []
    got_valid = asyncio.Event()

    async def on_rpc(sender: NodeId, msg: RpcMessage) -> None:
        received.append((sender, msg))
        got_valid.set()

    t_recv.set_handler(on_rpc)
    await t_recv.start()
    await t_send.start()
    raw_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        dest = ("127.0.0.1", t_recv.bound_port)
        t_send.update_peer_addr("n2", dest)

        # Send garbage: short packet, wrong magic, bad CRC, out-of-range part index.
        raw_sock.sendto(b"short", dest)
        raw_sock.sendto(struct.pack(">2sIHHI", b"XX", 1, 0, 1, 0) + b"{}", dest)
        raw_sock.sendto(struct.pack(">2sIHHI", b"RU", 2, 0, 1, 0xDEADBEEF) + b"{}", dest)
        raw_sock.sendto(struct.pack(">2sIHHI", b"RU", 3, 5, 2, 0) + b"{}", dest)

        # Send 3 incomplete multi-part messages (missing part 1 of 2) to exercise capacity eviction.
        for mid in (10, 11, 12):
            part = b"partial-payload"
            crc = zlib.crc32(part)
            raw_sock.sendto(struct.pack(">2sIHHI", b"RU", mid, 0, 2, crc) + part, dest)

        await asyncio.sleep(0.08)

        # Send a new multi-part fragment after TTL expiry -> stale entries 11 & 12 must evict,
        # leaving only the newly arrived incomplete message (inflight_reassemblies == 1).
        fresh_part = b"fresh-partial"
        raw_sock.sendto(
            struct.pack(">2sIHHI", b"RU", 99, 0, 2, zlib.crc32(fresh_part)) + fresh_part,
            dest,
        )

        # Now send a valid RPC -> receiver must still be healthy and bounded.
        valid_msg = AppendEntriesRequest(
            term=1,
            leader_id="n1",
            prev_log_index=0,
            prev_log_term=0,
            entries=(LogEntry(index=1, term=1, kind=EntryKind.COMMAND, command=b"ok"),),
            leader_commit=0,
        )
        t_send.send("n2", valid_msg)
        await asyncio.wait_for(got_valid.wait(), timeout=2.0)
        assert received == [("n1", valid_msg)]
        assert t_recv.inflight_reassemblies == 1

        # Unknown peer & oversized payload increment dropped_count without raising.
        before_drops = t_send.dropped_count
        t_send.send("unknown-peer", valid_msg)
        assert t_send.dropped_count == before_drops + 1
    finally:
        raw_sock.close()
        await t_send.stop()
        await t_recv.stop()


async def test_udp_full_raft_kv_cluster_failover_and_snapshot_install(tmp_path: Path) -> None:
    """3-node Raft + KV cluster over UDP handles writes, failover, compaction & InstallSnapshot."""
    node_ids: tuple[NodeId, ...] = ("n1", "n2", "n3")
    cfg = RaftConfig(
        heartbeat_interval_ms=30,
        election_timeout_min_ms=100,
        election_timeout_max_ms=200,
        snapshot_threshold_entries=10,
    )
    # Use small 512-byte datagrams so snapshots MUST fragment across many UDP packets!
    transports = {
        nid: AsyncioUdpTransport(nid, "127.0.0.1", 0, {}, max_datagram_bytes=512)
        for nid in node_ids
    }
    storages = {nid: FileWalStorage(tmp_path / nid, fsync=False) for nid in node_ids}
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

        client = KVClient(kv_nodes, max_retries=30, retry_delay=0.05, request_timeout=2.0)

        # Write enough keys to confirm healthy UDP replication.
        for i in range(5):
            await client.put(f"k-{i}", f"val-{i}".encode())

        # Stop one follower (lagged node), then write 20 larger entries so leader compacts log.
        leader_id = next(nid for nid, rn in raft_nodes.items() if rn.status().role is Role.LEADER)
        lagged = next(nid for nid in node_ids if nid != leader_id)
        await raft_nodes[lagged].stop()
        await transports[lagged].stop()
        await storages[lagged].close()

        big_val = b"U" * 200
        for i in range(20):
            await client.put(f"big-{i}", big_val)
        assert raft_nodes[leader_id].status().snapshot_index >= 10

        # Restart lagged follower over UDP -> must catch up via fragmented InstallSnapshot!
        t_new = AsyncioUdpTransport(lagged, "127.0.0.1", 0, {}, max_datagram_bytes=512)
        await t_new.start()
        transports[lagged] = t_new
        for nid, t in transports.items():
            if nid != lagged:
                t.update_peer_addr(lagged, ("127.0.0.1", t_new.bound_port))
                t_new.update_peer_addr(nid, ("127.0.0.1", t.bound_port))

        s_new = FileWalStorage(tmp_path / lagged, fsync=False)
        sm_new = KVStateMachine()
        rn_new = RaftNode(
            lagged,
            [p for p in node_ids if p != lagged],
            sm_new,
            s_new,
            t_new,
            config=cfg,
        )
        await rn_new.start()
        storages[lagged] = s_new
        sms[lagged] = sm_new
        raft_nodes[lagged] = rn_new
        kv_nodes[lagged] = KVNode(lagged, rn_new, sm_new)

        for _ in range(80):
            if rn_new.status().snapshot_index >= 10 and sm_new.get_local("big-19") is not None:
                break
            await asyncio.sleep(0.05)

        val_19 = sm_new.get_local("big-19")
        assert val_19 is not None and val_19.value == big_val
        assert transports[leader_id].fragmented_count >= 1
    finally:
        for rn in raft_nodes.values():
            await rn.stop()
        for t in transports.values():
            await t.stop()
        for s in storages.values():
            await s.close()
