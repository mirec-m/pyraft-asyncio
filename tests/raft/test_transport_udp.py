"""Unit and end-to-end Raft cluster tests for AsyncioUdpTransport.

UDP datagrams are connectionless and MTU-limited (commonly ~1200-1400 bytes to
avoid IP fragmentation), yet Raft snapshots can be many kilobytes. To bridge
that gap, `AsyncioUdpTransport` wraps every datagram in a 14-byte header:
`[2B magic "RU"][4B msg_id][2B part_idx][2B total_parts][4B CRC32][chunk bytes]`

This suite tests:
1. Eager validation of constructor parameters and pre-start `bound_port` access.
2. Single-datagram small RPCs and multi-datagram fragmentation/reassembly.
3. Dropping corrupt headers/CRCs and evicting stale incomplete reassemblies so
   dropped UDP packets never leak memory.
4. A full 3-node Raft + KV cluster over UDP performing compaction and catching
   up a lagging follower via fragmented `InstallSnapshot` RPCs.
"""

from __future__ import annotations

import asyncio
import random
import socket
import struct
import zlib
from pathlib import Path

import pytest

from kv_app import KVClient, KVNode, KVStateMachine
from pyraft_asyncio import (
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
from pyraft_asyncio.transport import encode_rpc


def test_udp_transport_validation_and_bound_port_before_start() -> None:
    """Verify invalid UDP transport bounds fail fast at construction time.

    Why this matters:
    A datagram size <= the 14-byte header leaves zero bytes for payload, and
    non-positive timeouts or reassembly caps would break packet framing or
    eviction at runtime. Failing in `__init__` makes misconfiguration obvious.
    """
    # 14 bytes equals the header size itself, leaving 0 bytes for chunk payload.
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

    # Reading bound_port before start() has opened the socket must raise RuntimeError.
    t = AsyncioUdpTransport("n1", "127.0.0.1", 0, {})
    with pytest.raises(RuntimeError, match="not been started"):
        _ = t.bound_port


async def test_udp_roundtrip_and_large_message_fragmentation() -> None:
    """Verify small RPCs use 1 datagram while large snapshots fragment and reassemble cleanly.

    Why this matters:
    Small heartbeats/votes should pay zero fragmentation overhead, while large
    `InstallSnapshotRequest` payloads (containing arbitrary binary bytes) must
    split cleanly across dozens of MTU-sized UDP packets and reassemble bit-for-bit.
    """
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

        # 1. Small single-datagram RPC (fits easily inside 512 bytes).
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


async def test_udp_reassembles_out_of_order_and_duplicate_fragments() -> None:
    """Verify UDP reassembles a multi-fragment snapshot when packets arrive shuffled/duplicated.

    Why this matters:
    Over real networks, UDP datagrams from a single large `InstallSnapshotRequest`
    can arrive in any order (e.g., part 19 before part 0) and routers can duplicate
    individual packets. Because `AsyncioUdpTransport` indexes fragments by `part_idx`
    and stitches them in strict `0..total_parts-1` order, out-of-order and duplicate
    fragments must reconstruct the exact snapshot bit-for-bit without leaking reassembly
    buffer entries.
    """
    t_recv = AsyncioUdpTransport("n2", "127.0.0.1", 0, {}, max_datagram_bytes=512)
    received: list[tuple[NodeId, RpcMessage]] = []
    got_snap = asyncio.Event()

    async def on_rpc(sender: NodeId, msg: RpcMessage) -> None:
        received.append((sender, msg))
        got_snap.set()

    t_recv.set_handler(on_rpc)
    await t_recv.start()
    raw_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        dest = ("127.0.0.1", t_recv.bound_port)

        # Build a realistic ~10 KB snapshot RPC (~14 KB JSON/base64 -> ~28 UDP fragments).
        snap_req = InstallSnapshotRequest(
            term=4,
            leader_id="n1",
            last_included_index=250,
            last_included_term=4,
            offset=0,
            data=bytes((i * 13 + 7) % 256 for i in range(10_240)),
            done=True,
            voters=("n1", "n2", "n3"),
        )
        payload = encode_rpc("n1", snap_req)
        chunk_size = 512 - 14  # max_datagram_bytes - 14-byte "RU" header
        total_parts = (len(payload) + chunk_size - 1) // chunk_size
        assert total_parts >= 10

        msg_id = 424242
        packets: list[bytes] = []
        for part_idx in range(total_parts):
            chunk = payload[part_idx * chunk_size : (part_idx + 1) * chunk_size]
            header = struct.pack(">2sIHHI", b"RU", msg_id, part_idx, total_parts, zlib.crc32(chunk))
            packets.append(header + chunk)

        # Shuffle all fragments out of order and hold back one fragment (`final_pkt`) until
        # the end while interleaving duplicates of already-seen fragments before it. That way
        # we verify out-of-order reassembly, in-flight duplicate deduplication, and zero
        # leftover reassembly entries after completion.
        rng = random.Random(7)
        shuffled = list(packets)
        rng.shuffle(shuffled)
        assert shuffled != packets  # Confirm fragments are genuinely out of order.
        final_pkt = shuffled.pop()
        to_send = [
            shuffled[-1],  # Early duplicate of a non-final fragment.
            *shuffled,
            shuffled[0],  # Duplicate while reassembly is still in progress.
            shuffled[len(shuffled) // 2],  # Another in-flight duplicate.
            final_pkt,  # Final missing fragment completes the message!
        ]

        for pkt in to_send:
            raw_sock.sendto(pkt, dest)

        await asyncio.wait_for(got_snap.wait(), timeout=2.0)
        assert received == [("n1", snap_req)]
        assert t_recv.inflight_reassemblies == 0
    finally:
        raw_sock.close()
        await t_recv.stop()


async def test_udp_drops_corrupt_packets_and_evicts_stale_fragments() -> None:
    """Verify corrupt datagrams are ignored and incomplete messages expire cleanly.

    Why this matters:
    UDP is open to random traffic, packet corruption, and lost fragments. If
    missing fragments stayed in the reassembly buffer forever, a noisy network
    or spoofed flood could leak memory until the node OOMed. Both capacity
    eviction (`max_inflight_reassemblies`) and TTL expiry (`reassembly_timeout_s`)
    keep memory strictly bounded while valid RPCs continue arriving.
    """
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

        # Inject malformed datagrams directly via a raw UDP socket:
        # 1) shorter than 14-byte header, 2) wrong magic "XX",
        # 3) bad CRC32 checksum, 4) part_idx=5 >= total_parts=2.
        raw_sock.sendto(b"short", dest)
        raw_sock.sendto(struct.pack(">2sIHHI", b"XX", 1, 0, 1, 0) + b"{}", dest)
        raw_sock.sendto(struct.pack(">2sIHHI", b"RU", 2, 0, 1, 0xDEADBEEF) + b"{}", dest)
        raw_sock.sendto(struct.pack(">2sIHHI", b"RU", 3, 5, 2, 0) + b"{}", dest)

        # Send 3 incomplete 2-part messages (only part 0 arrives) to exceed max_inflight=2
        # and verify capacity eviction drops the oldest incomplete entry (mid=10).
        for mid in (10, 11, 12):
            part = b"partial-payload"
            crc = zlib.crc32(part)
            raw_sock.sendto(struct.pack(">2sIHHI", b"RU", mid, 0, 2, crc) + part, dest)

        # Wait past reassembly_timeout_s (0.05s) so entries 11 and 12 expire.
        await asyncio.sleep(0.08)

        # Send a new incomplete fragment after TTL expiry -> triggers sweeping of stale
        # entries 11 & 12, leaving only msg_id=99 buffered (inflight_reassemblies == 1).
        fresh_part = b"fresh-partial"
        raw_sock.sendto(
            struct.pack(">2sIHHI", b"RU", 99, 0, 2, zlib.crc32(fresh_part)) + fresh_part,
            dest,
        )

        # Now send a valid RPC -> receiver must still be healthy and deliver it intact.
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

        # Sending to an unregistered peer increments dropped_count without raising.
        before_drops = t_send.dropped_count
        t_send.send("unknown-peer", valid_msg)
        assert t_send.dropped_count == before_drops + 1
    finally:
        raw_sock.close()
        await t_send.stop()
        await t_recv.stop()


async def test_udp_full_raft_kv_cluster_failover_and_snapshot_install(tmp_path: Path) -> None:
    """Verify a 3-node Raft + KV cluster over UDP handles compaction and snapshot catch-up.

    Why this matters:
    Unit tests alone don't prove that UDP fragmentation interoperates with live
    Raft elections, heartbeats, log compaction, and `InstallSnapshot` retries.
    By forcing a 512-byte datagram ceiling and stopping a follower while the
    leader compacts 20 large KV entries, the restarted follower can only catch
    up if fragmented `InstallSnapshot` RPCs succeed end-to-end.
    """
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
        # Connect all 3 UDP transports to each other's ephemeral loopback ports.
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

        # Write 5 initial keys to confirm healthy election and UDP replication.
        for i in range(5):
            await client.put(f"k-{i}", f"val-{i}".encode())

        # Stop one follower (lagged node), then write 20 larger entries so the leader
        # crosses snapshot_threshold_entries=10 and discards old log entries.
        leader_id = next(nid for nid, rn in raft_nodes.items() if rn.status().role is Role.LEADER)
        lagged = next(nid for nid in node_ids if nid != leader_id)
        await raft_nodes[lagged].stop()
        await transports[lagged].stop()
        await storages[lagged].close()

        big_val = b"U" * 200
        for i in range(20):
            await client.put(f"big-{i}", big_val)
        assert raft_nodes[leader_id].status().snapshot_index >= 10

        # Restart lagged follower on a fresh UDP port -> leader can no longer send old
        # log entries and must stream a fragmented InstallSnapshot over UDP instead.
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

        # Poll until the restarted follower has installed the snapshot and caught up to big-19.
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
