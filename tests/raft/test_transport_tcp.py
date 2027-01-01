"""Codec, loopback bidirectional RPC, reconnect, backpressure & frame-guard tests.

`AsyncioTcpTransport` sends JSON-encoded Raft RPCs over persistent, length-prefixed
TCP connections (`[4-byte big-endian length][UTF-8 JSON payload]`). Raft treats
networking as best-effort (it retries via heartbeats and election timeouts), so
the transport is designed to:
- Never block the Raft actor loop when a peer is dead (bounded per-peer queues
  drop oldest/excess messages under backpressure).
- Automatically reconnect after a peer restarts on the same address.
- Guard the server against malformed or oversized length prefixes so a single
  misbehaving peer cannot exhaust memory or crash the listener.
"""

from __future__ import annotations

import asyncio
import struct

import pytest

from pyraft_asyncio.transport import AsyncioTcpTransport, decode_rpc, encode_rpc
from pyraft_asyncio.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    EntryKind,
    LogEntry,
    NodeId,
    RequestVoteRequest,
    RequestVoteResponse,
    RpcMessage,
)


def test_rpc_codec_round_trips_and_rejects_malformed() -> None:
    """Verify every core RPC type round-trips cleanly and malformed bytes raise ValueError.

    Why this matters:
    Log commands carry arbitrary binary payloads (including non-UTF-8 bytes like
    `0x00` and `0xff`), which must survive JSON serialization via base64 without
    corruption, while corrupt or unknown wire frames must fail loudly instead of
    producing half-baked RPC objects.
    """
    messages: list[RpcMessage] = [
        RequestVoteRequest(
            term=3, candidate_id="n1", last_log_index=5, last_log_term=2, pre_vote=True
        ),
        RequestVoteResponse(term=3, vote_granted=True, pre_vote=False),
        AppendEntriesRequest(
            term=4,
            leader_id="n2",
            prev_log_index=1,
            prev_log_term=1,
            entries=(
                LogEntry(index=2, term=4, kind=EntryKind.NOOP),
                # Include binary bytes to confirm base64 payload encoding round-trips.
                LogEntry(index=3, term=4, kind=EntryKind.COMMAND, command=b"\x00\xffhello"),
            ),
            leader_commit=2,
        ),
        AppendEntriesResponse(
            term=4, success=False, match_index=0, conflict_term=2, conflict_index=1
        ),
    ]
    for msg in messages:
        assert decode_rpc(encode_rpc("n1", msg)) == ("n1", msg)

    # Reject invalid UTF-8, non-object JSON, and unknown RPC type tags.
    for bad in (b"\xff\xfe", b"[]", b'{"sender":"n1","msg":{"type":"bogus"}}'):
        with pytest.raises(ValueError):
            decode_rpc(bad)


async def test_tcp_transport_bidirectional_and_reconnect() -> None:
    """Verify 3-node loopback RPC mesh delivery and automatic reconnect after peer restart.

    Why this matters:
    In a real cluster, nodes crash and reboot onto the same host:port. The
    sender's background TCP task must detect the broken pipe, tear down the
    stale socket, reconnect after `reconnect_delay_s`, and resume delivering
    Raft RPCs without manual intervention.
    """
    received: dict[NodeId, list[tuple[NodeId, RpcMessage]]] = {"n1": [], "n2": [], "n3": []}
    event_done = asyncio.Event()

    # Bind to port 0 so the OS picks free ephemeral ports on loopback.
    t1 = AsyncioTcpTransport("n1", "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
    t2 = AsyncioTcpTransport("n2", "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
    t3 = AsyncioTcpTransport("n3", "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
    transports = {"n1": t1, "n2": t2, "n3": t3}

    for nid, t in transports.items():

        async def _handler(sender: NodeId, msg: RpcMessage, target: NodeId = nid) -> None:
            received[target].append((sender, msg))
            if sum(len(v) for v in received.values()) >= 3:
                event_done.set()

        t.set_handler(_handler)
        await t.start()

    try:
        # Wire up all peer addresses once ephemeral ports are bound.
        for nid, t in transports.items():
            for peer_id, peer_t in transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        # Send a ring of RPCs: n1 -> n2, n2 -> n3, n3 -> n1.
        t1.send("n2", RequestVoteRequest(1, "n1", 0, 0))
        t2.send("n3", RequestVoteResponse(1, True))
        t3.send("n1", AppendEntriesResponse(1, True, match_index=0))
        await asyncio.wait_for(event_done.wait(), timeout=2.0)

        assert received["n2"] == [("n1", RequestVoteRequest(1, "n1", 0, 0))]
        assert received["n3"] == [("n2", RequestVoteResponse(1, True))]
        assert received["n1"] == [("n3", AppendEntriesResponse(1, True, match_index=0))]

        # Stop & restart n2 on the exact same port -> n1 must detect EOF and reconnect.
        port_n2 = t2.bound_port
        await t2.stop()
        t2_re = AsyncioTcpTransport("n2", "127.0.0.1", port_n2, {}, reconnect_delay_s=0.02)
        got_after_restart = asyncio.Event()

        async def _h2(sender: NodeId, msg: RpcMessage) -> None:
            received["n2"].append((sender, msg))
            got_after_restart.set()

        t2_re.set_handler(_h2)
        await t2_re.start()
        try:
            # Periodic retries mirror Raft heartbeats (the first write after restart
            # may fail against the FIN'd old socket, triggering reconnect for the next).
            for seq in range(2, 12):
                if got_after_restart.is_set():
                    break
                t1.send("n2", AppendEntriesResponse(seq, True, match_index=1))
                try:
                    await asyncio.wait_for(got_after_restart.wait(), timeout=0.2)
                except TimeoutError:
                    continue
            assert got_after_restart.is_set()
        finally:
            await t2_re.stop()
    finally:
        for t in transports.values():
            await t.stop()


async def test_tcp_dead_peer_drops_without_blocking() -> None:
    """Verify sending to an unreachable peer drops excess frames instead of blocking or OOMing.

    Why this matters:
    In a 3-node cluster, one dead follower must never stall the leader's event
    loop or grow an unbounded outbound buffer. With `max_queue_size=4`, sending
    20 RPCs immediately completes synchronously and counts the dropped frames.
    """
    t = AsyncioTcpTransport(
        "n1",
        "127.0.0.1",
        0,
        {"dead": ("127.0.0.1", 1)},
        max_queue_size=4,
        reconnect_delay_s=0.5,
    )
    await t.start()
    try:
        for i in range(20):
            t.send("dead", RequestVoteRequest(i, "n1", 0, 0))
        # At most 4 messages fit in the queue (plus maybe 1 popped by the sender task).
        assert t.dropped_count >= 15
    finally:
        await t.stop()


async def test_tcp_oversized_frame_guard_does_not_crash_server() -> None:
    """Verify an oversized 4-byte length prefix closes only that bad connection.

    Why this matters:
    Without a `max_frame_bytes` check before `readexactly(length)`, a corrupt
    stream or malicious client advertising a 2 GiB frame could crash the Raft
    node with an Out-Of-Memory error. The server must reject the connection
    immediately and keep accepting healthy peer connections afterward.
    """
    t = AsyncioTcpTransport("n1", "127.0.0.1", 0, {}, max_frame_bytes=128)
    got_good = asyncio.Event()

    async def _handler(sender: NodeId, msg: RpcMessage) -> None:
        del sender, msg
        got_good.set()

    t.set_handler(_handler)
    await t.start()
    try:
        # Connect raw TCP and advertise a 1024-byte frame (> max_frame_bytes=128).
        reader, writer = await asyncio.open_connection("127.0.0.1", t.bound_port)
        writer.write(struct.pack(">I", 1024))
        await writer.drain()
        data = await reader.read(16)
        assert data == b""  # Server cleanly closed the bad connection (EOF).
        writer.close()
        await writer.wait_closed()

        # Verify the accept loop is still alive by delivering a valid RPC afterward.
        t.update_peer_addr("n1_self", ("127.0.0.1", t.bound_port))
        t.send("n1_self", RequestVoteResponse(1, True))
        await asyncio.wait_for(got_good.wait(), timeout=2.0)
    finally:
        await t.stop()
