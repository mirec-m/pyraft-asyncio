"""Non-blocking asyncio UDP transport with automatic datagram fragmentation and reassembly.

Why UDP needs a tiny framing header for Raft:
  UDP sends standalone packets ("datagrams") instead of a continuous byte stream. Most Raft
  messages (heartbeats, votes, normal writes) easily fit inside a single UDP packet (~1,400 B),
  but large snapshots or big catch-up batches can exceed UDP's maximum packet size.

  Every UDP packet therefore starts with a 14-byte header:

      +----------+-----------+----------+----------+-----------+--------------------+
      | magic 2B | msg_id 4B | part 2B  | total 2B | crc32 4B  | payload bytes...   |
      |  b"RU"   | (uint32)  | (0..N-1) | (1..N)   | (slice)   | (<= chunk size)    |
      +----------+-----------+----------+----------+-----------+--------------------+

  - **Fast path (total == 1)**: normal RPCs fit in one packet and are decoded immediately with
    zero reassembly overhead.
  - **Large messages (total > 1)**: ``send()`` splits oversized RPCs (such as snapshots or
    large log batches) across multiple packets; the receiver reassembles them in memory.
  - **Lost packets & memory safety**: UDP does not retransmit lost packets. Incomplete
    multi-packet messages expire after ``reassembly_timeout_s`` (and the reassembly table is
    bounded), while Raft's own heartbeat/election timers naturally retry anything dropped.
  - **Clean error handling**: sending to a stopped peer on localhost triggers ICMP "port
    unreachable" notifications via ``error_received()``; we count and ignore them cleanly.
"""

from __future__ import annotations

import asyncio
import struct
import time
import zlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from raft.interfaces import Transport
from raft.transport.codec import decode_rpc, encode_rpc
from raft.types import NodeId, RpcMessage

_MAGIC = b"RU"  # "Raft UDP"
_HEADER_STRUCT = struct.Struct(">2sIHHI")  # (magic, msg_id, part_idx, total_parts, crc32)
_HEADER_SIZE = _HEADER_STRUCT.size  # 14 bytes


@dataclass
class _ReassemblyEntry:
    """In-progress multi-packet message waiting for all parts to arrive."""

    total_parts: int
    created_at: float
    parts: dict[int, bytes] = field(default_factory=dict)
    total_bytes: int = 0


class _UdpProtocol(asyncio.DatagramProtocol):
    """Bridges asyncio's callback-based UDP socket to AsyncioUdpTransport."""

    def __init__(self, owner: AsyncioUdpTransport) -> None:
        self._owner = owner

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._owner._on_datagram(data, addr)

    def error_received(self, exc: Exception) -> None:
        # On Linux/macOS, sending UDP to a stopped localhost peer triggers transient
        # ConnectionRefusedError (ICMP port unreachable). Count it quietly and keep running.
        self._owner.error_count += 1


class AsyncioUdpTransport(Transport):
    """Drop-in fire-and-forget UDP RPC transport for Raft nodes."""

    def __init__(
        self,
        node_id: NodeId,
        listen_host: str,
        listen_port: int,
        peer_addrs: Mapping[NodeId, tuple[str, int]],
        *,
        max_datagram_bytes: int = 1400,
        max_message_bytes: int = 16 * 1024 * 1024,
        max_recv_queue_size: int = 1024,
        reassembly_timeout_s: float = 2.0,
        max_inflight_reassemblies: int = 256,
    ) -> None:
        if max_datagram_bytes <= _HEADER_SIZE:
            raise ValueError(f"max_datagram_bytes must be > {_HEADER_SIZE}")
        if max_message_bytes <= 0:
            raise ValueError("max_message_bytes must be > 0")
        if max_recv_queue_size <= 0:
            raise ValueError("max_recv_queue_size must be > 0")
        if reassembly_timeout_s <= 0:
            raise ValueError("reassembly_timeout_s must be > 0")
        if max_inflight_reassemblies <= 0:
            raise ValueError("max_inflight_reassemblies must be > 0")

        self.node_id = node_id
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._peer_addrs: dict[NodeId, tuple[str, int]] = dict(peer_addrs)
        self._max_chunk_bytes = max_datagram_bytes - _HEADER_SIZE
        self._max_message_bytes = max_message_bytes
        self._reassembly_timeout_s = reassembly_timeout_s
        self._max_inflight_reassemblies = max_inflight_reassemblies

        self._handler: Callable[[NodeId, RpcMessage], Awaitable[None]] | None = None
        self._transport: asyncio.DatagramTransport | None = None
        self._bound_port: int | None = None
        self._recv_queue: asyncio.Queue[tuple[NodeId, RpcMessage] | None] = asyncio.Queue(
            maxsize=max_recv_queue_size
        )
        self._dispatch_task: asyncio.Task[None] | None = None
        self._reassembly: dict[tuple[tuple[str, int], int], _ReassemblyEntry] = {}
        self._next_msg_id: int = 0
        self._stopping = False

        self.dropped_count: int = 0
        self.fragmented_count: int = 0
        self.error_count: int = 0

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("Transport has not been started")
        return self._bound_port

    def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
        """Update (or register) a peer's UDP address (useful with ephemeral port 0 or join)."""
        self._peer_addrs[peer_id] = addr

    def set_handler(self, handler: Callable[[NodeId, RpcMessage], Awaitable[None]]) -> None:
        self._handler = handler

    async def start(self) -> None:
        self._stopping = False
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _UdpProtocol(self),
            local_addr=(self._listen_host, self._listen_port),
        )
        self._transport = transport
        sockname = transport.get_extra_info("sockname")
        if sockname is not None:
            self._bound_port = int(sockname[1])
        self._recv_queue = asyncio.Queue(maxsize=self._recv_queue.maxsize)
        self._dispatch_task = asyncio.create_task(
            self._dispatch_loop(),
            name=f"raft-udp-recv-{self.node_id}",
        )

    async def stop(self) -> None:
        self._stopping = True
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        if self._dispatch_task is not None:
            self._dispatch_task.cancel()
            await asyncio.gather(self._dispatch_task, return_exceptions=True)
            self._dispatch_task = None
        self._reassembly.clear()

    def send(self, peer_id: NodeId, message: RpcMessage) -> None:
        """Encode and send an RPC via UDP without waiting, splitting large messages into chunks."""
        addr = self._peer_addrs.get(peer_id)
        if addr is None or self._transport is None or self._stopping:
            self.dropped_count += 1
            return

        payload = encode_rpc(self.node_id, message)
        if len(payload) > self._max_message_bytes:
            self.dropped_count += 1
            return

        # Split into 1 or more packets that fit within max_datagram_bytes.
        chunk_size = self._max_chunk_bytes
        total_parts = max(1, (len(payload) + chunk_size - 1) // chunk_size)
        if total_parts > 0xFFFF:
            self.dropped_count += 1
            return
        if total_parts > 1:
            self.fragmented_count += 1

        self._next_msg_id = (self._next_msg_id + 1) & 0xFFFFFFFF
        msg_id = self._next_msg_id

        for part_idx in range(total_parts):
            start = part_idx * chunk_size
            chunk = payload[start : start + chunk_size]
            crc = zlib.crc32(chunk) & 0xFFFFFFFF
            packet = _HEADER_STRUCT.pack(_MAGIC, msg_id, part_idx, total_parts, crc) + chunk
            try:
                self._transport.sendto(packet, addr)
            except OSError:
                self.dropped_count += 1
                return

    def _evict_stale_reassemblies(self, now: float) -> None:
        """Drop expired incomplete messages so lost fragments never leak memory."""
        cutoff = now - self._reassembly_timeout_s
        expired = [k for k, entry in self._reassembly.items() if entry.created_at < cutoff]
        for k in expired:
            del self._reassembly[k]

    def _on_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        if self._stopping or len(data) < _HEADER_SIZE:
            return
        magic, msg_id, part_idx, total_parts, expected_crc = _HEADER_STRUCT.unpack(
            data[:_HEADER_SIZE]
        )
        if magic != _MAGIC or total_parts == 0 or part_idx >= total_parts:
            return

        chunk = data[_HEADER_SIZE:]
        if (zlib.crc32(chunk) & 0xFFFFFFFF) != expected_crc:
            return

        # Fast path: single-packet RPC (no reassembly table touched).
        if total_parts == 1:
            self._decode_and_enqueue(chunk)
            return

        now = time.monotonic()
        if len(self._reassembly) >= self._max_inflight_reassemblies:
            self._evict_stale_reassemblies(now)

        key = (addr, msg_id)
        entry = self._reassembly.get(key)
        if entry is None:
            if len(self._reassembly) >= self._max_inflight_reassemblies:
                # Still full after evicting expired entries -> drop oldest incomplete message.
                oldest_key = min(self._reassembly, key=lambda k: self._reassembly[k].created_at)
                del self._reassembly[oldest_key]
            entry = _ReassemblyEntry(total_parts=total_parts, created_at=now)
            self._reassembly[key] = entry
        elif entry.total_parts != total_parts:
            # Conflicting header for the same (addr, msg_id); discard safely.
            del self._reassembly[key]
            return

        if part_idx not in entry.parts:
            if entry.total_bytes + len(chunk) > self._max_message_bytes:
                del self._reassembly[key]
                return
            entry.parts[part_idx] = chunk
            entry.total_bytes += len(chunk)

        if len(entry.parts) == entry.total_parts:
            del self._reassembly[key]
            full_payload = b"".join(entry.parts[i] for i in range(entry.total_parts))
            self._decode_and_enqueue(full_payload)

    def _decode_and_enqueue(self, payload: bytes) -> None:
        try:
            sender, message = decode_rpc(payload)
        except ValueError:
            return
        try:
            self._recv_queue.put_nowait((sender, message))
        except asyncio.QueueFull:
            self.dropped_count += 1

    async def _dispatch_loop(self) -> None:
        """Deliver received RPCs to the registered async handler one by one in arrival order."""
        while not self._stopping:
            item = await self._recv_queue.get()
            if item is None or self._stopping:
                break
            sender, message = item
            if self._handler is not None:
                await self._handler(sender, message)
