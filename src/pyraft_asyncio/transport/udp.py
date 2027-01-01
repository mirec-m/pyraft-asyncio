"""Non-blocking asyncio UDP transport with automatic datagram fragmentation and reassembly.

Why UDP needs a 14-byte framing header for Raft:
  Unlike TCP's continuous byte stream, UDP sends standalone packets ("datagrams") with no
  handshake, no retransmission, and no ordering guarantee — packets can be dropped, duplicated,
  or arrive out of order. Most Raft RPCs (heartbeats, votes, small writes) easily fit inside a
  single ~1,400-byte UDP packet (below the standard 1,500-byte Ethernet MTU), but large
  ``InstallSnapshot`` chunks or big catch-up batches exceed a single datagram.

  Every UDP datagram therefore starts with a 14-byte big-endian header:

      +----------+-----------+----------+----------+-----------+--------------------+
      | magic 2B | msg_id 4B | part 2B  | total 2B | crc32 4B  | payload bytes...   |
      |  b"RU"   | (uint32)  | (0..N-1) | (1..N)   | (slice)   | (<= chunk size)    |
      +----------+-----------+----------+----------+-----------+--------------------+

  - **Fast path (``total_parts == 1``)**: normal RPCs fit in one datagram and are decoded
    immediately without touching the reassembly table.
  - **Fragmentation & out-of-order reassembly (``total_parts > 1``)**:
    ``send()`` slices an oversized RPC into ``total_parts`` packets that all share the same
    ``msg_id``, each tagged with its ``part_idx`` (``0 .. total_parts - 1``) and per-slice
    ``crc32``. Because UDP packets may arrive in *any* order (e.g., part 2, then 0, then 1),
    the receiver stores each verified slice in ``entry.parts[part_idx]`` keyed by
    ``(sender_addr, msg_id)``. As soon as ``len(entry.parts) == entry.total_parts``, it
    stitches them back together in exact ``0 .. total_parts - 1`` order and decodes the RPC.
  - **Dropped fragments & memory safety**:
    UDP never retransmits lost packets; if even one fragment drops, the message cannot finish.
    Incomplete entries expire automatically after ``reassembly_timeout_s`` (swept on incoming
    multi-part datagrams and checked on lookup so stale fragments never splice across restarts),
    and total buffered memory (including per-fragment Python dict overhead) is capped by
    ``max_inflight_reassemblies`` and ``max_reassembly_bytes``.
  - **Practical note on ``RaftConfig.snapshot_chunk_bytes`` over lossy UDP networks**:
    Snapshot bytes are base64-encoded (~33% overhead) before fragmentation. At the default
    ``snapshot_chunk_bytes = 1 MiB``, one ``InstallSnapshotRequest`` (~1.4 MB JSON/base64)
    splits into **~1,000 UDP packets** (~1,386 B payload each). On a lossy WAN with even 1%
    packet loss, the chance of all ~1,000 fragments surviving intact is ``0.99^1000 ~= 0.004%``,
    so snapshot streaming will stall repeatedly. Over lossy networks, either lower
    ``RaftConfig.snapshot_chunk_bytes`` (for example, 8-32 KiB) or use ``AsyncioTcpTransport``
    so the OS TCP stack retransmits individual lost packets automatically.
  - **Clean error handling**: sending UDP to a stopped localhost peer triggers ICMP "port
    unreachable" notifications via ``error_received()``; we count and ignore them cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import random
import struct
import time
import zlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

from pyraft_asyncio.interfaces import Transport
from pyraft_asyncio.transport.codec import decode_rpc, encode_rpc
from pyraft_asyncio.types import NodeId, RpcMessage

_MAGIC = b"RU"  # "Raft UDP"
_HEADER_STRUCT = struct.Struct(">2sIHHI")  # (magic, msg_id, part_idx, total_parts, crc32)
_HEADER_SIZE = _HEADER_STRUCT.size  # 14 bytes
# Per-fragment overhead charged against max_reassembly_bytes so 1-byte chunk floods cannot
# amplify Python dict/bytes heap memory far beyond the configured byte budget.
_PART_OVERHEAD_BYTES = 128
_LOGGER = logging.getLogger(__name__)


@dataclass
class _ReassemblyEntry:
    """In-progress multi-packet message waiting for all parts to arrive."""

    total_parts: int
    created_at: float
    parts: dict[int, bytes] = field(default_factory=dict)
    total_bytes: int = 0
    accounted_bytes: int = 0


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
    """Drop-in fire-and-forget UDP RPC transport for Raft nodes.

    Supports ``async with AsyncioUdpTransport(...)`` for automatic ``start()`` / ``stop()``.
    """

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
        max_reassembly_bytes: int = 64 * 1024 * 1024,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not (0 <= listen_port <= 65535):
            raise ValueError("listen_port must be in [0, 65535]")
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
        if max_reassembly_bytes <= 0:
            raise ValueError("max_reassembly_bytes must be > 0")

        self.node_id = node_id
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._peer_addrs: dict[NodeId, tuple[str, int]] = dict(peer_addrs)
        self._max_chunk_bytes = max_datagram_bytes - _HEADER_SIZE
        self._max_message_bytes = max_message_bytes
        self._reassembly_timeout_s = reassembly_timeout_s
        self._max_inflight_reassemblies = max_inflight_reassemblies
        self._max_reassembly_bytes = max_reassembly_bytes
        self._clock = clock if clock is not None else time.monotonic

        self._handler: Callable[[NodeId, RpcMessage], Awaitable[None]] | None = None
        self._transport: asyncio.DatagramTransport | None = None
        self._bound_port: int | None = None
        self._recv_queue: asyncio.Queue[tuple[NodeId, RpcMessage] | None] = asyncio.Queue(
            maxsize=max_recv_queue_size
        )
        self._dispatch_task: asyncio.Task[None] | None = None
        # Insertion-ordered table for O(1) oldest eviction; keyed by (addr, msg_id) because the
        # Raft sender NodeId lives inside the JSON payload and isn't known until reassembled.
        self._reassembly: OrderedDict[tuple[tuple[str, int], int], _ReassemblyEntry] = OrderedDict()
        self._reassembly_bytes: int = 0
        # Start from a random 32-bit offset so restarting a node on the same port doesn't collide
        # with in-flight msg_id=1..k fragments still sitting in a peer's reassembly table.
        self._next_msg_id: int = random.getrandbits(32)
        self._lifecycle_lock = asyncio.Lock()
        self._stopping = False

        self.dropped_count: int = 0
        self.fragmented_count: int = 0
        self.error_count: int = 0

    @property
    def bound_port(self) -> int:
        """UDP port the socket is currently bound to (raises ``RuntimeError`` if stopped)."""
        if self._bound_port is None:
            raise RuntimeError("Transport has not been started")
        return self._bound_port

    @property
    def inflight_reassemblies(self) -> int:
        """Number of incomplete multi-part UDP messages currently buffered (diagnostic helper)."""
        return len(self._reassembly)

    def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
        """Register or update a peer's ``(host, port)`` UDP address."""
        self._peer_addrs[peer_id] = addr

    def remove_peer_addr(self, peer_id: NodeId) -> None:
        """Remove a peer's UDP address."""
        self._peer_addrs.pop(peer_id, None)

    def set_handler(self, handler: Callable[[NodeId, RpcMessage], Awaitable[None]]) -> None:
        """Register the async callback invoked for each decoded incoming peer RPC."""
        self._handler = handler

    async def start(self) -> None:
        """Bind the UDP socket and start the receive-dispatch loop (idempotent)."""
        async with self._lifecycle_lock:
            if self._transport is not None:
                return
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
        """Close the UDP socket and stop the receive-dispatch loop (idempotent)."""
        async with self._lifecycle_lock:
            self._stopping = True
            if self._transport is not None:
                self._transport.close()
                self._transport = None
            if self._dispatch_task is not None:
                self._dispatch_task.cancel()
                await asyncio.gather(self._dispatch_task, return_exceptions=True)
                self._dispatch_task = None
            self._bound_port = None
            self._reassembly.clear()
            self._reassembly_bytes = 0

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    def send(self, peer_id: NodeId, message: RpcMessage) -> None:
        """Encode and send an RPC via UDP without waiting, fragmenting oversized messages.

        Note: each fragment carries up to ``max_datagram_bytes - 14`` payload bytes (1,386 B
        by default). A 1 MiB ``InstallSnapshot`` chunk (~1.4 MB after base64) therefore fans
        out into ~1,000 UDP datagrams; lower ``RaftConfig.snapshot_chunk_bytes`` or use TCP
        on lossy links so a single dropped datagram does not discard the whole chunk.
        """
        addr = self._peer_addrs.get(peer_id)
        if addr is None or self._transport is None or self._stopping:
            self.dropped_count += 1
            if addr is None:
                _LOGGER.debug("UDP %s dropping RPC to unknown peer %r", self.node_id, peer_id)
            return

        payload = encode_rpc(self.node_id, message)
        if len(payload) > self._max_message_bytes:
            self.dropped_count += 1
            _LOGGER.warning(
                "UDP %s dropping oversized message (%d bytes > max_message_bytes=%d) to %r",
                self.node_id,
                len(payload),
                self._max_message_bytes,
                peer_id,
            )
            return

        # Split into 1 or more packets; total_parts is encoded in a 16-bit header field (<= 65535).
        chunk_size = self._max_chunk_bytes
        total_parts = max(1, (len(payload) + chunk_size - 1) // chunk_size)
        if total_parts > 0xFFFF:
            self.dropped_count += 1
            return
        if total_parts > 1:
            self.fragmented_count += 1

        # Wrap-around 32-bit message ID shared by all fragments of this single RPC.
        self._next_msg_id = (self._next_msg_id + 1) & 0xFFFFFFFF
        msg_id = self._next_msg_id

        for part_idx in range(total_parts):
            start = part_idx * chunk_size
            chunk = payload[start : start + chunk_size]
            crc = zlib.crc32(chunk)
            packet = _HEADER_STRUCT.pack(_MAGIC, msg_id, part_idx, total_parts, crc) + chunk
            try:
                self._transport.sendto(packet, addr)
            except OSError:
                self.dropped_count += 1
                return

    def _delete_reassembly(self, key: tuple[tuple[str, int], int]) -> None:
        """Remove a reassembly entry and release its accounted bytes from the global budget."""
        entry = self._reassembly.pop(key, None)
        if entry is not None:
            self._reassembly_bytes = max(0, self._reassembly_bytes - entry.accounted_bytes)

    def _evict_stale_reassemblies(self, now: float) -> None:
        """Drop expired incomplete messages (e.g., lost fragment) from the oldest end."""
        cutoff = now - self._reassembly_timeout_s
        while self._reassembly:
            oldest_key, oldest_entry = next(iter(self._reassembly.items()))
            if oldest_entry.created_at < cutoff:
                self._delete_reassembly(oldest_key)
            else:
                break

    def _on_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        """Validate one incoming UDP datagram, reassemble out-of-order parts, and enqueue."""
        if self._stopping or len(data) < _HEADER_SIZE:
            return
        magic, msg_id, part_idx, total_parts, expected_crc = _HEADER_STRUCT.unpack(
            data[:_HEADER_SIZE]
        )
        if magic != _MAGIC or total_parts == 0 or part_idx >= total_parts:
            return

        chunk = data[_HEADER_SIZE:]
        if zlib.crc32(chunk) != expected_crc:
            return

        # Fast path: single-packet RPC (no reassembly table touched).
        if total_parts == 1:
            self._decode_and_enqueue(chunk)
            return

        # Reject zero-length chunks in multi-part messages to prevent 65k empty-part dict bombs.
        if not chunk:
            return

        now = self._clock()
        self._evict_stale_reassemblies(now)

        key = (addr, msg_id)
        entry = self._reassembly.get(key)
        if entry is not None and (now - entry.created_at) > self._reassembly_timeout_s:
            # Never splice fragments into an expired entry (e.g., if a peer restarted).
            self._delete_reassembly(key)
            entry = None

        if entry is None:
            while len(self._reassembly) >= self._max_inflight_reassemblies:
                oldest_key, _ = next(iter(self._reassembly.items()))
                self._delete_reassembly(oldest_key)
            entry = _ReassemblyEntry(total_parts=total_parts, created_at=now)
            self._reassembly[key] = entry
        elif entry.total_parts != total_parts:
            # Conflicting header for the same (addr, msg_id); discard safely.
            self._delete_reassembly(key)
            return

        # Store this fragment at its part_idx slot (fragments can arrive in any order; duplicate
        # deliveries of the same part_idx are ignored idempotently).
        if part_idx not in entry.parts:
            if entry.total_bytes + len(chunk) > self._max_message_bytes:
                self._delete_reassembly(key)
                return
            part_cost = len(chunk) + _PART_OVERHEAD_BYTES
            # Enforce global byte budget (payload + per-fragment dict overhead) across all entries.
            while (
                self._reassembly_bytes + part_cost > self._max_reassembly_bytes
                and len(self._reassembly) > 1
            ):
                oldest_key, _ = next(iter(self._reassembly.items()))
                if oldest_key == key:
                    break
                self._delete_reassembly(oldest_key)
            if self._reassembly_bytes + part_cost > self._max_reassembly_bytes:
                self._delete_reassembly(key)
                return
            entry.parts[part_idx] = chunk
            entry.total_bytes += len(chunk)
            entry.accounted_bytes += part_cost
            self._reassembly_bytes += part_cost

        # Once all parts 0..total_parts-1 have arrived, stitch them back in exact index order.
        if len(entry.parts) == entry.total_parts:
            self._delete_reassembly(key)
            full_payload = b"".join(entry.parts[i] for i in range(entry.total_parts))
            self._decode_and_enqueue(full_payload)

    def _decode_and_enqueue(self, payload: bytes) -> None:
        try:
            sender, message = decode_rpc(payload)
        except ValueError as exc:
            _LOGGER.warning("UDP %s dropping malformed RPC: %s", self.node_id, exc)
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
                try:
                    await self._handler(sender, message)
                except Exception:
                    _LOGGER.exception(
                        "UDP %s RPC handler failed for message from %r",
                        self.node_id,
                        sender,
                    )
