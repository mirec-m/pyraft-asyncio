"""TCP network transport for Raft nodes using length-prefixed framing.

Why TCP needs length-prefixed framing:
    Unlike UDP (which delivers discrete packets), TCP exposes a **continuous byte stream**
    with no built-in message boundaries. A single 500-byte ``write()`` might arrive at the
    receiver in two separate reads of 200 and 300 bytes, or two back-to-back RPCs might arrive
    glued together in one read. To recover exact RPC boundaries, every message is prefixed with
    a 4-byte big-endian unsigned integer length header:

        +--------------------+---------------------------------------------+
        | frame_len (4B)     |   JSON/base64 encoded RPC (raft.transport)  |
        | (big-endian uint)  |              (frame_len bytes)              |
        +--------------------+---------------------------------------------+

    The receiver simply calls ``reader.readexactly(4)`` to learn ``frame_len``, and then calls
    ``reader.readexactly(frame_len)`` to collect the exact bytes of one complete RPC.

Connection topology:
    Each node opens one outgoing TCP connection per peer (managed by its own background
    ``_sender_loop`` task) and listens on a server socket for incoming peer connections.

Key design choices for Raft:
  - **Fire-and-forget ``send()`` with per-peer bounded queues (backpressure)**:
    A hung, slow, or network-partitioned peer must NEVER freeze the Raft actor loop while it
    talks to healthy peers. ``send()`` is synchronous: it encodes the frame and pushes it into
    that peer's bounded ``asyncio.Queue`` (capped by both ``max_queue_size`` message count and
    ``max_queue_bytes`` total bytes). If the queue is full or the frame exceeds
    ``max_frame_bytes``, ``send()`` drops the frame immediately and increments
    ``dropped_count`` — Raft recovers naturally on its next heartbeat or election timer.
  - **Lazy connect & automatic reconnection**:
    Each peer's ``_sender_loop`` opens a TCP socket on demand when the first message arrives
    (with ``connect_timeout_s``). On any connect/write/drain error or timeout, it immediately
    aborts the dead socket (``transport.abort()``), flushes stale queued frames so retries send
    up-to-date Raft state instead of old backlog, sleeps ``reconnect_delay_s``, and reconnects
    automatically on the next message. Changing a peer's address via ``update_peer_addr()``
    cancels and restarts that peer's sender loop so it connects to the new endpoint cleanly.
  - **Clean shutdown order**:
    In Python 3.12+, ``server.wait_closed()`` waits until every open incoming connection
    handler finishes. Because peers keep sockets open between RPCs, ``stop()`` cancels and
    awaits all sender and connection tasks *before* calling ``wait_closed()`` so shutdown never
    hangs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
from collections.abc import Awaitable, Callable, Mapping
from types import TracebackType
from typing import Self

from pyraft_asyncio.interfaces import Transport
from pyraft_asyncio.transport.codec import decode_rpc, encode_rpc
from pyraft_asyncio.types import NodeId, RpcMessage

# 4-byte big-endian unsigned integer header giving the exact byte length of each TCP frame.
_LEN_STRUCT = struct.Struct(">I")
_MAX_UINT32 = (1 << 32) - 1
_LOGGER = logging.getLogger(__name__)


class AsyncioTcpTransport(Transport):
    """Non-blocking fire-and-forget TCP RPC transport for Raft nodes.

    Supports ``async with AsyncioTcpTransport(...)`` for automatic ``start()`` / ``stop()``.
    """

    def __init__(
        self,
        node_id: NodeId,
        listen_host: str,
        listen_port: int,
        peer_addrs: Mapping[NodeId, tuple[str, int]],
        *,
        max_queue_size: int = 256,
        max_frame_bytes: int = 16 * 1024 * 1024,
        reconnect_delay_s: float = 0.05,
        max_connections: int = 128,
        max_queue_bytes: int = 64 * 1024 * 1024,
        connect_timeout_s: float = 5.0,
        write_timeout_s: float = 5.0,
        read_timeout_s: float | None = 30.0,
    ) -> None:
        if not (0 <= listen_port <= 65535):
            raise ValueError("listen_port must be in [0, 65535]")
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be > 0")
        if not (0 < max_frame_bytes <= _MAX_UINT32):
            raise ValueError(f"max_frame_bytes must be in (0, {_MAX_UINT32}]")
        if reconnect_delay_s < 0:
            raise ValueError("reconnect_delay_s must be >= 0")
        if max_connections <= 0:
            raise ValueError("max_connections must be > 0")
        if max_queue_bytes <= 0:
            raise ValueError("max_queue_bytes must be > 0")
        if connect_timeout_s <= 0:
            raise ValueError("connect_timeout_s must be > 0")
        if write_timeout_s <= 0:
            raise ValueError("write_timeout_s must be > 0")
        if read_timeout_s is not None and read_timeout_s <= 0:
            raise ValueError("read_timeout_s must be > 0 or None")

        self.node_id = node_id
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._peer_addrs: dict[NodeId, tuple[str, int]] = dict(peer_addrs)
        self._max_queue_size = max_queue_size
        self._max_frame_bytes = max_frame_bytes
        self._reconnect_delay_s = reconnect_delay_s
        self._max_connections = max_connections
        self._max_queue_bytes = max_queue_bytes
        self._connect_timeout_s = connect_timeout_s
        self._write_timeout_s = write_timeout_s
        self._read_timeout_s = read_timeout_s

        self._handler: Callable[[NodeId, RpcMessage], Awaitable[None]] | None = None
        self._server: asyncio.Server | None = None
        self._bound_port: int | None = None
        self._queues: dict[NodeId, asyncio.Queue[bytes]] = {
            peer: asyncio.Queue(maxsize=max_queue_size) for peer in self._peer_addrs
        }
        self._queued_bytes: dict[NodeId, int] = dict.fromkeys(self._peer_addrs, 0)
        self._sender_tasks: dict[NodeId, asyncio.Task[None]] = {}
        self._dying_tasks: set[asyncio.Task[None]] = set()
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._lifecycle_lock = asyncio.Lock()
        self._stopping = False
        self.dropped_count: int = 0

    def _retire_sender_task(self, task: asyncio.Task[None]) -> None:
        """Cancel a replaced/removed sender task and track it until done so stop() awaits it."""
        self._dying_tasks.add(task)
        task.add_done_callback(self._dying_tasks.discard)
        task.cancel()

    @staticmethod
    def _abort_writer(writer: asyncio.StreamWriter) -> None:
        """Force-close a TCP writer immediately without hanging on buffered unsent bytes."""
        writer.transport.abort()

    @property
    def bound_port(self) -> int:
        """TCP port the server socket is currently bound to (raises ``RuntimeError`` if stopped)."""
        if self._bound_port is None:
            raise RuntimeError("Transport has not been started")
        return self._bound_port

    def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
        """Register or update a peer's ``(host, port)`` TCP address.

        If the peer already has an open outgoing connection to a different address, its
        sender loop closes the old socket and reconnects to ``addr`` on the next message.
        """
        prev_addr = self._peer_addrs.get(peer_id)
        self._peer_addrs[peer_id] = addr
        if peer_id not in self._queues:
            self._queues[peer_id] = asyncio.Queue(maxsize=self._max_queue_size)
            self._queued_bytes[peer_id] = 0
            if self._server is not None and not self._stopping:
                self._sender_tasks[peer_id] = asyncio.create_task(
                    self._sender_loop(peer_id),
                    name=f"raft-tcp-send-{self.node_id}-{peer_id}",
                )
        elif prev_addr != addr and self._server is not None and not self._stopping:
            # Restart sender loop so the old socket closes and reconnects on the next message.
            old_task = self._sender_tasks.pop(peer_id, None)
            if old_task is not None:
                self._retire_sender_task(old_task)
            self._sender_tasks[peer_id] = asyncio.create_task(
                self._sender_loop(peer_id),
                name=f"raft-tcp-send-{self.node_id}-{peer_id}",
            )

    def remove_peer_addr(self, peer_id: NodeId) -> None:
        """Remove a peer's TCP address, cancel its sender loop, and drop its outbound queue."""
        self._peer_addrs.pop(peer_id, None)
        self._queues.pop(peer_id, None)
        self._queued_bytes.pop(peer_id, None)
        task = self._sender_tasks.pop(peer_id, None)
        if task is not None:
            self._retire_sender_task(task)

    def set_handler(self, handler: Callable[[NodeId, RpcMessage], Awaitable[None]]) -> None:
        """Register the async callback invoked for each decoded incoming peer RPC."""
        self._handler = handler

    async def start(self) -> None:
        """Bind the TCP listener and start per-peer sender loops (idempotent)."""
        async with self._lifecycle_lock:
            if self._server is not None:
                return
            self._stopping = False
            self._server = await asyncio.start_server(
                self._handle_client,
                self._listen_host,
                self._listen_port,
            )
            sockets = self._server.sockets
            if sockets:
                self._bound_port = int(sockets[0].getsockname()[1])
            for peer_id in self._peer_addrs:
                self._sender_tasks[peer_id] = asyncio.create_task(
                    self._sender_loop(peer_id),
                    name=f"raft-tcp-send-{self.node_id}-{peer_id}",
                )

    async def stop(self) -> None:
        """Stop listening, cancel sender/client tasks, and release sockets (idempotent)."""
        async with self._lifecycle_lock:
            self._stopping = True
            if self._server is not None:
                self._server.close()

            # Cancel & wait for all active sender, retiring, and incoming-connection tasks
            # BEFORE calling server.wait_closed(). In Python 3.12+, wait_closed() waits until
            # every open peer handler exits, so leaving idle sockets open would hang shutdown.
            all_tasks: list[asyncio.Task[None]] = [
                *self._sender_tasks.values(),
                *self._dying_tasks,
                *self._conn_tasks,
            ]
            for task in all_tasks:
                task.cancel()
            if all_tasks:
                await asyncio.gather(*all_tasks, return_exceptions=True)
            self._sender_tasks.clear()
            self._dying_tasks.clear()
            self._conn_tasks.clear()

            if self._server is not None:
                await self._server.wait_closed()
                self._server = None
            self._bound_port = None
            for peer_id, q in self._queues.items():
                while not q.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                self._queued_bytes[peer_id] = 0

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
        """Enqueue a length-prefixed RPC without blocking (fire-and-forget).

        Drops the message and increments ``dropped_count`` if the peer is unknown, the frame
        exceeds ``max_frame_bytes``, or the peer's bounded queue is full (backpressure).
        """
        queue = self._queues.get(peer_id)
        if queue is None or self._stopping:
            self.dropped_count += 1
            if queue is None:
                _LOGGER.debug("TCP %s dropping RPC to unknown peer %r", self.node_id, peer_id)
            return
        payload = encode_rpc(self.node_id, message)
        if len(payload) > self._max_frame_bytes:
            self.dropped_count += 1
            _LOGGER.warning(
                "TCP %s dropping oversized frame (%d bytes > max_frame_bytes=%d) to %r",
                self.node_id,
                len(payload),
                self._max_frame_bytes,
                peer_id,
            )
            return
        # Prepend the 4-byte big-endian length prefix so the receiver knows the frame boundary.
        frame = _LEN_STRUCT.pack(len(payload)) + payload
        if self._queued_bytes.get(peer_id, 0) + len(frame) > self._max_queue_bytes:
            self.dropped_count += 1
            return
        try:
            queue.put_nowait(frame)
            self._queued_bytes[peer_id] = self._queued_bytes.get(peer_id, 0) + len(frame)
        except asyncio.QueueFull:
            self.dropped_count += 1

    async def _read_exact_with_timeout(
        self,
        reader: asyncio.StreamReader,
        n: int,
    ) -> bytes:
        """Read exactly ``n`` bytes from the TCP stream, bounding idle/stalled reads."""
        coro = reader.readexactly(n)
        if self._read_timeout_s is None:
            return await coro
        return await asyncio.wait_for(coro, timeout=self._read_timeout_s)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Read length-prefixed frames from one incoming peer socket until closed or invalid."""
        task = asyncio.current_task()
        if len(self._conn_tasks) >= self._max_connections:
            _LOGGER.warning(
                "TCP %s rejecting excess incoming connection (max_connections=%d)",
                self.node_id,
                self._max_connections,
            )
            writer.close()
            with contextlib.suppress(OSError, ConnectionError):
                await writer.wait_closed()
            return
        if task is not None:
            self._conn_tasks.add(task)
        try:
            while not self._stopping:
                # Step 1: Read the 4-byte length prefix to determine where the message ends.
                try:
                    header = await self._read_exact_with_timeout(reader, _LEN_STRUCT.size)
                except (asyncio.IncompleteReadError, TimeoutError, ConnectionError, OSError):
                    break
                (frame_len,) = _LEN_STRUCT.unpack(header)
                # Close the connection on empty or oversized frames (a TCP byte stream cannot
                # be resynchronized after a corrupt length header).
                if frame_len == 0 or frame_len > self._max_frame_bytes:
                    _LOGGER.warning(
                        "TCP %s closing peer connection on invalid frame_len=%d",
                        self.node_id,
                        frame_len,
                    )
                    break
                # Step 2: Read the exact frame_len payload bytes and decode the JSON RPC.
                try:
                    payload = await self._read_exact_with_timeout(reader, frame_len)
                except (asyncio.IncompleteReadError, TimeoutError, ConnectionError, OSError):
                    break
                try:
                    sender, message = decode_rpc(payload)
                except ValueError as exc:
                    _LOGGER.warning("TCP %s closing peer on malformed RPC: %s", self.node_id, exc)
                    break
                if self._handler is not None:
                    await self._handler(sender, message)
        finally:
            self._abort_writer(writer)
            if task is not None:
                self._conn_tasks.discard(task)

    def _drain_stale_queue(self, peer_id: NodeId, queue: asyncio.Queue[bytes]) -> None:
        """Drop queued stale frames after a connection failure so retries send fresh Raft state."""
        while not queue.empty():
            try:
                stale = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self._queued_bytes[peer_id] = max(0, self._queued_bytes.get(peer_id, 0) - len(stale))
            self.dropped_count += 1

    async def _sender_loop(self, peer_id: NodeId) -> None:
        """Background per-peer worker that connects on demand and auto-reconnects on errors."""
        queue = self._queues.get(peer_id)
        if queue is None:
            return
        writer: asyncio.StreamWriter | None = None
        connected_addr: tuple[str, int] | None = None
        try:
            while not self._stopping and peer_id in self._peer_addrs:
                frame = await queue.get()
                self._queued_bytes[peer_id] = max(
                    0, self._queued_bytes.get(peer_id, 0) - len(frame)
                )
                if self._stopping or peer_id not in self._peer_addrs:
                    break

                # If the peer moved to a new (host, port), drop the old TCP connection first.
                target_addr = self._peer_addrs[peer_id]
                if writer is not None and connected_addr != target_addr:
                    self._abort_writer(writer)
                    writer = None
                    connected_addr = None

                # Lazy connect: open the TCP socket only when there is actually a frame to send.
                if writer is None:
                    host, port = target_addr
                    try:
                        _, writer = await asyncio.wait_for(
                            asyncio.open_connection(host, port),
                            timeout=self._connect_timeout_s,
                        )
                        connected_addr = target_addr
                    except (OSError, TimeoutError):
                        self.dropped_count += 1
                        self._drain_stale_queue(peer_id, queue)
                        await asyncio.sleep(self._reconnect_delay_s)
                        continue
                try:
                    writer.write(frame)
                    await asyncio.wait_for(writer.drain(), timeout=self._write_timeout_s)
                except (OSError, ConnectionError, TimeoutError):
                    self.dropped_count += 1
                    # Abort immediately rather than graceful close()+wait_closed(): if drain()
                    # timed out on a zero-window/blackholed peer, unsent bytes remain in the
                    # transport buffer and wait_closed() would hang until OS TCP retries exhaust.
                    self._abort_writer(writer)
                    writer = None
                    connected_addr = None
                    self._drain_stale_queue(peer_id, queue)
                    await asyncio.sleep(self._reconnect_delay_s)
        finally:
            if writer is not None:
                self._abort_writer(writer)
