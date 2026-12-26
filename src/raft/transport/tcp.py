"""TCP network transport for Raft nodes using length-prefixed messages.

How messages are sent over the wire:

    +--------------------+---------------------------------------------+
    | frame_len (4B)     |   JSON/base64 encoded RPC (raft.transport)  |
    | (big-endian uint)  |              (frame_len bytes)              |
    +--------------------+---------------------------------------------+

Each node opens its own outgoing TCP connection to each peer, and listens on a server socket
for incoming connections from peers.

Key design choices for Raft:
  - **``send()`` never waits for the network**: if one peer is slow or unreachable, Raft must
    not freeze while talking to healthy peers. ``send()`` simply drops the message into a
    fixed-size queue for that peer and throws it away if the queue is full. Raft handles
    missing messages naturally by retrying on its normal heartbeat and election timers.
  - **Connect on demand & auto-reconnect**: each peer has a background ``_sender_loop`` task
    that opens a TCP connection when the first message arrives, and closes + retries after
    ``reconnect_delay_s`` if the connection breaks.
  - **Clean shutdown order**: in Python 3.12+, ``server.wait_closed()`` waits until every open
    client connection closes. Because peers keep their sockets open between messages, ``stop()``
    cancels and waits for all sender and connection tasks *before* calling ``wait_closed()`` so
    shutdown never hangs.
"""

from __future__ import annotations

import asyncio
import contextlib
import struct
from collections.abc import Awaitable, Callable, Mapping

from raft.interfaces import Transport
from raft.transport.codec import decode_rpc, encode_rpc
from raft.types import NodeId, RpcMessage

_LEN_STRUCT = struct.Struct(">I")


class AsyncioTcpTransport(Transport):
    """Non-blocking fire-and-forget TCP RPC transport for Raft nodes."""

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
    ) -> None:
        self.node_id = node_id
        self._listen_host = listen_host
        self._listen_port = listen_port
        self._peer_addrs: dict[NodeId, tuple[str, int]] = dict(peer_addrs)
        self._max_queue_size = max_queue_size
        self._max_frame_bytes = max_frame_bytes
        self._reconnect_delay_s = reconnect_delay_s

        self._handler: Callable[[NodeId, RpcMessage], Awaitable[None]] | None = None
        self._server: asyncio.Server | None = None
        self._bound_port: int | None = None
        self._queues: dict[NodeId, asyncio.Queue[bytes]] = {
            peer: asyncio.Queue(maxsize=max_queue_size) for peer in self._peer_addrs
        }
        self._sender_tasks: list[asyncio.Task[None]] = []
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._stopping = False
        self.dropped_count: int = 0

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("Transport has not been started")
        return self._bound_port

    def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
        """Update (or register) a peer's TCP address (useful with ephemeral port 0 or join)."""
        self._peer_addrs[peer_id] = addr
        if peer_id not in self._queues:
            # Dynamically added peer (e.g., via add_server): allocate its queue and spin up a
            # sender loop immediately if the transport is already running.
            self._queues[peer_id] = asyncio.Queue(maxsize=self._max_queue_size)
            if self._server is not None and not self._stopping:
                self._sender_tasks.append(
                    asyncio.create_task(
                        self._sender_loop(peer_id),
                        name=f"raft-tcp-send-{self.node_id}-{peer_id}",
                    )
                )

    def set_handler(self, handler: Callable[[NodeId, RpcMessage], Awaitable[None]]) -> None:
        self._handler = handler

    async def start(self) -> None:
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
            task = asyncio.create_task(
                self._sender_loop(peer_id),
                name=f"raft-tcp-send-{self.node_id}-{peer_id}",
            )
            self._sender_tasks.append(task)

    async def stop(self) -> None:
        self._stopping = True
        if self._server is not None:
            # Stop accepting new connections first.
            self._server.close()

        # Cancel & wait for all active sender and incoming-connection tasks BEFORE calling
        # server.wait_closed(). In Python 3.12+, wait_closed() waits until every open peer
        # handler exits, so leaving idle peer connections open would hang shutdown forever.
        all_tasks: list[asyncio.Task[None]] = [*self._sender_tasks, *self._conn_tasks]
        for task in all_tasks:
            task.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        self._sender_tasks.clear()
        self._conn_tasks.clear()

        if self._server is not None:
            await self._server.wait_closed()
            self._server = None

    def send(self, peer_id: NodeId, message: RpcMessage) -> None:
        """Queue an encoded RPC without waiting; drop it immediately if the peer's queue is full.

        Dropping when full is intentional: Raft is built for unreliable networks and will resend
        on the next heartbeat/election tick, whereas waiting here would freeze the whole node
        for every other healthy peer.
        """
        queue = self._queues.get(peer_id)
        if queue is None or self._stopping:
            self.dropped_count += 1
            return
        payload = encode_rpc(self.node_id, message)
        frame = _LEN_STRUCT.pack(len(payload)) + payload
        try:
            queue.put_nowait(frame)
        except asyncio.QueueFull:
            self.dropped_count += 1

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Read length-prefixed messages from one peer until the socket closes or breaks."""
        task = asyncio.current_task()
        if task is not None:
            self._conn_tasks.add(task)
        try:
            while not self._stopping:
                try:
                    header = await reader.readexactly(_LEN_STRUCT.size)
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                (frame_len,) = _LEN_STRUCT.unpack(header)
                # Drop empty or huge messages before allocating memory, protecting against
                # corrupted TCP streams or misbehaving peers.
                if frame_len == 0 or frame_len > self._max_frame_bytes:
                    break
                try:
                    payload = await reader.readexactly(frame_len)
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    break
                try:
                    sender, message = decode_rpc(payload)
                except ValueError:
                    break
                if self._handler is not None:
                    await self._handler(sender, message)
        finally:
            writer.close()
            with contextlib.suppress(OSError, ConnectionError):
                await writer.wait_closed()
            if task is not None:
                self._conn_tasks.discard(task)

    async def _sender_loop(self, peer_id: NodeId) -> None:
        """Send queued messages to one peer, connecting on demand and reconnecting on errors.

        If connecting or writing fails, we discard that single message rather than retrying it
        forever: Raft will send fresh state (newer heartbeats or log entries) on the next timer
        tick, so we avoid getting stuck behind stale messages.
        """
        queue = self._queues[peer_id]
        writer: asyncio.StreamWriter | None = None
        try:
            while not self._stopping:
                frame = await queue.get()
                if self._stopping:
                    break
                if writer is None:
                    host, port = self._peer_addrs[peer_id]
                    try:
                        _, writer = await asyncio.open_connection(host, port)
                    except OSError:
                        await asyncio.sleep(self._reconnect_delay_s)
                        continue
                try:
                    writer.write(frame)
                    await writer.drain()
                except (OSError, ConnectionError):
                    writer.close()
                    with contextlib.suppress(OSError, ConnectionError):
                        await writer.wait_closed()
                    writer = None
                    await asyncio.sleep(self._reconnect_delay_s)
        finally:
            if writer is not None:
                writer.close()
                with contextlib.suppress(OSError, ConnectionError):
                    await writer.wait_closed()
