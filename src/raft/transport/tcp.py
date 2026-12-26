"""Length-prefixed asyncio TCP transport with bounded drop-on-full per-peer queues."""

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
        """Update (or register) a peer's TCP address (useful with ephemeral port 0)."""
        self._peer_addrs[peer_id] = addr
        if peer_id not in self._queues:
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
            self._server.close()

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
        """Enqueue encoded RPC without blocking; drop immediately if peer queue is full."""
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
