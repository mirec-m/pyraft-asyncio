"""Lightweight stdlib asyncio HTTP/1.1 JSON server, client, and cluster config helpers.

Used by ``examples/kv_server.py`` and ``examples/kv_cli.py`` to run Raft nodes as separate
OS processes (on localhost or across different machines) with zero external dependencies.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

_HTTP_REASONS: dict[int, str] = {
    200: "OK",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    413: "Payload Too Large",
    421: "Misdirected Request",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


@dataclass(frozen=True, slots=True)
class PeerEndpoint:
    """Network addresses for a single Raft KV server node."""

    node_id: str
    raft_addr: tuple[str, int]
    client_addr: tuple[str, int]

    def to_dict(self) -> dict[str, str]:
        return {
            "raft_addr": format_addr(self.raft_addr),
            "client_addr": format_addr(self.client_addr),
        }


@dataclass(frozen=True, slots=True)
class ClusterSpec:
    """Parsed cluster configuration file shared across nodes and CLI clients."""

    nodes: dict[str, PeerEndpoint]
    transport: str = "tcp"
    storage: str = "segmented"
    heartbeat_ms: int = 100
    election_min_ms: int = 350
    election_max_ms: int = 700
    snapshot_threshold: int | None = None


def parse_addr(raw: str) -> tuple[str, int]:
    """Parse ``host:port`` into ``(host, port)``."""
    text = raw.strip()
    if ":" not in text:
        raise ValueError(f"Expected host:port, got {raw!r}")
    host, port_str = text.rsplit(":", 1)
    if not host:
        raise ValueError(f"Missing host in {raw!r}")
    port = int(port_str)
    if not (0 <= port <= 65535):
        raise ValueError(f"Port out of range in {raw!r}")
    return host, port


def format_addr(addr: tuple[str, int]) -> str:
    """Format ``(host, port)`` as ``host:port``."""
    return f"{addr[0]}:{addr[1]}"


def load_cluster_spec(path: Path) -> ClusterSpec:
    """Load a shared JSON cluster specification file."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Cluster config JSON must be an object")
    raw_nodes = obj.get("nodes")
    if not isinstance(raw_nodes, dict) or not raw_nodes:
        raise ValueError("Cluster config must contain a non-empty 'nodes' object")

    nodes: dict[str, PeerEndpoint] = {}
    for nid, info in raw_nodes.items():
        if not isinstance(nid, str) or not isinstance(info, dict):
            raise ValueError(f"Invalid node entry for {nid!r}")
        nodes[nid] = PeerEndpoint(
            node_id=nid,
            raft_addr=parse_addr(str(info["raft_addr"])),
            client_addr=parse_addr(str(info["client_addr"])),
        )

    raw_thresh = obj.get("snapshot_threshold")
    snapshot_threshold = int(raw_thresh) if raw_thresh is not None else None
    return ClusterSpec(
        nodes=nodes,
        transport=str(obj.get("transport", "tcp")),
        storage=str(obj.get("storage", "segmented")),
        heartbeat_ms=int(obj.get("heartbeat_ms", 100)),
        election_min_ms=int(obj.get("election_min_ms", 350)),
        election_max_ms=int(obj.get("election_max_ms", 700)),
        snapshot_threshold=snapshot_threshold,
    )


def parse_peer_map(raw: str) -> dict[str, tuple[str, int]]:
    """Parse ``n1=host1:port1,n2=host2:port2`` into ``{node_id: (host, port)}``."""
    result: dict[str, tuple[str, int]] = {}
    if not raw.strip():
        return result
    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"Expected node_id=host:port, got {entry!r}")
        nid, addr_str = entry.split("=", 1)
        nid = nid.strip()
        if not nid:
            raise ValueError(f"Empty node_id in {entry!r}")
        result[nid] = parse_addr(addr_str)
    return result


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """Minimal parsed HTTP/1.1 request."""

    method: str
    path: str
    body: bytes


HttpHandler = Callable[[HttpRequest], Awaitable[tuple[int, dict[str, Any]]]]


class AsyncHttpJsonServer:
    """Minimal single-request-per-connection HTTP/1.1 JSON server (zero dependencies)."""

    def __init__(
        self,
        host: str,
        port: int,
        handler: HttpHandler,
        *,
        max_body_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self._host = host
        self._port = port
        self._handler = handler
        self._max_body_bytes = max_body_bytes
        self._server: asyncio.Server | None = None
        self._bound_port: int | None = None
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._stopping = False

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("HTTP server has not been started")
        return self._bound_port

    async def start(self) -> None:
        self._stopping = False
        self._server = await asyncio.start_server(
            self._handle_client,
            self._host,
            self._port,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])

    async def stop(self) -> None:
        self._stopping = True
        if self._server is not None:
            self._server.close()
        tasks = list(self._conn_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._conn_tasks.clear()
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._conn_tasks.add(task)
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            lines = raw_head.decode("iso-8859-1").split("\r\n")
            req_parts = lines[0].split(" ")
            if len(req_parts) < 2:
                await self._write_json(writer, 400, {"error": "malformed request line"})
                return
            method = req_parts[0].upper()
            raw_target = req_parts[1].split("?", 1)[0]
            path = unquote(raw_target)

            content_length = 0
            for hdr_line in lines[1:]:
                if not hdr_line:
                    continue
                if ":" in hdr_line:
                    name, val = hdr_line.split(":", 1)
                    if name.strip().lower() == "content-length":
                        content_length = int(val.strip())

            if content_length < 0 or content_length > self._max_body_bytes:
                await self._write_json(writer, 413, {"error": "payload too large"})
                return

            body = b""
            if content_length > 0:
                body = await asyncio.wait_for(reader.readexactly(content_length), timeout=5.0)

            status_code, resp_obj = await self._handler(
                HttpRequest(method=method, path=path, body=body)
            )
            await self._write_json(writer, status_code, resp_obj)
        except (
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            TimeoutError,
            ConnectionError,
            OSError,
            ValueError,
        ):
            with contextlib.suppress(OSError, ConnectionError):
                await self._write_json(writer, 400, {"error": "bad request"})
        except Exception as exc:
            with contextlib.suppress(OSError, ConnectionError):
                await self._write_json(writer, 500, {"error": str(exc)})
        finally:
            writer.close()
            with contextlib.suppress(OSError, ConnectionError):
                await writer.wait_closed()
            if task is not None:
                self._conn_tasks.discard(task)

    async def _write_json(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        payload: Mapping[str, Any],
    ) -> None:
        reason = _HTTP_REASONS.get(status_code, "Error")
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        response = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii") + body
        writer.write(response)
        await writer.drain()


async def http_json_request(
    addr: tuple[str, int],
    method: str,
    path: str,
    body: Mapping[str, Any] | None = None,
    *,
    timeout: float = 3.0,
) -> tuple[int, dict[str, Any]]:
    """Send a single HTTP/1.1 JSON request over asyncio TCP and parse the JSON response."""
    host, port = addr
    body_bytes = (
        json.dumps(body, separators=(",", ":")).encode("utf-8") if body is not None else b""
    )
    req = (
        f"{method.upper()} {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode("ascii") + body_bytes

    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    try:
        writer.write(req)
        await asyncio.wait_for(writer.drain(), timeout=timeout)
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        lines = raw_head.decode("iso-8859-1").split("\r\n")
        status_parts = lines[0].split(" ", 2)
        if len(status_parts) < 2:
            raise ValueError(f"Malformed HTTP response line: {lines[0]!r}")
        status_code = int(status_parts[1])

        content_length: int | None = None
        for hdr_line in lines[1:]:
            if ":" in hdr_line:
                name, val = hdr_line.split(":", 1)
                if name.strip().lower() == "content-length":
                    content_length = int(val.strip())

        if content_length is not None:
            raw_body = await asyncio.wait_for(reader.readexactly(content_length), timeout=timeout)
        else:
            raw_body = await asyncio.wait_for(reader.read(), timeout=timeout)

        parsed = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        if not isinstance(parsed, dict):
            raise ValueError("HTTP JSON response must be an object")
        return status_code, parsed
    finally:
        writer.close()
        with contextlib.suppress(OSError, ConnectionError):
            await writer.wait_closed()
