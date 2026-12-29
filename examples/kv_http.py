"""Lightweight stdlib asyncio HTTP/1.1 JSON server, client, and cluster config helpers.

Used by ``examples/kv_server.py`` and ``examples/kv_cli.py`` to run Raft nodes as
separate OS processes (on localhost or across different machines) with zero
third-party dependencies (no aiohttp, FastAPI, or requests needed).

Design highlights:
- Uses a simple one-request-per-connection HTTP/1.1 model (``Connection: close``)
  with explicit ``Content-Length`` framing so both the server and client stay
  short, predictable, and free of chunked-encoding or keep-alive edge cases.
- Enforces a body size cap (default 4 MiB, returning HTTP 413 Payload Too Large)
  and socket read timeouts so a slow or misbehaving client cannot tie up a node.
- Uses HTTP 421 Misdirected Request to signal Raft leader redirects: when a
  client sends a KV or membership request to a follower, the server responds
  with status 421 plus the current leader's ID and client address.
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

# Standard HTTP reason phrases used when building response status lines.
# Notable Raft-specific codes used by kv_server.py:
#   409 Conflict            - another membership change is already in progress
#   413 Payload Too Large   - request Content-Length exceeds AsyncHttpJsonServer's size cap
#   421 Misdirected Request - request hit a non-leader; JSON body includes leader redirect hint
#   503 Service Unavailable - proposal timed out (no quorum) or node is shutting down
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
    """Network addresses for a single Raft KV server node.

    Each server exposes two distinct network ports:
    - ``raft_addr``: internal peer-to-peer Raft RPC traffic (TCP or UDP).
    - ``client_addr``: external HTTP/JSON API for CLI clients and admin endpoints.
    """

    node_id: str
    raft_addr: tuple[str, int]
    client_addr: tuple[str, int]

    def to_dict(self) -> dict[str, str]:
        """Serialize both addresses into ``host:port`` strings for JSON responses."""
        return {
            "raft_addr": format_addr(self.raft_addr),
            "client_addr": format_addr(self.client_addr),
        }


@dataclass(frozen=True, slots=True)
class ClusterSpec:
    """Parsed cluster configuration file shared across nodes and CLI clients.

    Loaded from a JSON file like ``examples/cluster_local.json`` so every server
    process and CLI instance agrees on node addresses, transport/storage choices,
    and Raft election/heartbeat timings.
    """

    nodes: dict[str, PeerEndpoint]
    transport: str = "tcp"
    storage: str = "segmented"
    heartbeat_ms: int = 100
    election_min_ms: int = 350
    election_max_ms: int = 700
    snapshot_threshold: int | None = None


def parse_addr(raw: str) -> tuple[str, int]:
    """Parse ``host:port`` into ``(host, port)`` with port range validation.

    Uses ``rsplit(':', 1)`` so hosts containing colons (like bracketed IPv6
    addresses) split on the final port separator. Port 0 is allowed so callers
    can request an OS-assigned ephemeral port in tests.
    """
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
    """Load and validate a shared JSON cluster specification file.

    Expected JSON shape::

        {
            "transport": "tcp",
            "storage": "segmented",
            "nodes": {
                "n1": {"raft_addr": "127.0.0.1:7001", "client_addr": "127.0.0.1:8001"}
            }
        }
    """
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
    """Parse ``n1=host1:port1,n2=host2:port2`` into ``{node_id: (host, port)}``.

    Used for CLI flags like ``--peers`` and ``--nodes`` when running without a
    shared JSON cluster file.
    """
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
    """Minimal parsed HTTP/1.1 request passed to ``AsyncHttpJsonServer`` handlers.

    ``path`` has any query string stripped and percent-encoding decoded (e.g.
    ``/kv/hello%20world`` becomes ``/kv/hello world``).
    """

    method: str
    path: str
    body: bytes


# Async handler callback signature: takes an HttpRequest, returns (status_code, json_dict).
HttpHandler = Callable[[HttpRequest], Awaitable[tuple[int, dict[str, Any]]]]


class AsyncHttpJsonServer:
    """Minimal single-request-per-connection HTTP/1.1 JSON server (zero dependencies).

    Built directly on ``asyncio.start_server``. Each incoming TCP connection
    reads one HTTP header block + exact ``Content-Length`` body, invokes the
    async handler, writes a JSON response with ``Connection: close``, and
    closes the socket.
    """

    def __init__(
        self,
        host: str,
        port: int,
        handler: HttpHandler,
        *,
        max_body_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        """Configure bind address, request handler, and maximum allowed request body size."""
        self._host = host
        self._port = port
        self._handler = handler
        # Reject requests larger than this cap with HTTP 413 to prevent OOM on bad input.
        self._max_body_bytes = max_body_bytes
        self._server: asyncio.Server | None = None
        self._bound_port: int | None = None
        # Track active connection tasks so stop() can cancel and await them cleanly.
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._stopping = False

    @property
    def bound_port(self) -> int:
        """Return the actual TCP port bound by the OS (useful when started with port 0)."""
        if self._bound_port is None:
            raise RuntimeError("HTTP server has not been started")
        return self._bound_port

    async def start(self) -> None:
        """Bind the listening TCP socket and begin accepting HTTP connections."""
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
        """Stop accepting new connections and cancel any in-flight request handlers."""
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
        """Parse one HTTP/1.1 request, dispatch to ``self._handler``, and send a JSON reply."""
        task = asyncio.current_task()
        if task is not None:
            self._conn_tasks.add(task)
        try:
            # HTTP/1.1 headers end at the blank line "\r\n\r\n". asyncio's default StreamReader
            # buffer limit (64 KiB) also bounds header size, raising LimitOverrunError if exceeded.
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            # RFC 9112 specifies ISO-8859-1 for raw HTTP header bytes.
            lines = raw_head.decode("iso-8859-1").split("\r\n")
            req_parts = lines[0].split(" ")
            if len(req_parts) < 2:
                await self._write_json(writer, 400, {"error": "malformed request line"})
                return
            method = req_parts[0].upper()
            # Drop any "?query=..." suffix and decode %XX escapes in key paths.
            raw_target = req_parts[1].split("?", 1)[0]
            path = unquote(raw_target)

            # Scan header lines case-insensitively to find Content-Length (default 0 for GET/etc.).
            content_length = 0
            for hdr_line in lines[1:]:
                if not hdr_line:
                    continue
                if ":" in hdr_line:
                    name, val = hdr_line.split(":", 1)
                    if name.strip().lower() == "content-length":
                        content_length = int(val.strip())

            # Enforce body size cap before allocating or reading the request payload.
            if content_length < 0 or content_length > self._max_body_bytes:
                await self._write_json(writer, 413, {"error": "payload too large"})
                return

            body = b""
            if content_length > 0:
                # Read the exact byte count declared in Content-Length.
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
            # Malformed framing, oversized headers, invalid Content-Length, or client timeout.
            with contextlib.suppress(OSError, ConnectionError):
                await self._write_json(writer, 400, {"error": "bad request"})
        except Exception as exc:
            # Unexpected server-side bug: surface as HTTP 500 rather than dropping the connection.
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
        """Serialize ``payload`` as compact UTF-8 JSON and write a full HTTP/1.1 response."""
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
    """Send a single HTTP/1.1 JSON request over asyncio TCP and parse the JSON response.

    Opens a fresh TCP connection, writes the HTTP request with an explicit
    ``Content-Length`` and ``Connection: close``, reads the status code and
    headers, reads the exact response body (or until EOF if ``Content-Length``
    is absent), and returns ``(status_code, decoded_json_object)``.
    """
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
        # Read response headers up to the blank separator line.
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        lines = raw_head.decode("iso-8859-1").split("\r\n")
        # Status line format: "HTTP/1.1 200 OK" -> extract numeric status code.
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

        # Prefer exact framing via Content-Length; fall back to reading until connection close.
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
