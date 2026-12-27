"""Standalone remote CLI & interactive shell for multi-process / multi-machine Raft KV clusters.

Connects to ``examples/kv_server.py`` nodes over HTTP/JSON, follows leader redirects
automatically, and maintains a client session ID + sequence number for at-most-once writes.

Examples:
    # Interactive REPL against 3 local processes:
    .venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json

    # One-shot commands:
    .venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json status
    .venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json put greeting "hello!"
    .venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json get greeting
    .venv/bin/python examples/kv_cli.py --nodes n1=192.168.1.11:8001,n2=192.168.1.12:8001 status
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import shlex
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

_EXAMPLES_DIR = str(Path(__file__).resolve().parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from kv_http import (  # noqa: E402
    format_addr,
    http_json_request,
    load_cluster_spec,
    parse_addr,
    parse_peer_map,
)


class RemoteClusterError(RuntimeError):
    """Raised when a remote cluster request fails after retries."""


class RemoteKVClient:
    """Async HTTP/JSON client with leader redirect tracking, retries, and session dedup."""

    def __init__(
        self,
        nodes: Mapping[str, tuple[str, int]],
        *,
        client_id: str | None = None,
        max_retries: int = 12,
        retry_delay: float = 0.1,
        timeout: float = 3.0,
    ) -> None:
        if not nodes:
            raise ValueError("nodes must be non-empty")
        self.nodes: dict[str, tuple[str, int]] = dict(nodes)
        self.client_id = client_id or str(uuid.uuid4())
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._timeout = timeout
        self._leader_hint: str | None = None
        self._rr_idx: int = 0
        self._seq_num: int = 0

    def _next_seq(self) -> int:
        self._seq_num += 1
        return self._seq_num

    def _pick_node(self) -> str:
        if self._leader_hint is not None and self._leader_hint in self.nodes:
            return self._leader_hint
        keys = list(self.nodes.keys())
        chosen = keys[self._rr_idx % len(keys)]
        self._rr_idx += 1
        return chosen

    def _learn_peers(self, raw_peers: Any) -> None:
        if not isinstance(raw_peers, dict):
            return
        for nid, info in raw_peers.items():
            if isinstance(nid, str) and isinstance(info, dict) and "client_addr" in info:
                with contextlib.suppress(ValueError):
                    self.nodes[nid] = parse_addr(str(info["client_addr"]))

    async def _request_leader(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        last_err: str = "no nodes reachable"
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            node_id = self._pick_node()
            addr = self.nodes[node_id]
            try:
                code, resp = await http_json_request(
                    addr,
                    method,
                    path,
                    body,
                    timeout=self._timeout,
                )
            except (OSError, TimeoutError, ValueError) as exc:
                last_err = f"{node_id} ({format_addr(addr)}): {exc}"
                if self._leader_hint == node_id:
                    self._leader_hint = None
                if attempt < attempts - 1:
                    await asyncio.sleep(self._retry_delay)
                continue

            if code == 421:
                last_err = str(resp.get("error", "not_leader"))
                leader_id = resp.get("leader_id")
                leader_addr = resp.get("leader_client_addr")
                if isinstance(leader_id, str):
                    if isinstance(leader_addr, str):
                        with contextlib.suppress(ValueError):
                            self.nodes[leader_id] = parse_addr(leader_addr)
                    if leader_id in self.nodes:
                        self._leader_hint = leader_id
                    else:
                        self._leader_hint = None
                else:
                    self._leader_hint = None
                if attempt < attempts - 1:
                    await asyncio.sleep(self._retry_delay)
                continue

            if code == 503:
                last_err = str(resp.get("error", "service unavailable"))
                if self._leader_hint == node_id:
                    self._leader_hint = None
                if attempt < attempts - 1:
                    await asyncio.sleep(self._retry_delay)
                continue

            self._leader_hint = node_id
            self._learn_peers(resp.get("peers"))
            return code, resp

        raise RemoteClusterError(f"Cluster unavailable after {attempts} attempts: {last_err}")

    async def put(self, key: str, value: str) -> dict[str, Any]:
        seq = self._next_seq()
        code, resp = await self._request_leader(
            "PUT",
            f"/kv/{quote(key, safe='')}",
            {"value": value, "client_id": self.client_id, "seq_num": seq},
        )
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def get(self, key: str) -> dict[str, Any] | None:
        code, resp = await self._request_leader("GET", f"/kv/{quote(key, safe='')}")
        if code == 404:
            return None
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def delete(self, key: str) -> dict[str, Any]:
        seq = self._next_seq()
        code, resp = await self._request_leader(
            "DELETE",
            f"/kv/{quote(key, safe='')}",
            {"client_id": self.client_id, "seq_num": seq},
        )
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def cas(self, key: str, expected_version: int | None, value: str) -> dict[str, Any]:
        seq = self._next_seq()
        code, resp = await self._request_leader(
            "POST",
            f"/kv/{quote(key, safe='')}/cas",
            {
                "expected_version": expected_version,
                "value": value,
                "client_id": self.client_id,
                "seq_num": seq,
            },
        )
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def add_node(self, node_id: str, raft_addr: str, client_addr: str) -> dict[str, Any]:
        code, resp = await self._request_leader(
            "POST",
            "/cluster/add",
            {"node_id": node_id, "raft_addr": raft_addr, "client_addr": client_addr},
        )
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def remove_node(self, node_id: str) -> dict[str, Any]:
        code, resp = await self._request_leader(
            "POST",
            "/cluster/remove",
            {"node_id": node_id},
        )
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def cluster_status(self) -> dict[str, dict[str, Any] | None]:
        """Query GET /status on every known node in parallel (None if unreachable)."""

        async def _probe(nid: str, addr: tuple[str, int]) -> tuple[str, dict[str, Any] | None]:
            try:
                code, resp = await http_json_request(addr, "GET", "/status", timeout=1.5)
                if code == 200:
                    self._learn_peers(resp.get("peers"))
                    if resp.get("role") == "leader":
                        self._leader_hint = nid
                    return nid, resp
            except (OSError, TimeoutError, ValueError):
                pass
            return nid, None

        pairs = await asyncio.gather(*(_probe(nid, addr) for nid, addr in self.nodes.items()))
        return dict(pairs)

    async def node_keys(self, node_id: str | None = None) -> dict[str, Any]:
        if node_id is None:
            code, resp = await self._request_leader("GET", "/keys")
            if code != 200:
                raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
            return resp
        addr = self.nodes.get(node_id)
        if addr is None:
            raise RemoteClusterError(f"Unknown node {node_id!r}")
        try:
            code, resp = await http_json_request(addr, "GET", "/keys", timeout=self._timeout)
        except (OSError, TimeoutError, ValueError) as exc:
            raise RemoteClusterError(f"{node_id} unreachable: {exc}") from exc
        if code != 200:
            raise RemoteClusterError(str(resp.get("error", f"HTTP {code}")))
        return resp

    async def snapshot(self, node_id: str | None = None) -> dict[str, dict[str, Any] | str]:
        targets = [node_id] if node_id is not None else list(self.nodes.keys())
        out: dict[str, dict[str, Any] | str] = {}
        for nid in targets:
            addr = self.nodes.get(nid)
            if addr is None:
                out[nid] = f"unknown node {nid!r}"
                continue
            try:
                code, resp = await http_json_request(
                    addr,
                    "POST",
                    "/admin/snapshot",
                    {},
                    timeout=self._timeout,
                )
                out[nid] = resp if code == 200 else str(resp.get("error", f"HTTP {code}"))
            except (OSError, TimeoutError, ValueError) as exc:
                out[nid] = f"unreachable ({exc})"
        return out


HELP_TEXT = """Available commands:
  KV operations:
    put <key> <value>                           Write a key (quote values with spaces)
    get <key>                                   Linearizable read via ReadIndex
    delete <key>                                Delete a key (alias: del)
    cas <key> <ver|none> <new_value>            Compare-and-swap if version matches
    keys [node_id]                              Show local KV entries on leader (or node_id)

  Cluster inspection & operations:
    status                                      Query every node's live Raft status (alias: st)
    snapshot [node_id]                          Compact WAL on one node or all reachable nodes
    add-node <id> <raft_addr> <client_addr>     Register peer addresses and add server to cluster
    remove-node <id>                            Remove voting server from cluster

  Shell:
    help                                        Show this message (alias: ?)
    quit                                        Exit CLI (alias: exit)"""


def format_cluster_status(statuses: Mapping[str, dict[str, Any] | None]) -> str:
    header = (
        f"{'NODE':<6} {'STATE':<7} {'ROLE':<9} {'TERM':>4} {'LEADER':<6} "
        f"{'COMMIT':>6} {'APPLIED':>7} {'LOG':>5} {'SNAP':>5} {'WAL_B':>7}  VOTERS"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for nid in sorted(statuses):
        st = statuses[nid]
        if st is None:
            rows.append(
                f"{nid:<6} {'DOWN':<7} {'-':<9} {'-':>4} {'-':<6} "
                f"{'-':>6} {'-':>7} {'-':>5} {'-':>5} {'-':>7}  -"
            )
            continue
        leader = str(st.get("leader_id") or "-")
        voters = ",".join(str(v) for v in st.get("voters", []))
        rows.append(
            f"{nid:<6} {'UP':<7} {st['role']!s:<9} {int(st['current_term']):>4} "
            f"{leader:<6} {int(st['commit_index']):>6} {int(st['last_applied']):>7} "
            f"{int(st['last_log_index']):>5} {int(st['snapshot_index']):>5} "
            f"{int(st.get('wal_bytes', 0)):>7}  {voters}"
        )
    return "\n".join(rows)


class RemoteShell:
    """Command dispatcher for RemoteKVClient (used by both REPL and one-shot mode)."""

    def __init__(self, client: RemoteKVClient) -> None:
        self.client = client
        self.should_exit = False

    async def execute_parts(self, parts: list[str]) -> str:
        if not parts:
            return ""
        cmd = parts[0].lower()
        args = parts[1:]
        try:
            return await self._dispatch(cmd, args)
        except (RemoteClusterError, ValueError) as exc:
            return f"Error: {exc}"

    async def execute_line(self, line: str) -> str:
        stripped = line.strip()
        if not stripped:
            return ""
        try:
            parts = shlex.split(stripped)
        except ValueError as exc:
            return f"Parse error: {exc}"
        return await self.execute_parts(parts)

    async def _dispatch(self, cmd: str, args: list[str]) -> str:
        if cmd in ("help", "?"):
            return HELP_TEXT
        if cmd in ("quit", "exit"):
            self.should_exit = True
            return "Bye."
        if cmd in ("status", "st"):
            return format_cluster_status(await self.client.cluster_status())
        if cmd == "put":
            if len(args) != 2:
                return "Usage: put <key> <value>"
            res = await self.client.put(args[0], args[1])
            prev = res.get("previous")
            prev_txt = f" (replaced v{prev['version']}={prev['value']!r})" if prev else ""
            return f"OK: {args[0]} = {args[1]!r} (version {res['version']}){prev_txt}"
        if cmd == "get":
            if len(args) != 1:
                return "Usage: get <key>"
            get_res = await self.client.get(args[0])
            if get_res is None:
                return f"{args[0]}: (not found)"
            return f"{args[0]} = {get_res['value']!r} (version {get_res['version']})"
        if cmd in ("delete", "del"):
            if len(args) != 1:
                return "Usage: delete <key>"
            res = await self.client.delete(args[0])
            if not res.get("existed"):
                return f"{args[0]}: did not exist"
            prev = res["previous"]
            return f"Deleted {args[0]} (was v{prev['version']}={prev['value']!r})"
        if cmd == "cas":
            if len(args) != 3:
                return "Usage: cas <key> <expected_version|none> <new_value>"
            expected = None if args[1].lower() == "none" else int(args[1])
            res = await self.client.cas(args[0], expected, args[2])
            if res.get("swapped"):
                cur = res["current"]
                return f"SWAPPED: {args[0]} = {cur['value']!r} (version {cur['version']})"
            cur = res.get("current")
            if cur is None:
                return f"CAS FAILED: {args[0]} does not exist (expected version {expected})"
            return (
                f"CAS FAILED: {args[0]} is currently v{cur['version']}={cur['value']!r} "
                f"(expected {expected})"
            )
        if cmd == "keys":
            if len(args) > 1:
                return "Usage: keys [node_id]"
            res = await self.client.node_keys(args[0] if args else None)
            items = res.get("keys", {})
            if not items:
                return f"{res['node_id']}: (empty)"
            lines = [f"{res['node_id']} local KV entries ({len(items)}):"]
            for k, info in items.items():
                lines.append(f"  {k} = {info['value']!r} (v{info['version']})")
            return "\n".join(lines)
        if cmd in ("snapshot", "compact"):
            if len(args) > 1:
                return "Usage: snapshot [node_id]"
            results = await self.client.snapshot(args[0] if args else None)
            lines = []
            for nid, info in sorted(results.items()):
                if isinstance(info, str):
                    lines.append(f"{nid}: {info}")
                elif not info.get("compacted"):
                    lines.append(f"{nid}: nothing new to compact (WAL {info['wal_after']} B)")
                else:
                    lines.append(
                        f"{nid}: compacted up to index={info['last_included_index']} "
                        f"(term={info['last_included_term']}), "
                        f"WAL {info['wal_before']} B -> {info['wal_after']} B"
                    )
            return "\n".join(lines)
        if cmd == "add-node":
            if len(args) != 3:
                return "Usage: add-node <node_id> <raft_host:port> <client_host:port>"
            res = await self.client.add_node(args[0], args[1], args[2])
            return f"Added {args[0]}. Active voters: {', '.join(res['voters'])}"
        if cmd == "remove-node":
            if len(args) != 1:
                return "Usage: remove-node <node_id>"
            res = await self.client.remove_node(args[0])
            return f"Removed {args[0]}. Active voters: {', '.join(res['voters'])}"
        return f"Unknown command {cmd!r}. Type 'help' to see available commands."


async def _run_repl(client: RemoteKVClient) -> None:
    # Enable arrow-up/down command history and line editing on POSIX terminals (stdlib).
    with contextlib.suppress(ImportError):
        import readline  # noqa: F401

    shell = RemoteShell(client)
    print(format_cluster_status(await client.cluster_status()))
    print("\nType 'help' for commands, 'quit' to exit.")
    while not shell.should_exit:
        prompt = f"raft-cli({client._leader_hint or '?'})> "
        try:
            line = await asyncio.to_thread(input, prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        out = await shell.execute_line(line)
        if out:
            print(out)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remote CLI for pyraft-asyncio KV servers.")
    parser.add_argument(
        "--cluster",
        type=Path,
        default=None,
        help="Path to shared cluster JSON config (e.g. examples/cluster_local.json).",
    )
    parser.add_argument(
        "--nodes",
        default=None,
        help="Comma-separated HTTP client addresses n1=host:port,n2=host:port,n3=host:port.",
    )
    parser.add_argument(
        "command",
        nargs="*",
        help="Optional one-shot command (omit for interactive REPL).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    nodes: dict[str, tuple[str, int]] = {}
    if args.cluster is not None:
        spec = load_cluster_spec(args.cluster)
        for nid, ep in spec.nodes.items():
            nodes[nid] = ep.client_addr
    if args.nodes is not None:
        nodes.update(parse_peer_map(args.nodes))
    if not nodes:
        raise SystemExit("Error: provide --cluster <file> or --nodes n1=host:port,...")

    client = RemoteKVClient(nodes)
    if args.command:
        shell = RemoteShell(client)
        out = asyncio.run(shell.execute_parts(args.command))
        if out:
            print(out)
        return
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_run_repl(client))


if __name__ == "__main__":
    main()
