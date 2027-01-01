"""Standalone Raft + KV server process with an HTTP/JSON client & admin API.

Run 3 separate OS processes locally (Step 1) using the shared cluster config:

    .venv/bin/python examples/kv_server.py --id n1 --cluster examples/cluster_local.json \
        --data-dir ./data/n1
    .venv/bin/python examples/kv_server.py --id n2 --cluster examples/cluster_local.json \
        --data-dir ./data/n2
    .venv/bin/python examples/kv_server.py --id n3 --cluster examples/cluster_local.json \
        --data-dir ./data/n3

Or run across 3 different machines (Step 2) by putting each machine's LAN IP in ``cluster.json``
and binding to ``0.0.0.0``:

    .venv/bin/python examples/kv_server.py --id n1 --cluster cluster.json \
        --raft-listen 0.0.0.0:7001 --client-listen 0.0.0.0:8001 --data-dir ./data/n1

To start a 4th joining node and add it dynamically:

    .venv/bin/python examples/kv_server.py --id n4 --join --cluster examples/cluster_local.json \
        --raft-addr 127.0.0.1:7004 --client-addr 127.0.0.1:8004 --data-dir ./data/n4

How this process is structured:
- Each OS process runs one ``RaftNode`` + ``KVNode`` + ``KVStateMachine`` backed
  by a network ``Transport`` (TCP or UDP) and a ``Storage`` engine (segmented
  WAL, single-file WAL, or in-memory).
- An ``AsyncHttpJsonServer`` exposes client and operational HTTP endpoints:
  * ``GET/PUT/DELETE /kv/<key>`` and ``POST /kv/<key>/cas`` (KV operations)
  * ``GET /status`` (Raft state, WAL bytes, and known peer directory)
  * ``GET /keys`` (unlinearized snapshot of this node's local KV store)
  * ``POST /admin/snapshot`` (manual log compaction)
  * ``POST /cluster/register-peer``, ``/cluster/add``, ``/cluster/remove``
    (peer address propagation and online membership changes)
- Requests requiring leadership return HTTP 421 Misdirected Request with the
  leader's ID and HTTP address when sent to a follower, so clients like
  ``examples/kv_cli.py`` can redirect automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import Any

# Allow running directly via `python examples/kv_server.py` without setting PYTHONPATH.
_EXAMPLES_DIR = str(Path(__file__).resolve().parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from kv_app import KVNode, KVStateMachine  # noqa: E402
from kv_http import (  # noqa: E402
    AsyncHttpJsonServer,
    HttpRequest,
    PeerEndpoint,
    format_addr,
    http_json_request,
    load_cluster_spec,
    parse_addr,
    parse_peer_map,
)
from pyraft_asyncio import (  # noqa: E402
    AsyncioTcpTransport,
    AsyncioUdpTransport,
    ConfigChangeError,
    FileWalStorage,
    InMemoryStorage,
    LeadershipLostError,
    NodeId,
    NodeStoppedError,
    NotLeaderError,
    ProposalTimeoutError,
    RaftConfig,
    RaftNode,
    SegmentedWalStorage,
)
from pyraft_asyncio.interfaces import Storage  # noqa: E402

ServerTransport = AsyncioTcpTransport | AsyncioUdpTransport


def _log(node_id: str, msg: str) -> None:
    """Print a timestamped status line prefixed with this node's ID."""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{node_id}] {msg}", flush=True)


class KVServerApp:
    """Runs one RaftNode + KVNode + HTTP/JSON API server inside an OS process.

    Wires together the full Raft server stack:
    - ``transport``: peer-to-peer Raft RPC transport (TCP or UDP).
    - ``storage``: persistent WAL + snapshot store (or in-memory for testing).
    - ``sm`` / ``raft`` / ``kv``: deterministic KV state machine, consensus
      engine, and typed KV application wrapper.
    - ``http_server``: HTTP/1.1 JSON frontend for ``kv_cli.py`` and peer
      address discovery.

    Separates *listen* addresses (the local interface/port to bind, e.g.
    ``0.0.0.0:7001``) from *advertise* addresses (the routable IP/port other
    machines dial, e.g. ``192.168.1.11:7001``).
    """

    def __init__(
        self,
        *,
        node_id: NodeId,
        raft_listen: tuple[str, int],
        raft_advertise: tuple[str, int],
        client_listen: tuple[str, int],
        client_advertise: tuple[str, int],
        peer_directory: dict[NodeId, PeerEndpoint],
        data_dir: Path,
        config: RaftConfig,
        transport_kind: str = "tcp",
        storage_kind: str = "segmented",
        fsync: bool = True,
        join: bool = False,
        request_timeout: float = 3.0,
        quiet: bool = False,
    ) -> None:
        """Store node configuration and initialize the local peer directory."""
        self.node_id = node_id
        self._raft_listen = raft_listen
        self._raft_advertise = raft_advertise
        self._client_listen = client_listen
        self._client_advertise = client_advertise
        # Peer directory maps every known node_id to both its Raft and HTTP client addresses.
        self.peer_directory: dict[NodeId, PeerEndpoint] = dict(peer_directory)
        self.peer_directory[node_id] = PeerEndpoint(
            node_id=node_id,
            raft_addr=raft_advertise,
            client_addr=client_advertise,
        )
        self._data_dir = data_dir
        self._config = config
        self._transport_kind = transport_kind
        self._storage_kind = storage_kind
        self._fsync = fsync
        # When join=True, RaftNode starts passively (no elections) until added by the leader.
        self._join = join
        self._request_timeout = request_timeout
        self._quiet = quiet

        self.transport: ServerTransport | None = None
        self.storage: Storage | None = None
        self.sm: KVStateMachine | None = None
        self.raft: RaftNode | None = None
        self.kv: KVNode | None = None
        self.http_server: AsyncHttpJsonServer | None = None
        self._monitor_task: asyncio.Task[None] | None = None
        self._stopping = False

    def _emit(self, msg: str) -> None:
        """Log a lifecycle message unless ``--quiet`` was passed."""
        if not self._quiet:
            _log(self.node_id, msg)

    async def start(self) -> None:
        """Start the Raft transport, WAL storage, RaftNode, HTTP API, and monitor task.

        Startup order matters: the Raft transport binds first so ``RaftNode``
        can immediately send/receive RPCs once it replays disk storage, and the
        HTTP server starts after ``KVNode`` is ready to serve requests.
        """
        peer_raft_addrs = {
            nid: ep.raft_addr for nid, ep in self.peer_directory.items() if nid != self.node_id
        }
        if self._transport_kind == "udp":
            self.transport = AsyncioUdpTransport(
                self.node_id,
                self._raft_listen[0],
                self._raft_listen[1],
                peer_raft_addrs,
            )
        else:
            self.transport = AsyncioTcpTransport(
                self.node_id,
                self._raft_listen[0],
                self._raft_listen[1],
                peer_raft_addrs,
            )
        await self.transport.start()

        # If bound on ephemeral port 0, update advertised port so tests/local runs match.
        if self._raft_advertise[1] == 0:
            self._raft_advertise = (self._raft_advertise[0], self.transport.bound_port)

        if self._storage_kind == "memory":
            self.storage = InMemoryStorage()
        elif self._storage_kind == "wal":
            self.storage = FileWalStorage(self._data_dir, fsync=self._fsync)
        else:
            self.storage = SegmentedWalStorage(self._data_dir, fsync=self._fsync)

        self.sm = KVStateMachine()
        peers = sorted(nid for nid in self.peer_directory if nid != self.node_id)
        self.raft = RaftNode(
            node_id=self.node_id,
            peers=peers,
            state_machine=self.sm,
            storage=self.storage,
            transport=self.transport,
            config=self._config,
            join=self._join,
        )
        await self.raft.start()
        self.kv = KVNode(self.node_id, self.raft, self.sm)

        self.http_server = AsyncHttpJsonServer(
            self._client_listen[0],
            self._client_listen[1],
            self._handle_http,
        )
        await self.http_server.start()
        # Similarly resolve ephemeral port 0 for the HTTP client API.
        if self._client_advertise[1] == 0:
            self._client_advertise = (self._client_advertise[0], self.http_server.bound_port)

        self.peer_directory[self.node_id] = PeerEndpoint(
            node_id=self.node_id,
            raft_addr=self._raft_advertise,
            client_addr=self._client_advertise,
        )

        self._stopping = False
        self._monitor_task = asyncio.create_task(
            self._status_monitor_loop(),
            name=f"kv-server-monitor-{self.node_id}",
        )
        mode = "joining (non-voting)" if self._join else "voting"
        self._emit(
            f"started ({mode}) | raft={self._transport_kind}://{format_addr(self._raft_advertise)} "
            f"| http=http://{format_addr(self._client_advertise)} | data={self._data_dir}"
        )

    async def stop(self) -> None:
        """Gracefully shut down HTTP, Raft, transport, and storage in reverse startup order."""
        if self._stopping:
            return
        self._stopping = True
        self._emit("shutting down...")
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            await asyncio.gather(self._monitor_task, return_exceptions=True)
            self._monitor_task = None
        if self.http_server is not None:
            await self.http_server.stop()
            self.http_server = None
        if self.raft is not None:
            await self.raft.stop()
            self.raft = None
        if self.transport is not None:
            await self.transport.stop()
            self.transport = None
        if self.storage is not None:
            await self.storage.close()
            self.storage = None
        self._emit("stopped.")

    def _register_peer_local(
        self,
        node_id: NodeId,
        raft_addr: tuple[str, int],
        client_addr: tuple[str, int],
    ) -> None:
        """Record a peer's Raft and HTTP addresses locally and update the Raft transport."""
        self.peer_directory[node_id] = PeerEndpoint(
            node_id=node_id,
            raft_addr=raft_addr,
            client_addr=client_addr,
        )
        if node_id != self.node_id and self.transport is not None:
            self.transport.update_peer_addr(node_id, raft_addr)

    async def _propagate_peer(self, ep: PeerEndpoint) -> None:
        """Best-effort broadcast of a newly added peer's addresses to all existing peers.

        Raft itself only replicates node IDs (e.g. ``"n4"``) in its membership
        log entries, not IP/port pairs. Before calling ``raft.add_server()``,
        the leader pushes ``ep``'s addresses to every other node via
        ``POST /cluster/register-peer`` so followers immediately know how to
        talk to the newcomer if one of them later becomes leader.
        """
        payload = {
            "node_id": ep.node_id,
            "raft_addr": format_addr(ep.raft_addr),
            "client_addr": format_addr(ep.client_addr),
        }

        async def _notify(target: PeerEndpoint) -> None:
            with contextlib.suppress(OSError, TimeoutError, ValueError):
                await http_json_request(
                    target.client_addr,
                    "POST",
                    "/cluster/register-peer",
                    payload,
                    timeout=1.0,
                )

        targets = [
            p for nid, p in self.peer_directory.items() if nid not in (self.node_id, ep.node_id)
        ]
        if targets:
            await asyncio.gather(*(_notify(t) for t in targets))

    async def _sync_missing_voters(self) -> None:
        """If Raft's voter list contains an unknown node_id, fetch its addresses from a peer.

        Acts as a self-healing fallback to ``_propagate_peer``: if a node was
        temporarily offline when a new server joined (or missed the broadcast),
        it notices the unknown voter ID in ``raft.status().voters`` and queries
        ``GET /status`` on the leader (or another known peer) to learn the
        missing ``raft_addr`` and ``client_addr``.
        """
        if self.raft is None:
            return
        st = self.raft.status()
        missing = [v for v in st.voters if v not in self.peer_directory]
        if not missing:
            return

        # Prefer asking the current leader first, then fall back to any known peer.
        candidates: list[PeerEndpoint] = []
        if st.leader_id is not None and st.leader_id in self.peer_directory:
            candidates.append(self.peer_directory[st.leader_id])
        for nid, ep in self.peer_directory.items():
            if nid != self.node_id and ep not in candidates:
                candidates.append(ep)

        for ep in candidates:
            try:
                code, data = await http_json_request(ep.client_addr, "GET", "/status", timeout=1.0)
            except (OSError, TimeoutError, ValueError):
                continue
            if code != 200:
                continue
            raw_peers = data.get("peers")
            if not isinstance(raw_peers, dict):
                continue
            for nid in missing:
                info = raw_peers.get(nid)
                if isinstance(info, dict) and "raft_addr" in info and "client_addr" in info:
                    r_addr = parse_addr(str(info["raft_addr"]))
                    c_addr = parse_addr(str(info["client_addr"]))
                    self._register_peer_local(nid, r_addr, c_addr)
                    self._emit(f"learned peer {nid} from {ep.node_id} (raft={format_addr(r_addr)})")
            return

    async def _status_monitor_loop(self) -> None:
        """Log role/term/leader transitions and keep peer addresses synced with Raft voters."""
        last_seen: tuple[str, int, str | None, tuple[str, ...]] | None = None
        while not self._stopping:
            if self.raft is not None:
                st = self.raft.status()
                cur = (st.role.value, st.current_term, st.leader_id, st.voters)
                if cur != last_seen:
                    self._emit(
                        f"role={st.role.value} term={st.current_term} "
                        f"leader={st.leader_id or '-'} commit={st.commit_index} "
                        f"voters={','.join(st.voters)}"
                    )
                    last_seen = cur
                await self._sync_missing_voters()
            await asyncio.sleep(0.25)

    def _redirect_payload(
        self, reason: str, leader_id: NodeId | None
    ) -> tuple[int, dict[str, Any]]:
        """Build an HTTP 421 Misdirected Request response with a leader hint for clients.

        Includes both ``leader_id`` and ``leader_client_addr`` (when known) so
        a remote client can immediately retry against the leader without
        probing every node in the cluster.
        """
        leader_client: str | None = None
        if leader_id is not None and leader_id in self.peer_directory:
            leader_client = format_addr(self.peer_directory[leader_id].client_addr)
        return 421, {
            "error": reason,
            "leader_id": leader_id,
            "leader_client_addr": leader_client,
        }

    def _parse_json_body(self, body: bytes) -> dict[str, Any]:
        """Decode a UTF-8 JSON request body and verify that the top-level value is an object."""
        if not body:
            return {}
        obj = json.loads(body.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Request body must be a JSON object")
        return obj

    def _wal_bytes(self) -> int:
        """Return total on-disk bytes used by this node's WAL or segment files."""
        if not self._data_dir.exists():
            return 0
        total = 0
        for p in self._data_dir.iterdir():
            if p.is_file() and (p.name == "raft.wal" or p.name.endswith(".seg")):
                total += p.stat().st_size
        return total

    async def _handle_http(self, req: HttpRequest) -> tuple[int, dict[str, Any]]:
        """Route incoming HTTP requests to status, admin, membership, and KV endpoints.

        Endpoints:
        - ``GET /status``: Raft status, WAL size, and known peer directory.
        - ``GET /keys``: local (non-linearizable) dump of this node's KV store.
        - ``POST /admin/snapshot``: trigger manual log compaction on this node.
        - ``POST /cluster/register-peer``: add/update a peer's Raft + HTTP addresses.
        - ``POST /cluster/add``: propagate peer addresses and add a voting server.
        - ``POST /cluster/remove``: remove a voting server via Raft.
        - ``GET/PUT/DELETE /kv/<key>`` & ``POST /kv/<key>/cas``: replicated KV API.
        """
        assert self.raft is not None
        assert self.kv is not None
        assert self.sm is not None

        # --- Node & cluster inspection ---
        if req.method == "GET" and req.path == "/status":
            st = self.raft.status()
            return 200, {
                "node_id": st.node_id,
                "role": st.role.value,
                "current_term": st.current_term,
                "leader_id": st.leader_id,
                "commit_index": st.commit_index,
                "last_applied": st.last_applied,
                "last_log_index": st.last_log_index,
                "last_log_term": st.last_log_term,
                "snapshot_index": st.snapshot_index,
                "snapshot_term": st.snapshot_term,
                "voters": list(st.voters),
                "wal_bytes": self._wal_bytes(),
                "raft_addr": format_addr(self._raft_advertise),
                "client_addr": format_addr(self._client_advertise),
                "peers": {nid: ep.to_dict() for nid, ep in sorted(self.peer_directory.items())},
            }

        if req.method == "GET" and req.path == "/keys":
            # Reads directly from the local state machine snapshot (useful for inspecting
            # follower replicas without going through the leader's ReadIndex protocol).
            snap_obj = json.loads(self.sm.snapshot().decode("utf-8"))
            decoded: dict[str, dict[str, Any]] = {}
            for k in sorted(snap_obj["store"]):
                item = snap_obj["store"][k]
                raw_bytes = base64.b64decode(item["value"].encode("ascii"))
                decoded[k] = {
                    "value": raw_bytes.decode("utf-8", errors="replace"),
                    "version": int(item["version"]),
                }
            return 200, {"node_id": self.node_id, "keys": decoded}

        # --- Local log compaction ---
        if req.method == "POST" and req.path == "/admin/snapshot":
            before = self._wal_bytes()
            snap = await self.raft.compact_log()
            after = self._wal_bytes()
            if snap is None:
                return 200, {"compacted": False, "wal_before": before, "wal_after": after}
            self._emit(
                f"compacted snapshot index={snap.last_included_index} "
                f"term={snap.last_included_term} ({before}B -> {after}B)"
            )
            return 200, {
                "compacted": True,
                "last_included_index": snap.last_included_index,
                "last_included_term": snap.last_included_term,
                "wal_before": before,
                "wal_after": after,
            }

        # --- Peer address discovery & dynamic membership ---
        if req.method == "POST" and req.path == "/cluster/register-peer":
            try:
                data = self._parse_json_body(req.body)
                nid = str(data["node_id"])
                r_addr = parse_addr(str(data["raft_addr"]))
                c_addr = parse_addr(str(data["client_addr"]))
            except (KeyError, ValueError) as exc:
                return 400, {"error": str(exc)}
            self._register_peer_local(nid, r_addr, c_addr)
            self._emit(f"registered peer {nid} (raft={format_addr(r_addr)})")
            return 200, {"ok": True}

        if req.method == "POST" and req.path == "/cluster/add":
            try:
                data = self._parse_json_body(req.body)
                nid = str(data["node_id"])
                r_addr = parse_addr(str(data["raft_addr"]))
                c_addr = parse_addr(str(data["client_addr"]))
            except (KeyError, ValueError) as exc:
                return 400, {"error": str(exc)}
            # Register locally and fan out the newcomer's addresses before proposing the
            # Raft membership change so the leader can immediately dial the joining node.
            ep = PeerEndpoint(node_id=nid, raft_addr=r_addr, client_addr=c_addr)
            self._register_peer_local(nid, r_addr, c_addr)
            await self._propagate_peer(ep)
            try:
                voters = await self.raft.add_server(nid, timeout=self._request_timeout)
            except NotLeaderError as exc:
                return self._redirect_payload("not_leader", exc.leader_id)
            except LeadershipLostError as exc:
                return self._redirect_payload("leadership_lost", exc.leader_id)
            except ConfigChangeError as exc:
                return 409, {"error": str(exc)}
            except (ProposalTimeoutError, NodeStoppedError) as exc:
                return 503, {"error": str(exc)}
            return 200, {
                "voters": list(voters),
                "peers": {k: v.to_dict() for k, v in sorted(self.peer_directory.items())},
            }

        if req.method == "POST" and req.path == "/cluster/remove":
            try:
                data = self._parse_json_body(req.body)
                nid = str(data["node_id"])
            except (KeyError, ValueError) as exc:
                return 400, {"error": str(exc)}
            try:
                voters = await self.raft.remove_server(nid, timeout=self._request_timeout)
            except NotLeaderError as exc:
                return self._redirect_payload("not_leader", exc.leader_id)
            except LeadershipLostError as exc:
                return self._redirect_payload("leadership_lost", exc.leader_id)
            except ConfigChangeError as exc:
                return 409, {"error": str(exc)}
            except (ProposalTimeoutError, NodeStoppedError) as exc:
                return 503, {"error": str(exc)}
            return 200, {"voters": list(voters)}

        # --- Key-value routes: /kv/<key> and /kv/<key>/cas ---
        if req.path.startswith("/kv/"):
            rest = req.path[len("/kv/") :]
            is_cas = req.method == "POST" and rest.endswith("/cas")
            key = rest[: -len("/cas")] if is_cas else rest
            if not key or "/" in key:
                return 400, {"error": f"Invalid key path {req.path!r}"}

            try:
                if req.method == "GET" and not is_cas:
                    # Linearizable read: confirms leadership via ReadIndex before reading.
                    val_obj = await self.kv.get(key, timeout=self._request_timeout)
                    if val_obj is None:
                        return 404, {"found": False, "key": key}
                    return 200, {
                        "found": True,
                        "key": key,
                        "value": val_obj.value.decode("utf-8", errors="replace"),
                        "version": val_obj.version,
                    }

                # Write operations accept optional client_id + seq_num for Raft session
                # deduplication; if omitted (e.g. raw curl calls), generate a one-shot ID.
                data = self._parse_json_body(req.body)
                client_id = str(data.get("client_id") or f"oneshot-{uuid.uuid4()}")
                seq_num = int(data.get("seq_num", 1))

                if req.method == "PUT" and not is_cas:
                    if "value" not in data:
                        return 400, {"error": "Missing 'value' field"}
                    val_bytes = str(data["value"]).encode("utf-8")
                    put_res = await self.kv.put(
                        key,
                        val_bytes,
                        client_id=client_id,
                        seq_num=seq_num,
                        timeout=self._request_timeout,
                    )
                    prev_obj = (
                        {
                            "value": put_res.previous.value.decode("utf-8", errors="replace"),
                            "version": put_res.previous.version,
                        }
                        if put_res.previous is not None
                        else None
                    )
                    return 200, {"key": key, "version": put_res.version, "previous": prev_obj}

                if req.method == "DELETE" and not is_cas:
                    del_res = await self.kv.delete(
                        key,
                        client_id=client_id,
                        seq_num=seq_num,
                        timeout=self._request_timeout,
                    )
                    prev_obj = (
                        {
                            "value": del_res.previous.value.decode("utf-8", errors="replace"),
                            "version": del_res.previous.version,
                        }
                        if del_res.previous is not None
                        else None
                    )
                    return 200, {"key": key, "existed": del_res.existed, "previous": prev_obj}

                if is_cas:
                    if "value" not in data or "expected_version" not in data:
                        return 400, {"error": "Missing 'expected_version' or 'value' field"}
                    raw_exp = data["expected_version"]
                    expected_version = None if raw_exp is None else int(raw_exp)
                    cas_res = await self.kv.cas(
                        key,
                        expected_version,
                        str(data["value"]).encode("utf-8"),
                        client_id=client_id,
                        seq_num=seq_num,
                        timeout=self._request_timeout,
                    )
                    cur_obj = (
                        {
                            "value": cas_res.current.value.decode("utf-8", errors="replace"),
                            "version": cas_res.current.version,
                        }
                        if cas_res.current is not None
                        else None
                    )
                    return 200, {"key": key, "swapped": cas_res.swapped, "current": cur_obj}

                return 405, {"error": f"Method {req.method} not allowed on {req.path}"}
            except NotLeaderError as exc:
                return self._redirect_payload("not_leader", exc.leader_id)
            except LeadershipLostError as exc:
                return self._redirect_payload("leadership_lost", exc.leader_id)
            except (ProposalTimeoutError, NodeStoppedError) as exc:
                return 503, {"error": str(exc)}
            except ValueError as exc:
                return 400, {"error": str(exc)}

        return 404, {"error": f"Unknown endpoint: {req.method} {req.path}"}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for node identity, cluster config, network bindings, and storage."""
    parser = argparse.ArgumentParser(description="Standalone pyraft-asyncio KV server node.")
    parser.add_argument("--id", required=True, dest="node_id", help="Unique node ID (e.g. n1).")
    parser.add_argument(
        "--cluster",
        type=Path,
        default=None,
        help="Path to shared cluster JSON config (e.g. examples/cluster_local.json).",
    )
    parser.add_argument(
        "--raft-addr",
        default=None,
        help="Advertised Raft peer host:port (overrides cluster config; required with --join).",
    )
    parser.add_argument(
        "--raft-listen",
        default=None,
        help="Local bind host:port for Raft peer traffic (default: same as --raft-addr).",
    )
    parser.add_argument(
        "--client-addr",
        default=None,
        help="Advertised HTTP client host:port (overrides cluster config; required with --join).",
    )
    parser.add_argument(
        "--client-listen",
        default=None,
        help="Local bind host:port for HTTP client API (default: same as --client-addr).",
    )
    parser.add_argument(
        "--peers",
        default=None,
        help="Comma-separated Raft peers n2=host:port,n3=host:port (when not using --cluster).",
    )
    parser.add_argument(
        "--client-peers",
        default=None,
        help="Optional comma-separated HTTP client peer addresses n2=host:port,n3=host:port.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory for this node's WAL segments and snapshot.dat.",
    )
    parser.add_argument(
        "--join",
        action="store_true",
        help="Start as a passive non-voting node ready to join via add-node / POST /cluster/add.",
    )
    parser.add_argument(
        "--transport",
        choices=("tcp", "udp"),
        default=None,
        help="Raft peer transport protocol (default: from cluster config or tcp).",
    )
    parser.add_argument(
        "--storage",
        choices=("segmented", "wal", "memory"),
        default=None,
        help="Storage engine (default: from cluster config or segmented).",
    )
    parser.add_argument(
        "--no-fsync",
        action="store_true",
        help="Disable os.fsync() for faster local demos (not power-loss safe).",
    )
    parser.add_argument("--snapshot-threshold", type=int, default=None)
    parser.add_argument("--heartbeat-ms", type=int, default=None)
    parser.add_argument("--election-min-ms", type=int, default=None)
    parser.add_argument("--election-max-ms", type=int, default=None)
    parser.add_argument("--quiet", action="store_true", help="Suppress node lifecycle logs.")
    return parser.parse_args(argv)


def _build_app(args: argparse.Namespace) -> KVServerApp:
    """Merge shared ``--cluster`` JSON defaults with per-node CLI flag overrides."""
    peer_dir: dict[NodeId, PeerEndpoint] = {}
    transport_kind = "tcp"
    storage_kind = "segmented"
    heartbeat_ms = 100
    election_min_ms = 350
    election_max_ms = 700
    snapshot_threshold: int | None = None

    # 1. Load cluster-wide defaults from --cluster JSON if provided.
    if args.cluster is not None:
        spec = load_cluster_spec(args.cluster)
        peer_dir.update(spec.nodes)
        transport_kind = spec.transport
        storage_kind = spec.storage
        heartbeat_ms = spec.heartbeat_ms
        election_min_ms = spec.election_min_ms
        election_max_ms = spec.election_max_ms
        snapshot_threshold = spec.snapshot_threshold

    # 2. Apply explicit --peers / --client-peers maps (defaults HTTP port to raft_port + 1000).
    if args.peers is not None:
        raft_map = parse_peer_map(args.peers)
        client_map = parse_peer_map(args.client_peers) if args.client_peers else {}
        for nid, r_addr in raft_map.items():
            c_addr = client_map.get(nid, (r_addr[0], r_addr[1] + 1000))
            peer_dir[nid] = PeerEndpoint(node_id=nid, raft_addr=r_addr, client_addr=c_addr)

    # 3. Resolve this node's advertised and local listen addresses.
    existing = peer_dir.get(args.node_id)
    if args.raft_addr is not None:
        raft_adv = parse_addr(args.raft_addr)
    elif existing is not None:
        raft_adv = existing.raft_addr
    else:
        raise ValueError("Provide --raft-addr or define this node in --cluster")

    if args.client_addr is not None:
        client_adv = parse_addr(args.client_addr)
    elif existing is not None:
        client_adv = existing.client_addr
    else:
        raise ValueError("Provide --client-addr or define this node in --cluster")

    raft_listen = parse_addr(args.raft_listen) if args.raft_listen else raft_adv
    client_listen = parse_addr(args.client_listen) if args.client_listen else client_adv

    config = RaftConfig(
        heartbeat_interval_ms=args.heartbeat_ms or heartbeat_ms,
        election_timeout_min_ms=args.election_min_ms or election_min_ms,
        election_timeout_max_ms=args.election_max_ms or election_max_ms,
        snapshot_threshold_entries=(
            args.snapshot_threshold if args.snapshot_threshold is not None else snapshot_threshold
        ),
    )

    return KVServerApp(
        node_id=args.node_id,
        raft_listen=raft_listen,
        raft_advertise=raft_adv,
        client_listen=client_listen,
        client_advertise=client_adv,
        peer_directory=peer_dir,
        data_dir=args.data_dir,
        config=config,
        transport_kind=args.transport or transport_kind,
        storage_kind=args.storage or storage_kind,
        fsync=not args.no_fsync,
        join=args.join,
        quiet=args.quiet,
    )


async def _serve(app: KVServerApp) -> None:
    """Run ``app`` until ``SIGINT`` or ``SIGTERM`` arrives, then perform a clean shutdown."""
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    # Register OS signal handlers so Ctrl-C or `kill <pid>` flushes and closes WAL files cleanly.
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    await app.start()
    try:
        await stop_event.wait()
    finally:
        await app.stop()


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for launching a standalone Raft KV server process."""
    args = _parse_args(argv)
    app = _build_app(args)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_serve(app))


if __name__ == "__main__":
    main()
