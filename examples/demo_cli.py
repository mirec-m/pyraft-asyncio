"""Interactive CLI demo for a live local Raft + Key-Value Store cluster.

Run directly from the repository root (no extra dependencies required):

    .venv/bin/python examples/demo_cli.py
    .venv/bin/python examples/demo_cli.py --nodes 5 --transport udp --storage segmented

Architecture overview:
- Every node in the cluster runs inside this single Python ``asyncio`` process,
  making it easy to observe Raft elections, log replication, failovers, log
  compaction, and dynamic membership changes from one terminal.
- Even though nodes share one process, they communicate over real localhost
  sockets (``AsyncioTcpTransport`` or ``AsyncioUdpTransport``) and persist
  their Raft state to real crash-safe disk logs (``FileWalStorage`` or
  ``SegmentedWalStorage``), exercising the full production I/O path.
- User input is read on a background worker thread via ``asyncio.to_thread``
  so blocking terminal reads never stall the ``asyncio`` event loop where
  Raft heartbeats, election timers, and RPC handlers are running.
- On POSIX terminals, Python's stdlib ``readline`` module is loaded when
  available to enable arrow-up/down command history and line editing.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import shlex
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Allow running directly via `python examples/demo_cli.py` without setting PYTHONPATH.
_EXAMPLES_DIR = str(Path(__file__).resolve().parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from kv_app import ClusterUnavailableError, KVClient, KVNode, KVStateMachine  # noqa: E402
from pyraft_asyncio import (  # noqa: E402
    AsyncioTcpTransport,
    AsyncioUdpTransport,
    FileWalStorage,
    NodeId,
    RaftConfig,
    RaftError,
    RaftNode,
    Role,
    SegmentedWalStorage,
)

# Type aliases for the swappable transport and disk-storage backends supported by the demo.
TransportKind = Literal["tcp", "udp"]
StorageKind = Literal["wal", "segmented"]
DemoTransport = AsyncioTcpTransport | AsyncioUdpTransport
DemoStorage = FileWalStorage | SegmentedWalStorage


def _wal_bytes(data_dir: Path) -> int:
    """Return total on-disk bytes used by WAL files in ``data_dir``.

    Counts both the single-file WAL (``raft.wal`` from ``FileWalStorage``) and
    rotated segment files (``*.seg`` from ``SegmentedWalStorage``) so the user
    can watch log growth and see disk usage drop after running ``snapshot``.
    """
    if not data_dir.exists():
        return 0
    return sum(
        p.stat().st_size
        for p in data_dir.iterdir()
        if p.is_file() and (p.name == "raft.wal" or p.name.endswith(".seg"))
    )


@dataclass
class _NodeSlot:
    """Live runtime handles (or stopped placeholder) for a single cluster node.

    When a node is killed via ``kill <node_id>``, its ``_NodeSlot`` stays in
    ``DemoCluster._slots`` with ``running=False`` and its ``data_dir`` intact
    on disk, so ``restart <node_id>`` can reboot it from its saved WAL and
    snapshot files.
    """

    node_id: NodeId
    data_dir: Path
    running: bool
    raft: RaftNode | None = None
    kv: KVNode | None = None
    sm: KVStateMachine | None = None
    transport: DemoTransport | None = None
    storage: DemoStorage | None = None
    port: int | None = None


class DemoCluster:
    """Manages a live local Raft + KV cluster with fault injection and membership controls.

    Hosts N ``RaftNode`` + ``KVNode`` instances inside one ``asyncio`` event loop,
    wiring them together over localhost TCP/UDP sockets and per-node disk
    directories. Provides operations to simulate crashes (``kill_node``),
    disk-backed recoveries (``restart_node``), manual log compaction
    (``snapshot_nodes``), and online cluster resizing (``add_node`` /
    ``remove_node``).
    """

    def __init__(
        self,
        *,
        num_nodes: int = 3,
        data_dir: Path | None = None,
        config: RaftConfig | None = None,
        request_timeout: float = 2.0,
        transport_kind: TransportKind = "tcp",
        storage_kind: StorageKind = "wal",
    ) -> None:
        """Configure cluster size, storage/transport backends, and Raft timing parameters.

        If ``data_dir`` is omitted, a temporary directory is created and
        automatically deleted when ``stop()`` runs. Passing an explicit
        ``data_dir`` keeps the WAL and snapshot files on disk after exit.
        """
        if num_nodes < 1:
            raise ValueError("num_nodes must be >= 1")
        self._num_nodes = num_nodes
        self._transport_kind: TransportKind = transport_kind
        self._storage_kind: StorageKind = storage_kind
        # Only delete data_dir on shutdown when this class created the temp dir itself.
        self._owns_dir = data_dir is None
        self.data_dir = (
            Path(tempfile.mkdtemp(prefix="pyraft-demo-")) if data_dir is None else Path(data_dir)
        )
        # Slightly relaxed default timers keep CPU usage negligible while waiting at the prompt
        # while still completing leader failovers in under a second.
        self.config = (
            config
            if config is not None
            else RaftConfig(
                heartbeat_interval_ms=80,
                election_timeout_min_ms=250,
                election_timeout_max_ms=500,
            )
        )
        self._request_timeout = request_timeout
        self._slots: dict[NodeId, _NodeSlot] = {}
        self._client: KVClient | None = None
        self._started = False

    @property
    def node_ids(self) -> tuple[NodeId, ...]:
        """Return all known node IDs in the cluster (both running and stopped)."""
        return tuple(self._slots.keys())

    def _make_transport(self, node_id: NodeId) -> DemoTransport:
        """Create a localhost transport bound to port 0 so the OS assigns a free port.

        Peer addresses start empty and are populated once every node's socket
        has bound and revealed its ephemeral port.
        """
        if self._transport_kind == "udp":
            return AsyncioUdpTransport(node_id, "127.0.0.1", 0, {})
        return AsyncioTcpTransport(node_id, "127.0.0.1", 0, {})

    async def start(self) -> None:
        """Start all initial cluster nodes and wait briefly for an initial leader.

        Bootstrap happens in three steps because nodes bind ephemeral ports:
        1. Start every node's transport so the OS assigns each a free port.
        2. Cross-register every node's ``(127.0.0.1, port)`` with all peers.
        3. Start ``RaftNode`` and ``KVNode`` on each slot and wait for election.
        """
        if self._started:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        initial_ids = [f"n{i}" for i in range(1, self._num_nodes + 1)]

        # 1. Start transports first so every node gets an OS-assigned localhost port.
        for nid in initial_ids:
            node_dir = self.data_dir / nid
            node_dir.mkdir(parents=True, exist_ok=True)
            transport = self._make_transport(nid)
            await transport.start()
            self._slots[nid] = _NodeSlot(
                node_id=nid,
                data_dir=node_dir,
                running=False,
                transport=transport,
                port=transport.bound_port,
            )

        # 2. Wire every node's transport with the addresses of all peers.
        self._sync_all_peer_addrs()

        # 3. Boot RaftNode + KVNode on every slot.
        for nid in initial_ids:
            peers = [p for p in initial_ids if p != nid]
            await self._boot_slot(self._slots[nid], peers=peers, join=False)

        self._started = True
        self._rebuild_client()
        await self.wait_for_leader(timeout=5.0)

    async def stop(self) -> None:
        """Cleanly stop all running nodes, transports, and WAL files.

        Also removes ``self.data_dir`` if it was auto-created as a temp folder.
        """
        for slot in list(self._slots.values()):
            await self._teardown_slot(slot)
        self._client = None
        self._started = False
        if self._owns_dir and self.data_dir.exists():
            shutil.rmtree(self.data_dir, ignore_errors=True)

    def _make_storage(self, data_dir: Path) -> DemoStorage:
        """Open the configured WAL storage backend inside a node's directory."""
        if self._storage_kind == "segmented":
            return SegmentedWalStorage(data_dir)
        return FileWalStorage(data_dir)

    async def _boot_slot(
        self,
        slot: _NodeSlot,
        *,
        peers: list[NodeId],
        join: bool,
    ) -> None:
        """Instantiate and start storage, state machine, RaftNode, and KVNode for one slot.

        When ``slot.data_dir`` already holds a WAL/snapshot (on ``restart``),
        ``RaftNode.start()`` replays persisted entries and restores the latest
        snapshot into the fresh ``KVStateMachine`` before resuming replication.
        """
        assert slot.transport is not None
        storage = self._make_storage(slot.data_dir)
        sm = KVStateMachine()
        raft = RaftNode(
            node_id=slot.node_id,
            peers=peers,
            state_machine=sm,
            storage=storage,
            transport=slot.transport,
            config=self.config,
            join=join,
        )
        await raft.start()
        slot.storage = storage
        slot.sm = sm
        slot.raft = raft
        slot.kv = KVNode(slot.node_id, raft, sm)
        slot.running = True

    async def _teardown_slot(self, slot: _NodeSlot) -> None:
        """Stop a node's Raft engine, network socket, and WAL handle without deleting disk data."""
        slot.running = False
        if slot.raft is not None:
            await slot.raft.stop()
            slot.raft = None
        if slot.transport is not None:
            await slot.transport.stop()
            slot.transport = None
        if slot.storage is not None:
            await slot.storage.close()
            slot.storage = None
        slot.kv = None
        slot.sm = None
        slot.port = None

    def _sync_all_peer_addrs(self) -> None:
        """Broadcast every running node's localhost address to all other running transports.

        Called at startup, after a node restarts (receiving a new ephemeral port),
        and when a new node is added dynamically.
        """
        for nid, slot in self._slots.items():
            if slot.transport is None:
                continue
            for peer_id, peer_slot in self._slots.items():
                if peer_id != nid and peer_slot.port is not None:
                    slot.transport.update_peer_addr(peer_id, ("127.0.0.1", peer_slot.port))

    def _rebuild_client(self) -> None:
        """Refresh the in-process ``KVClient`` with the currently running ``KVNode`` handles.

        ``KVClient`` automatically routes requests to the current leader and retries
        across surviving nodes during an election failover.
        """
        live_kv = {
            nid: slot.kv
            for nid, slot in self._slots.items()
            if slot.running and slot.kv is not None
        }
        if not live_kv:
            self._client = None
            return
        self._client = KVClient(
            live_kv,
            max_retries=25,
            retry_delay=0.05,
            request_timeout=self._request_timeout,
        )

    def _require_client(self) -> KVClient:
        """Return the active ``KVClient`` or raise if every node has been killed."""
        if self._client is None:
            raise ClusterUnavailableError("No running nodes in cluster")
        return self._client

    def find_leader_id(self) -> NodeId | None:
        """Return the running leader with the highest term, if any.

        During a brief failover window two nodes can momentarily believe they
        are leader (an old deposed leader and a newly elected one); picking the
        highest term identifies the true current leader.
        """
        best_id: NodeId | None = None
        best_term = -1
        for nid, slot in self._slots.items():
            if not slot.running or slot.raft is None:
                continue
            st = slot.raft.status()
            if st.role is Role.LEADER and st.current_term > best_term:
                best_id = nid
                best_term = st.current_term
        return best_id

    async def wait_for_leader(self, timeout: float = 5.0) -> NodeId | None:
        """Poll until a running leader is elected or ``timeout`` seconds elapse."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            leader_id = self.find_leader_id()
            if leader_id is not None:
                return leader_id
            await asyncio.sleep(0.02)
        return None

    def _current_voters(self) -> tuple[NodeId, ...]:
        """Return the cluster's latest committed voter set from the leader or any live node."""
        leader_id = self.find_leader_id()
        if leader_id is not None:
            leader_raft = self._slots[leader_id].raft
            if leader_raft is not None:
                return leader_raft.status().voters
        for slot in self._slots.values():
            if slot.running and slot.raft is not None:
                return slot.raft.status().voters
        return tuple(self._slots.keys())

    async def kill_node(self, node_id: NodeId) -> str:
        """Stop a single node (keeping its WAL and snapshot files on disk).

        Simulates a crash stop: the node stops answering RPCs and heartbeats.
        If it was the leader, the remaining quorum will time out and elect a
        new leader automatically.
        """
        slot = self._slots.get(node_id)
        if slot is None:
            raise ValueError(f"Unknown node {node_id!r}")
        if not slot.running:
            return f"Node {node_id} is already stopped."
        await self._teardown_slot(slot)
        self._rebuild_client()
        return f"Killed {node_id} (data preserved in {slot.data_dir})."

    async def restart_node(self, node_id: NodeId) -> str:
        """Restart a stopped node from its saved WAL + snapshot directory.

        Binds a fresh ephemeral port, broadcasts the updated port to all peers,
        and replays the node's on-disk log before catching up with the leader.
        """
        slot = self._slots.get(node_id)
        if slot is None:
            raise ValueError(f"Unknown node {node_id!r}")
        if slot.running:
            return f"Node {node_id} is already running."

        transport = self._make_transport(node_id)
        await transport.start()
        slot.transport = transport
        slot.port = transport.bound_port
        self._sync_all_peer_addrs()

        voters = self._current_voters()
        peers = [p for p in voters if p != node_id]
        # If the node was removed while stopped, boot it passively (join=True) so it does not
        # start disruptive elections against a cluster that no longer considers it a voter.
        await self._boot_slot(slot, peers=peers, join=(node_id not in voters))
        self._rebuild_client()
        return f"Restarted {node_id} on 127.0.0.1:{slot.port}."

    async def add_node(self, node_id: NodeId) -> str:
        """Spin up a new joining node and add it as a voting member via the leader.

        The new node boots with ``join=True`` (passive non-voting mode) so it
        waits for the leader to stream the existing log/snapshot and commit a
        membership-change entry via ``leader_raft.add_server()``. If the
        membership change fails or times out, the new node is torn down cleanly.
        """
        if not node_id or any(ch.isspace() for ch in node_id):
            raise ValueError("Node ID must be a non-empty word without whitespace")
        if node_id in self._slots:
            raise ValueError(
                f"Node {node_id!r} already exists (use 'restart {node_id}' if stopped)"
            )

        leader_id = await self.wait_for_leader(timeout=2.0)
        if leader_id is None:
            raise ClusterUnavailableError("No leader available to add a server")
        leader_raft = self._slots[leader_id].raft
        assert leader_raft is not None

        current_voters = list(leader_raft.status().voters)
        node_dir = self.data_dir / node_id
        node_dir.mkdir(parents=True, exist_ok=True)
        transport = self._make_transport(node_id)
        await transport.start()
        slot = _NodeSlot(
            node_id=node_id,
            data_dir=node_dir,
            running=False,
            transport=transport,
            port=transport.bound_port,
        )
        self._slots[node_id] = slot
        # Share the new node's port with existing peers before asking the leader to dial it.
        self._sync_all_peer_addrs()
        await self._boot_slot(slot, peers=current_voters, join=True)

        try:
            new_voters = await leader_raft.add_server(node_id, timeout=self._request_timeout)
        except Exception:
            # Roll back local slot state if Raft rejected or timed out the config change.
            await self._teardown_slot(slot)
            del self._slots[node_id]
            raise

        self._rebuild_client()
        return f"Added {node_id} on 127.0.0.1:{slot.port}. Active voters: {', '.join(new_voters)}"

    async def remove_node(self, node_id: NodeId) -> str:
        """Remove a voting member via the leader (supports leader self-removal too).

        The removed node remains running as a non-voting process until killed;
        if the leader removes itself, Raft steps it down once the new
        configuration commits.
        """
        if node_id not in self._slots:
            raise ValueError(f"Unknown node {node_id!r}")
        leader_id = await self.wait_for_leader(timeout=2.0)
        if leader_id is None:
            raise ClusterUnavailableError("No leader available to remove a server")
        leader_raft = self._slots[leader_id].raft
        assert leader_raft is not None

        new_voters = await leader_raft.remove_server(node_id, timeout=self._request_timeout)
        note = " (leader stepped down after self-removal)" if node_id == leader_id else ""
        return f"Removed {node_id}{note}. Active voters: {', '.join(new_voters)}"

    async def snapshot_nodes(self, target: NodeId | None = None) -> str:
        """Trigger manual log compaction on one node or on all running nodes.

        Calls ``raft.compact_log()`` to snapshot the current ``KVStateMachine``
        and discard already-applied WAL entries, reporting before/after WAL
        sizes in bytes.
        """
        if target is not None:
            slot = self._slots.get(target)
            if slot is None:
                raise ValueError(f"Unknown node {target!r}")
            if not slot.running or slot.raft is None:
                raise ValueError(f"Node {target!r} is stopped")
            targets = [slot]
        else:
            targets = [s for s in self._slots.values() if s.running and s.raft is not None]
            if not targets:
                return "No running nodes to snapshot."

        lines: list[str] = []
        for slot in targets:
            assert slot.raft is not None
            before = _wal_bytes(slot.data_dir)
            snap = await slot.raft.compact_log()
            after = _wal_bytes(slot.data_dir)
            if snap is None:
                lines.append(f"{slot.node_id}: nothing new to compact (WAL {after} B)")
            else:
                lines.append(
                    f"{slot.node_id}: compacted up to index={snap.last_included_index} "
                    f"(term={snap.last_included_term}), WAL {before} B -> {after} B"
                )
        return "\n".join(lines)

    def local_keys(self, target: NodeId | None = None) -> tuple[NodeId, dict[str, tuple[str, int]]]:
        """Inspect local KVStateMachine contents of a node (defaults to current leader).

        Unlike ``get`` (which performs a linearizable ReadIndex round-trip
        through the leader), this reads a node's local state machine snapshot
        directly so you can verify that followers have replicated your writes.
        """
        node_id = target if target is not None else self.find_leader_id()
        if node_id is None:
            raise ClusterUnavailableError("No leader elected (specify a node_id to inspect)")
        slot = self._slots.get(node_id)
        if slot is None:
            raise ValueError(f"Unknown node {node_id!r}")
        if not slot.running or slot.sm is None:
            raise ValueError(f"Node {node_id!r} is stopped")

        snap_obj = json.loads(slot.sm.snapshot().decode("utf-8"))
        store = snap_obj["store"]
        decoded: dict[str, tuple[str, int]] = {}
        for k in sorted(store):
            raw_bytes = base64.b64decode(store[k]["value"].encode("ascii"))
            decoded[k] = (raw_bytes.decode("utf-8", errors="replace"), int(store[k]["version"]))
        return node_id, decoded

    def format_status(self) -> str:
        """Render a tabular summary of every cluster node's Raft state and WAL size.

        Columns show each node's up/stopped state, Raft role, term, perceived
        leader, commit/applied/log/snapshot indices, on-disk WAL bytes, and
        committed voter list.
        """
        header = (
            f"{'NODE':<6} {'STATE':<7} {'ROLE':<9} {'TERM':>4} {'LEADER':<6} "
            f"{'COMMIT':>6} {'APPLIED':>7} {'LOG':>5} {'SNAP':>5} {'WAL_B':>7}  VOTERS"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for nid, slot in self._slots.items():
            wal_bytes = _wal_bytes(slot.data_dir)
            if not slot.running or slot.raft is None:
                rows.append(
                    f"{nid:<6} {'STOPPED':<7} {'-':<9} {'-':>4} {'-':<6} "
                    f"{'-':>6} {'-':>7} {'-':>5} {'-':>5} {wal_bytes:>7}  -"
                )
                continue
            st = slot.raft.status()
            leader_str = st.leader_id if st.leader_id is not None else "-"
            voters_str = ",".join(st.voters)
            rows.append(
                f"{nid:<6} {'UP':<7} {st.role.value:<9} {st.current_term:>4} {leader_str:<6} "
                f"{st.commit_index:>6} {st.last_applied:>7} {st.last_log_index:>5} "
                f"{st.snapshot_index:>5} {wal_bytes:>7}  {voters_str}"
            )
        return "\n".join(rows)


HELP_TEXT = """Available commands:
  KV operations (replicated through Raft):
    put <key> <value>                 Write a key (quote values with spaces)
    get <key>                         Linearizable read via ReadIndex
    delete <key>                      Delete a key (alias: del)
    cas <key> <ver|none> <new_val>    Compare-and-swap if version matches
    keys [node_id]                    Show local KV entries on leader (or node_id)

  Cluster inspection:
    status                            Show node roles, terms, log/snap indices, WAL size (alias: st)
    leader                            Show the current leader and term
    wait-leader [seconds]             Wait until a leader is elected (default: 5s)

  Fault injection & operations:
    kill <node_id>                    Stop a node, keeping its disk WAL/snapshot (alias: stop)
    kill-leader                       Stop the current leader to trigger an election
    restart <node_id>                 Restart a stopped node from disk (alias: start)
    snapshot [node_id]                Compact log on one node or all running nodes (alias: compact)
    add-node <node_id>                Join a new voting server into the cluster
    remove-node <node_id>             Remove a voting server from the cluster

  Shell:
    help                              Show this message (alias: ?)
    quit                              Shut down cluster and exit (alias: exit)"""


class DemoShell:
    """Command parser and dispatcher for interactive or scripted control of DemoCluster.

    Separated from ``run_repl`` so automated tests and scripts can feed command
    strings directly to ``execute()`` without touching stdin/stdout.
    """

    def __init__(self, cluster: DemoCluster) -> None:
        """Bind the shell to a ``DemoCluster`` instance."""
        self.cluster = cluster
        self.should_exit = False

    async def execute(self, line: str) -> str:
        """Execute one command line and return human-readable output (never raises).

        Uses ``shlex.split`` so quoted values with spaces (for example
        ``put greeting "hello world"``) are parsed like a normal shell.
        """
        stripped = line.strip()
        if not stripped:
            return ""
        try:
            parts = shlex.split(stripped)
        except ValueError as exc:
            return f"Parse error: {exc}"

        cmd = parts[0].lower()
        args = parts[1:]

        try:
            return await self._dispatch(cmd, args)
        except (RaftError, ClusterUnavailableError, ValueError) as exc:
            return f"Error: {exc}"

    async def _dispatch(self, cmd: str, args: list[str]) -> str:
        """Route a parsed command and its arguments to the corresponding cluster action."""
        if cmd in ("help", "?"):
            return HELP_TEXT
        if cmd in ("quit", "exit"):
            self.should_exit = True
            return "Shutting down cluster..."
        if cmd in ("status", "st"):
            return self.cluster.format_status()
        if cmd == "leader":
            leader_id = self.cluster.find_leader_id()
            if leader_id is None:
                return "No leader currently elected."
            st = self.cluster._slots[leader_id].raft
            assert st is not None
            return f"Leader: {leader_id} (term {st.status().current_term})"
        if cmd == "wait-leader":
            timeout = float(args[0]) if args else 5.0
            leader_id = await self.cluster.wait_for_leader(timeout=timeout)
            if leader_id is None:
                return f"No leader elected within {timeout:.1f}s."
            raft = self.cluster._slots[leader_id].raft
            assert raft is not None
            return f"Leader ready: {leader_id} (term {raft.status().current_term})"
        if cmd == "put":
            if len(args) != 2:
                return "Usage: put <key> <value>"
            key, val = args
            res = await self.cluster._require_client().put(key, val.encode("utf-8"))
            prev_txt = ""
            if res.previous is not None:
                prev_val = res.previous.value.decode("utf-8", "replace")
                prev_txt = f" (replaced v{res.previous.version}={prev_val!r})"
            return f"OK: {key} = {val!r} (version {res.version}){prev_txt}"
        if cmd == "get":
            if len(args) != 1:
                return "Usage: get <key>"
            val_obj = await self.cluster._require_client().get(args[0])
            if val_obj is None:
                return f"{args[0]}: (not found)"
            decoded = val_obj.value.decode("utf-8", "replace")
            return f"{args[0]} = {decoded!r} (version {val_obj.version})"
        if cmd in ("delete", "del"):
            if len(args) != 1:
                return "Usage: delete <key>"
            del_res = await self.cluster._require_client().delete(args[0])
            if not del_res.existed:
                return f"{args[0]}: did not exist"
            assert del_res.previous is not None
            old = del_res.previous.value.decode("utf-8", "replace")
            return f"Deleted {args[0]} (was v{del_res.previous.version}={old!r})"
        if cmd == "cas":
            if len(args) != 3:
                return "Usage: cas <key> <expected_version|none> <new_value>"
            key, raw_ver, new_val = args
            # "none" asserts that the key does not currently exist (create-if-absent).
            expected_ver = None if raw_ver.lower() == "none" else int(raw_ver)
            cas_res = await self.cluster._require_client().cas(
                key, expected_ver, new_val.encode("utf-8")
            )
            if cas_res.swapped:
                assert cas_res.current is not None
                return f"SWAPPED: {key} = {new_val!r} (version {cas_res.current.version})"
            if cas_res.current is None:
                return f"CAS FAILED: {key} does not exist (expected version {expected_ver})"
            cur = cas_res.current.value.decode("utf-8", "replace")
            return (
                f"CAS FAILED: {key} is currently v{cas_res.current.version}={cur!r} "
                f"(expected {expected_ver})"
            )
        if cmd == "keys":
            if len(args) > 1:
                return "Usage: keys [node_id]"
            node_id, items = self.cluster.local_keys(args[0] if args else None)
            if not items:
                return f"{node_id}: (empty)"
            lines = [f"{node_id} local KV entries ({len(items)}):"]
            for k, (v, ver) in items.items():
                lines.append(f"  {k} = {v!r} (v{ver})")
            return "\n".join(lines)
        if cmd in ("kill", "stop"):
            if len(args) != 1:
                return "Usage: kill <node_id>"
            return await self.cluster.kill_node(args[0])
        if cmd == "kill-leader":
            leader_id = self.cluster.find_leader_id()
            if leader_id is None:
                return "No leader currently elected."
            return await self.cluster.kill_node(leader_id)
        if cmd in ("restart", "start"):
            if len(args) != 1:
                return "Usage: restart <node_id>"
            return await self.cluster.restart_node(args[0])
        if cmd in ("snapshot", "compact"):
            if len(args) > 1:
                return "Usage: snapshot [node_id]"
            return await self.cluster.snapshot_nodes(args[0] if args else None)
        if cmd == "add-node":
            if len(args) != 1:
                return "Usage: add-node <node_id>"
            return await self.cluster.add_node(args[0])
        if cmd == "remove-node":
            if len(args) != 1:
                return "Usage: remove-node <node_id>"
            return await self.cluster.remove_node(args[0])

        return f"Unknown command {cmd!r}. Type 'help' to see available commands."


async def run_repl(cluster: DemoCluster) -> None:
    """Run the interactive prompt loop without blocking Raft's asyncio event loop.

    Importing ``readline`` hooks Python's built-in ``input()`` so POSIX users
    get arrow-up/down history and Emacs/Vi editing for free. Calling
    ``asyncio.to_thread(input, prompt)`` offloads the blocking stdin read to a
    thread pool so Raft heartbeats, elections, and replication continue running
    in the background while you type.
    """
    # Enable arrow-up/down command history and line editing on POSIX terminals (stdlib).
    with contextlib.suppress(ImportError):
        import readline  # noqa: F401

    shell = DemoShell(cluster)
    await cluster.start()
    try:
        print(f"Started {len(cluster.node_ids)}-node Raft cluster (data dir: {cluster.data_dir})")
        print(cluster.format_status())
        print("\nType 'help' for commands, 'quit' to exit.")
        while not shell.should_exit:
            leader_id = cluster.find_leader_id()
            prompt = f"raft({leader_id or 'no-leader'})> "
            try:
                line = await asyncio.to_thread(input, prompt)
            except (EOFError, KeyboardInterrupt):
                print()
                break
            output = await shell.execute(line)
            if output:
                print(output)
    finally:
        await cluster.stop()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for cluster size, transport/storage backends, and Raft timers."""
    parser = argparse.ArgumentParser(
        description="Interactive CLI demo for a local pyraft-asyncio KV cluster."
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=3,
        help="Initial number of voting Raft nodes (default: 3).",
    )
    parser.add_argument(
        "--transport",
        choices=("tcp", "udp"),
        default="tcp",
        help="Network transport protocol (default: tcp).",
    )
    parser.add_argument(
        "--storage",
        choices=("wal", "segmented"),
        default="wal",
        help="Disk WAL storage backend (default: wal).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for WAL/snapshot files (default: temp dir deleted on exit).",
    )
    parser.add_argument(
        "--snapshot-threshold",
        type=int,
        default=None,
        help="Auto-compact log after this many applied entries (default: manual only).",
    )
    parser.add_argument(
        "--heartbeat-ms",
        type=int,
        default=80,
        help="Leader heartbeat interval in ms (default: 80).",
    )
    parser.add_argument(
        "--election-min-ms",
        type=int,
        default=250,
        help="Minimum election timeout in ms (default: 250).",
    )
    parser.add_argument(
        "--election-max-ms",
        type=int,
        default=500,
        help="Maximum election timeout in ms (default: 500).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: build ``RaftConfig`` and ``DemoCluster``, then launch the REPL."""
    args = _parse_args(argv)
    config = RaftConfig(
        heartbeat_interval_ms=args.heartbeat_ms,
        election_timeout_min_ms=args.election_min_ms,
        election_timeout_max_ms=args.election_max_ms,
        snapshot_threshold_entries=args.snapshot_threshold,
    )
    cluster = DemoCluster(
        num_nodes=args.nodes,
        data_dir=args.data_dir,
        config=config,
        transport_kind=args.transport,
        storage_kind=args.storage,
    )
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_repl(cluster))


if __name__ == "__main__":
    main()
