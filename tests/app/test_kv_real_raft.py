"""End-to-end KV app tests running on real asyncio RaftNode + TCP + FileWalStorage.

Unlike `test_kv_integration.py` (which uses the in-memory `FakeRaftCluster`),
this file wires `KVClient` and `KVNode` onto the *real* Raft stack:
`RaftNode` + `AsyncioTcpTransport` over localhost TCP + `FileWalStorage` on
disk. It validates both normal CRUD/CAS failover and **linearizability** under
concurrent clients while the leader is abruptly stopped mid-workload.
"""

from __future__ import annotations

import asyncio
import random
import time
from pathlib import Path

from kv_app import (
    CasResult,
    ClusterUnavailableError,
    DeleteResult,
    KVClient,
    KVNode,
    KVStateMachine,
    PutResult,
    VersionedValue,
)
from pyraft_asyncio import AsyncioTcpTransport, FileWalStorage, NodeId, RaftConfig, RaftNode, Role
from tests.harness.linearizability import HistoryOp, check_kv_linearizability


class _RealRaftKVCluster:
    """In-process harness managing N real RaftNode + TCP + WAL + KVNode instances."""

    def __init__(self, node_ids: tuple[NodeId, ...], base_dir: Path) -> None:
        self.node_ids = node_ids
        self.base_dir = base_dir
        # Short timeouts keep real-time elections fast; Pre-Vote avoids needless term bumps.
        self.cfg = RaftConfig(
            election_timeout_min_ms=100,
            election_timeout_max_ms=180,
            heartbeat_interval_ms=30,
            pre_vote=True,
        )
        self.transports: dict[NodeId, AsyncioTcpTransport] = {}
        self.storages: dict[NodeId, FileWalStorage] = {}
        self.sms: dict[NodeId, KVStateMachine] = {}
        self.raft_nodes: dict[NodeId, RaftNode] = {}
        self.kv_nodes: dict[NodeId, KVNode] = {}

    async def start(self) -> None:
        """Bind ephemeral TCP ports, wire up peer addresses, and start all RaftNodes."""
        # Bind port 0 so the OS allocates conflict-free ephemeral ports for every node.
        for nid in self.node_ids:
            t = AsyncioTcpTransport(nid, "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
            await t.start()
            self.transports[nid] = t

        # Once all ports are bound, populate each transport's full peer address table.
        for nid, t in self.transports.items():
            for peer_id, peer_t in self.transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for i, nid in enumerate(self.node_ids):
            # fsync=False keeps test disk I/O fast while still exercising real WAL files.
            storage = FileWalStorage(self.base_dir / nid, fsync=False)
            sm = KVStateMachine()
            peers = [p for p in self.node_ids if p != nid]
            rn = RaftNode(
                nid,
                peers,
                sm,
                storage,
                self.transports[nid],
                config=self.cfg,
                rng=random.Random(10 + i),
            )
            await rn.start()
            self.storages[nid] = storage
            self.sms[nid] = sm
            self.raft_nodes[nid] = rn
            self.kv_nodes[nid] = KVNode(nid, rn, sm)

    async def wait_for_leader(
        self, exclude: set[NodeId] | None = None, timeout: float = 3.0
    ) -> NodeId:
        """Poll until exactly one active node (not in `exclude`) reports Role.LEADER."""
        skip = exclude or set()
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            leaders = [
                nid
                for nid, n in self.raft_nodes.items()
                if nid not in skip and n.status().role is Role.LEADER
            ]
            if len(leaders) == 1:
                return leaders[0]
            await asyncio.sleep(0.01)
        raise AssertionError("Timed out waiting for leader")

    async def stop_node(self, nid: NodeId) -> None:
        """Shut down a single node's Raft engine, TCP socket, and WAL to simulate failure."""
        await self.raft_nodes[nid].stop()
        await self.transports[nid].stop()
        await self.storages[nid].close()

    async def close(self) -> None:
        """Stop all nodes, transports, and WAL files during test teardown."""
        for rn in self.raft_nodes.values():
            await rn.stop()
        for t in self.transports.values():
            await t.stop()
        for s in self.storages.values():
            await s.close()


async def test_kv_crud_cas_and_failover_on_real_raft(tmp_path: Path) -> None:
    """Verify follower redirect, CRUD/CAS, and seamless client failover on a 3-node real cluster."""
    cluster = _RealRaftKVCluster(("n1", "n2", "n3"), tmp_path)
    await cluster.start()
    try:
        leader = await cluster.wait_for_leader()
        # Point client at a follower first to verify real redirect
        follower = next(n for n in cluster.node_ids if n != leader)
        ordered = {follower: cluster.kv_nodes[follower]}
        for nid in cluster.node_ids:
            if nid != follower:
                ordered[nid] = cluster.kv_nodes[nid]

        client = KVClient(ordered, client_id="e2e-c1", max_retries=10, retry_delay=0.03)
        assert await client.get("missing") is None

        p1 = await client.put("k", b"v1")
        assert p1 == PutResult(previous=None, version=1)
        assert await client.get("k") == VersionedValue(b"v1", 1)

        c1 = await client.cas("k", expected_version=p1.version, new_value=b"v2")
        assert c1 == CasResult(swapped=True, current=VersionedValue(b"v2", 2))

        # Kill current leader mid-session -> client seamlessly fails over to new leader
        await cluster.stop_node(leader)
        new_leader = await cluster.wait_for_leader(exclude={leader})
        assert new_leader != leader

        assert await client.get("k") == VersionedValue(b"v2", 2)
        d1 = await client.delete("k")
        assert d1 == DeleteResult(existed=True, previous=VersionedValue(b"v2", 2))
        assert await client.get("k") is None
    finally:
        await cluster.close()


async def test_concurrent_kv_linearizability_with_leader_kill(tmp_path: Path) -> None:
    """Verify linearizability across 3 concurrent KVClients while killing the leader mid-run.

    Runs a 5-node cluster while 3 independent clients issue overlapping puts,
    linearizable gets, and CAS operations on shared keys (`alpha`, `beta`,
    `gamma`), and kills the leader 80ms in. Every operation's real-time
    `[invoke_ns, complete_ns]` interval and result (or `indeterminate=True` if
    retries exhausted during failover) is recorded and checked by the Wing &
    Gong linearizability checker (`check_kv_linearizability`).
    """
    cluster = _RealRaftKVCluster(("n1", "n2", "n3", "n4", "n5"), tmp_path)
    await cluster.start()
    try:
        leader = await cluster.wait_for_leader()
        history: list[HistoryOp] = []
        op_counter = 0

        async def _worker(worker_id: int, keys: list[str]) -> None:
            nonlocal op_counter
            client = KVClient(
                cluster.kv_nodes,
                client_id=f"w{worker_id}",
                max_retries=12,
                retry_delay=0.03,
                request_timeout=0.5,
            )
            for step in range(5):
                key = keys[(step + worker_id) % len(keys)]
                op_counter += 1
                oid = op_counter
                inv = time.monotonic_ns()
                try:
                    if step % 3 == 0:
                        res = await client.put(key, f"w{worker_id}-s{step}".encode())
                        history.append(
                            HistoryOp(
                                oid,
                                key,
                                "put",
                                (f"w{worker_id}-s{step}".encode(),),
                                inv,
                                time.monotonic_ns(),
                                res,
                            )
                        )
                    elif step % 3 == 1:
                        res_g = await client.get(key)
                        history.append(
                            HistoryOp(oid, key, "get", (), inv, time.monotonic_ns(), res_g)
                        )
                    else:
                        res_c = await client.cas(key, None, f"cas-{worker_id}".encode())
                        history.append(
                            HistoryOp(
                                oid,
                                key,
                                "cas",
                                (None, f"cas-{worker_id}".encode()),
                                inv,
                                time.monotonic_ns(),
                                res_c,
                            )
                        )
                except ClusterUnavailableError:
                    history.append(
                        HistoryOp(
                            oid,
                            key,
                            "put" if step % 3 == 0 else ("get" if step % 3 == 1 else "cas"),
                            (f"w{worker_id}-s{step}".encode(),)
                            if step % 3 == 0
                            else (() if step % 3 == 1 else (None, f"cas-{worker_id}".encode())),
                            inv,
                            time.monotonic_ns(),
                            None,
                            indeterminate=True,
                        )
                    )

        async def _kill_leader_midway() -> None:
            await asyncio.sleep(0.08)
            await cluster.stop_node(leader)

        await asyncio.gather(
            _worker(0, ["alpha", "beta"]),
            _worker(1, ["alpha", "beta"]),
            _worker(2, ["alpha", "gamma"]),
            _kill_leader_midway(),
        )

        check = check_kv_linearizability(history)
        assert check.ok is True, f"Linearizability failed on {check.failing_key}: {check.detail}"
    finally:
        await cluster.close()
