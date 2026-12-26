"""Real asyncio RaftNode tests over AsyncioTcpTransport + FileWalStorage."""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest

from raft import (
    AsyncioTcpTransport,
    FileWalStorage,
    InMemoryStorage,
    LogIndex,
    NodeId,
    NodeStoppedError,
    ProposalTimeoutError,
    RaftConfig,
    RaftNode,
    Role,
)


class _RecordingSM:
    def __init__(self) -> None:
        self.commands: list[bytes] = []
        self.last_applied: LogIndex = 0

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        assert index > self.last_applied
        self.last_applied = index
        self.commands.append(command)
        return f"ok:{command.decode()}".encode()

    def snapshot(self) -> bytes:
        return b"\n".join(self.commands)

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        self.last_applied = last_included_index
        self.commands = data.split(b"\n") if data else []


async def _wait_for_leader(nodes: dict[NodeId, RaftNode], timeout: float = 3.0) -> NodeId:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        leaders = [nid for nid, n in nodes.items() if n.status().role is Role.LEADER]
        if len(leaders) == 1:
            return leaders[0]
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for leader")


async def _wait_for_commands(
    sms: dict[NodeId, _RecordingSM],
    expected: list[bytes],
    node_ids: tuple[NodeId, ...],
    timeout: float = 3.0,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if all(sms[nid].commands == expected for nid in node_ids):
            return
        await asyncio.sleep(0.01)
    raise AssertionError(
        f"Timed out waiting for convergence: { {k: sms[k].commands for k in node_ids} }"
    )


async def test_three_node_real_asyncio_cluster_failover_and_restart(tmp_path: Path) -> None:
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(
        election_timeout_min_ms=100,
        election_timeout_max_ms=180,
        heartbeat_interval_ms=30,
        pre_vote=True,
    )
    transports: dict[NodeId, AsyncioTcpTransport] = {
        nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}, reconnect_delay_s=0.02)
        for nid in node_ids
    }
    storages: dict[NodeId, FileWalStorage] = {
        nid: FileWalStorage(tmp_path / nid, fsync=True) for nid in node_ids
    }
    sms: dict[NodeId, _RecordingSM] = {nid: _RecordingSM() for nid in node_ids}
    nodes: dict[NodeId, RaftNode] = {}

    for t in transports.values():
        await t.start()
    try:
        for nid, t in transports.items():
            for peer_id, peer_t in transports.items():
                if peer_id != nid:
                    t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for i, nid in enumerate(node_ids):
            peers = [p for p in node_ids if p != nid]
            nodes[nid] = RaftNode(
                nid,
                peers,
                sms[nid],
                storages[nid],
                transports[nid],
                config=cfg,
                rng=random.Random(i),
            )
            await nodes[nid].start()

        leader = await _wait_for_leader(nodes)
        r1 = await nodes[leader].submit(b"hello", timeout=2.0)
        r2 = await nodes[leader].submit(b"world", timeout=2.0)
        assert r1.result == b"ok:hello"
        assert r2.result == b"ok:world"
        assert await nodes[leader].read_barrier(timeout=2.0) == r2.index
        await _wait_for_commands(sms, [b"hello", b"world"], node_ids)

        # Stop a follower, commit more, restart from FileWalStorage -> full replay catch-up
        follower = next(n for n in node_ids if n != leader)
        follower_port = transports[follower].bound_port
        await nodes[follower].stop()
        await transports[follower].stop()
        await storages[follower].close()

        await nodes[leader].submit(b"while-down", timeout=2.0)

        transports[follower] = AsyncioTcpTransport(
            follower, "127.0.0.1", follower_port, {}, reconnect_delay_s=0.02
        )
        await transports[follower].start()
        for peer_id in node_ids:
            if peer_id != follower:
                transports[follower].update_peer_addr(
                    peer_id, ("127.0.0.1", transports[peer_id].bound_port)
                )
        storages[follower] = FileWalStorage(tmp_path / follower, fsync=True)
        sms[follower] = _RecordingSM()
        nodes[follower] = RaftNode(
            follower,
            [p for p in node_ids if p != follower],
            sms[follower],
            storages[follower],
            transports[follower],
            config=cfg,
            rng=random.Random(99),
        )
        await nodes[follower].start()
        await _wait_for_commands(sms, [b"hello", b"world", b"while-down"], node_ids)

        # Stop leader -> remaining two elect a new leader and commit
        await nodes[leader].stop()
        remaining = {k: v for k, v in nodes.items() if k != leader}
        new_leader = await _wait_for_leader(remaining)
        assert new_leader != leader
        await nodes[new_leader].submit(b"after-failover", timeout=2.0)
        await _wait_for_commands(
            sms,
            [b"hello", b"world", b"while-down", b"after-failover"],
            tuple(remaining.keys()),
        )
    finally:
        for n in nodes.values():
            await n.stop()
        for t in transports.values():
            await t.stop()
        for s in storages.values():
            await s.close()


async def test_stopped_node_and_timeout_errors() -> None:
    class _DeadTransport:
        def send(self, peer_id: NodeId, message: object) -> None:
            del peer_id, message

        def set_handler(self, handler: object) -> None:
            del handler

    sm = _RecordingSM()
    storage = InMemoryStorage()
    node = RaftNode(
        "n1",
        ["n2", "n3"],
        sm,
        storage,
        _DeadTransport(),
        config=RaftConfig(
            election_timeout_min_ms=500, election_timeout_max_ms=600, heartbeat_interval_ms=50
        ),
    )
    assert node.status().role is Role.FOLLOWER
    with pytest.raises(NodeStoppedError):
        await node.submit(b"x")
    with pytest.raises(NodeStoppedError):
        await node.read_barrier()

    await node.start()
    try:
        # Force into leader locally with unreachable peers to verify ProposalTimeoutError
        assert node._core is not None
        node._core._role = Role.LEADER
        node._core._leader_id = "n1"
        node._core._next_index = {"n2": 1, "n3": 1}
        node._core._match_index = {"n2": 0, "n3": 0}
        with pytest.raises(ProposalTimeoutError):
            await node.submit(b"stuck", timeout=0.05)
        with pytest.raises(ProposalTimeoutError):
            await node.read_barrier(timeout=0.05)
    finally:
        await node.stop()
