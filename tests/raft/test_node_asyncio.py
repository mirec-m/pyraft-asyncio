"""Real asyncio RaftNode tests over AsyncioTcpTransport + FileWalStorage."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from raft import (
    AsyncioTcpTransport,
    FileWalStorage,
    HardState,
    InMemoryStorage,
    LogEntry,
    LogIndex,
    NodeId,
    NodeStoppedError,
    ProposalTimeoutError,
    RaftConfig,
    RaftNode,
    Role,
    Snapshot,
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


async def _wait_for_leader(nodes: dict[NodeId, RaftNode], timeout: float = 5.0) -> NodeId:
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
    timeout: float = 5.0,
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
    # This test runs with real os.fsync() enabled on every node; keep election timeouts well
    # above slow virtualized CI disk fsync latency (which can spike to 50-150 ms) so normal
    # writes never trigger spurious Check-Quorum step-downs or elections.
    cfg = RaftConfig(
        election_timeout_min_ms=400,
        election_timeout_max_ms=700,
        heartbeat_interval_ms=80,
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
        r1 = await nodes[leader].submit(b"hello", timeout=3.0)
        r2 = await nodes[leader].submit(b"world", timeout=3.0)
        assert r1.result == b"ok:hello"
        assert r2.result == b"ok:world"
        assert await nodes[leader].read_barrier(timeout=3.0) == r2.index
        await _wait_for_commands(sms, [b"hello", b"world"], node_ids)

        # Stop a follower, commit more, restart from FileWalStorage -> full replay catch-up
        follower = next(n for n in node_ids if n != leader)
        follower_port = transports[follower].bound_port
        await nodes[follower].stop()
        await transports[follower].stop()
        await storages[follower].close()

        await nodes[leader].submit(b"while-down", timeout=3.0)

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
        await nodes[new_leader].submit(b"after-failover", timeout=3.0)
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
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def send(self, peer_id: NodeId, message: object) -> None:
            del peer_id, message

        def set_handler(self, handler: object) -> None:
            del handler

        def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
            del peer_id, addr

        def remove_peer_addr(self, peer_id: NodeId) -> None:
            del peer_id

    sm = _RecordingSM()
    storage = InMemoryStorage()
    transport = _DeadTransport()
    node = RaftNode(
        "n1",
        ["n2", "n3"],
        sm,
        storage,
        transport,
        config=RaftConfig(
            election_timeout_min_ms=50,
            election_timeout_max_ms=60,
            heartbeat_interval_ms=10,
            pre_vote=False,
            check_quorum=False,
        ),
    )
    assert node.status().role is Role.FOLLOWER
    assert node.status().voters == ("n1", "n2", "n3")
    assert node.is_running is False
    assert node.is_leader is False
    with pytest.raises(NodeStoppedError):
        await node.submit(b"x")
    with pytest.raises(NodeStoppedError):
        await node.read_barrier()

    await node.start()
    try:
        # Elect n1 legitimately by injecting a single vote from n2 while peers stay unreachable.
        from raft import RequestVoteResponse

        deadline = asyncio.get_running_loop().time() + 1.0
        while (
            node.status().role is not Role.CANDIDATE
            and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(0.01)
        assert node.status().role is Role.CANDIDATE
        await node._on_rpc(
            "n2",
            RequestVoteResponse(term=node.status().current_term, vote_granted=True),
        )
        await _wait_for_leader({"n1": node}, timeout=1.0)
        assert node.is_leader is True

        with pytest.raises(ProposalTimeoutError) as p_exc:
            await node.submit(b"stuck", timeout=0.05)
        assert p_exc.value.operation == "submit"
        assert p_exc.value.node_id == "n1"
        with pytest.raises(ProposalTimeoutError) as r_exc:
            await node.read_barrier(timeout=0.05)
        assert r_exc.value.operation == "read_barrier"
    finally:
        await node.stop()


async def test_stop_behind_queued_proposal_does_not_deadlock() -> None:
    """R1-PROTO-3 / R1-SEC-3: stop() enqueued behind ClientProposalEvent must not deadlock."""

    class _BlockingStorage(InMemoryStorage):
        def __init__(self) -> None:
            super().__init__()
            self.gate = asyncio.Event()
            self.persist_entered = asyncio.Event()

        async def persist(
            self,
            hard_state: HardState | None = None,
            truncate_from: LogIndex | None = None,
            entries: Sequence[LogEntry] = (),
            snapshot: Snapshot | None = None,
        ) -> None:
            self.persist_entered.set()
            await self.gate.wait()
            await super().persist(
                hard_state=hard_state,
                truncate_from=truncate_from,
                entries=entries,
                snapshot=snapshot,
            )

    class _DeadTransport:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def send(self, peer_id: NodeId, message: object) -> None:
            del peer_id, message

        def set_handler(self, handler: object) -> None:
            del handler

        def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
            del peer_id, addr

        def remove_peer_addr(self, peer_id: NodeId) -> None:
            del peer_id

    sm = _RecordingSM()
    storage = _BlockingStorage()
    node = RaftNode(
        "n1",
        [],
        sm,
        storage,
        _DeadTransport(),
        config=RaftConfig(
            election_timeout_min_ms=20,
            election_timeout_max_ms=30,
            heartbeat_interval_ms=10,
            max_batch_size=64,
        ),
    )
    await node.start()
    # Wait for single-node election to enter storage.persist() and pause on gate.
    await asyncio.wait_for(storage.persist_entered.wait(), timeout=1.0)
    # Queue a proposal right before stop() so batching peeks _STOP directly behind it.
    prop_task = asyncio.create_task(node.submit(b"cmd-1", timeout=2.0))
    await asyncio.sleep(0)
    stop_task = asyncio.create_task(node.stop())
    await asyncio.sleep(0)
    storage.gate.set()

    await asyncio.wait_for(stop_task, timeout=1.0)
    with pytest.raises(NodeStoppedError):
        await prop_task


async def test_actor_loop_storage_failure_fails_all_waiters_and_cleans_up() -> None:
    """R1-API-1 / R1-PROTO-5: storage.persist() failure must not zombie RaftNode or hang waiters."""

    class _FailingStorage(InMemoryStorage):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next = False

        async def persist(
            self,
            hard_state: HardState | None = None,
            truncate_from: LogIndex | None = None,
            entries: Sequence[LogEntry] = (),
            snapshot: Snapshot | None = None,
        ) -> None:
            if self.fail_next:
                raise OSError("disk full")
            await super().persist(
                hard_state=hard_state,
                truncate_from=truncate_from,
                entries=entries,
                snapshot=snapshot,
            )

    class _DeadTransport:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def send(self, peer_id: NodeId, message: object) -> None:
            del peer_id, message

        def set_handler(self, handler: object) -> None:
            del handler

        def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
            del peer_id, addr

        def remove_peer_addr(self, peer_id: NodeId) -> None:
            del peer_id

    sm = _RecordingSM()
    storage = _FailingStorage()
    node = RaftNode(
        "n1",
        [],
        sm,
        storage,
        _DeadTransport(),
        config=RaftConfig(
            election_timeout_min_ms=20,
            election_timeout_max_ms=30,
            heartbeat_interval_ms=10,
        ),
    )
    await node.start()
    await _wait_for_leader({"n1": node})
    await node.submit(b"ok-before-fail", timeout=1.0)

    storage.fail_next = True
    p_task = asyncio.create_task(node.submit(b"boom", timeout=2.0))
    c_task = asyncio.create_task(node.compact_log())

    with pytest.raises(OSError, match="disk full"):
        await asyncio.wait_for(p_task, timeout=1.0)
    with pytest.raises(OSError, match="disk full"):
        await asyncio.wait_for(c_task, timeout=1.0)

    assert node._running is False
    with pytest.raises(NodeStoppedError):
        await node.submit(b"after-crash", timeout=1.0)
    with pytest.raises(OSError, match="disk full"):
        await node.stop()
    # Second stop() is a clean no-op.
    await node.stop()


async def test_malformed_append_entries_rejected_without_crashing_or_corrupting() -> None:
    """R1-SEC-1: Non-contiguous entries or invalid CONFIG bytes must not crash or brick WAL."""
    from raft import AppendEntriesRequest, EntryKind, LogEntry, RaftCore, RpcReceivedEvent

    core = RaftCore("n2", ["n1", "n3"])
    # 1. Non-contiguous index (prev_log_index=0, entry.index=99)
    bad_idx = AppendEntriesRequest(
        term=2,
        leader_id="n1",
        prev_log_index=0,
        prev_log_term=0,
        entries=(LogEntry(index=99, term=2, kind=EntryKind.COMMAND, command=b"x"),),
        leader_commit=0,
    )
    assert core.step(RpcReceivedEvent(now_ms=10, sender="n1", message=bad_idx)) == []
    assert core.current_term == 0
    assert core.status().last_log_index == 0

    # 2. Invalid CONFIG payload (non-JSON bytes)
    bad_cfg = AppendEntriesRequest(
        term=2,
        leader_id="n1",
        prev_log_index=0,
        prev_log_term=0,
        entries=(LogEntry(index=1, term=2, kind=EntryKind.CONFIG, command=b"\xffnot-json"),),
        leader_commit=0,
    )
    assert core.step(RpcReceivedEvent(now_ms=20, sender="n1", message=bad_cfg)) == []
    assert core.current_term == 0
    assert core.status().last_log_index == 0

    # 3. Empty CONFIG voter list
    empty_cfg = AppendEntriesRequest(
        term=2,
        leader_id="n1",
        prev_log_index=0,
        prev_log_term=0,
        entries=(LogEntry(index=1, term=2, kind=EntryKind.CONFIG, command=b"[]"),),
        leader_commit=0,
    )
    assert core.step(RpcReceivedEvent(now_ms=30, sender="n1", message=empty_cfg)) == []
    assert core.current_term == 0
    assert core.status().last_log_index == 0
