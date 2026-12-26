"""Stub asyncio RaftNode runtime shell (to be implemented in Phase 3)."""

from __future__ import annotations

from collections.abc import Sequence

from raft.interfaces import RaftNodeProtocol, StateMachine, Storage, Transport
from raft.types import ApplyResult, LogIndex, NodeId, NodeStatus


class RaftNode(RaftNodeProtocol):
    """Single-actor asyncio Raft node implementation (Phase 3 stub)."""

    def __init__(
        self,
        node_id: NodeId,
        peers: Sequence[NodeId],
        state_machine: StateMachine,
        storage: Storage,
        transport: Transport,
    ) -> None:
        self.node_id = node_id
        self.peers = tuple(peers)
        self.state_machine = state_machine
        self.storage = storage
        self.transport = transport

    async def start(self) -> None:
        raise NotImplementedError("Implemented in Phase 3")

    async def stop(self) -> None:
        raise NotImplementedError("Implemented in Phase 3")

    async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
        raise NotImplementedError("Implemented in Phase 3")

    async def read_barrier(self, timeout: float | None = None) -> LogIndex:
        raise NotImplementedError("Implemented in Phase 3")

    def status(self) -> NodeStatus:
        raise NotImplementedError("Implemented in Phase 3")
