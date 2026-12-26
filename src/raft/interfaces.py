"""Clean protocol boundaries decoupling Raft core from app, storage, and transport."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

from raft.types import (
    ApplyResult,
    HardState,
    LogEntry,
    LogIndex,
    NodeId,
    NodeStatus,
    PersistedState,
    RpcMessage,
    Snapshot,
)


class StateMachine(Protocol):
    """Deterministic application state machine driven by Raft log replay.

    Implementations MUST be synchronous, deterministic, and apply entries
    in strictly monotonically increasing log index order.
    """

    def apply(self, index: LogIndex, command: bytes) -> bytes: ...

    def snapshot(self) -> bytes: ...

    def restore(self, last_included_index: LogIndex, data: bytes) -> None: ...


class Storage(Protocol):
    """Crash-safe durable storage for Raft hard state, log entries, and snapshots."""

    async def load(self) -> PersistedState: ...

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
        snapshot: Snapshot | None = None,
    ) -> None:
        """Atomically persist hard state, truncation, appended entries, and/or snapshot."""
        ...


class Transport(Protocol):
    """Non-blocking fire-and-forget peer RPC transport."""

    def send(self, peer_id: NodeId, message: RpcMessage) -> None:
        """Enqueue message for peer without blocking (drop-on-full bounded queue)."""
        ...

    def set_handler(self, handler: Callable[[NodeId, RpcMessage], Awaitable[None]]) -> None: ...


class RaftNodeProtocol(Protocol):
    """Public async interface exposed by a Raft consensus node."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult: ...

    async def read_barrier(self, timeout: float | None = None) -> LogIndex:
        """Return a committed log index guaranteed to satisfy last_applied >= index."""
        ...

    def status(self) -> NodeStatus: ...
