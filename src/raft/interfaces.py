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

    Contracts:
      - Implementations MUST be synchronous and deterministic.
      - ``apply(index, command)`` is called in strictly increasing ``index`` order, but
        indices are **non-contiguous** because internal ``NOOP`` and ``CONFIG`` entries are
        skipped (for example, the first user command typically arrives at ``index=2``).
      - ``apply()``, ``snapshot()``, and ``restore()`` run directly on the ``asyncio`` event
        loop thread inside ``RaftNode``; slow or blocking work stalls heartbeats and elections.
      - On node restart without a snapshot, Raft replays entries starting from index ``1``;
        callers must provide a fresh ``StateMachine`` instance rather than reusing one with
        stale in-memory state.
    """

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        """Apply a committed user command at ``index`` and return application result bytes."""
        ...

    def snapshot(self) -> bytes:
        """Serialize the complete current state machine state into bytes."""
        ...

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        """Replace state machine state with ``data`` at ``last_included_index``."""
        ...


class Storage(Protocol):
    """Crash-safe durable storage for Raft hard state, log entries, and snapshots."""

    async def load(self) -> PersistedState:
        """Load durable hard state, snapshot, and log entries from storage.

        MUST be called before ``persist()`` on any existing data directory so internal
        caches and compaction state are hydrated.
        """
        ...

    async def persist(
        self,
        hard_state: HardState | None = None,
        truncate_from: LogIndex | None = None,
        entries: Sequence[LogEntry] = (),
        snapshot: Snapshot | None = None,
    ) -> None:
        """Atomically persist Raft state changes to durable storage before returning.

        Contracts:
          - **Application order**: when multiple arguments are supplied in one call, they
            MUST be applied in exact order: (1) ``hard_state``, (2) ``snapshot`` (dropping
            entries ``<= snapshot.last_included_index``), (3) ``truncate_from`` (dropping
            entries ``>= truncate_from``), (4) append ``entries``.
          - **Durability before return (Figure 2)**: changes MUST be flushed/fsynced before
            returning, because ``RaftNode`` immediately dispatches outbound RPCs afterward.
          - **Lifecycle**: ``load()`` MUST be called before ``persist()`` on existing storage.
        """
        ...

    async def close(self) -> None:
        """Release any open file handles and background worker threads (idempotent)."""
        ...


class Transport(Protocol):
    """Non-blocking fire-and-forget peer RPC transport."""

    async def start(self) -> None:
        """Bind listening sockets and start background I/O tasks (idempotent)."""
        ...

    async def stop(self) -> None:
        """Stop background I/O tasks and close sockets cleanly (idempotent)."""
        ...

    def send(self, peer_id: NodeId, message: RpcMessage) -> None:
        """Send or enqueue message without blocking; may drop under backpressure or socket error."""
        ...

    def set_handler(self, handler: Callable[[NodeId, RpcMessage], Awaitable[None]]) -> None:
        """Register the async callback invoked for each decoded incoming peer RPC."""
        ...

    def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
        """Register or update a peer's ``(host, port)`` network address."""
        ...

    def remove_peer_addr(self, peer_id: NodeId) -> None:
        """Remove a peer's network address and clean up any per-peer sender resources."""
        ...


class RaftNodeProtocol(Protocol):
    """Public async interface exposed by a Raft consensus node."""

    async def start(self) -> None:
        """Load durable state, restore any snapshot, and start the consensus actor loop."""
        ...

    async def stop(self) -> None:
        """Stop timers and the actor loop, failing in-flight callers with ``NodeStoppedError``."""
        ...

    async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
        """Replicate and apply ``command`` on the cluster; ``timeout`` is in seconds."""
        ...

    async def read_barrier(self, timeout: float | None = None) -> LogIndex:
        """Return a committed command index with ``last_applied >= index``; ``timeout`` in s."""
        ...

    async def add_server(self, node_id: NodeId, timeout: float | None = None) -> tuple[NodeId, ...]:
        """Add a single voting member (Dissertation §4.1); ``timeout`` is in seconds."""
        ...

    async def remove_server(
        self, node_id: NodeId, timeout: float | None = None
    ) -> tuple[NodeId, ...]:
        """Remove a single voting member (Dissertation §4.1); ``timeout`` is in seconds."""
        ...

    async def compact_log(self, timeout: float | None = None) -> Snapshot | None:
        """Take a manual snapshot up to ``last_applied`` and compact the log (``timeout`` in s)."""
        ...

    def status(self) -> NodeStatus:
        """Return a read-only diagnostic snapshot of the node's current consensus state."""
        ...
