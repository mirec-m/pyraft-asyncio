"""Clean protocol boundaries decoupling Raft core from app, storage, and transport.

Raft's consensus logic is completely independent of *what* application you are replicating,
*how* bytes are written to disk, and *which* network protocol moves messages between nodes.
This module defines those three pluggable boundaries as Python ``Protocol`` classes:

  1. ``StateMachine`` — your application logic (e.g., a key-value store or lock service).
  2. ``Storage`` — crash-safe disk persistence (e.g., ``FileWalStorage``,
     ``SegmentedWalStorage``, or ``InMemoryStorage`` for tests).
  3. ``Transport`` — peer-to-peer RPC networking (e.g., ``AsyncioTcpTransport`` or
     ``AsyncioUdpTransport``).

Any class that implements the matching methods satisfies the protocol structurally (no
inheritance required).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

from pyraft_asyncio.types import (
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

    Raft replicates a *command log*, not application state directly. Every node in the cluster
    feeds the exact same sequence of committed commands into its own ``StateMachine``. For all
    replicas to stay in sync, implementations MUST follow these contracts:

      - **Strict determinism**: given the same initial state and the same command bytes,
        ``apply()`` MUST produce the exact same state transition and return value on every
        node — never depend on wall-clock time (``time.time()``), random numbers, external
        network calls, or non-deterministic dict/set iteration.
      - **Synchronous & fast**: ``apply()``, ``snapshot()``, and ``restore()`` run directly on
        the ``asyncio`` event loop thread inside ``RaftNode``; slow or blocking work stalls
        heartbeats and can trigger false elections.
      - **Non-contiguous indices**: ``apply(index, command)`` is called in strictly increasing
        ``index`` order, but indices have gaps because internal ``NOOP`` and ``CONFIG`` entries
        also occupy log indices and are skipped (for example, the first user command typically
        arrives at ``index=2`` right after the leader's election ``NOOP`` at ``index=1``).
      - **Complete ``snapshot()`` / ``restore()`` round-trip**: ``snapshot()`` must serialize
        the *entire* application state (including any client deduplication tables) into raw
        bytes, and ``restore(last_included_index, data)`` must completely wipe any prior
        in-memory state and replace it with ``data`` so a node restored from a snapshot at
        index ``N`` is indistinguishable from one that replayed entries ``1..N``.
      - **Fresh instance on restart**: when a node restarts without a snapshot, Raft replays
        entries starting from index ``1``; callers must supply a clean ``StateMachine`` rather
        than reusing an instance with leftover in-memory state.
    """

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        """Apply a committed user command at ``index`` and return application result bytes."""
        ...

    def snapshot(self) -> bytes:
        """Serialize the complete current state machine state into deterministic bytes."""
        ...

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        """Completely replace state machine state with ``data`` at ``last_included_index``."""
        ...


class Storage(Protocol):
    """Crash-safe durable storage for Raft HardState, log entries, and snapshots.

    Raft's safety guarantees assume that once ``persist()`` returns, the saved ``HardState``
    (term and vote), log entries, and snapshots will survive a sudden process crash or power
    loss. Built-in disk backends (``FileWalStorage``, ``SegmentedWalStorage``) satisfy this by
    writing CRC32-framed WAL records and calling ``os.fsync()`` on a dedicated I/O thread.
    """

    async def load(self) -> PersistedState:
        """Load durable HardState, snapshot, and log entries from storage.

        MUST be called before ``persist()`` on any existing data directory so internal
        caches, file handles, and compaction metadata are hydrated from disk.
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
            MUST be applied in exact order:
              1. ``hard_state`` (update ``current_term`` / ``voted_for``),
              2. ``snapshot`` (save snapshot and drop log entries ``<= last_included_index``),
              3. ``truncate_from`` (drop conflicting suffix entries ``>= truncate_from``),
              4. append ``entries``.
          - **Durability before return (Figure 2)**: changes MUST be flushed and ``fsync``ed
            before returning, because ``RaftNode`` immediately dispatches outbound RPCs
            afterward that depend on this state being durable.
          - **Lifecycle**: ``load()`` MUST be called before ``persist()`` on existing storage.
        """
        ...

    async def close(self) -> None:
        """Release any open file handles and background worker threads (idempotent)."""
        ...


class Transport(Protocol):
    """Non-blocking fire-and-forget peer RPC transport.

    Raft is specifically designed to tolerate unreliable networks that drop, delay, duplicate,
    or reorder messages. Therefore ``Transport`` intentionally keeps a minimal contract:

      - **Never block the consensus loop**: ``send()`` is synchronous and must return
        immediately (e.g., enqueue into a bounded per-peer buffer or fire a UDP datagram).
        A slow or dead peer must never freeze communication with healthy peers.
      - **Best-effort delivery**: silently dropping a message when a peer is unreachable or
        its send queue is full (backpressure) is completely safe — Raft's heartbeat, election,
        and replication timers automatically retransmit whatever is still needed.
      - **Dynamic membership hooks**: ``update_peer_addr()`` and ``remove_peer_addr()`` allow
        wiring up or tearing down peer endpoints when nodes join or leave the cluster.
    """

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
