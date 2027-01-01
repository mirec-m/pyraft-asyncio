"""Asyncio runtime shell ("actor") that connects Sans-I/O ``RaftCore`` to real I/O.

How this module fits into the Sans-I/O architecture:
  ``RaftCore`` (in ``raft.core``) is pure in-memory Python that never touches disk, sockets, or
  clocks. ``RaftNode`` is the thin ``asyncio`` wrapper around it: it owns the real event-loop
  timers, disk ``Storage``, network ``Transport``, and application ``StateMachine``.

Why ``RaftNode`` uses a single-actor inbox queue (``self._inbox``):
  In Python ``asyncio``, code runs cooperatively on one thread, which means every ``await``
  (like ``await self.storage.persist(...)`` waiting for a disk ``fsync``) is a pause point
  where another coroutine can jump in. If two incoming RPCs ran concurrently, RPC #2 could read
  ``RaftCore``'s updated term or send a network reply *before* RPC #1 finished flushing its
  term/vote to disk — violating Raft's fundamental Disk-Before-Network safety rule (Figure 2).

  Processing one inbox item at a time eliminates that entire class of race conditions:
    1. Public methods (``submit``, ``read_barrier``, ``add_server``, ``remove_server``,
       ``compact_log``), timer callbacks, and incoming RPC callbacks do zero protocol work
       themselves; they just drop an item into ``_inbox`` and (for client calls) await a
       ``Future``.
    2. ``_actor_loop()`` pulls one item at a time, calls ``self._core.step(event)``
       synchronously, and executes the returned effects in exact order — so disk ``fsync``
       (``PersistEffect`` at index 0) ALWAYS completes before any network packet leaves or
       ``StateMachine.restore()`` mutates memory.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Literal, Self, assert_never

from pyraft_asyncio.core import (
    ApplyEntriesEffect,
    CancelElectionTimerEffect,
    CancelHeartbeatTimerEffect,
    ClientProposalBatchEvent,
    ClientProposalEvent,
    ConfigChangeCommittedEffect,
    ConfigChangeEvent,
    ElectionTimeoutEvent,
    HeartbeatTimeoutEvent,
    InstallSnapshotEffect,
    PersistEffect,
    ProposalCommittedEffect,
    RaftConfig,
    RaftCore,
    RaftEvent,
    ReadBarrierEvent,
    ReadBarrierReadyEffect,
    RejectConfigChangeEffect,
    RejectProposalEffect,
    RejectReadBarrierEffect,
    ResetElectionTimerEffect,
    ResetHeartbeatTimerEffect,
    RpcReceivedEvent,
    SendRpcEffect,
    StartEvent,
    TakeSnapshotEvent,
)
from pyraft_asyncio.interfaces import RaftNodeProtocol, StateMachine, Storage, Transport
from pyraft_asyncio.types import (
    ApplyResult,
    ConfigChangeError,
    EntryKind,
    LeadershipLostError,
    LogIndex,
    NodeId,
    NodeStatus,
    NodeStoppedError,
    NotLeaderError,
    ProposalTimeoutError,
    Role,
    RpcMessage,
    Snapshot,
)

_LOGGER = logging.getLogger(__name__)


def _default_clock_ms() -> int:
    """Monotonic clock in whole milliseconds.

    Uses ``time.monotonic()`` rather than wall-clock ``time.time()`` because NTP clock sync or
    daylight-saving jumps can move wall-clock time backward or forward suddenly, which would
    falsely trip election or Check-Quorum timeouts.
    """
    return int(time.monotonic() * 1000)


class _StopSignal:
    """Unique sentinel placed into ``_inbox`` by ``stop()`` to wake and exit ``_actor_loop``.

    Using a dedicated object (instead of ``None``) avoids ambiguity with empty slots during
    group-commit proposal batching.
    """


class _EmptySlot:
    """Unique sentinel meaning no non-proposal item was peeked ahead during batching."""


@dataclass(frozen=True, slots=True)
class _CompactRequest:
    """Inbox command requesting a manual ``compact_log()`` snapshot on the actor loop.

    Routed through ``_inbox`` (instead of running directly in the caller's coroutine) so
    ``state_machine.snapshot()`` can never overlap with an in-progress ``state_machine.apply()``
    or ``storage.persist()``.
    """

    future: asyncio.Future[Snapshot | None]


_STOP = _StopSignal()
_EMPTY = _EmptySlot()
_InboxItem = RaftEvent | _CompactRequest | _StopSignal


class RaftNode(RaftNodeProtocol):
    """Asyncio Raft node that processes all events sequentially via a single actor inbox.

    Lifecycle & ownership notes:
      - Every event finishes saving to disk (``PersistEffect``) before any network messages
        (``SendRpcEffect``) or ``StateMachine.restore()`` from that step execute.
      - ``RaftNode.stop()`` stops only this node's timers and actor loop; it does **not**
        stop ``transport`` or close ``storage`` (caller owns those resources).
      - ``RaftNode`` supports ``async with RaftNode(...)`` to call ``start()`` and ``stop()``.
      - When restarting a stopped node from persistent storage, construct a fresh
        ``StateMachine`` (unless a snapshot covers the full log) so replayed entries start cleanly.
      - All request ``timeout`` arguments on ``RaftNode`` are in **seconds** (``float | None``),
        whereas ``RaftConfig`` timer settings are in integer **milliseconds** (``*_ms``).
    """

    def __init__(
        self,
        node_id: NodeId,
        peers: Sequence[NodeId],
        state_machine: StateMachine,
        storage: Storage,
        transport: Transport,
        config: RaftConfig | None = None,
        rng: random.Random | None = None,
        *,
        join: bool = False,
        max_inbox_size: int = 4096,
        clock: Callable[[], int] | None = None,
    ) -> None:
        if not node_id:
            raise ValueError("node_id must be non-empty")
        peer_tuple = tuple(peers)
        if any(not p for p in peer_tuple):
            raise ValueError("peers must contain non-empty node IDs")
        if node_id in peer_tuple:
            raise ValueError(f"node_id {node_id!r} must not appear in peers")
        if len(set(peer_tuple)) != len(peer_tuple):
            raise ValueError("peers must contain unique node IDs")
        if max_inbox_size <= 0:
            raise ValueError("max_inbox_size must be > 0")

        self.node_id = node_id
        self._initial_peers = peer_tuple
        self._initial_voters: tuple[NodeId, ...] = (
            tuple(sorted(peer_tuple)) if join else tuple(sorted((*peer_tuple, node_id)))
        )
        self.state_machine = state_machine
        self.storage = storage
        self.transport = transport
        self._config = config if config is not None else RaftConfig()
        self._rng = rng
        self._join = join
        self._max_inbox_size = max_inbox_size
        self._clock_ms = clock if clock is not None else _default_clock_ms

        self._core: RaftCore | None = None
        # What can be placed in the inbox queue:
        #   - RaftEvent: normal protocol input (RPC, timer tick, client write/read/config)
        #   - _CompactRequest: manual compact_log() request serialized with applies & persists
        #   - _STOP: stop signal posted by stop() to shut down the loop cleanly
        self._inbox: asyncio.Queue[_InboxItem] = asyncio.Queue()
        self._actor_task: asyncio.Task[None] | None = None
        self._lifecycle_lock = asyncio.Lock()
        self._running: bool = False
        self._fatal_error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        self._election_timer: asyncio.TimerHandle | None = None
        self._heartbeat_timer: asyncio.TimerHandle | None = None

        self._next_proposal_id: int = 0
        self._next_barrier_id: int = 0
        self._next_change_id: int = 0
        self._proposal_waiters: dict[int, asyncio.Future[ApplyResult]] = {}
        self._barrier_waiters: dict[int, asyncio.Future[LogIndex]] = {}
        self._config_waiters: dict[int, tuple[NodeId, asyncio.Future[tuple[NodeId, ...]]]] = {}
        self.dropped_rpc_count: int = 0

    @property
    def peers(self) -> tuple[NodeId, ...]:
        """Current voting peers (reflects dynamic membership changes once started)."""
        if self._core is not None:
            return self._core.peers
        return self._initial_peers

    @property
    def is_running(self) -> bool:
        """True while the node's actor loop is actively running."""
        return self._running

    @property
    def is_leader(self) -> bool:
        """True if this node is running and currently holds the LEADER role."""
        return self._running and self._core is not None and self._core.role is Role.LEADER

    @property
    def fatal_error(self) -> BaseException | None:
        """Fatal exception that terminated the actor loop, if any (``None`` when healthy)."""
        return self._fatal_error

    async def start(self) -> None:
        """Load persisted state, restore any saved snapshot, and start the actor loop.

        Idempotent: calling ``start()`` on an already-running node is a safe no-op.

        Startup snapshot recovery order:
          1. Load ``PersistedState`` (hard state, saved snapshot, remaining log tail) from disk.
          2. If a snapshot exists on disk, call ``state_machine.restore(...)`` BEFORE creating
             ``RaftCore`` or starting ``_actor_loop``. Why? Because ``RaftCore`` initializes
             ``commit_index = last_applied = snapshot.last_included_index`` — it assumes the
             app's state machine already reflects everything inside the snapshot and will only
             replay committed log entries strictly *after* that index.
          3. Start ``_actor_loop`` and post ``StartEvent`` to arm the initial election timer.
        """
        async with self._lifecycle_lock:
            if self._running:
                return
            self._loop = asyncio.get_running_loop()
            persisted = await self.storage.load()
            # Restore any persisted snapshot into the app's StateMachine BEFORE starting the
            # actor loop (see docstring above).
            if persisted.snapshot is not None:
                self.state_machine.restore(
                    persisted.snapshot.last_included_index,
                    persisted.snapshot.data,
                )
            self._core = RaftCore(
                node_id=self.node_id,
                peers=self._initial_peers,
                config=self._config,
                persisted=persisted,
                rng=self._rng,
                join=self._join,
            )
            self._inbox = asyncio.Queue()
            self._fatal_error = None
            self._running = True
            self.transport.set_handler(self._on_rpc)
            self._actor_task = asyncio.create_task(
                self._actor_loop(),
                name=f"raft-actor-{self.node_id}",
            )
            self._inbox.put_nowait(StartEvent(now_ms=self._clock_ms()))

    async def stop(self) -> None:
        """Stop timers and the actor loop, failing any in-flight callers (idempotent).

        If the actor loop terminated with a fatal storage or state-machine exception, calling
        ``stop()`` still cleans up timers/waiters and re-raises that fatal exception once.
        """
        async with self._lifecycle_lock:
            if not self._running and self._actor_task is None:
                return
            self._running = False
            self._cancel_election_timer()
            self._cancel_heartbeat_timer()
            # Drop _STOP into the queue so the main loop exits promptly.
            self._inbox.put_nowait(_STOP)
            task = self._actor_task
            self._actor_task = None
            try:
                if task is not None:
                    await task
            finally:
                self._cancel_election_timer()
                self._cancel_heartbeat_timer()
                # Fail any clients still waiting on submit/read_barrier/config/compact calls.
                self._fail_all_waiters(NodeStoppedError(f"Node {self.node_id!r} stopped"))

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
        """Replicate ``command`` through Raft and return its ``ApplyResult`` once applied.

        Args:
            command: Opaque application command bytes.
            timeout: Optional timeout in **seconds** (``None`` waits until commit or error).

        Raises:
            NodeStoppedError: Node is stopped (or stops before commit).
            NotLeaderError: Node is not leader (command was NOT appended; safe to redirect).
            LeadershipLostError: Leadership lost mid-flight (outcome is AMBIGUOUS; use
                idempotent commands or client deduplication on retry).
            ProposalTimeoutError: Timeout elapsed before commit (outcome is AMBIGUOUS).
        """
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        self._next_proposal_id += 1
        proposal_id = self._next_proposal_id
        fut: asyncio.Future[ApplyResult] = self._loop.create_future()
        self._proposal_waiters[proposal_id] = fut
        self._inbox.put_nowait(
            ClientProposalEvent(
                now_ms=self._clock_ms(),
                proposal_id=proposal_id,
                command=command,
            )
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            raise ProposalTimeoutError(
                operation="submit",
                timeout=timeout,
                node_id=self.node_id,
            ) from exc
        finally:
            self._proposal_waiters.pop(proposal_id, None)

    async def read_barrier(self, timeout: float | None = None) -> LogIndex:
        """Confirm leadership and return a committed command index safe for linearizable reads.

        Why a leader cannot just read straight from local memory:
          A "linearizable" read must never return stale data (if write W completed before read R
          started, R must see W). If a network partition silently cuts the current leader off
          from the rest of the cluster, the majority side can elect a new leader and commit new
          writes while the old isolated ("zombie") leader doesn't even know it was deposed.

        How ``read_barrier()`` prevents stale reads:
          With ReadIndex enabled (default, Dissertation §6.4), the leader confirms with a strict
          majority (quorum) via a lightweight heartbeat round — without writing a log entry to
          disk — that it is still the active leader, waits until its local ``StateMachine`` has
          applied up through the recorded ``read_index``, and returns ``last_command_index``
          (the highest user ``COMMAND`` index applied, skipping internal ``NOOP``/``CONFIG``
          entries). Once this ``await`` returns, reading from ``self.state_machine`` is safe.

        Args:
            timeout: Optional timeout in **seconds**.

        Raises:
            NodeStoppedError, NotLeaderError, LeadershipLostError, ProposalTimeoutError.
        """
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        self._next_barrier_id += 1
        barrier_id = self._next_barrier_id
        fut: asyncio.Future[LogIndex] = self._loop.create_future()
        self._barrier_waiters[barrier_id] = fut
        self._inbox.put_nowait(ReadBarrierEvent(now_ms=self._clock_ms(), barrier_id=barrier_id))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            raise ProposalTimeoutError(
                operation="read_barrier",
                timeout=timeout,
                node_id=self.node_id,
            ) from exc
        finally:
            self._barrier_waiters.pop(barrier_id, None)

    async def add_server(self, node_id: NodeId, timeout: float | None = None) -> tuple[NodeId, ...]:
        """Add a single voting member to the cluster (Ongaro Dissertation §4.1).

        Adding only ONE server at a time guarantees that any majority (quorum) of the old
        voter set overlaps with any majority of the new voter set, preventing two disjoint
        leaders (split-brain) during the transition.

        Prerequisites: wire ``node_id``'s network address into peers' transports via
        ``update_peer_addr()`` and start the joining node with ``join=True`` (so it stays a
        quiet follower until the leader replicates the ``CONFIG`` entry or snapshot to it).

        Args:
            node_id: Unique ID of the server to add.
            timeout: Optional timeout in **seconds**.

        Returns:
            The new sorted tuple of voting member IDs once committed.

        Raises:
            NodeStoppedError, NotLeaderError, LeadershipLostError, ConfigChangeError,
            ProposalTimeoutError.
        """
        return await self._submit_config_change("add", node_id, timeout=timeout)

    async def remove_server(
        self, node_id: NodeId, timeout: float | None = None
    ) -> tuple[NodeId, ...]:
        """Remove a single voting member from the cluster (Ongaro Dissertation §4.1).

        Like ``add_server``, removing one voter at a time preserves quorum overlap. Leaders may
        even remove themselves (§4.2.2): the leader stops counting itself toward the new
        majority, commits the change on the remaining voters, notifies them, and steps down.

        Args:
            node_id: Voting member ID to remove.
            timeout: Optional timeout in **seconds**.

        Returns:
            The remaining sorted tuple of voting member IDs once committed.
        """
        return await self._submit_config_change("remove", node_id, timeout=timeout)

    async def _submit_config_change(
        self,
        action: Literal["add", "remove"],
        target_node_id: NodeId,
        *,
        timeout: float | None,
    ) -> tuple[NodeId, ...]:
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        self._next_change_id += 1
        change_id = self._next_change_id
        fut: asyncio.Future[tuple[NodeId, ...]] = self._loop.create_future()
        self._config_waiters[change_id] = (target_node_id, fut)
        self._inbox.put_nowait(
            ConfigChangeEvent(
                now_ms=self._clock_ms(),
                change_id=change_id,
                action=action,
                target_node_id=target_node_id,
            )
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            raise ProposalTimeoutError(
                operation=f"{action}_server({target_node_id!r})",
                timeout=timeout,
                node_id=self.node_id,
            ) from exc
        finally:
            self._config_waiters.pop(change_id, None)

    async def compact_log(self, timeout: float | None = None) -> Snapshot | None:
        """Manually snapshot all applied entries and compact the local log (Raft Paper §7).

        In Raft, each node takes snapshots *independently* (no cluster-wide coordination is
        needed), either manually via this method or automatically once the log grows past
        ``RaftConfig.snapshot_threshold_entries``.

        Sending this request through ``_inbox`` guarantees two things:
          1. The application ``StateMachine`` is never halfway through ``apply()`` when
             ``snapshot()`` serializes its state.
          2. Compaction's disk write is strictly serialized with every other ``storage.persist()``
             call on the actor loop.

        Returns ``None`` if no new entries have been applied since the previous snapshot.

        Args:
            timeout: Optional timeout in **seconds**.
        """
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        fut: asyncio.Future[Snapshot | None] = self._loop.create_future()
        self._inbox.put_nowait(_CompactRequest(future=fut))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            raise ProposalTimeoutError(
                operation="compact_log",
                timeout=timeout,
                node_id=self.node_id,
            ) from exc

    def status(self) -> NodeStatus:
        """Return a read-only diagnostic snapshot of this node's current consensus state."""
        if self._core is None:
            return NodeStatus(
                node_id=self.node_id,
                role=Role.FOLLOWER,
                current_term=0,
                leader_id=None,
                commit_index=0,
                last_applied=0,
                last_log_index=0,
                last_log_term=0,
                voters=self._initial_voters,
            )
        return self._core.status()

    async def _on_rpc(self, sender: NodeId, message: RpcMessage) -> None:
        if not self._running:
            return
        # Soft-bound incoming RPCs so an RPC flood cannot exhaust RAM, while leaving timers,
        # client requests, and _STOP free to enqueue without blocking.
        if self._inbox.qsize() >= self._max_inbox_size:
            self.dropped_rpc_count += 1
            _LOGGER.warning(
                "Node %s dropping incoming RPC from %r (inbox qsize >= %d)",
                self.node_id,
                sender,
                self._max_inbox_size,
            )
            return
        self._inbox.put_nowait(
            RpcReceivedEvent(now_ms=self._clock_ms(), sender=sender, message=message)
        )

    def _cancel_election_timer(self) -> None:
        if self._election_timer is not None:
            self._election_timer.cancel()
            self._election_timer = None

    def _cancel_heartbeat_timer(self) -> None:
        if self._heartbeat_timer is not None:
            self._heartbeat_timer.cancel()
            self._heartbeat_timer = None

    def _fire_election_timeout(self, timer_generation: int) -> None:
        # Stamp the event with the exact timer_generation that scheduled this callback.
        # Even if the timer was reset right as this callback fired, RaftCore will see that
        # timer_generation != self._election_timer_generation and safely drop the stale tick.
        if self._running:
            self._inbox.put_nowait(
                ElectionTimeoutEvent(now_ms=self._clock_ms(), timer_generation=timer_generation)
            )

    def _fire_heartbeat_timeout(self, timer_generation: int) -> None:
        # Same stale-timer protection as _fire_election_timeout: drops late ticks after a
        # heartbeat reset or leader step-down.
        if self._running:
            self._inbox.put_nowait(
                HeartbeatTimeoutEvent(now_ms=self._clock_ms(), timer_generation=timer_generation)
            )

    def _fail_all_waiters(self, exc: BaseException) -> None:
        for fut in self._proposal_waiters.values():
            if not fut.done():
                fut.set_exception(exc)
        self._proposal_waiters.clear()
        for b_fut in self._barrier_waiters.values():
            if not b_fut.done():
                b_fut.set_exception(exc)
        self._barrier_waiters.clear()
        for _, c_fut in self._config_waiters.values():
            if not c_fut.done():
                c_fut.set_exception(exc)
        self._config_waiters.clear()
        while True:
            try:
                queued = self._inbox.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(queued, _CompactRequest) and not queued.future.done():
                queued.future.set_exception(exc)

    async def _run_compaction(
        self, *, fail_future: asyncio.Future[Snapshot | None] | None = None
    ) -> Snapshot | None:
        """Serialize the app state at ``last_applied`` and compact the on-disk log (§7).

        Two critical ordering & safety invariants:
          1. **Only snapshot up to ``last_applied``**: uncommitted entries might still be rolled
             back by a future leader, and committed entries above ``last_applied`` haven't been
             fed to ``state_machine.apply()`` yet. Snapshotting exactly at ``last_applied``
             guarantees the serialized bytes match the log index recorded in the snapshot.
          2. **Run ``state_machine.snapshot()`` BEFORE ``core.step(TakeSnapshotEvent)``**:
             If serializing the app state raises an error, ``RaftCore`` hasn't discarded any
             log entries yet — so for manual ``compact_log()`` calls (``fail_future`` set) we
             fail that caller's future and keep the node alive. Once ``core.step()`` has
             compacted the in-memory log, any ``storage.persist()`` failure MUST propagate and
             terminate the actor loop so RAM can never silently diverge from disk.
        """
        core = self._core
        if core is None:
            raise RuntimeError("Cannot compact log before RaftNode.start()")
        if core.last_applied <= core.snapshot_index:
            # Nothing new has been applied since the last snapshot.
            return None
        try:
            data = self.state_machine.snapshot()
        except Exception as exc:
            if fail_future is not None:
                if not fail_future.done():
                    fail_future.set_exception(exc)
                return None
            raise
        snap_effects = core.step(
            TakeSnapshotEvent(
                now_ms=self._clock_ms(),
                last_included_index=core.last_applied,
                data=data,
            )
        )
        try:
            for snap_eff in snap_effects:
                if isinstance(snap_eff, PersistEffect):
                    await self.storage.persist(
                        hard_state=snap_eff.hard_state,
                        truncate_from=snap_eff.truncate_from,
                        entries=snap_eff.entries,
                        snapshot=snap_eff.snapshot,
                    )
        except BaseException as exc:
            if fail_future is not None and not fail_future.done():
                fail_future.set_exception(exc)
            raise
        return core.snapshot

    async def _actor_loop(self) -> None:
        """Main loop: pull items from the inbox, step RaftCore, and execute its effects."""
        core = self._core
        loop = self._loop
        if core is None or loop is None:
            raise RuntimeError("RaftNode._actor_loop started before initialization")
        # Use a distinct _EMPTY sentinel (not None) so peeking _STOP during proposal batching
        # is never lost and strict queue arrival order is preserved.
        pending_next: _InboxItem | _EmptySlot = _EMPTY
        exit_exc: BaseException | None = None
        try:
            while True:
                if not isinstance(pending_next, _EmptySlot):
                    item: _InboxItem = pending_next
                    pending_next = _EMPTY
                else:
                    item = await self._inbox.get()
                if isinstance(item, _StopSignal) or not self._running:
                    if isinstance(item, _CompactRequest) and not item.future.done():
                        item.future.set_exception(
                            NodeStoppedError(f"Node {self.node_id!r} stopped")
                        )
                    break
                if isinstance(item, _CompactRequest):
                    # Manual compact_log() request. state_machine.snapshot() errors fail only
                    # this request; storage.persist() errors propagate to the fatal boundary.
                    snap = await self._run_compaction(fail_future=item.future)
                    if not item.future.done():
                        item.future.set_result(snap)
                    continue

                # Opportunistic group-commit batching:
                # Disk fsync (forcing bytes onto durable storage) is by far the slowest step in
                # Raft (typically a few milliseconds). If multiple client writes are ALREADY
                # queued back-to-back in _inbox right behind this one, pack them into a single
                # ClientProposalBatchEvent so they share ONE WAL fsync and ONE AppendEntries RPC.
                # Because we only drain already-queued items (no sleep/delay timer), single
                # writes under low load pay zero extra latency.
                if isinstance(item, ClientProposalEvent) and self._config.max_batch_size > 1:
                    batch: list[tuple[int, bytes]] = [(item.proposal_id, item.command)]
                    while len(batch) < self._config.max_batch_size:
                        try:
                            nxt = self._inbox.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if isinstance(nxt, ClientProposalEvent):
                            batch.append((nxt.proposal_id, nxt.command))
                        else:
                            # Stop batching at the first non-proposal item (RPC, timer, compact,
                            # or _STOP) and stash it in pending_next so strict FIFO arrival order
                            # is preserved on the very next loop turn.
                            pending_next = nxt
                            break
                    if len(batch) > 1:
                        item = ClientProposalBatchEvent(
                            now_ms=item.now_ms,
                            proposals=tuple(batch),
                        )

                effects = core.step(item)
                # Cache apply() outputs only for this step's ProposalCommittedEffects, then
                # discard any remaining entries (followers and prior-term commits never emit
                # ProposalCommittedEffect).
                step_applied_results: dict[LogIndex, bytes] = {}
                # Execute effects in the EXACT order RaftCore returned them:
                #   1. PersistEffect (always index 0 when present) finishes disk fsync FIRST.
                #   2. InstallSnapshotEffect / SendRpcEffect run only AFTER disk persistence.
                #   3. ApplyEntriesEffect runs BEFORE ProposalCommitted / ReadBarrierReady /
                #      ConfigChangeCommitted so client awaits observe the updated StateMachine.
                for effect in effects:
                    match effect:
                        case PersistEffect():
                            await self.storage.persist(
                                hard_state=effect.hard_state,
                                truncate_from=effect.truncate_from,
                                entries=effect.entries,
                                snapshot=effect.snapshot,
                            )
                        case InstallSnapshotEffect():
                            # Disk-Before-Memory ordering: PersistEffect(snapshot=...) ran just
                            # before this effect, so the snapshot is already durable on disk
                            # before we overwrite the app's in-memory state.
                            self.state_machine.restore(
                                effect.snapshot.last_included_index,
                                effect.snapshot.data,
                            )
                        case SendRpcEffect():
                            self.transport.send(effect.peer_id, effect.message)
                        case ResetElectionTimerEffect():
                            self._cancel_election_timer()
                            if self._running:
                                self._election_timer = loop.call_later(
                                    effect.delay_ms / 1000.0,
                                    self._fire_election_timeout,
                                    effect.timer_generation,
                                )
                        case CancelElectionTimerEffect():
                            self._cancel_election_timer()
                        case ResetHeartbeatTimerEffect():
                            self._cancel_heartbeat_timer()
                            if self._running:
                                self._heartbeat_timer = loop.call_later(
                                    effect.delay_ms / 1000.0,
                                    self._fire_heartbeat_timeout,
                                    effect.timer_generation,
                                )
                        case CancelHeartbeatTimerEffect():
                            self._cancel_heartbeat_timer()
                        case ApplyEntriesEffect():
                            # Only pass user COMMAND entries to the application StateMachine.
                            # NOOP and CONFIG entries are internal Raft coordination records.
                            for entry in effect.entries:
                                if entry.kind is EntryKind.COMMAND:
                                    res = self.state_machine.apply(entry.index, entry.command)
                                    step_applied_results[entry.index] = res
                        case ProposalCommittedEffect():
                            result_bytes = step_applied_results.pop(effect.index, b"")
                            waiter = self._proposal_waiters.pop(effect.proposal_id, None)
                            if waiter is not None and not waiter.done():
                                waiter.set_result(
                                    ApplyResult(
                                        index=effect.index,
                                        term=effect.term,
                                        result=result_bytes,
                                    )
                                )
                        case RejectProposalEffect():
                            waiter = self._proposal_waiters.pop(effect.proposal_id, None)
                            if waiter is not None and not waiter.done():
                                err: Exception = (
                                    NotLeaderError(leader_id=effect.leader_id)
                                    if effect.reason == "not_leader"
                                    else LeadershipLostError(leader_id=effect.leader_id)
                                )
                                waiter.set_exception(err)
                        case ReadBarrierReadyEffect():
                            # Return last_command_index (the highest user COMMAND index applied)
                            # rather than the raw Raft log index: NOOP and CONFIG entries are
                            # skipped by StateMachine.apply(), so the app's own applied index
                            # only advances on COMMAND entries.
                            b_waiter = self._barrier_waiters.pop(effect.barrier_id, None)
                            if b_waiter is not None and not b_waiter.done():
                                b_waiter.set_result(effect.last_command_index)
                        case RejectReadBarrierEffect():
                            b_waiter = self._barrier_waiters.pop(effect.barrier_id, None)
                            if b_waiter is not None and not b_waiter.done():
                                b_err: Exception = (
                                    NotLeaderError(leader_id=effect.leader_id)
                                    if effect.reason == "not_leader"
                                    else LeadershipLostError(leader_id=effect.leader_id)
                                )
                                b_waiter.set_exception(b_err)
                        case ConfigChangeCommittedEffect():
                            entry_cfg = self._config_waiters.pop(effect.change_id, None)
                            if entry_cfg is not None:
                                _, c_waiter = entry_cfg
                                if not c_waiter.done():
                                    c_waiter.set_result(effect.voters)
                        case RejectConfigChangeEffect():
                            entry_cfg = self._config_waiters.pop(effect.change_id, None)
                            if entry_cfg is not None:
                                target_id, c_waiter = entry_cfg
                                if not c_waiter.done():
                                    c_err: Exception
                                    if effect.reason == "not_leader":
                                        c_err = NotLeaderError(leader_id=effect.leader_id)
                                    elif effect.reason == "leadership_lost":
                                        c_err = LeadershipLostError(leader_id=effect.leader_id)
                                    else:
                                        c_err = ConfigChangeError(
                                            effect.reason,
                                            node_id=target_id,
                                            leader_id=effect.leader_id,
                                        )
                                    c_waiter.set_exception(c_err)
                        case _:
                            assert_never(effect)

                # Automatic per-node log compaction: once at least ``snapshot_threshold_entries``
                # new entries have been applied since the previous snapshot, independently take a
                # snapshot after all effects for this step have completed.
                threshold = self._config.snapshot_threshold_entries
                if (
                    self._running
                    and threshold is not None
                    and (core.last_applied - core.snapshot_index) >= threshold
                ):
                    await self._run_compaction()
        except BaseException as exc:
            exit_exc = exc
            if not isinstance(exc, asyncio.CancelledError):
                self._fatal_error = exc
                _LOGGER.exception("Fatal error in RaftNode(%s) actor loop", self.node_id)
            raise
        finally:
            self._running = False
            self._cancel_election_timer()
            self._cancel_heartbeat_timer()
            fail_exc: BaseException = (
                exit_exc
                if exit_exc is not None and not isinstance(exit_exc, asyncio.CancelledError)
                else NodeStoppedError(f"Node {self.node_id!r} stopped")
            )
            if isinstance(pending_next, _CompactRequest) and not pending_next.future.done():
                pending_next.future.set_exception(fail_exc)
            self._fail_all_waiters(fail_exc)
