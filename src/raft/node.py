"""Asyncio runtime shell that connects RaftCore to real timers, disk, and network.

How concurrency is kept safe:
  ``RaftNode`` feeds every incoming event (network messages, timers, client requests) into a
  single queue (``self._inbox``) and processes items **one at a time** in ``_actor_loop()``.

  Why not handle network messages directly when they arrive?
  In ``asyncio``, whenever a coroutine pauses at ``await self.storage.persist(...)``, another
  coroutine can run. If two messages were processed at the same time, message #2 could read or
  reply with new state *before* message #1's term/vote finished writing to disk — breaking
  Raft's core safety rule (always save ``currentTerm``, ``votedFor``, and log changes to disk
  *before* sending any network reply).

  Using a one-at-a-time queue avoids that entire class of bugs:
    1. Public methods (``submit``, ``read_barrier``, ``add_server``, ``remove_server``,
       ``compact_log``), timers, and network callbacks simply drop an item into ``_inbox``
       and wait on a ``Future``.
    2. ``_actor_loop`` pops one item, calls ``self._core.step(event)``, and runs the returned
       actions in exact order — so disk writes always finish before any network messages go out.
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

from raft.core import (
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
from raft.interfaces import RaftNodeProtocol, StateMachine, Storage, Transport
from raft.types import (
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
    """Steady clock in whole milliseconds (never jumps backward if system time changes)."""
    return int(time.monotonic() * 1000)


class _StopSignal:
    """Sentinel placed into _inbox by stop() so it never collides with _EMPTY."""


class _EmptySlot:
    """Sentinel indicating no item was peeked during proposal batching."""


@dataclass(frozen=True, slots=True)
class _CompactRequest:
    """Tagged inbox command requesting manual snapshot compaction on the actor loop."""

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
        """Load persisted state, restore any snapshot, and start the actor loop (idempotent)."""
        async with self._lifecycle_lock:
            if self._running:
                return
            self._loop = asyncio.get_running_loop()
            persisted = await self.storage.load()
            # Load any saved snapshot into the app's StateMachine BEFORE starting the main loop.
            # RaftCore assumes everything up through snapshot.last_included_index is already loaded
            # and will only send entries *after* that index to StateMachine.apply().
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

        Once this returns ``idx``, the local ``StateMachine`` has already applied every user
        command committed prior to the call (``last_applied >= idx``).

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

        Prerequisites: wire ``node_id``'s network address into peers' transports via
        ``update_peer_addr()`` and start the joining node with ``join=True``.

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

        Args:
            node_id: Voting member ID to remove (leaders may remove themselves per §4.2.2).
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
        """Take a manual snapshot of all applied entries through the actor inbox loop.

        Sending this through ``_inbox`` ensures the app's ``StateMachine`` isn't halfway through
        applying a command when ``snapshot()`` runs, and serializes compaction with other disk
        writes. Returns ``None`` if no new entries have been applied since the previous snapshot.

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
        if self._running:
            self._inbox.put_nowait(
                ElectionTimeoutEvent(now_ms=self._clock_ms(), timer_generation=timer_generation)
            )

    def _fire_heartbeat_timeout(self, timer_generation: int) -> None:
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
        """Save a snapshot of the app at ``last_applied`` and shrink the on-disk log (§7).

        Errors in ``state_machine.snapshot()`` happen *before* ``RaftCore`` mutates its log,
        so for manual ``compact_log()`` requests (``fail_future is not None``) we fail that
        future and keep the actor running. Once ``core.step(TakeSnapshotEvent)`` has compacted
        in-memory state, any ``storage.persist()`` failure MUST propagate and terminate the
        actor loop so memory never diverges from disk.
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

                # Opportunistic group-commit batching: if more client writes are already sitting in
                # the inbox right behind this one, pack them into a single ClientProposalBatchEvent
                # so they share one WAL fsync and one AppendEntries RPC (zero delay when idle).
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
                            # or _STOP) and process it on the very next turn in arrival order.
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
                # Run effects in the exact order RaftCore returned them: disk writes always come
                # before network sends, and applying entries comes before waking waiting clients.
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
                            # Runs right after PersistEffect(snapshot=...), so the snapshot is
                            # already safely on disk before we replace the app's in-memory state.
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
                            # NOOP and CONFIG entries are internal to Raft itself.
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
                            # Return last_command_index (the highest user command index) rather
                            # than the raw Raft log index, because NOOP/CONFIG entries are skipped
                            # by the app's StateMachine and don't move its last_applied forward.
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

                # Automatic log cleanup: if enough new entries have been applied since our last
                # snapshot, take a snapshot now after all effects for this step have finished.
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
