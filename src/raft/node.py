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
import random
import time
from collections.abc import Sequence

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


def _now_ms() -> int:
    """Steady clock in whole milliseconds (never jumps backward if system time changes)."""
    return int(time.monotonic() * 1000)


class RaftNode(RaftNodeProtocol):
    """Asyncio Raft node that processes all events one at a time via an inbox queue.

    Every event finishes saving to disk (PersistEffect) before any network messages
    (SendRpcEffect) from that step are sent out.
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
    ) -> None:
        self.node_id = node_id
        self.peers = tuple(peers)
        self.state_machine = state_machine
        self.storage = storage
        self.transport = transport
        self._config = config if config is not None else RaftConfig()
        self._rng = rng
        self._join = join

        self._core: RaftCore | None = None
        # What can be placed in the inbox queue:
        #   - RaftEvent: normal protocol input (RPC, timer tick, client write/read/config)
        #   - asyncio.Future[Snapshot | None]: a manual compact_log() request, queued here so
        #     it never runs at the same time as an entry being applied or written to disk
        #   - None: stop signal posted by stop() to shut down the loop cleanly
        self._inbox: asyncio.Queue[RaftEvent | asyncio.Future[Snapshot | None] | None] = (
            asyncio.Queue()
        )
        self._actor_task: asyncio.Task[None] | None = None
        self._running: bool = False
        self._loop: asyncio.AbstractEventLoop | None = None

        self._election_timer: asyncio.TimerHandle | None = None
        self._heartbeat_timer: asyncio.TimerHandle | None = None

        self._next_proposal_id: int = 0
        self._next_barrier_id: int = 0
        self._next_change_id: int = 0
        self._proposal_waiters: dict[int, asyncio.Future[ApplyResult]] = {}
        self._barrier_waiters: dict[int, asyncio.Future[LogIndex]] = {}
        self._config_waiters: dict[int, asyncio.Future[tuple[NodeId, ...]]] = {}
        # Holds return bytes from StateMachine.apply() until ProposalCommittedEffect delivers
        # them to the waiting caller's Future right afterward.
        self._applied_results: dict[LogIndex, bytes] = {}

    async def start(self) -> None:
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
            peers=self.peers,
            config=self._config,
            persisted=persisted,
            rng=self._rng,
            join=self._join,
        )
        self._inbox = asyncio.Queue()
        self._running = True
        self.transport.set_handler(self._on_rpc)
        self._actor_task = asyncio.create_task(
            self._actor_loop(),
            name=f"raft-actor-{self.node_id}",
        )
        self._inbox.put_nowait(StartEvent(now_ms=_now_ms()))

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._cancel_election_timer()
        self._cancel_heartbeat_timer()
        # Drop None into the queue so the main loop finishes its current item and exits.
        self._inbox.put_nowait(None)
        if self._actor_task is not None:
            await self._actor_task
            self._actor_task = None
        # Fail any clients still waiting on submit/read_barrier/config calls so they don't hang.
        self._fail_all_waiters(NodeStoppedError(f"Node {self.node_id!r} stopped"))

    async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        self._next_proposal_id += 1
        proposal_id = self._next_proposal_id
        fut: asyncio.Future[ApplyResult] = self._loop.create_future()
        self._proposal_waiters[proposal_id] = fut
        self._inbox.put_nowait(
            ClientProposalEvent(now_ms=_now_ms(), proposal_id=proposal_id, command=command)
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._proposal_waiters.pop(proposal_id, None)
            raise ProposalTimeoutError(f"Proposal {proposal_id} timed out") from exc

    async def read_barrier(self, timeout: float | None = None) -> LogIndex:
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        self._next_barrier_id += 1
        barrier_id = self._next_barrier_id
        fut: asyncio.Future[LogIndex] = self._loop.create_future()
        self._barrier_waiters[barrier_id] = fut
        self._inbox.put_nowait(ReadBarrierEvent(now_ms=_now_ms(), barrier_id=barrier_id))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._barrier_waiters.pop(barrier_id, None)
            raise ProposalTimeoutError(f"Read barrier {barrier_id} timed out") from exc

    async def add_server(self, node_id: NodeId, timeout: float | None = None) -> tuple[NodeId, ...]:
        """Add a single voting member to the cluster (Ongaro Dissertation §4.1)."""
        return await self._submit_config_change("add", node_id, timeout=timeout)

    async def remove_server(
        self, node_id: NodeId, timeout: float | None = None
    ) -> tuple[NodeId, ...]:
        """Remove a single voting member from the cluster (Ongaro Dissertation §4.1)."""
        return await self._submit_config_change("remove", node_id, timeout=timeout)

    async def _submit_config_change(
        self,
        action: str,
        target_node_id: NodeId,
        *,
        timeout: float | None,
    ) -> tuple[NodeId, ...]:
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        self._next_change_id += 1
        change_id = self._next_change_id
        fut: asyncio.Future[tuple[NodeId, ...]] = self._loop.create_future()
        self._config_waiters[change_id] = fut
        self._inbox.put_nowait(
            ConfigChangeEvent(
                now_ms=_now_ms(),
                change_id=change_id,
                action="add" if action == "add" else "remove",
                target_node_id=target_node_id,
            )
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._config_waiters.pop(change_id, None)
            raise ProposalTimeoutError(f"Config change {change_id} timed out") from exc

    async def compact_log(self) -> Snapshot | None:
        """Take a manual snapshot of all applied entries through the main inbox loop.

        Sending this through ``_inbox`` ensures the app's StateMachine isn't halfway through
        applying a command when ``snapshot()`` runs, and avoids clashing with other disk writes.
        """
        if not self._running or self._loop is None:
            raise NodeStoppedError(f"Node {self.node_id!r} is stopped")
        fut: asyncio.Future[Snapshot | None] = self._loop.create_future()
        self._inbox.put_nowait(fut)
        return await fut

    def status(self) -> NodeStatus:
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
            )
        return self._core.status()

    async def _on_rpc(self, sender: NodeId, message: RpcMessage) -> None:
        if self._running:
            self._inbox.put_nowait(
                RpcReceivedEvent(now_ms=_now_ms(), sender=sender, message=message)
            )

    def _cancel_election_timer(self) -> None:
        if self._election_timer is not None:
            self._election_timer.cancel()
            self._election_timer = None

    def _cancel_heartbeat_timer(self) -> None:
        if self._heartbeat_timer is not None:
            self._heartbeat_timer.cancel()
            self._heartbeat_timer = None

    def _fire_election_timeout(self, timer_id: int) -> None:
        if self._running:
            self._inbox.put_nowait(ElectionTimeoutEvent(now_ms=_now_ms(), timer_id=timer_id))

    def _fire_heartbeat_timeout(self, timer_id: int) -> None:
        if self._running:
            self._inbox.put_nowait(HeartbeatTimeoutEvent(now_ms=_now_ms(), timer_id=timer_id))

    def _fail_all_waiters(self, exc: Exception) -> None:
        for fut in self._proposal_waiters.values():
            if not fut.done():
                fut.set_exception(exc)
        self._proposal_waiters.clear()
        for b_fut in self._barrier_waiters.values():
            if not b_fut.done():
                b_fut.set_exception(exc)
        self._barrier_waiters.clear()
        for c_fut in self._config_waiters.values():
            if not c_fut.done():
                c_fut.set_exception(exc)
        self._config_waiters.clear()
        self._applied_results.clear()

    async def _run_compaction(self) -> Snapshot | None:
        """Save a snapshot of the app at ``last_applied`` and shrink the on-disk log (§7)."""
        assert self._core is not None
        if self._core.last_applied <= self._core.snapshot_index:
            # Nothing new has been applied since the last snapshot.
            return None
        data = self.state_machine.snapshot()
        snap_effects = self._core.step(
            TakeSnapshotEvent(
                now_ms=_now_ms(),
                last_included_index=self._core.last_applied,
                data=data,
            )
        )
        for snap_eff in snap_effects:
            if isinstance(snap_eff, PersistEffect):
                await self.storage.persist(
                    hard_state=snap_eff.hard_state,
                    truncate_from=snap_eff.truncate_from,
                    entries=snap_eff.entries,
                    snapshot=snap_eff.snapshot,
                )
        return self._core.snapshot

    async def _actor_loop(self) -> None:
        """Main loop: pull items from the inbox, step RaftCore, and execute its effects."""
        assert self._core is not None
        assert self._loop is not None
        # Holds a non-proposal item peeked while coalescing a proposal batch so strict queue
        # order is preserved without putting items back into asyncio.Queue.
        pending_next: RaftEvent | asyncio.Future[Snapshot | None] | None = None
        while True:
            if pending_next is not None:
                item: RaftEvent | asyncio.Future[Snapshot | None] | None = pending_next
                pending_next = None
            else:
                item = await self._inbox.get()
            if item is None:
                break
            if isinstance(item, asyncio.Future):
                # Manual compact_log() request.
                try:
                    snap = await self._run_compaction()
                except Exception as exc:
                    if not item.done():
                        item.set_exception(exc)
                else:
                    if not item.done():
                        item.set_result(snap)
                continue

            # Opportunistic group-commit batching: if more client writes are already sitting in
            # the inbox right behind this one, pack them into a single ClientProposalBatchEvent
            # so they share one WAL fsync and one AppendEntries RPC (zero extra delay when idle).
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
                        # Stop batching at the first non-proposal item (RPC, timer, or stop)
                        # and process it on the very next loop turn in exact arrival order.
                        pending_next = nxt
                        break
                if len(batch) > 1:
                    item = ClientProposalBatchEvent(
                        now_ms=item.now_ms,
                        proposals=tuple(batch),
                    )

            effects = self._core.step(item)
            # Run effects in the exact order RaftCore returned them: disk writes always come
            # before network sends, and applying entries comes before waking up waiting clients.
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
                        self._election_timer = self._loop.call_later(
                            effect.delay_ms / 1000.0,
                            self._fire_election_timeout,
                            effect.timer_id,
                        )
                    case CancelElectionTimerEffect():
                        self._cancel_election_timer()
                    case ResetHeartbeatTimerEffect():
                        self._cancel_heartbeat_timer()
                        self._heartbeat_timer = self._loop.call_later(
                            effect.delay_ms / 1000.0,
                            self._fire_heartbeat_timeout,
                            effect.timer_id,
                        )
                    case CancelHeartbeatTimerEffect():
                        self._cancel_heartbeat_timer()
                    case ApplyEntriesEffect():
                        # Only pass user COMMAND entries to the application StateMachine.
                        # NOOP and CONFIG entries are internal to Raft itself.
                        for entry in effect.entries:
                            if entry.kind is EntryKind.COMMAND:
                                res = self.state_machine.apply(entry.index, entry.command)
                                self._applied_results[entry.index] = res
                    case ProposalCommittedEffect():
                        result_bytes = self._applied_results.pop(effect.index, b"")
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
                        # Return last_command_index (the highest user command index) rather than
                        # the raw Raft log index, because NOOP/CONFIG entries are skipped by the
                        # app's StateMachine and don't move its last_applied index forward.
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
                        c_waiter = self._config_waiters.pop(effect.change_id, None)
                        if c_waiter is not None and not c_waiter.done():
                            c_waiter.set_result(effect.voters)
                    case RejectConfigChangeEffect():
                        c_waiter = self._config_waiters.pop(effect.change_id, None)
                        if c_waiter is not None and not c_waiter.done():
                            c_err: Exception
                            if effect.reason == "not_leader":
                                c_err = NotLeaderError(leader_id=effect.leader_id)
                            elif effect.reason == "leadership_lost":
                                c_err = LeadershipLostError(leader_id=effect.leader_id)
                            else:
                                c_err = ConfigChangeError(effect.reason)
                            c_waiter.set_exception(c_err)

            # Automatic log cleanup: if enough new entries have been applied since our last
            # snapshot, take a snapshot now after all effects for this step have finished.
            threshold = self._config.snapshot_threshold_entries
            if (
                threshold is not None
                and (self._core.last_applied - self._core.snapshot_index) >= threshold
            ):
                await self._run_compaction()
