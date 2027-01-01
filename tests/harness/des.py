"""Pure synchronous Discrete-Event Simulator (DES) for sans-I/O RaftCore.

What is a Discrete-Event Simulator (DES)?
-----------------------------------------
Testing distributed systems over real TCP sockets and wall-clock timers is slow
and flaky: simulating 5 minutes of leader elections, network partitions, and
crashes takes 5 real minutes, and OS thread/socket scheduling makes bugs nearly
impossible to reproduce reliably.

A DES solves both problems by taking complete control of time, networking, disk,
and randomness inside a single-threaded loop:

1. **Virtual time (`now_ms`)**: Instead of calling `time.sleep()`, events are
   tagged with a virtual delivery timestamp and stored in a min-heap (`heapq`).
   The simulator jumps directly from one event timestamp to the next, simulating
   hours of cluster activity in a few milliseconds of real CPU time.
2. **Seeded randomness (`seed`)**: Every random choice -- election timeouts,
   packet delays, packet drops, and packet duplications -- is drawn from PRNGs
   derived from one `seed`. Running a failing test again with the same seed
   replays the *exact* same sequence of events, packet reorderings, and crashes,
   giving 100% deterministic bug reproduction.
3. **Sans-I/O protocol core**: Because `RaftCore.step(event)` is a pure state
   machine that returns effect objects (instead of opening sockets or writing
   files directly), the simulator intercepts every effect to inject faults
   (partitions, drops, duplicates, crashes) and verifies all Raft safety
   invariants after *every single event*.
"""

from __future__ import annotations

import heapq
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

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
from pyraft_asyncio.interfaces import StateMachine
from pyraft_asyncio.types import (
    EntryKind,
    HardState,
    LogEntry,
    LogIndex,
    NodeId,
    PersistedState,
    RequestVoteResponse,
    Role,
    RpcMessage,
    Snapshot,
    Term,
)
from tests.harness.invariants import NodeSnapshot, RaftInvariantMonitor


@dataclass(frozen=True, slots=True)
class NetworkConfig:
    """Simulated network latency, drop, and duplication parameters.

    Note that choosing a random delay in `[min_delay_ms, max_delay_ms]` per RPC
    also naturally simulates **packet reordering**: a second RPC can draw a
    shorter delay than an earlier RPC and arrive first.

    Attributes:
        min_delay_ms: Lower bound (inclusive) for one-way RPC delivery latency.
        max_delay_ms: Upper bound (inclusive) for one-way RPC delivery latency.
        drop_rate: Probability in [0.0, 1.0] that any RPC is silently lost.
        dup_rate: Probability in [0.0, 1.0] that a delivered RPC is delivered
            twice (with independent delays), modeling duplicate network packets.
    """

    min_delay_ms: int = 5
    max_delay_ms: int = 20
    drop_rate: float = 0.0
    dup_rate: float = 0.0


@dataclass(frozen=True, slots=True)
class CapturedRpc:
    """Audit record of every RPC emitted during simulation.

    Recording every RPC (including whether the simulated network dropped it)
    lets tests assert on protocol traffic -- e.g., verifying that Pre-Vote
    prevents term inflation or counting AppendEntries heartbeats -- and makes
    post-mortem debugging of a failed seed much easier.
    """

    sent_at_ms: int
    src: NodeId
    dst: NodeId
    message: RpcMessage
    dropped: bool


class SimStorage:
    """Crash-safe in-memory storage tracking atomic PersistEffect updates.

    Models what survives on durable disk (WAL + snapshot) across a power loss.
    When `SimulatedCluster.crash_node()` runs, volatile RAM (`RaftCore` and
    active timers) is wiped, while `SimStorage` is kept intact and passed back
    into a fresh `RaftCore` when `restart_node()` runs.
    """

    def __init__(self, initial: PersistedState | None = None) -> None:
        if initial is not None:
            self.hard_state: HardState = initial.hard_state
            self.entries: list[LogEntry] = list(initial.entries)
            self.snapshot: Snapshot | None = initial.snapshot
        else:
            self.hard_state = HardState()
            self.entries = []
            self.snapshot = None

    def apply_persist(self, effect: PersistEffect) -> None:
        """Apply a single atomic persistence batch emitted by RaftCore.

        The order of operations matches durable WAL/snapshot semantics:
        1. Update `hard_state` (current_term, voted_for).
        2. Install any new `snapshot` and discard log entries covered by it.
        3. Truncate conflicting suffix entries from `truncate_from` onward.
        4. Append newly added log entries.
        """
        if effect.hard_state is not None:
            self.hard_state = effect.hard_state
        if effect.snapshot is not None:
            self.snapshot = effect.snapshot
            self.entries = [
                e for e in self.entries if e.index > effect.snapshot.last_included_index
            ]
        if effect.truncate_from is not None:
            self.entries = [e for e in self.entries if e.index < effect.truncate_from]
        if effect.entries:
            self.entries.extend(effect.entries)

    def load(self) -> PersistedState:
        """Return an immutable snapshot of durable state for booting a RaftCore."""
        return PersistedState(
            hard_state=self.hard_state,
            entries=tuple(self.entries),
            snapshot=self.snapshot,
        )


@dataclass(frozen=True, order=True, slots=True)
class _ScheduledEvent:
    """Heap sort key ordering queued events by virtual time, then FIFO sequence.

    Using a strictly increasing `seq` tie-breaker guarantees two things:
    1. Events scheduled for the same `deliver_at_ms` run in deterministic FIFO
       order.
    2. Python's `heapq` never falls through to comparing `NodeId` or `RaftEvent`
       objects when two events share the exact same timestamp.
    """

    deliver_at_ms: int
    seq: int


class SimulatedCluster:
    """Deterministic single-threaded heapq simulator driving RaftCore directly.

    Each call to `step_one()` pops the earliest scheduled event from the min-heap,
    advances virtual time (`now_ms`) to that event's timestamp, feeds the event
    to the target `RaftCore`, executes all returned effects (durable storage,
    timers, state machine applies, simulated network RPCs), and runs the
    `RaftInvariantMonitor` across the whole cluster.
    """

    def __init__(
        self,
        node_ids: Sequence[NodeId],
        seed: int = 42,
        raft_config: RaftConfig | Mapping[NodeId, RaftConfig] | None = None,
        network_config: NetworkConfig | None = None,
        initial_storage: Mapping[NodeId, PersistedState] | None = None,
        sm_factory: Callable[[], StateMachine] | None = None,
    ) -> None:
        """Create a simulated cluster with deterministic RNGs and virtual clock at t=0.

        Args:
            node_ids: Unique identifiers for the initial voting nodes.
            seed: Master PRNG seed; identical seeds produce identical runs.
            raft_config: Shared `RaftConfig` or per-node mapping of configs.
            network_config: Simulated latency, drop, and duplication rates.
            initial_storage: Optional pre-populated durable state per node
                (useful for testing crash recovery or pre-built logs).
            sm_factory: Optional factory creating a `StateMachine` per node so
                tests can verify end-to-end applied results and snapshots.
        """
        if not node_ids:
            raise ValueError("node_ids must be non-empty")
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("node_ids must be unique")

        self.node_ids: tuple[NodeId, ...] = tuple(node_ids)
        self.network_config = network_config if network_config is not None else NetworkConfig()
        # Derive independent child RNGs from one master seed so network fault
        # draws do not perturb individual nodes' election-timeout streams.
        self._base_rng = random.Random(seed)
        self._net_rng = random.Random(self._base_rng.randrange(1 << 62))
        self.now_ms: int = 0

        self._configs: dict[NodeId, RaftConfig] = {}
        for nid in self.node_ids:
            if isinstance(raft_config, Mapping):
                self._configs[nid] = raft_config[nid]
            elif raft_config is not None:
                self._configs[nid] = raft_config
            else:
                self._configs[nid] = RaftConfig()

        self._storages: dict[NodeId, SimStorage] = {
            nid: SimStorage(initial_storage.get(nid) if initial_storage is not None else None)
            for nid in self.node_ids
        }
        self._nodes: dict[NodeId, RaftCore] = {}
        # Tracks whether each node is currently powered on (False after crash_node).
        self._up: dict[NodeId, bool] = {}
        # Active timer generation IDs per node; lets us ignore stale/cancelled
        # timers lazily in O(1) instead of removing entries from the middle of heapq.
        self._active_election_timer: dict[NodeId, int | None] = {}
        self._active_heartbeat_timer: dict[NodeId, int | None] = {}
        # Directed (src, dst) links currently blackholed by drop_link/partition/isolate.
        self._dropped_links: set[tuple[NodeId, NodeId]] = set()

        # Priority queue of (sort_key, target_node_id, raft_event).
        self._queue: list[tuple[_ScheduledEvent, NodeId, RaftEvent]] = []
        self._seq: int = 0
        self._next_proposal_id: int = 0
        self._next_barrier_id: int = 0
        self._next_change_id: int = 0
        self.sent_messages: list[CapturedRpc] = []
        self.monitor = RaftInvariantMonitor()
        # Observable outputs recorded as effects are processed so tests can assert on them.
        self.applied_logs: dict[NodeId, list[LogEntry]] = {nid: [] for nid in self.node_ids}
        self.committed_proposals: dict[int, tuple[LogIndex, Term]] = {}
        self.rejected_proposals: dict[int, tuple[str, NodeId | None]] = {}
        self.ready_read_barriers: dict[int, tuple[LogIndex, LogIndex]] = {}
        self.rejected_read_barriers: dict[int, tuple[str, NodeId | None]] = {}
        self.committed_config_changes: dict[int, tuple[LogIndex, Term, tuple[NodeId, ...]]] = {}
        self.rejected_config_changes: dict[int, tuple[str, NodeId | None]] = {}
        self.installed_snapshots: dict[NodeId, list[Snapshot]] = {nid: [] for nid in self.node_ids}
        # Nodes spawned dynamically with join=True remember that flag across restarts.
        self._joined_nodes: set[NodeId] = set()
        self._sm_factory = sm_factory
        self.state_machines: dict[NodeId, StateMachine] = {}
        self.applied_results: dict[tuple[NodeId, LogIndex], bytes] = {}

        for nid in self.node_ids:
            self._nodes[nid] = self._make_core(nid)
            self._init_sm(nid)
            self._up[nid] = True
            self._active_election_timer[nid] = None
            self._active_heartbeat_timer[nid] = None

    def _init_sm(self, node_id: NodeId) -> None:
        """Instantiate a fresh StateMachine for `node_id` and restore its snapshot if any."""
        if self._sm_factory is None:
            return
        sm = self._sm_factory()
        snap = self._storages[node_id].snapshot
        if snap is not None:
            sm.restore(snap.last_included_index, snap.data)
        self.state_machines[node_id] = sm

    def _make_core(self, node_id: NodeId) -> RaftCore:
        """Build a RaftCore from `node_id`'s durable SimStorage and a fresh deterministic RNG."""
        peers = tuple(n for n in self.node_ids if n != node_id)
        node_rng = random.Random(self._base_rng.randrange(1 << 62))
        return RaftCore(
            node_id=node_id,
            peers=peers,
            config=self._configs[node_id],
            persisted=self._storages[node_id].load(),
            rng=node_rng,
            join=node_id in self._joined_nodes,
        )

    def spawn_joining_node(
        self,
        node_id: NodeId,
        raft_config: RaftConfig | None = None,
    ) -> None:
        """Dynamically spin up a brand-new non-voting node ready to be added via add_server.

        In single-server membership changes, a newly started server boots with
        `join=True` so it stays passive (does not start elections on its own)
        until the cluster leader replicates and commits an `add` config change
        promoting it to a voting member.
        """
        if node_id in self._nodes:
            raise ValueError(f"Node {node_id!r} already exists in cluster")
        existing_peers = self.node_ids
        self.node_ids = (*self.node_ids, node_id)
        self._configs[node_id] = raft_config if raft_config is not None else RaftConfig()
        self._storages[node_id] = SimStorage()
        self._joined_nodes.add(node_id)
        self.applied_logs[node_id] = []
        self.installed_snapshots[node_id] = []
        node_rng = random.Random(self._base_rng.randrange(1 << 62))
        self._nodes[node_id] = RaftCore(
            node_id=node_id,
            peers=existing_peers,
            config=self._configs[node_id],
            persisted=self._storages[node_id].load(),
            rng=node_rng,
            join=True,
        )
        self._init_sm(node_id)
        self._up[node_id] = True
        self._active_election_timer[node_id] = None
        self._active_heartbeat_timer[node_id] = None
        self._schedule(self.now_ms, node_id, StartEvent(now_ms=self.now_ms))

    def add_server(self, node_id: NodeId, target_node_id: NodeId) -> int:
        """Schedule ConfigChangeEvent(action='add') on node_id."""
        self._next_change_id += 1
        cid = self._next_change_id
        self._schedule(
            self.now_ms,
            node_id,
            ConfigChangeEvent(
                now_ms=self.now_ms,
                change_id=cid,
                action="add",
                target_node_id=target_node_id,
            ),
        )
        return cid

    def remove_server(self, node_id: NodeId, target_node_id: NodeId) -> int:
        """Schedule ConfigChangeEvent(action='remove') on node_id."""
        self._next_change_id += 1
        cid = self._next_change_id
        self._schedule(
            self.now_ms,
            node_id,
            ConfigChangeEvent(
                now_ms=self.now_ms,
                change_id=cid,
                action="remove",
                target_node_id=target_node_id,
            ),
        )
        return cid

    def _schedule(self, deliver_at_ms: int, target: NodeId, event: RaftEvent) -> None:
        """Push an event onto the priority queue to be delivered to `target` at `deliver_at_ms`."""
        self._seq += 1
        heapq.heappush(self._queue, (_ScheduledEvent(deliver_at_ms, self._seq), target, event))

    def start_all(self) -> None:
        """Deliver StartEvent to all currently running nodes so their election timers arm."""
        for nid in self.node_ids:
            if self._up[nid]:
                self._schedule(self.now_ms, nid, StartEvent(now_ms=self.now_ms))

    def node(self, node_id: NodeId) -> RaftCore:
        """Return the live (or last-known) RaftCore instance for `node_id`."""
        return self._nodes[node_id]

    def storage(self, node_id: NodeId) -> SimStorage:
        """Return the durable simulated storage backing `node_id`."""
        return self._storages[node_id]

    def is_up(self, node_id: NodeId) -> bool:
        """Return True if `node_id` is currently running (not crashed)."""
        return self._up[node_id]

    def leaders(self) -> list[NodeId]:
        """Return all currently running nodes that believe they are LEADER.

        Note: during a network partition, an isolated old leader can temporarily
        still believe it is LEADER in an older term while the majority elects a
        new leader in a higher term. Election Safety forbids two leaders in the
        *same* term, not across different terms.
        """
        return [
            nid for nid in self.node_ids if self._up[nid] and self._nodes[nid].role is Role.LEADER
        ]

    def single_leader(self) -> NodeId | None:
        """Return the unique running leader's ID, or None if 0 or 2+ nodes think they lead."""
        found = self.leaders()
        return found[0] if len(found) == 1 else None

    # --- Fault controls ---

    def drop_link(self, src: NodeId, dst: NodeId) -> None:
        """Drop all future RPCs sent one-way from `src` to `dst` (asymmetric fault)."""
        self._dropped_links.add((src, dst))

    def restore_link(self, src: NodeId, dst: NodeId) -> None:
        """Re-enable the one-way link from `src` to `dst`."""
        self._dropped_links.discard((src, dst))

    def partition(self, group_a: Iterable[NodeId], group_b: Iterable[NodeId]) -> None:
        """Cut all bidirectional traffic between `group_a` and `group_b` (netsplit)."""
        a_list = list(group_a)
        b_list = list(group_b)
        for a in a_list:
            for b in b_list:
                self._dropped_links.add((a, b))
                self._dropped_links.add((b, a))

    def isolate(self, node_id: NodeId) -> None:
        """Disconnect `node_id` bidirectionally from every other node in the cluster."""
        for peer in self.node_ids:
            if peer != node_id:
                self._dropped_links.add((node_id, peer))
                self._dropped_links.add((peer, node_id))

    def heal_all(self) -> None:
        """Remove all link drops and partitions, restoring full cluster connectivity."""
        self._dropped_links.clear()

    def crash_node(self, node_id: NodeId) -> None:
        """Abruptly crash node: discard volatile state and active timers, keep SimStorage.

        Any already-queued RPCs or timers addressed to `node_id` will be ignored
        when popped while `_up[node_id]` is False.
        """
        self._up[node_id] = False
        self._active_election_timer[node_id] = None
        self._active_heartbeat_timer[node_id] = None

    def restart_node(self, node_id: NodeId) -> None:
        """Restart node from durable SimStorage and deliver StartEvent.

        Rebuilds both `RaftCore` (loading persisted hard_state, log, and snapshot)
        and the optional `StateMachine` (restoring from snapshot if present),
        simulating a clean reboot after a crash.
        """
        self._nodes[node_id] = self._make_core(node_id)
        self._init_sm(node_id)
        self._up[node_id] = True
        self._active_election_timer[node_id] = None
        self._active_heartbeat_timer[node_id] = None
        self.applied_logs[node_id] = []
        self._schedule(self.now_ms, node_id, StartEvent(now_ms=self.now_ms))

    def submit(self, node_id: NodeId, command: bytes) -> int:
        """Schedule a ClientProposalEvent on node_id and return its proposal_id."""
        self._next_proposal_id += 1
        proposal_id = self._next_proposal_id
        self._schedule(
            self.now_ms,
            node_id,
            ClientProposalEvent(now_ms=self.now_ms, proposal_id=proposal_id, command=command),
        )
        return proposal_id

    def submit_batch(self, node_id: NodeId, commands: Sequence[bytes]) -> list[int]:
        """Schedule a ClientProposalBatchEvent on node_id and return its proposal_ids."""
        pairs: list[tuple[int, bytes]] = []
        ids: list[int] = []
        for cmd in commands:
            self._next_proposal_id += 1
            pid = self._next_proposal_id
            pairs.append((pid, cmd))
            ids.append(pid)
        self._schedule(
            self.now_ms,
            node_id,
            ClientProposalBatchEvent(now_ms=self.now_ms, proposals=tuple(pairs)),
        )
        return ids

    def submit_to_leader(self, command: bytes) -> int:
        """Schedule a ClientProposalEvent on the current single leader."""
        leader = self.single_leader()
        assert leader is not None, "Expected a single elected leader"
        return self.submit(leader, command)

    def read_barrier(self, node_id: NodeId) -> int:
        """Schedule a ReadBarrierEvent on node_id and return its barrier_id."""
        self._next_barrier_id += 1
        barrier_id = self._next_barrier_id
        self._schedule(
            self.now_ms,
            node_id,
            ReadBarrierEvent(now_ms=self.now_ms, barrier_id=barrier_id),
        )
        return barrier_id

    def read_barrier_on_leader(self) -> int:
        """Schedule a ReadBarrierEvent on the current single leader."""
        leader = self.single_leader()
        assert leader is not None, "Expected a single elected leader"
        return self.read_barrier(leader)

    def take_snapshot(
        self, node_id: NodeId, last_included_index: LogIndex, data: bytes = b"snap"
    ) -> None:
        """Schedule a TakeSnapshotEvent on node_id at the current logical time.

        Triggers log compaction up through `last_included_index`, allowing tests
        to exercise snapshot persistence and InstallSnapshot catch-up for lagging
        or newly joined followers.
        """
        self._schedule(
            self.now_ms,
            node_id,
            TakeSnapshotEvent(
                now_ms=self.now_ms,
                last_included_index=last_included_index,
                data=data,
            ),
        )

    def applied_log(self, node_id: NodeId) -> tuple[LogEntry, ...]:
        """Return all entries applied by node_id since its last start/restart."""
        return tuple(self.applied_logs[node_id])

    def applied_commands(self, node_id: NodeId) -> list[bytes]:
        """Return only COMMAND payloads applied by node_id in order."""
        return [e.command for e in self.applied_logs[node_id] if e.kind is EntryKind.COMMAND]

    def inject_rpc(self, src: NodeId, dst: NodeId, message: RpcMessage, delay_ms: int = 0) -> None:
        """Inject an RPC directly into dst's queue (bypasses drop_rate/links).

        Useful for unit-style protocol tests that want to feed a hand-crafted,
        stale, or adversarial RPC straight into a specific node.
        """
        self._schedule(
            self.now_ms + delay_ms,
            dst,
            RpcReceivedEvent(now_ms=self.now_ms + delay_ms, sender=src, message=message),
        )

    # --- Simulation stepping ---

    def step_one(self) -> bool:
        """Execute the single earliest queued event and check all cluster invariants.

        Returns False if the event queue is empty, True otherwise.

        Every single step follows this strict pipeline:
        1. Pop the earliest event and jump virtual time (`now_ms`) to it.
        2. Skip events for crashed nodes or superseded timer generations.
        3. Call `RaftCore.step(raw_event)` to get pure effect objects.
        4. Verify effect-ordering invariants (persist-before-send, apply-before-notify).
        5. Execute each effect against `SimStorage`, timers, state machine, or network.
        6. Run full cluster safety checks (`RaftInvariantMonitor.check_cluster`) so
           any violation is caught immediately at the exact step that caused it.
        """
        if not self._queue:
            return False
        sched, target, raw_event = heapq.heappop(self._queue)
        self.now_ms = sched.deliver_at_ms

        if not self._up[target]:
            return True

        # Ignore cancelled/stale timer events. Because we cannot cheaply delete
        # old timers from the middle of a heapq, each timer reset increments a
        # generation number and we lazily discard outdated timer events here.
        if isinstance(raw_event, ElectionTimeoutEvent) and (
            self._active_election_timer[target] != raw_event.timer_generation
        ):
            return True
        if isinstance(raw_event, HeartbeatTimeoutEvent) and (
            self._active_heartbeat_timer[target] != raw_event.timer_generation
        ):
            return True

        core = self._nodes[target]
        effects = core.step(raw_event)
        # Check ordering guarantees within this single step before applying effects.
        self.monitor.check_step_effects(target, effects)

        for effect in effects:
            match effect:
                case PersistEffect():
                    self._storages[target].apply_persist(effect)
                case InstallSnapshotEffect():
                    # Follower received a snapshot from leader covering entries it lacked.
                    self.installed_snapshots[target].append(effect.snapshot)
                    if target in self.state_machines:
                        self.state_machines[target].restore(
                            effect.snapshot.last_included_index,
                            effect.snapshot.data,
                        )
                case ApplyEntriesEffect():
                    # Record applied entries for State Machine Safety checking first.
                    self.monitor.record_applied(target, effect.entries)
                    self.applied_logs[target].extend(effect.entries)
                    if target in self.state_machines:
                        sm = self.state_machines[target]
                        for entry in effect.entries:
                            if entry.kind is EntryKind.COMMAND:
                                self.applied_results[(target, entry.index)] = sm.apply(
                                    entry.index, entry.command
                                )
                case ProposalCommittedEffect():
                    self.committed_proposals[effect.proposal_id] = (effect.index, effect.term)
                case RejectProposalEffect():
                    self.rejected_proposals[effect.proposal_id] = (
                        effect.reason,
                        effect.leader_id,
                    )
                case ReadBarrierReadyEffect():
                    self.ready_read_barriers[effect.barrier_id] = (
                        effect.index,
                        effect.last_command_index,
                    )
                case RejectReadBarrierEffect():
                    self.rejected_read_barriers[effect.barrier_id] = (
                        effect.reason,
                        effect.leader_id,
                    )
                case ConfigChangeCommittedEffect():
                    self.committed_config_changes[effect.change_id] = (
                        effect.index,
                        effect.term,
                        effect.voters,
                    )
                case RejectConfigChangeEffect():
                    self.rejected_config_changes[effect.change_id] = (
                        effect.reason,
                        effect.leader_id,
                    )
                case ResetElectionTimerEffect():
                    self._active_election_timer[target] = effect.timer_generation
                    fire_at = self.now_ms + effect.delay_ms
                    self._schedule(
                        fire_at,
                        target,
                        ElectionTimeoutEvent(
                            now_ms=fire_at, timer_generation=effect.timer_generation
                        ),
                    )
                case CancelElectionTimerEffect():
                    self._active_election_timer[target] = None
                case ResetHeartbeatTimerEffect():
                    self._active_heartbeat_timer[target] = effect.timer_generation
                    fire_at = self.now_ms + effect.delay_ms
                    self._schedule(
                        fire_at,
                        target,
                        HeartbeatTimeoutEvent(
                            now_ms=fire_at, timer_generation=effect.timer_generation
                        ),
                    )
                case CancelHeartbeatTimerEffect():
                    self._active_heartbeat_timer[target] = None
                case SendRpcEffect():
                    # Track real (non-Pre-Vote) granted votes so the monitor can
                    # catch any node that ever grants two votes in the same term.
                    if (
                        isinstance(effect.message, RequestVoteResponse)
                        and not effect.message.pre_vote
                        and effect.message.vote_granted
                    ):
                        self.monitor.record_vote_granted(
                            target, effect.message.term, effect.peer_id
                        )
                    self._deliver_rpc(target, effect.peer_id, effect.message)
                case _:
                    assert_never(effect)

        # Verify all Figure 3 Raft safety properties after this state transition.
        self._check_invariants()
        return True

    def _deliver_rpc(self, src: NodeId, dst: NodeId, message: RpcMessage) -> None:
        """Simulate unreliable network delivery: partitions, drops, duplicates, and jitter."""
        dropped = (src, dst) in self._dropped_links or (
            self.network_config.drop_rate > 0
            and self._net_rng.random() < self.network_config.drop_rate
        )
        self.sent_messages.append(
            CapturedRpc(sent_at_ms=self.now_ms, src=src, dst=dst, message=message, dropped=dropped)
        )
        if dropped:
            return

        # Duplicated packets get two separate delivery times, exercising Raft's
        # idempotency when an RPC arrives twice or out of order.
        deliveries = (
            2
            if (
                self.network_config.dup_rate > 0
                and self._net_rng.random() < self.network_config.dup_rate
            )
            else 1
        )
        for _ in range(deliveries):
            delay = self._net_rng.randint(
                self.network_config.min_delay_ms, self.network_config.max_delay_ms
            )
            deliver_at = self.now_ms + delay
            self._schedule(
                deliver_at,
                dst,
                RpcReceivedEvent(now_ms=deliver_at, sender=src, message=message),
            )

    def _check_invariants(self) -> None:
        """Take an immutable snapshot of all live nodes and check Figure 3 invariants."""
        snapshots = {
            nid: NodeSnapshot(
                node_id=nid,
                role=core.role,
                current_term=core.current_term,
                voted_for=core.voted_for,
                commit_index=core.commit_index,
                last_applied=core.last_applied,
                log=core.log,
            )
            for nid, core in self._nodes.items()
            if self._up[nid]
        }
        self.monitor.check_cluster(snapshots)

    def run_for_ms(self, duration_ms: int) -> int:
        """Advance virtual time by `duration_ms`, processing all events due up to then.

        Returns the number of discrete events executed. Runs at CPU speed with no
        real-time sleeping.
        """
        target_ms = self.now_ms + duration_ms
        steps = 0
        while self._queue and self._queue[0][0].deliver_at_ms <= target_ms:
            self.step_one()
            steps += 1
        self.now_ms = target_ms
        return steps

    def run_until(self, predicate: Callable[[], bool], max_ms: int = 10_000) -> bool:
        """Step events until `predicate()` becomes True or `max_ms` of virtual time elapses.

        Returns True if the predicate was satisfied before the deadline, False otherwise.
        """
        if predicate():
            return True
        deadline = self.now_ms + max_ms
        while self._queue and self._queue[0][0].deliver_at_ms <= deadline:
            self.step_one()
            if predicate():
                return True
        return False
