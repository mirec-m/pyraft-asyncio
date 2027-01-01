"""In-memory contract fake implementing RaftNodeProtocol for Phase 1 app tests.

Why build a fake Raft stub before real Raft?
--------------------------------------------
This project follows a **test-first / outside-in** architecture: before writing
a full distributed consensus engine, we design the narrow boundary interface
(`RaftNodeProtocol` + `StateMachine`) and build the KV application on top of an
in-memory contract fake (`FakeRaftCluster` + `FakeRaftNode`).

Testing the KV app against this fake gives three major benefits:
1. **Isolation**: We validate command serialization, client retries, leader
   redirects, session deduplication (exactly-once semantics), CAS logic, and
   read-barrier safety checks completely independently of real Raft elections,
   WAL files, or TCP sockets.
2. **Surgical fault injection**: Real distributed failure modes that are rare or
   timing-sensitive -- such as "a write commits on the leader, then leadership
   is lost before the client gets the reply" (`commit_then_fail_next_submit`),
   or "Raft delivers the same command twice at consecutive indices"
   (`enable_duplicate_delivery_once`) -- can be triggered on demand in 1 line.
3. **Speed & determinism**: The whole KV integration suite runs in milliseconds
   with zero sleeps or flakiness.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pyraft_asyncio.interfaces import RaftNodeProtocol, StateMachine
from pyraft_asyncio.types import (
    ApplyResult,
    EntryKind,
    LogEntry,
    LogIndex,
    NodeId,
    NodeStatus,
    NodeStoppedError,
    NotLeaderError,
    RaftError,
    Role,
    Term,
)


class FakeRaftNode(RaftNodeProtocol):
    """Contract fake node delegating log replication to a FakeRaftCluster.

    Implements the same `RaftNodeProtocol` interface as the real `RaftNode` so
    `KVNode` and `KVClient` cannot tell whether they are talking to the fake or
    a real networked Raft cluster.
    """

    def __init__(
        self,
        node_id: NodeId,
        cluster: FakeRaftCluster,
        state_machine: StateMachine,
    ) -> None:
        self.node_id = node_id
        self._cluster = cluster
        self._state_machine = state_machine
        self.running: bool = False
        self.last_applied: LogIndex = 0

    async def start(self) -> None:
        """Mark the node running and replay any committed entries it missed while stopped."""
        self.running = True
        self._cluster.replay_to_node(self)

    async def stop(self) -> None:
        """Simulate stopping this node; future calls raise NodeStoppedError."""
        self.running = False

    async def submit(self, command: bytes, timeout: float | None = None) -> ApplyResult:
        """Forward a client write proposal through the shared fake cluster log."""
        del timeout
        return self._cluster.submit_from(self, command)

    async def read_barrier(self, timeout: float | None = None) -> LogIndex:
        """Confirm leadership and return the commit index needed for a linearizable read."""
        del timeout
        return self._cluster.read_barrier_from(self)

    async def add_server(self, node_id: NodeId, timeout: float | None = None) -> tuple[NodeId, ...]:
        del node_id, timeout
        raise NotImplementedError("FakeRaftNode does not simulate dynamic membership changes")

    async def remove_server(
        self, node_id: NodeId, timeout: float | None = None
    ) -> tuple[NodeId, ...]:
        del node_id, timeout
        raise NotImplementedError("FakeRaftNode does not simulate dynamic membership changes")

    async def compact_log(self, timeout: float | None = None) -> None:
        del timeout
        return None

    def status(self) -> NodeStatus:
        """Return a snapshot of this node's role, term, leader hint, and log indices."""
        role = Role.LEADER if self._cluster.leader_id == self.node_id else Role.FOLLOWER
        last_entry = self._cluster.log[-1]
        return NodeStatus(
            node_id=self.node_id,
            role=role,
            current_term=self._cluster.current_term,
            leader_id=self._cluster.leader_id,
            commit_index=self._cluster.commit_index,
            last_applied=self.last_applied,
            last_log_index=last_entry.index,
            last_log_term=last_entry.term,
        )

    def apply_entry(self, entry: LogEntry) -> bytes:
        """Apply the next sequential log entry to this node's local StateMachine."""
        assert entry.index == self.last_applied + 1
        result = self._state_machine.apply(entry.index, entry.command)
        self.last_applied = entry.index
        return result


class FakeRaftCluster:
    """Single-leader in-memory Raft contract fake with fault injection.

    Maintains a single shared in-memory `log` and `commit_index` across all
    running `FakeRaftNode`s. Instead of running real elections or RPCs, tests
    explicitly pick the leader (`elect_leader`), trigger failovers (`stop_node`,
    `step_down`), and arm one-shot fault hooks to test edge cases in `KVNode`
    and `KVClient`.
    """

    def __init__(self, state_machines: Mapping[NodeId, StateMachine]) -> None:
        if not state_machines:
            raise ValueError("state_machines must be non-empty")
        # Index 0 is the standard Raft sentinel entry so real commands start at index 1.
        self.log: list[LogEntry] = [LogEntry(index=0, term=0, kind=EntryKind.NOOP)]
        self.current_term: Term = 0
        self.leader_id: NodeId | None = None
        self.commit_index: LogIndex = 0
        self.nodes: dict[NodeId, FakeRaftNode] = {
            node_id: FakeRaftNode(node_id=node_id, cluster=self, state_machine=sm)
            for node_id, sm in state_machines.items()
        }
        # One-shot fault-injection triggers consumed by the next matching call.
        self._fail_next_submit: RaftError | None = None
        self._commit_then_fail_next_submit: RaftError | None = None
        self._fail_next_read_barrier: RaftError | None = None
        self._duplicate_next_delivery: bool = False
        self._lag_next_read_barrier: bool = False

    async def start_all(self) -> None:
        """Start every node in the fake cluster."""
        for node in self.nodes.values():
            await node.start()

    async def stop_all(self) -> None:
        """Stop every node and clear the current leader."""
        for node in self.nodes.values():
            await node.stop()
        self.leader_id = None

    def elect_leader(self, node_id: NodeId) -> None:
        """Manually promote `node_id` to leader in a new incremented term."""
        node = self.nodes[node_id]
        if not node.running:
            raise RuntimeError(f"Cannot elect stopped node {node_id!r}")
        self.current_term += 1
        self.leader_id = node_id

    def step_down(self) -> None:
        """Demote the current leader so the cluster temporarily has no leader."""
        self.leader_id = None

    async def stop_node(self, node_id: NodeId) -> None:
        """Stop a single node; clears leadership if that node was the leader."""
        await self.nodes[node_id].stop()
        if self.leader_id == node_id:
            self.leader_id = None

    async def restart_node(self, node_id: NodeId) -> None:
        """Restart a stopped node, replaying all committed entries it missed."""
        await self.nodes[node_id].start()

    def fail_next_submit(self, error: RaftError) -> None:
        """Fail the next submit call on the leader without committing."""
        self._fail_next_submit = error

    def commit_then_fail_next_submit(self, error: RaftError) -> None:
        """Commit and apply the next command on all running nodes, then raise error.

        Simulates the classic distributed-systems ambiguity where the leader
        crashes or loses leadership *after* committing a write but *before* the
        client receives the response, forcing the client to retry and relying on
        session deduplication to avoid applying the mutation twice.
        """
        self._commit_then_fail_next_submit = error

    def fail_next_read_barrier(self, error: RaftError) -> None:
        """Fail the next read_barrier call on the leader."""
        self._fail_next_read_barrier = error

    def enable_duplicate_delivery_once(self) -> None:
        """Deliver the next submitted command twice at consecutive log indices.

        Tests that the KV state machine's client-session deduplication table
        returns the exact cached result without mutating state a second time.
        """
        self._duplicate_next_delivery = True

    def inject_read_barrier_lag_once(self) -> None:
        """Return barrier_index = last_applied + 1 without applying (tests KVNode guard).

        Simulates a buggy Raft layer that violates the read-barrier contract by
        returning before the local state machine has caught up to the barrier.
        """
        self._lag_next_read_barrier = True

    def replay_to_node(self, node: FakeRaftNode) -> None:
        """Bring a lagging or restarted node's StateMachine up to `commit_index`."""
        for entry in self.log[node.last_applied + 1 : self.commit_index + 1]:
            if entry.kind is EntryKind.COMMAND:
                node.apply_entry(entry)
            else:
                node.last_applied = entry.index

    def submit_from(self, node: FakeRaftNode, command: bytes) -> ApplyResult:
        """Validate leadership, apply fault hooks, append to log, and apply to running nodes."""
        if not node.running:
            raise NodeStoppedError(f"Node {node.node_id!r} is stopped")
        if self.leader_id != node.node_id:
            raise NotLeaderError(leader_id=self.leader_id)

        if self._fail_next_submit is not None:
            err = self._fail_next_submit
            self._fail_next_submit = None
            raise err

        deliveries = 2 if self._duplicate_next_delivery else 1
        self._duplicate_next_delivery = False

        last_entry: LogEntry | None = None
        leader_result = b""
        for _ in range(deliveries):
            entry = LogEntry(
                index=self.log[-1].index + 1,
                term=self.current_term,
                kind=EntryKind.COMMAND,
                command=command,
            )
            self.log.append(entry)
            self.commit_index = entry.index
            last_entry = entry
            # Synchronously replicate & apply to every currently running node.
            for peer in self.nodes.values():
                if peer.running:
                    res = peer.apply_entry(entry)
                    if peer.node_id == node.node_id:
                        leader_result = res

        if self._commit_then_fail_next_submit is not None:
            err = self._commit_then_fail_next_submit
            self._commit_then_fail_next_submit = None
            raise err

        assert last_entry is not None
        return ApplyResult(index=last_entry.index, term=last_entry.term, result=leader_result)

    def read_barrier_from(self, node: FakeRaftNode) -> LogIndex:
        """Validate leadership, apply read-barrier fault hooks, and ensure node is caught up."""
        if not node.running:
            raise NodeStoppedError(f"Node {node.node_id!r} is stopped")
        if self.leader_id != node.node_id:
            raise NotLeaderError(leader_id=self.leader_id)

        if self._fail_next_read_barrier is not None:
            err = self._fail_next_read_barrier
            self._fail_next_read_barrier = None
            raise err

        if self._lag_next_read_barrier:
            self._lag_next_read_barrier = False
            return node.last_applied + 1

        self.replay_to_node(node)
        return self.commit_index

    def running_nodes(self) -> Sequence[FakeRaftNode]:
        """Return all nodes that are currently started."""
        return [n for n in self.nodes.values() if n.running]
