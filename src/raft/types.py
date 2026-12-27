"""Core Raft protocol data types, RPC messages, and exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

NodeId = str
Term = int
LogIndex = int


class Role(Enum):
    """Raft server role per Ongaro & Ousterhout Figure 2."""

    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class EntryKind(Enum):
    """Discriminator for Raft log entries."""

    COMMAND = "command"
    NOOP = "noop"
    CONFIG = "config"


@dataclass(frozen=True, slots=True)
class LogEntry:
    """Single 1-indexed Raft log entry (index=0, term=0 reserved for sentinel)."""

    index: LogIndex
    term: Term
    kind: EntryKind
    command: bytes = b""


@dataclass(frozen=True, slots=True)
class HardState:
    """Durable consensus metadata persisted before sending or responding to RPCs."""

    current_term: Term = 0
    voted_for: NodeId | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Compacted state machine snapshot at (last_included_index, last_included_term)."""

    last_included_index: LogIndex
    last_included_term: Term
    data: bytes
    voters: tuple[NodeId, ...] = ()


@dataclass(frozen=True, slots=True)
class PersistedState:
    """Full durable state loaded on node startup/restart."""

    hard_state: HardState
    entries: tuple[LogEntry, ...]
    snapshot: Snapshot | None = None


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Result returned once a submitted command is committed and applied."""

    index: LogIndex
    term: Term
    result: bytes


@dataclass(frozen=True, slots=True)
class NodeStatus:
    """Read-only diagnostic snapshot of a Raft node's state."""

    node_id: NodeId
    role: Role
    current_term: Term
    leader_id: NodeId | None
    commit_index: LogIndex
    last_applied: LogIndex
    last_log_index: LogIndex
    last_log_term: Term
    snapshot_index: LogIndex = 0
    snapshot_term: Term = 0
    voters: tuple[NodeId, ...] = ()


@dataclass(frozen=True, slots=True)
class RequestVoteRequest:
    """RequestVote RPC arguments (Figure 2 + §9.6 Pre-Vote flag)."""

    term: Term
    candidate_id: NodeId
    last_log_index: LogIndex
    last_log_term: Term
    pre_vote: bool = False


@dataclass(frozen=True, slots=True)
class RequestVoteResponse:
    """RequestVote RPC reply (Figure 2 + §9.6 Pre-Vote flag)."""

    term: Term
    vote_granted: bool
    pre_vote: bool = False


@dataclass(frozen=True, slots=True)
class AppendEntriesRequest:
    """AppendEntries RPC arguments (Figure 2 + ReadIndex heartbeat_ctx).

    ``heartbeat_ctx`` is ``0`` for normal replication/heartbeats or a positive ReadIndex
    round ID (> 0) echoed back by followers to confirm leadership.
    """

    term: Term
    leader_id: NodeId
    prev_log_index: LogIndex
    prev_log_term: Term
    entries: tuple[LogEntry, ...]
    leader_commit: LogIndex
    heartbeat_ctx: int = 0


@dataclass(frozen=True, slots=True)
class AppendEntriesResponse:
    """AppendEntries RPC reply (Figure 2 + fast backtrack hints + ReadIndex ctx)."""

    term: Term
    success: bool
    match_index: LogIndex = 0
    conflict_term: Term | None = None
    conflict_index: LogIndex | None = None
    heartbeat_ctx: int = 0


@dataclass(frozen=True, slots=True)
class InstallSnapshotRequest:
    """InstallSnapshot RPC arguments (Raft Paper Figure 13)."""

    term: Term
    leader_id: NodeId
    last_included_index: LogIndex
    last_included_term: Term
    offset: int
    data: bytes
    done: bool = True
    voters: tuple[NodeId, ...] = ()


@dataclass(frozen=True, slots=True)
class InstallSnapshotResponse:
    """InstallSnapshot RPC reply (Figure 13 + installed index and chunk-offset hints).

    Semantics:
      - ``last_included_index > 0``: Full snapshot installed (or already covered by commit_index).
      - ``last_included_index == 0`` and ``next_offset is not None``: Non-final chunk accepted;
        send next chunk starting at byte ``next_offset``.
      - ``last_included_index == 0`` and ``next_offset is None``: Chunk rejected (stale term,
        out-of-order offset, or oversized); leader resets transfer to offset 0 on retry.
    """

    term: Term
    last_included_index: LogIndex = 0
    next_offset: int | None = None


RpcMessage = (
    RequestVoteRequest
    | RequestVoteResponse
    | AppendEntriesRequest
    | AppendEntriesResponse
    | InstallSnapshotRequest
    | InstallSnapshotResponse
)


class RaftError(Exception):
    """Base class for all Raft node errors."""


class NotLeaderError(RaftError):
    """Raised when a client contacts a non-leader node (entry was NOT appended)."""

    def __init__(self, leader_id: NodeId | None = None, message: str | None = None) -> None:
        self.leader_id = leader_id
        detail = message or (
            f"Node is not leader; known leader is {leader_id!r}"
            if leader_id is not None
            else "Node is not leader; leader unknown"
        )
        super().__init__(detail)


class LeadershipLostError(RaftError):
    """Raised when leadership is lost mid-proposal (outcome is AMBIGUOUS)."""

    def __init__(self, leader_id: NodeId | None = None, message: str | None = None) -> None:
        self.leader_id = leader_id
        detail = message or (
            f"Leadership lost during proposal; new leader hint is {leader_id!r}"
            if leader_id is not None
            else "Leadership lost during proposal; outcome ambiguous"
        )
        super().__init__(detail)


class ProposalTimeoutError(RaftError):
    """Raised when a proposal, read barrier, or config change times out (outcome is AMBIGUOUS)."""

    def __init__(
        self,
        message: str | None = None,
        *,
        operation: str | None = None,
        timeout: float | None = None,
        node_id: NodeId | None = None,
    ) -> None:
        self.operation = operation
        self.timeout = timeout
        self.node_id = node_id
        if message is None:
            parts = [operation or "Operation", "timed out"]
            if timeout is not None:
                parts.append(f"after {timeout:.3f}s")
            if node_id is not None:
                parts.append(f"on node {node_id!r}")
            message = " ".join(parts)
        super().__init__(message)


class NodeStoppedError(RaftError):
    """Raised when an operation is attempted on or interrupted by a stopped node."""


class StorageClosedError(RaftError, RuntimeError):
    """Raised when load() or persist() is called on a closed Storage backend."""


class ConfigChangeError(RaftError):
    """Raised when a dynamic membership change is rejected by Raft safety rules.

    Retryable reasons: ``"no_current_term_commit"``, ``"config_change_in_progress"``.
    Permanent reasons: ``"already_member"``, ``"not_member"``, ``"cannot_remove_last_member"``.
    """

    def __init__(
        self,
        reason: str,
        message: str | None = None,
        *,
        node_id: NodeId | None = None,
        leader_id: NodeId | None = None,
    ) -> None:
        self.reason = reason
        self.node_id = node_id
        self.leader_id = leader_id
        if message is None:
            suffix = f" for target {node_id!r}" if node_id is not None else ""
            message = f"Config change rejected ({reason}){suffix}"
        super().__init__(message)
