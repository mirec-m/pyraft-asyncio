"""Core Raft protocol data types, RPC messages, and exceptions.

This module defines the vocabulary shared across the entire library:
  - **Consensus state**: ``Role``, ``LogEntry`` (``COMMAND``, ``NOOP``, ``CONFIG``),
    ``HardState`` (durable term/vote metadata), and ``Snapshot``.
  - **Peer RPCs**: the three request/response pairs from the Raft paper — ``RequestVote``
    (elections), ``AppendEntries`` (log replication & heartbeats), and ``InstallSnapshot``
    (bringing far-behind followers up to date).
  - **Client-facing errors**: ``NotLeaderError`` (safe to redirect), ``LeadershipLostError``
    and ``ProposalTimeoutError`` (ambiguous outcome), ``ConfigChangeError``, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

NodeId = str  # Unique non-empty string identifying a node in the cluster (e.g. "node-1").
Term = int  # Monotonically increasing election epoch (Raft's logical clock; starts at 0).
LogIndex = int  # 1-based position in the replicated log (0 is the empty-log sentinel).


class Role(Enum):
    """Raft server role per Ongaro & Ousterhout Figure 2.

    - ``FOLLOWER``: Passive default role; responds to leader heartbeats and vote requests.
    - ``CANDIDATE``: Transitional role seeking votes from a majority to become leader.
    - ``LEADER``: Handles all client writes/reads and replicates log entries to followers.
    """

    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class EntryKind(Enum):
    """Discriminator for the three kinds of entries stored in a Raft log.

    - ``COMMAND``: Opaque application bytes submitted by a client and delivered to
      ``StateMachine.apply()`` once committed.
    - ``NOOP``: Empty Raft-internal entry appended by a newly elected leader (so it can commit
      older-term entries immediately per §8) or used as a fallback for linearizable reads.
      Never passed to ``StateMachine.apply()``.
    - ``CONFIG``: Cluster membership entry whose ``command`` bytes hold the canonical sorted
      voter list (see ``encode_voters`` / ``decode_voters``). Takes effect immediately when
      appended to the log (Ongaro Dissertation §4.1).
    """

    COMMAND = "command"
    NOOP = "noop"
    CONFIG = "config"


@dataclass(frozen=True, slots=True)
class LogEntry:
    """Single 1-indexed Raft log entry (index=0, term=0 is reserved as the empty sentinel).

    Every entry records both its ``index`` (position) and the ``term`` of the leader that
    created it. Two entries on different servers with the same ``(index, term)`` are guaranteed
    by Raft's Log Matching Property to hold the exact same command and identical prior logs.
    """

    index: LogIndex
    term: Term
    kind: EntryKind
    command: bytes = b""


@dataclass(frozen=True, slots=True)
class HardState:
    """Durable consensus metadata persisted to disk BEFORE sending or answering any RPC.

    "HardState" is standard Raft terminology for the two small fields that must survive a
    crash/reboot to preserve consensus safety:
      - ``current_term``: Highest election term this node has ever seen. Never decreases.
      - ``voted_for``: The ``NodeId`` this node voted for in ``current_term`` (or ``None``).

    If ``HardState`` were lost on a crash, a node could reboot and cast a second vote for a
    different candidate in the same term, allowing two leaders to be elected simultaneously.
    """

    current_term: Term = 0
    voted_for: NodeId | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Point-in-time compacted state of the application ``StateMachine`` and cluster voters.

    A snapshot replaces all log entries ``1..last_included_index`` with a single serialized
    blob ``data``. Keeping ``(last_included_index, last_included_term)`` lets the leader still
    verify log continuity for entry ``last_included_index + 1``, and storing ``voters`` ensures
    cluster membership survives even after older ``CONFIG`` entries are compacted away.
    """

    last_included_index: LogIndex
    last_included_term: Term
    data: bytes
    voters: tuple[NodeId, ...] = ()


@dataclass(frozen=True, slots=True)
class PersistedState:
    """Complete durable state loaded from ``Storage.load()`` on node startup/restart."""

    hard_state: HardState
    entries: tuple[LogEntry, ...]
    snapshot: Snapshot | None = None


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """Result returned to a client once its submitted command is committed and applied."""

    index: LogIndex
    term: Term
    result: bytes


@dataclass(frozen=True, slots=True)
class NodeStatus:
    """Read-only diagnostic snapshot of a Raft node's current consensus and log state."""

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
    """RequestVote RPC sent by candidates (or pre-candidates) to gather election votes.

    Voters only grant a vote if the candidate's log (``last_log_term``, ``last_log_index``) is
    at least as up-to-date as their own, guaranteeing any elected leader holds every previously
    committed entry. When ``pre_vote=True`` (Dissertation §9.6), voters do not bump their
    ``current_term`` or persist a vote — it is a dry-run check to prevent partitioned nodes
    from disrupting a healthy leader.
    """

    term: Term
    candidate_id: NodeId
    last_log_index: LogIndex
    last_log_term: Term
    pre_vote: bool = False


@dataclass(frozen=True, slots=True)
class RequestVoteResponse:
    """Reply to ``RequestVoteRequest`` indicating whether the peer granted its vote."""

    term: Term
    vote_granted: bool
    pre_vote: bool = False


@dataclass(frozen=True, slots=True)
class AppendEntriesRequest:
    """AppendEntries RPC sent by the leader for both log replication and periodic heartbeats.

    - ``prev_log_index`` / ``prev_log_term``: The entry immediately preceding ``entries``. The
      follower rejects the RPC unless its own log matches at this point (consistency check).
    - ``entries``: New entries to append (empty ``()`` for a pure heartbeat).
    - ``leader_commit``: Leader's current ``commit_index`` so followers know what is safe to
      apply to their local ``StateMachine``.
    - ``heartbeat_ctx``: ``0`` for normal replication/heartbeats, or a positive ReadIndex round
      ID (> 0) echoed back by followers to prove the leader still commands a majority.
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
    """Reply to ``AppendEntriesRequest`` with fast-backtrack conflict hints and ReadIndex ctx.

    - When ``success=True``, ``match_index`` tells the leader the highest log index now safely
      replicated on this follower.
    - When ``success=False`` due to a log mismatch, ``conflict_term`` and ``conflict_index``
      (Paper §5.3 optimization) let the leader skip back an entire conflicting term in one
      round-trip instead of stepping backward one index at a time.
    """

    term: Term
    success: bool
    match_index: LogIndex = 0
    conflict_term: Term | None = None
    conflict_index: LogIndex | None = None
    heartbeat_ctx: int = 0


@dataclass(frozen=True, slots=True)
class InstallSnapshotRequest:
    """InstallSnapshot RPC sent by the leader when a follower lags behind compacted history.

    If the leader has already compacted away the log entries a slow or newly joined follower
    needs, the leader streams its latest snapshot in byte-offset chunks (``offset``, ``data``,
    ``done=True`` on the final chunk). ``voters`` carries the cluster membership at
    ``last_included_index``.
    """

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
    """Base class for all Raft node and storage errors."""


class NotLeaderError(RaftError):
    """Raised when a client contacts a non-leader node (entry was definitively NOT appended).

    Because the request was rejected before touching the log, the caller can safely redirect
    to ``leader_id`` (if known) and retry without risk of duplicate execution.
    """

    def __init__(self, leader_id: NodeId | None = None, message: str | None = None) -> None:
        self.leader_id = leader_id
        detail = message or (
            f"Node is not leader; known leader is {leader_id!r}"
            if leader_id is not None
            else "Node is not leader; leader unknown"
        )
        super().__init__(detail)


class LeadershipLostError(RaftError):
    """Raised when leadership is lost mid-proposal (outcome is AMBIGUOUS).

    Why this is ambiguous: the former leader already appended the command to its log and may
    have replicated it to a majority of peers before stepping down or losing connectivity. A
    newly elected leader may therefore still commit and apply the command even though this
    call raised ``LeadershipLostError``.

    Callers MUST NOT blindly retry non-idempotent operations (e.g., "debit $50"). Instead,
    either include a unique client idempotency key that your ``StateMachine`` deduplicates, or
    read the cluster state via ``read_barrier()`` first to check whether the write landed.
    """

    def __init__(self, leader_id: NodeId | None = None, message: str | None = None) -> None:
        self.leader_id = leader_id
        detail = message or (
            f"Leadership lost during proposal; new leader hint is {leader_id!r}"
            if leader_id is not None
            else "Leadership lost during proposal; outcome ambiguous"
        )
        super().__init__(detail)


class ProposalTimeoutError(RaftError):
    """Raised when a proposal, read barrier, or config change times out (outcome is AMBIGUOUS).

    Like ``LeadershipLostError``, a timed-out write may already be in flight and commit right
    after the caller's deadline expires. Retry only with an idempotency key or after checking
    cluster state.
    """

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
    """Raised when an operation is attempted on or interrupted by a stopped ``RaftNode``."""


class StorageClosedError(RaftError, RuntimeError):
    """Raised when ``load()`` or ``persist()`` is called on an already-closed ``Storage``."""


class ConfigChangeError(RaftError):
    """Raised when a dynamic membership change is rejected by Raft safety rules.

    Retryable reasons (transient cluster state — back off and retry):
      - ``"no_current_term_commit"``: new leader has not yet committed a current-term entry.
      - ``"config_change_in_progress"``: another membership change is still uncommitted.

    Permanent reasons (invalid requested transition):
      - ``"already_member"``: target node is already in the voting configuration.
      - ``"not_member"``: target node is not in the voting configuration.
      - ``"cannot_remove_last_member"``: removing the sole remaining voter would brick the cluster.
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
