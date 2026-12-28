"""Configuration, input events, output effects, and voter-list codecs for RaftCore."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from raft.types import (
    HardState,
    LogEntry,
    LogIndex,
    NodeId,
    RpcMessage,
    Snapshot,
    Term,
)


@dataclass(frozen=True, slots=True)
class RaftConfig:
    """Timing, throughput, and safety options for a Raft node.

    All duration fields are in **integer milliseconds** (``*_ms``). Note that async request
    timeouts on ``RaftNode`` (``submit``, ``read_barrier``, ``add_server``, ``remove_server``,
    ``compact_log``) are in **seconds** (``float | None``).

    Attributes:
        election_timeout_min_ms: Lower bound of the randomized election timeout (ms). Must be
            strictly greater than ``heartbeat_interval_ms``.
        election_timeout_max_ms: Upper bound of the randomized election timeout (ms). Must be
            ``>= election_timeout_min_ms``. Also used as the Check-Quorum liveness window.
        heartbeat_interval_ms: Leader heartbeat period (ms). Must be ``> 0``.
        pre_vote: Enable Dissertation §9.6 Pre-Vote to prevent partitioned nodes from bumping
            cluster terms.
        append_noop_on_election: Append an empty current-term ``NOOP`` entry upon election (§8).
            Strongly recommended when ``use_read_index=True`` or using membership changes;
            disabling it stalls ``read_barrier()`` and rejects config changes with
            ``no_current_term_commit`` until a client write commits.
        snapshot_threshold_entries: Trigger automatic log compaction in ``RaftNode`` once at
            least this many new entries have been applied since the previous snapshot. ``None``
            (default) disables automatic compaction — call ``compact_log()`` periodically or
            set a positive threshold in long-running clusters to bound memory and WAL growth.
        use_read_index: Serve ``read_barrier()`` via zero-log ReadIndex heartbeats (§6.4)
            instead of appending a ``NOOP`` log entry per read.
        check_quorum: Enable Dissertation §9.6 Check-Quorum so partitioned leaders step down
            automatically after ``election_timeout_max_ms`` without quorum contact.
        pipeline: Optimistically advance ``next_index`` for followers in replicate mode so
            consecutive writes overlap in flight up to ``max_inflight_msgs``.
        max_inflight_msgs: Maximum unacknowledged pipelined ``AppendEntries`` RPCs per peer.
        max_batch_size: Maximum client proposals coalesced into one WAL fsync / RPC batch in
            ``RaftNode``.
        max_entries_per_rpc: Maximum log entries included in a single ``AppendEntries`` RPC.
        max_bytes_per_rpc: Soft byte cap for command payloads in a single ``AppendEntries`` RPC
            (at least one entry is always sent so oversized single commands never stall).
        max_snapshot_bytes: Maximum total bytes accepted by follower-side ``InstallSnapshot``
            reassembly before rejecting the transfer.
        snapshot_chunk_bytes: Chunk size (bytes) used by leaders when streaming
            ``InstallSnapshot`` RPCs to lagging followers.
        max_pending_read_index: Maximum concurrent unresolved ReadIndex barriers queued on a
            leader before rejecting excess requests.
    """

    election_timeout_min_ms: int = 150
    election_timeout_max_ms: int = 300
    heartbeat_interval_ms: int = 50
    pre_vote: bool = True
    append_noop_on_election: bool = True
    snapshot_threshold_entries: int | None = None
    use_read_index: bool = True
    check_quorum: bool = True
    pipeline: bool = True
    max_inflight_msgs: int = 64
    max_batch_size: int = 64
    max_entries_per_rpc: int = 1024
    max_bytes_per_rpc: int = 4 * 1024 * 1024
    max_snapshot_bytes: int = 64 * 1024 * 1024
    snapshot_chunk_bytes: int = 1024 * 1024
    max_pending_read_index: int = 10_000

    def __post_init__(self) -> None:
        if self.heartbeat_interval_ms <= 0:
            raise ValueError("heartbeat_interval_ms must be > 0")
        if self.election_timeout_min_ms <= self.heartbeat_interval_ms:
            raise ValueError("election_timeout_min_ms must be > heartbeat_interval_ms")
        if self.election_timeout_max_ms < self.election_timeout_min_ms:
            raise ValueError("election_timeout_max_ms must be >= election_timeout_min_ms")
        if self.snapshot_threshold_entries is not None and self.snapshot_threshold_entries <= 0:
            raise ValueError("snapshot_threshold_entries must be > 0")
        if self.max_inflight_msgs <= 0:
            raise ValueError("max_inflight_msgs must be > 0")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be > 0")
        if self.max_entries_per_rpc <= 0:
            raise ValueError("max_entries_per_rpc must be > 0")
        if self.max_bytes_per_rpc <= 0:
            raise ValueError("max_bytes_per_rpc must be > 0")
        if self.max_snapshot_bytes <= 0:
            raise ValueError("max_snapshot_bytes must be > 0")
        if self.snapshot_chunk_bytes <= 0:
            raise ValueError("snapshot_chunk_bytes must be > 0")
        if self.max_pending_read_index <= 0:
            raise ValueError("max_pending_read_index must be > 0")


# --- Input Events ---


@dataclass(frozen=True, slots=True)
class StartEvent:
    """Node startup / post-restart initialization."""

    now_ms: int


@dataclass(frozen=True, slots=True)
class ElectionTimeoutEvent:
    """Election timer expiration tagged with timer_generation to ignore stale firings."""

    now_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class HeartbeatTimeoutEvent:
    """Leader heartbeat timer expiration tagged with timer_generation to ignore stale firings."""

    now_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class RpcReceivedEvent:
    """Incoming peer RPC message."""

    now_ms: int
    sender: NodeId
    message: RpcMessage


@dataclass(frozen=True, slots=True)
class ClientProposalEvent:
    """Client command submission to replicate through the Raft log."""

    now_ms: int
    proposal_id: int
    command: bytes


@dataclass(frozen=True, slots=True)
class ClientProposalBatchEvent:
    """Batch of client commands persisted and replicated together (group commit)."""

    now_ms: int
    proposals: tuple[tuple[int, bytes], ...]


@dataclass(frozen=True, slots=True)
class ReadBarrierEvent:
    """Linearizable read barrier request (Dissertation §6.4 ReadIndex or NOOP fallback)."""

    now_ms: int
    barrier_id: int


@dataclass(frozen=True, slots=True)
class TakeSnapshotEvent:
    """Compact committed log entries up through last_included_index into a snapshot (§7)."""

    now_ms: int
    last_included_index: LogIndex
    data: bytes


@dataclass(frozen=True, slots=True)
class ConfigChangeEvent:
    """Single-server membership change request (Ongaro Dissertation §4.1)."""

    now_ms: int
    change_id: int
    action: Literal["add", "remove"]
    target_node_id: NodeId


RaftEvent = (
    StartEvent
    | ElectionTimeoutEvent
    | HeartbeatTimeoutEvent
    | RpcReceivedEvent
    | ClientProposalEvent
    | ClientProposalBatchEvent
    | ReadBarrierEvent
    | TakeSnapshotEvent
    | ConfigChangeEvent
)


# --- Output Effects ---


@dataclass(frozen=True, slots=True)
class PersistEffect:
    """Atomic persistence update; MUST complete before any subsequent SendRpcEffect."""

    hard_state: HardState | None = None
    truncate_from: LogIndex | None = None
    entries: tuple[LogEntry, ...] = ()
    snapshot: Snapshot | None = None


@dataclass(frozen=True, slots=True)
class SendRpcEffect:
    """Fire-and-forget peer RPC message."""

    peer_id: NodeId
    message: RpcMessage


@dataclass(frozen=True, slots=True)
class ResetElectionTimerEffect:
    """Arm (or replace) the node's election timer."""

    delay_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class CancelElectionTimerEffect:
    """Cancel the node's active election timer."""


@dataclass(frozen=True, slots=True)
class ResetHeartbeatTimerEffect:
    """Arm (or replace) the leader's heartbeat timer."""

    delay_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class CancelHeartbeatTimerEffect:
    """Cancel the leader's active heartbeat timer."""


@dataclass(frozen=True, slots=True)
class ApplyEntriesEffect:
    """Deliver newly committed entries to the state machine in index order."""

    entries: tuple[LogEntry, ...]


@dataclass(frozen=True, slots=True)
class ProposalCommittedEffect:
    """Notify runtime that a submitted client proposal has been committed."""

    proposal_id: int
    index: LogIndex
    term: Term


@dataclass(frozen=True, slots=True)
class RejectProposalEffect:
    """Notify runtime that a client proposal was rejected or lost leadership."""

    proposal_id: int
    reason: Literal["not_leader", "leadership_lost"]
    leader_id: NodeId | None = None


@dataclass(frozen=True, slots=True)
class ReadBarrierReadyEffect:
    """Notify runtime that a read barrier is satisfied and all prior commands have applied."""

    barrier_id: int
    index: LogIndex
    last_command_index: LogIndex


@dataclass(frozen=True, slots=True)
class RejectReadBarrierEffect:
    """Notify runtime that a read barrier was rejected or lost leadership."""

    barrier_id: int
    reason: Literal["not_leader", "leadership_lost"]
    leader_id: NodeId | None = None


@dataclass(frozen=True, slots=True)
class InstallSnapshotEffect:
    """Instruct runtime to restore application StateMachine from snapshot."""

    snapshot: Snapshot


@dataclass(frozen=True, slots=True)
class ConfigChangeCommittedEffect:
    """Notify runtime that a single-server membership change has committed."""

    change_id: int
    index: LogIndex
    term: Term
    voters: tuple[NodeId, ...]


ConfigRejectReason = Literal[
    "not_leader",
    "leadership_lost",
    "no_current_term_commit",
    "config_change_in_progress",
    "already_member",
    "not_member",
    "cannot_remove_last_member",
]


@dataclass(frozen=True, slots=True)
class RejectConfigChangeEffect:
    """Notify runtime that a membership change was rejected."""

    change_id: int
    reason: ConfigRejectReason
    leader_id: NodeId | None = None


RaftEffect = (
    PersistEffect
    | SendRpcEffect
    | ResetElectionTimerEffect
    | CancelElectionTimerEffect
    | ResetHeartbeatTimerEffect
    | CancelHeartbeatTimerEffect
    | ApplyEntriesEffect
    | ProposalCommittedEffect
    | RejectProposalEffect
    | ReadBarrierReadyEffect
    | RejectReadBarrierEffect
    | InstallSnapshotEffect
    | ConfigChangeCommittedEffect
    | RejectConfigChangeEffect
)


def encode_voters(voters: Sequence[NodeId]) -> bytes:
    """Encode sorted unique voting member IDs for ``EntryKind.CONFIG`` log entries."""
    return json.dumps(sorted(set(voters)), separators=(",", ":")).encode("utf-8")


def decode_voters(data: bytes) -> tuple[NodeId, ...]:
    """Decode voting member IDs from an ``EntryKind.CONFIG`` log entry."""
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid CONFIG entry payload") from exc
    if not isinstance(raw, list) or not all(isinstance(v, str) and v for v in raw):
        raise ValueError("Invalid CONFIG entry payload")
    return tuple(sorted(set(raw)))


__all__ = [
    "ApplyEntriesEffect",
    "CancelElectionTimerEffect",
    "CancelHeartbeatTimerEffect",
    "ClientProposalBatchEvent",
    "ClientProposalEvent",
    "ConfigChangeCommittedEffect",
    "ConfigChangeEvent",
    "ConfigRejectReason",
    "ElectionTimeoutEvent",
    "HeartbeatTimeoutEvent",
    "InstallSnapshotEffect",
    "PersistEffect",
    "ProposalCommittedEffect",
    "RaftConfig",
    "RaftEffect",
    "RaftEvent",
    "ReadBarrierEvent",
    "ReadBarrierReadyEffect",
    "RejectConfigChangeEffect",
    "RejectProposalEffect",
    "RejectReadBarrierEffect",
    "ResetElectionTimerEffect",
    "ResetHeartbeatTimerEffect",
    "RpcReceivedEvent",
    "SendRpcEffect",
    "StartEvent",
    "TakeSnapshotEvent",
    "decode_voters",
    "encode_voters",
]
