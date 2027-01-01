"""Configuration, input events, output effects, and voter-list codecs for RaftCore.

Why this module splits the world into ``Event`` inputs and ``Effect`` outputs (Sans-I/O):
    ``RaftCore`` is a pure, deterministic state machine: it never touches sockets, disk files,
    or wall-clock timers directly. Instead, the async runtime (``RaftNode``) wraps everything
    that happens in the outside world — timer expirations, incoming peer RPCs, client write
    requests — into immutable ``RaftEvent`` objects and passes them to ``RaftCore.step(event)``.

    ``RaftCore`` updates its in-memory consensus state and returns a list of immutable
    ``RaftEffect`` instructions describing what the runtime must do next (persist state to the
    WAL, send an RPC to a peer, reset a timer, or apply committed commands to the application).
    This "sans-I/O" split makes the consensus algorithm easy to reason about and lets tests drive
    entire clusters deterministically with simulated clocks and faulty networks.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pyraft_asyncio.types import (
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
        election_timeout_min_ms: Lower bound (ms) of the randomized election timeout. When a
            follower hears nothing from a leader for this long, it assumes the leader crashed
            and starts an election. Must be strictly greater than ``heartbeat_interval_ms``
            (typically 3x-10x larger) so normal network jitter does not cause false failovers.
        election_timeout_max_ms: Upper bound (ms) of the randomized election timeout. Picking a
            random value in ``[min, max]`` spreads out candidates so two followers rarely start
            elections at the exact same instant and split the vote. Must be
            ``>= election_timeout_min_ms``. Also acts as the Check-Quorum liveness window.
        heartbeat_interval_ms: How often (ms) the leader broadcasts empty ``AppendEntries``
            heartbeats to keep followers from timing out and starting elections. Must be ``> 0``.
            Lower values detect leader crashes faster but use more network and CPU overhead.
        pre_vote: Enable Dissertation §9.6 Pre-Vote. Without Pre-Vote, a node cut off by a
            network partition keeps incrementing its term while failing to win elections; when
            it reconnects, its higher term forces the healthy leader to step down unnecessarily.
            Pre-Vote runs a dry-run vote check without bumping the term first.
        append_noop_on_election: Append an empty current-term ``NOOP`` entry immediately upon
            winning an election (§8). Raft forbids a new leader from committing log entries from
            earlier terms by counting replicas alone (Paper Figure 8); committing a fresh-term
            ``NOOP`` indirectly commits all prior replicated entries right away. Strongly
            recommended when ``use_read_index=True`` or using membership changes; disabling it
            stalls ``read_barrier()`` and rejects config changes with ``no_current_term_commit``
            until a client write commits.
        snapshot_threshold_entries: Trigger automatic log compaction in ``RaftNode`` once at
            least this many new entries have been applied since the previous snapshot. Without
            compaction, the Raft log and WAL grow without bound. ``None`` (default) disables
            automatic compaction — call ``compact_log()`` periodically or set a positive
            threshold in long-running clusters to bound memory and disk usage.
        use_read_index: Serve linearizable ``read_barrier()`` calls via zero-log ReadIndex
            heartbeats (§6.4) instead of appending a ``NOOP`` log entry per read. ReadIndex
            avoids disk writes (WAL ``fsync``) on reads by confirming with a quorum of peers via
            heartbeats that this node is still the legitimate leader.
        check_quorum: Enable Dissertation §9.6 Check-Quorum. A leader that cannot hear back
            from a majority of voters within ``election_timeout_max_ms`` concludes it has been
            partitioned away and steps down to follower automatically instead of hanging client
            requests indefinitely.
        pipeline: Optimistically advance ``next_index`` for followers in replicate mode so
            consecutive writes overlap in flight (up to ``max_inflight_msgs``) rather than
            waiting for one network round-trip per batch. Greatly improves throughput on
            higher-latency networks; if a packet drops or conflicts, Raft rolls back safely.
        max_inflight_msgs: Maximum unacknowledged pipelined ``AppendEntries`` RPCs allowed per
            peer at once when ``pipeline=True``. Bounds in-flight memory and the amount of work
            to rewind if a peer disconnects or drops packets.
        max_batch_size: Maximum number of concurrent client proposals coalesced into a single
            WAL ``fsync`` and ``AppendEntries`` RPC batch in ``RaftNode`` (group commit). Since
            ``fsync`` takes milliseconds, batching many concurrent writes into one flush
            dramatically multiplies write throughput.
        max_entries_per_rpc: Maximum log entries packed into a single ``AppendEntries`` RPC.
            Keeps catch-up bursts bounded so one lagging follower does not starve heartbeats.
        max_bytes_per_rpc: Soft byte cap for command payloads in a single ``AppendEntries`` RPC
            (at least one entry is always sent so an oversized single command never stalls).
        max_snapshot_bytes: Safety cap (bytes) on total snapshot size accepted during
            follower-side ``InstallSnapshot`` reassembly before rejecting the transfer. Protects
            followers from running out of RAM on a corrupted or oversized snapshot stream.
        snapshot_chunk_bytes: Payload size (bytes) of each ``InstallSnapshot`` chunk streamed by
            a leader to a lagging follower. Larger chunks mean fewer RPC round-trips over TCP;
            over lossy UDP, smaller chunks (e.g., 8-32 KiB) avoid losing hundreds of fragments
            when a single datagram drops.
        max_pending_read_index: Maximum concurrent unresolved ReadIndex barriers queued on a
            leader before rejecting excess requests (protects memory under heavy read bursts).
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


# --- Input Events (fed into RaftCore.step() by the runtime) ---


@dataclass(frozen=True, slots=True)
class StartEvent:
    """Node startup / post-restart initialization event.

    Triggers ``RaftCore`` to arm its initial randomized election timer (or immediately win an
    election in a single-node cluster).
    """

    now_ms: int


@dataclass(frozen=True, slots=True)
class ElectionTimeoutEvent:
    """Election timer expiration event.

    Tagged with ``timer_generation`` so ``RaftCore`` can safely ignore stale timeout callbacks
    that were already queued on the event loop right before a heartbeat reset the timer.
    """

    now_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class HeartbeatTimeoutEvent:
    """Leader heartbeat timer expiration event.

    Tagged with ``timer_generation`` to ignore stale firings from an earlier leadership term.
    Prompts the leader to broadcast heartbeats / pending log entries and check quorum liveness.
    """

    now_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class RpcReceivedEvent:
    """Incoming peer RPC message delivered from the network transport."""

    now_ms: int
    sender: NodeId
    message: RpcMessage


@dataclass(frozen=True, slots=True)
class ClientProposalEvent:
    """Single client command submission to append and replicate through the Raft log."""

    now_ms: int
    proposal_id: int
    command: bytes


@dataclass(frozen=True, slots=True)
class ClientProposalBatchEvent:
    """Batch of client commands persisted and replicated together (group commit).

    Amortizes the cost of one WAL ``fsync`` and one ``AppendEntries`` round-trip across
    multiple concurrent client writes.
    """

    now_ms: int
    proposals: tuple[tuple[int, bytes], ...]


@dataclass(frozen=True, slots=True)
class ReadBarrierEvent:
    """Linearizable read barrier request (Dissertation §6.4 ReadIndex or NOOP fallback).

    Ensures a client reading local state on the leader never observes stale data from a
    deposed leader or from committed log entries that have not yet been applied.
    """

    now_ms: int
    barrier_id: int


@dataclass(frozen=True, slots=True)
class TakeSnapshotEvent:
    """Compact committed log entries up through ``last_included_index`` into a snapshot (§7).

    Replaces the prefix ``[1..last_included_index]`` in memory and on disk with ``data``
    produced by ``StateMachine.snapshot()`` so the log does not grow forever.
    """

    now_ms: int
    last_included_index: LogIndex
    data: bytes


@dataclass(frozen=True, slots=True)
class ConfigChangeEvent:
    """Single-server membership change request (Ongaro Dissertation §4.1).

    Adds or removes one voting node at a time; Raft allows at most one uncommitted config
    change in flight so two disjoint majorities can never form during a transition.
    """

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


# --- Output Effects (returned by RaftCore.step() for the runtime to execute) ---


@dataclass(frozen=True, slots=True)
class PersistEffect:
    """Atomic durable storage update; MUST complete before any subsequent ``SendRpcEffect``.

    Raft safety (Paper Figure 2) forbids sending an RPC that advertises a new term, a granted
    vote, or appended log entries until those changes are safely flushed (``fsync``ed) to disk.
    Otherwise, a crash and restart could make the node vote twice in one term or lose entries
    it promised to peers.
    """

    hard_state: HardState | None = None
    truncate_from: LogIndex | None = None
    entries: tuple[LogEntry, ...] = ()
    snapshot: Snapshot | None = None


@dataclass(frozen=True, slots=True)
class SendRpcEffect:
    """Fire-and-forget peer RPC message to hand off to ``Transport.send()``."""

    peer_id: NodeId
    message: RpcMessage


@dataclass(frozen=True, slots=True)
class ResetElectionTimerEffect:
    """Arm (or replace) the node's election timer with ``delay_ms`` and ``timer_generation``."""

    delay_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class CancelElectionTimerEffect:
    """Cancel the node's active election timer (e.g., after becoming leader)."""


@dataclass(frozen=True, slots=True)
class ResetHeartbeatTimerEffect:
    """Arm (or replace) the leader's periodic heartbeat timer."""

    delay_ms: int
    timer_generation: int


@dataclass(frozen=True, slots=True)
class CancelHeartbeatTimerEffect:
    """Cancel the leader's active heartbeat timer (e.g., after stepping down to follower)."""


@dataclass(frozen=True, slots=True)
class ApplyEntriesEffect:
    """Deliver newly committed log entries to the application ``StateMachine`` in index order."""

    entries: tuple[LogEntry, ...]


@dataclass(frozen=True, slots=True)
class ProposalCommittedEffect:
    """Notify runtime that a submitted client proposal has been committed by a quorum."""

    proposal_id: int
    index: LogIndex
    term: Term


@dataclass(frozen=True, slots=True)
class RejectProposalEffect:
    """Notify runtime that a client proposal failed (not leader, or leadership lost mid-flight).

    - ``"not_leader"``: entry was never appended to the log; safe to redirect to ``leader_id``.
    - ``"leadership_lost"``: entry WAS appended before stepping down, so its outcome is
      ambiguous (a new leader may still commit it).
    """

    proposal_id: int
    reason: Literal["not_leader", "leadership_lost"]
    leader_id: NodeId | None = None


@dataclass(frozen=True, slots=True)
class ReadBarrierReadyEffect:
    """Notify runtime that a read barrier is satisfied once ``last_applied >= last_command_index``.

    ``index`` is the confirmed Raft commit index; ``last_command_index`` is the highest
    ``COMMAND`` entry index at or below ``index`` (skips trailing ``NOOP``/``CONFIG`` entries).
    """

    barrier_id: int
    index: LogIndex
    last_command_index: LogIndex


@dataclass(frozen=True, slots=True)
class RejectReadBarrierEffect:
    """Notify runtime that a read barrier was rejected or aborted due to lost leadership."""

    barrier_id: int
    reason: Literal["not_leader", "leadership_lost"]
    leader_id: NodeId | None = None


@dataclass(frozen=True, slots=True)
class InstallSnapshotEffect:
    """Instruct runtime to replace the application ``StateMachine`` state with ``snapshot``."""

    snapshot: Snapshot


@dataclass(frozen=True, slots=True)
class ConfigChangeCommittedEffect:
    """Notify runtime that a single-server membership change committed with new ``voters``."""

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
    """Notify runtime that a membership change was rejected with a specific Raft safety reason."""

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
    """Encode sorted unique voting member IDs for ``EntryKind.CONFIG`` log entries.

    Sorting and deduplicating produces a canonical byte representation so every node
    records the exact same ``CONFIG`` payload regardless of set iteration order.
    """
    return json.dumps(sorted(set(voters)), separators=(",", ":")).encode("utf-8")


def decode_voters(data: bytes) -> tuple[NodeId, ...]:
    """Decode and validate voting member IDs from an ``EntryKind.CONFIG`` log entry."""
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
