"""Pure Raft consensus logic with no direct network, disk, or timer I/O.

How this module works:
  ``RaftCore`` never opens sockets, writes files, or sleeps. Instead, you feed it one event at
  a time — ``core.step(event)`` — and it returns an ordered list of actions ("effects") for the
  caller to carry out (save to disk, send a message, reset a timer, apply to the app, etc.).
  Because it is 100% deterministic, the exact same engine runs inside:
    - the real ``asyncio`` node (``raft.node.RaftNode``), and
    - our fast in-memory simulator (``tests/harness/des.py``) for fault-injection testing.

Two strict ordering rules in the list returned by ``step()``:
  1. **Save to disk before sending messages (Figure 2)**: whenever ``current_term``,
     ``voted_for``, log entries, or a snapshot change, a single ``PersistEffect`` is placed at
     index 0 of the list so the caller flushes it to disk *before* sending any network messages
     or replacing the app's state.
  2. **Apply to the app before answering clients**: ``ApplyEntriesEffect`` always comes before
     ``ProposalCommittedEffect`` or ``ReadBarrierReadyEffect`` so the app has already run the
     command before the client's ``await`` returns.

Spec references cited in comments below:
  - **Paper**: Ongaro & Ousterhout (2014), *In Search of an Understandable Consensus Algorithm
    (Extended Version)* — Figures 2, 7, 8, 13 and §§5, 7, 8, 9.6.
  - **Dissertation**: Ongaro (2014), *Consensus: Bridging Theory and Practice* — §4.1 (adding
    or removing one server at a time), §4.2.2 (leader removing itself), §6.4 (ReadIndex),
    §9.6 (Pre-Vote and Check-Quorum), plus the July 2015 membership-change erratum.
  - **Students' Guide**: Jon Gjengset / MIT 6.824 *Students' Guide to Raft* — fast log conflict
    skipping and safely handling out-of-order ``AppendEntries`` messages.
"""

from __future__ import annotations

import json
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from raft.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    EntryKind,
    HardState,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LogEntry,
    LogIndex,
    NodeId,
    NodeStatus,
    PersistedState,
    RequestVoteRequest,
    RequestVoteResponse,
    Role,
    RpcMessage,
    Snapshot,
    Term,
)


@dataclass(frozen=True, slots=True)
class RaftConfig:
    """Timing and protocol options for a Raft node."""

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


# --- Input Events ---


@dataclass(frozen=True, slots=True)
class StartEvent:
    """Node startup / post-restart initialization."""

    now_ms: int


@dataclass(frozen=True, slots=True)
class ElectionTimeoutEvent:
    """Election timer expiration tagged with timer_id to ignore stale firings."""

    now_ms: int
    timer_id: int


@dataclass(frozen=True, slots=True)
class HeartbeatTimeoutEvent:
    """Leader heartbeat timer expiration tagged with timer_id to ignore stale firings."""

    now_ms: int
    timer_id: int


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
    timer_id: int


@dataclass(frozen=True, slots=True)
class CancelElectionTimerEffect:
    """Cancel the node's active election timer."""


@dataclass(frozen=True, slots=True)
class ResetHeartbeatTimerEffect:
    """Arm (or replace) the leader's heartbeat timer."""

    delay_ms: int
    timer_id: int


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
    """Notify runtime that a read barrier committed and all prior commands applied."""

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
    """Encode sorted unique voting member IDs for EntryKind.CONFIG log entries."""
    return json.dumps(sorted(set(voters)), separators=(",", ":")).encode("utf-8")


def decode_voters(data: bytes) -> tuple[NodeId, ...]:
    """Decode voting member IDs from an EntryKind.CONFIG log entry."""
    raw = json.loads(data.decode("utf-8"))
    if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
        raise ValueError("Invalid CONFIG entry payload")
    return tuple(sorted(set(raw)))


class RaftCore:
    """Pure synchronous, deterministic Raft state machine."""

    def __init__(
        self,
        node_id: NodeId,
        peers: Sequence[NodeId],
        config: RaftConfig | None = None,
        persisted: PersistedState | None = None,
        rng: random.Random | None = None,
        *,
        join: bool = False,
    ) -> None:
        peer_tuple = tuple(peers)
        if node_id in peer_tuple:
            raise ValueError(f"node_id {node_id!r} must not appear in peers")
        if len(set(peer_tuple)) != len(peer_tuple):
            raise ValueError("peers must contain unique node IDs")

        self._node_id = node_id
        # A brand-new node joining an existing cluster (join=True) starts OUTSIDE the voter
        # list so it stays a quiet follower and doesn't start pointless elections before the
        # leader replicates the CONFIG entry (or snapshot) that adds it (Dissertation §4.1).
        self._initial_voters: tuple[NodeId, ...] = (
            tuple(sorted(peer_tuple)) if join else tuple(sorted((*peer_tuple, node_id)))
        )
        self._voters: tuple[NodeId, ...] = self._initial_voters
        self._peers: tuple[NodeId, ...] = tuple(v for v in self._voters if v != self._node_id)
        self._config = config if config is not None else RaftConfig()
        self._rng = rng if rng is not None else random.Random()

        # How the in-memory log list is indexed:
        #   self._log[0] is ALWAYS a placeholder entry whose (index, term) marks the start of
        #   our kept log — either (0, 0) initially, or (snapshot_index, snapshot_term) after
        #   compaction. Real log entries live in self._log[1:].
        #   Example: if a snapshot covers entries 1..100, then self._log[0] has index=100, and
        #   entry 101 sits at self._log[1] (`_offset(idx) = idx - self._log[0].index`).
        #   Keeping this placeholder avoids special-case code when checking prev_log_index == 0
        #   or prev_log_index == snapshot_index.
        self._snapshot: Snapshot | None = None
        if persisted is not None and persisted.snapshot is not None:
            snap = persisted.snapshot
            self._snapshot = snap
            self._log: list[LogEntry] = [
                LogEntry(
                    index=snap.last_included_index,
                    term=snap.last_included_term,
                    kind=EntryKind.NOOP,
                )
            ]
            start_idx = snap.last_included_index + 1
        else:
            self._log = [LogEntry(index=0, term=0, kind=EntryKind.NOOP)]
            start_idx = 1

        if persisted is not None:
            self._current_term: Term = persisted.hard_state.current_term
            self._voted_for: NodeId | None = persisted.hard_state.voted_for
            for expected_idx, entry in enumerate(persisted.entries, start=start_idx):
                if entry.index != expected_idx:
                    raise ValueError(
                        f"Persisted log entries must be contiguous {start_idx}..N; "
                        f"expected index {expected_idx}, got {entry.index}"
                    )
                self._log.append(entry)
        else:
            self._current_term = 0
            self._voted_for = None

        # In-memory Raft state (Figure 2). commit_index and last_applied start at snap_idx
        # because everything inside a saved snapshot is already committed and has already been
        # loaded into the app's StateMachine before RaftCore starts.
        self._role: Role = Role.FOLLOWER
        self._leader_id: NodeId | None = None
        self._pre_voting: bool = False
        snap_idx = self._log[0].index
        self._commit_index: LogIndex = snap_idx
        self._last_applied: LogIndex = snap_idx

        # Leader-only progress maps (Figure 2), reset fresh every time a node becomes leader.
        self._next_index: dict[NodeId, LogIndex] = {}
        self._match_index: dict[NodeId, LogIndex] = {}
        # Pipelining state (leader-only):
        #   - _peer_probing[peer]: True until a peer confirms it matches our log (or after a
        #     mismatch/snapshot). While probing, we wait for a reply before moving next_index.
        #     Once False ("replicate mode"), we optimistically advance next_index after each
        #     send so back-to-back writes don't resend already-sent entries over the network.
        #   - _inflight[peer]: last log index of each unacknowledged pipelined AppendEntries
        #     message, capped at config.max_inflight_msgs to prevent flooding a slow peer.
        #   - _peer_commit_sent[peer]: highest leader_commit value sent to this peer so far.
        self._peer_probing: dict[NodeId, bool] = {}
        self._inflight: dict[NodeId, deque[LogIndex]] = {}
        self._peer_commit_sent: dict[NodeId, LogIndex] = {}
        self._votes_granted: set[NodeId] = set()
        self._pre_votes_granted: set[NodeId] = set()

        # In-flight client requests on the leader, keyed by log index -> (term_written, req_id).
        # Saving the term lets _apply_committed() tell if a different leader overwrote that log
        # slot with a newer term, so we reject the old client request instead of lying.
        self._pending_proposals: dict[LogIndex, tuple[Term, int]] = {}
        self._pending_read_barriers: dict[LogIndex, tuple[Term, int]] = {}
        self._pending_config_changes: dict[LogIndex, tuple[Term, int, tuple[NodeId, ...]]] = {}

        # ReadIndex (§6.4) state for fast reads without writing to the log:
        #   - _read_index_waiting_commit: read requests waiting for the new leader to commit
        #     at least one entry in its own term (usually its startup NOOP) first.
        #   - _read_index_pending: barrier_id -> (commit_index_to_wait_for, round_id, peers_acked).
        self._read_index_waiting_commit: list[int] = []
        self._read_index_pending: dict[int, tuple[LogIndex, int, set[NodeId]]] = {}
        self._read_index_round_seq: int = 0

        # Check-Quorum (§9.6): tracks when the leader last got a reply from each voting peer.
        self._leader_elected_at_ms: int = 0
        self._peer_last_ack_ms: dict[NodeId, int] = {}

        # Highest user COMMAND index applied so far (ignores internal NOOP/CONFIG entries).
        self._last_applied_command_index: LogIndex = snap_idx
        # Log index of the newest CONFIG entry (0 if we are still on the startup voter list).
        self._latest_config_index: LogIndex = 0
        # Becomes True once this leader commits at least one entry from its own term
        # (needed before serving ReadIndex reads or starting membership changes).
        self._committed_in_current_term: bool = False
        # Temporary buffer while assembling a multi-chunk InstallSnapshot transfer (Figure 13).
        self._incoming_snapshot_meta: tuple[LogIndex, Term] | None = None
        self._incoming_snapshot_buf: bytearray = bytearray()

        # Ever-increasing timer IDs (1, 2, 3...) so if an old, already-reset timer callback
        # still fires late from the event queue, step() recognizes the old ID and ignores it.
        self._election_timer_id: int = 0
        self._heartbeat_timer_id: int = 0
        # When we last heard from a valid leader (used by Pre-Vote §9.6 to ignore disruptions).
        self._last_leader_contact_ms: int | None = None
        self._recompute_config_from_log()

    @property
    def node_id(self) -> NodeId:
        return self._node_id

    @property
    def peers(self) -> tuple[NodeId, ...]:
        return self._peers

    @property
    def voters(self) -> tuple[NodeId, ...]:
        return self._voters

    @property
    def config(self) -> RaftConfig:
        return self._config

    @property
    def role(self) -> Role:
        return self._role

    @property
    def current_term(self) -> Term:
        return self._current_term

    @property
    def voted_for(self) -> NodeId | None:
        return self._voted_for

    @property
    def leader_id(self) -> NodeId | None:
        return self._leader_id

    @property
    def pre_voting(self) -> bool:
        return self._pre_voting

    @property
    def commit_index(self) -> LogIndex:
        return self._commit_index

    @property
    def last_applied(self) -> LogIndex:
        return self._last_applied

    @property
    def log(self) -> tuple[LogEntry, ...]:
        return tuple(self._log)

    @property
    def hard_state(self) -> HardState:
        return HardState(current_term=self._current_term, voted_for=self._voted_for)

    @property
    def next_index(self) -> dict[NodeId, LogIndex]:
        return dict(self._next_index)

    @property
    def match_index(self) -> dict[NodeId, LogIndex]:
        return dict(self._match_index)

    @property
    def snapshot_index(self) -> LogIndex:
        return self._log[0].index

    @property
    def snapshot_term(self) -> Term:
        return self._log[0].term

    @property
    def snapshot(self) -> Snapshot | None:
        return self._snapshot

    def status(self) -> NodeStatus:
        last = self._log[-1]
        return NodeStatus(
            node_id=self._node_id,
            role=self._role,
            current_term=self._current_term,
            leader_id=self._leader_id,
            commit_index=self._commit_index,
            last_applied=self._last_applied,
            last_log_index=last.index,
            last_log_term=last.term,
            snapshot_index=self._log[0].index,
            snapshot_term=self._log[0].term,
            voters=self._voters,
        )

    def step(self, event: RaftEvent) -> list[RaftEffect]:
        """Process a single event synchronously and return ordered side effects."""
        effects: list[RaftEffect] = []
        match event:
            case StartEvent():
                self._arm_election_timer(effects)
            case ElectionTimeoutEvent():
                # Ignore old timer IDs, leader ticks, and non-voting/removed nodes (a node
                # that is not in _voters must never start elections or bump cluster terms).
                if (
                    event.timer_id == self._election_timer_id
                    and self._role is not Role.LEADER
                    and self._node_id in self._voters
                ):
                    if self._config.pre_vote and self._peers:
                        self._start_pre_vote(effects)
                    else:
                        self._start_election(event.now_ms, effects)
            case HeartbeatTimeoutEvent():
                if event.timer_id == self._heartbeat_timer_id and self._role is Role.LEADER:
                    if self._check_quorum_lost(event.now_ms):
                        # Leader lost contact with a majority; step down quietly (§9.6).
                        self._become_follower(self._current_term, leader_id=None, effects=effects)
                        self._arm_election_timer(effects)
                    else:
                        self._send_append_entries_to_all(effects, force_heartbeat=True)
                        self._arm_heartbeat_timer(effects)
            case RpcReceivedEvent():
                self._handle_rpc(event.now_ms, event.sender, event.message, effects)
            case ClientProposalEvent():
                self._handle_client_proposal(event, effects)
            case ClientProposalBatchEvent():
                self._handle_client_proposal_batch(event, effects)
            case ReadBarrierEvent():
                self._handle_read_barrier(event, effects)
            case TakeSnapshotEvent():
                self._handle_take_snapshot(event, effects)
            case ConfigChangeEvent():
                self._handle_config_change(event, effects)
        return effects

    # --- Internal helpers ---

    def _snapshot_index(self) -> LogIndex:
        return self._log[0].index

    def _snapshot_term(self) -> Term:
        return self._log[0].term

    def _offset(self, index: LogIndex) -> int:
        return index - self._log[0].index

    def _entry_at(self, index: LogIndex) -> LogEntry:
        return self._log[index - self._log[0].index]

    def _term_at(self, index: LogIndex) -> Term:
        return self._log[index - self._log[0].index].term

    def _entries_from(self, index: LogIndex) -> tuple[LogEntry, ...]:
        return tuple(self._log[index - self._log[0].index :])

    def _last_log_index(self) -> LogIndex:
        return self._log[-1].index

    def _last_log_term(self) -> Term:
        return self._log[-1].term

    def _quorum(self) -> int:
        return len(self._voters) // 2 + 1

    def _voters_at(self, target_index: LogIndex) -> tuple[NodeId, ...]:
        """Compute active voters as of target_index (used for snapshots and log recompute)."""
        if self._snapshot is not None and self._snapshot.voters:
            voters = self._snapshot.voters
        else:
            voters = self._initial_voters
        for entry in self._log[1:]:
            if entry.index > target_index:
                break
            if entry.kind is EntryKind.CONFIG:
                voters = decode_voters(entry.command)
        return voters

    def _recompute_config_from_log(self) -> None:
        """Apply the latest voter list found in our snapshot + log.

        Per Dissertation §4.1, a node switches to a new voter list the moment the ``CONFIG``
        entry is added to its log — NOT when it commits. Re-scanning from ``snapshot`` +
        ``_log`` on every append or rollback automatically undoes an uncommitted config change
        if a new leader overwrites it.
        """
        if self._snapshot is not None and self._snapshot.voters:
            voters = self._snapshot.voters
            cfg_idx = self._snapshot_index()
        else:
            voters = self._initial_voters
            cfg_idx = 0
        for entry in self._log[1:]:
            if entry.kind is EntryKind.CONFIG:
                voters = decode_voters(entry.command)
                cfg_idx = entry.index
        self._voters = voters
        self._peers = tuple(v for v in voters if v != self._node_id)
        self._latest_config_index = cfg_idx

        # If we are the leader, add tracking entries for new peers and drop removed ones.
        if self._role is Role.LEADER:
            next_idx = self._last_log_index() + 1
            for peer in self._peers:
                if peer not in self._next_index:
                    self._next_index[peer] = next_idx
                    self._match_index[peer] = 0
                    self._peer_probing[peer] = True
                    self._inflight[peer] = deque()
                    self._peer_commit_sent[peer] = 0
            for obsolete in list(self._next_index):
                if obsolete not in self._peers:
                    del self._next_index[obsolete]
                    self._match_index.pop(obsolete, None)
                    self._peer_probing.pop(obsolete, None)
                    self._inflight.pop(obsolete, None)
                    self._peer_commit_sent.pop(obsolete, None)

    def _is_log_up_to_date(self, last_log_index: LogIndex, last_log_term: Term) -> bool:
        """Raft §5.4.1: a candidate's log is at least as up-to-date if its last term is higher,
        or the terms match and its log is at least as long.
        """
        my_term = self._last_log_term()
        if last_log_term != my_term:
            return last_log_term > my_term
        return last_log_index >= self._last_log_index()

    def _has_recent_leader(self, now_ms: int) -> bool:
        """True if we heard from a valid leader recently (within election_timeout_min_ms).

        Used by Pre-Vote (§9.6): if our cluster already has a healthy leader sending heartbeats,
        refuse to help a disconnected/rejoining node start a disruptive election.
        """
        if self._role is Role.LEADER:
            return True
        if self._last_leader_contact_ms is None:
            return False
        return (now_ms - self._last_leader_contact_ms) < self._config.election_timeout_min_ms

    def _check_quorum_lost(self, now_ms: int) -> bool:
        """Check-Quorum (§9.6): True if the leader hasn't heard from a majority recently."""
        if not self._config.check_quorum:
            return False
        window = self._config.election_timeout_max_ms
        # Give a brand-new leader one full timeout window before expecting peer replies.
        if (now_ms - self._leader_elected_at_ms) < window:
            return False
        active = 1 if self._node_id in self._voters else 0
        for peer in self._peers:
            last_ack = self._peer_last_ack_ms.get(peer)
            if last_ack is not None and (now_ms - last_ack) < window:
                active += 1
        return active < self._quorum()

    def _next_election_timeout_ms(self) -> int:
        return self._rng.randint(
            self._config.election_timeout_min_ms,
            self._config.election_timeout_max_ms,
        )

    def _arm_election_timer(self, effects: list[RaftEffect]) -> None:
        self._election_timer_id += 1
        effects.append(
            ResetElectionTimerEffect(
                delay_ms=self._next_election_timeout_ms(),
                timer_id=self._election_timer_id,
            )
        )

    def _arm_heartbeat_timer(self, effects: list[RaftEffect]) -> None:
        self._heartbeat_timer_id += 1
        effects.append(
            ResetHeartbeatTimerEffect(
                delay_ms=self._config.heartbeat_interval_ms,
                timer_id=self._heartbeat_timer_id,
            )
        )

    def _become_follower(
        self,
        term: Term,
        leader_id: NodeId | None,
        effects: list[RaftEffect],
    ) -> bool:
        """Step down to FOLLOWER; returns True if saved term/vote changed and must hit disk.

        If this node was the leader, every pending client write, read barrier, and config change
        is rejected right away with ``leadership_lost`` so clients can retry on the new leader
        instead of hanging until timeout.
        """
        was_leader = self._role is Role.LEADER
        dirty = False
        if term > self._current_term:
            self._current_term = term
            self._voted_for = None
            dirty = True
        self._role = Role.FOLLOWER
        self._leader_id = leader_id
        self._pre_voting = False
        self._votes_granted.clear()
        self._pre_votes_granted.clear()
        self._committed_in_current_term = False
        if was_leader:
            self._heartbeat_timer_id += 1
            effects.append(CancelHeartbeatTimerEffect())
            if self._pending_proposals:
                for _, proposal_id in self._pending_proposals.values():
                    effects.append(
                        RejectProposalEffect(
                            proposal_id=proposal_id,
                            reason="leadership_lost",
                            leader_id=leader_id,
                        )
                    )
                self._pending_proposals.clear()
            if self._pending_read_barriers:
                for _, barrier_id in self._pending_read_barriers.values():
                    effects.append(
                        RejectReadBarrierEffect(
                            barrier_id=barrier_id,
                            reason="leadership_lost",
                            leader_id=leader_id,
                        )
                    )
                self._pending_read_barriers.clear()
            if self._read_index_waiting_commit:
                for barrier_id in self._read_index_waiting_commit:
                    effects.append(
                        RejectReadBarrierEffect(
                            barrier_id=barrier_id,
                            reason="leadership_lost",
                            leader_id=leader_id,
                        )
                    )
                self._read_index_waiting_commit.clear()
            if self._read_index_pending:
                for barrier_id in self._read_index_pending:
                    effects.append(
                        RejectReadBarrierEffect(
                            barrier_id=barrier_id,
                            reason="leadership_lost",
                            leader_id=leader_id,
                        )
                    )
                self._read_index_pending.clear()
            self._peer_last_ack_ms.clear()
            self._peer_probing.clear()
            self._inflight.clear()
            self._peer_commit_sent.clear()
            if self._pending_config_changes:
                for _, change_id, _ in self._pending_config_changes.values():
                    effects.append(
                        RejectConfigChangeEffect(
                            change_id=change_id,
                            reason="leadership_lost",
                            leader_id=leader_id,
                        )
                    )
                self._pending_config_changes.clear()
        return dirty

    def _start_pre_vote(self, effects: list[RaftEffect]) -> None:
        """Run a §9.6 Pre-Vote check ("would you vote for me?") without bumping our term.

        Stays a FOLLOWER and writes nothing to disk. If this node is cut off from a healthy
        cluster, peers say "no" without increasing anyone's term — preventing a reconnecting
        node from forcing unnecessary leader re-elections.
        """
        self._role = Role.FOLLOWER
        self._leader_id = None
        self._pre_voting = True
        self._pre_votes_granted = {self._node_id}
        self._arm_election_timer(effects)

        req = RequestVoteRequest(
            term=self._current_term + 1,
            candidate_id=self._node_id,
            last_log_index=self._last_log_index(),
            last_log_term=self._last_log_term(),
            pre_vote=True,
        )
        for peer in self._peers:
            effects.append(SendRpcEffect(peer_id=peer, message=req))

    def _start_election(self, now_ms: int, effects: list[RaftEffect]) -> None:
        """Become a CANDIDATE, save new term + self-vote to disk, and ask peers for votes."""
        self._current_term += 1
        self._role = Role.CANDIDATE
        self._leader_id = None
        self._pre_voting = False
        self._voted_for = self._node_id
        self._votes_granted = {self._node_id}
        self._pre_votes_granted.clear()

        if len(self._votes_granted) >= self._quorum():
            # Single-node cluster wins immediately with its own vote.
            self._become_leader(now_ms, effects, hard_state_dirty=True)
            return

        # Save to disk BEFORE sending RequestVote (Figure 2): if we crash right after sending,
        # restarting must remember this term and vote so we never vote twice in the same term.
        effects.insert(0, PersistEffect(hard_state=self.hard_state))

        self._arm_election_timer(effects)
        req = RequestVoteRequest(
            term=self._current_term,
            candidate_id=self._node_id,
            last_log_index=self._last_log_index(),
            last_log_term=self._last_log_term(),
            pre_vote=False,
        )
        for peer in self._peers:
            effects.append(SendRpcEffect(peer_id=peer, message=req))

    def _become_leader(
        self,
        now_ms: int,
        effects: list[RaftEffect],
        *,
        hard_state_dirty: bool = False,
    ) -> None:
        """Initialize leader state, optionally append a §8 NOOP entry, and send heartbeats."""
        self._role = Role.LEADER
        self._leader_id = self._node_id
        self._pre_voting = False
        self._votes_granted.clear()
        self._pre_votes_granted.clear()
        self._committed_in_current_term = False
        self._last_leader_contact_ms = now_ms
        self._leader_elected_at_ms = now_ms
        self._peer_last_ack_ms.clear()
        self._read_index_waiting_commit.clear()
        self._read_index_pending.clear()

        # Figure 2: assume peers are caught up (nextIndex = last_log_index + 1) and backtrack
        # if they disagree; matchIndex starts at 0 until each peer confirms what it has.
        # Every peer starts in probe mode until its first successful reply confirms a match.
        next_idx = self._last_log_index() + 1
        self._next_index = dict.fromkeys(self._peers, next_idx)
        self._match_index = dict.fromkeys(self._peers, 0)
        self._peer_probing = dict.fromkeys(self._peers, True)
        self._inflight = {peer: deque() for peer in self._peers}
        self._peer_commit_sent = dict.fromkeys(self._peers, 0)

        # Raft §8: append an empty NOOP entry from our new term right after winning.
        # Because Raft forbids committing entries from *older* terms directly (Figure 8),
        # committing this current-term NOOP pulls along any uncommitted older entries, unlocks
        # fast ReadIndex reads (§6.4), and lets the leader accept membership changes safely.
        noop_entries: tuple[LogEntry, ...] = ()
        if self._config.append_noop_on_election:
            noop = LogEntry(
                index=self._last_log_index() + 1,
                term=self._current_term,
                kind=EntryKind.NOOP,
            )
            self._log.append(noop)
            noop_entries = (noop,)
            # Send the new NOOP right away in our opening batch of AppendEntries.
            self._next_index = dict.fromkeys(self._peers, noop.index)

        if hard_state_dirty or noop_entries:
            effects.insert(
                0,
                PersistEffect(
                    hard_state=self.hard_state if hard_state_dirty else None,
                    entries=noop_entries,
                ),
            )

        if noop_entries:
            self._maybe_advance_commit_index(effects)

        self._election_timer_id += 1
        effects.append(CancelElectionTimerEffect())
        self._send_append_entries_to_all(effects)
        self._arm_heartbeat_timer(effects)

    def _send_append_entries(
        self,
        peer: NodeId,
        effects: list[RaftEffect],
        *,
        heartbeat_ctx: int | None = None,
        force_heartbeat: bool = False,
    ) -> None:
        """Send log entries to a peer (or send our snapshot if that peer fell too far behind)."""
        next_idx = self._next_index[peer]
        if next_idx <= self._snapshot_index():
            # We already deleted the old log entries this peer needs -> send our snapshot (§7).
            assert self._snapshot is not None
            self._peer_probing[peer] = True
            inflight = self._inflight.get(peer)
            if inflight is not None:
                inflight.clear()
            snap_req = InstallSnapshotRequest(
                term=self._current_term,
                leader_id=self._node_id,
                last_included_index=self._snapshot.last_included_index,
                last_included_term=self._snapshot.last_included_term,
                offset=0,
                data=self._snapshot.data,
                done=True,
                voters=self._snapshot.voters,
            )
            effects.append(SendRpcEffect(peer_id=peer, message=snap_req))
            return

        # Tag normal heartbeats with the latest ReadIndex round number too, so any reply to
        # later heartbeats also helps finish waiting read barriers.
        ctx = heartbeat_ctx if heartbeat_ctx is not None else self._read_index_round_seq
        prev_idx = next_idx - 1
        prev_term = self._term_at(prev_idx)
        entries = self._entries_from(next_idx)

        can_pipeline = self._config.pipeline and not self._peer_probing.get(peer, True)
        if can_pipeline and entries:
            inflight = self._inflight.setdefault(peer, deque())
            if len(inflight) >= self._config.max_inflight_msgs:
                # Pipeline window is full for this peer. Skip sending more entries until an ack
                # frees a slot, unless a heartbeat/ReadIndex specifically needs an empty ping
                # (which also detects if earlier in-flight packets were dropped on the network).
                if not force_heartbeat:
                    return
                entries = ()

        req = AppendEntriesRequest(
            term=self._current_term,
            leader_id=self._node_id,
            prev_log_index=prev_idx,
            prev_log_term=prev_term,
            entries=entries,
            leader_commit=self._commit_index,
            heartbeat_ctx=ctx,
        )
        self._peer_commit_sent[peer] = self._commit_index
        effects.append(SendRpcEffect(peer_id=peer, message=req))

        # Optimistic pipelining: advance next_index right after sending so the next proposal
        # sends only the newly appended entry instead of resending everything still in flight.
        if can_pipeline and entries:
            last_sent = entries[-1].index
            self._next_index[peer] = last_sent + 1
            self._inflight.setdefault(peer, deque()).append(last_sent)

    def _send_append_entries_to_all(
        self,
        effects: list[RaftEffect],
        *,
        heartbeat_ctx: int | None = None,
        force_heartbeat: bool = False,
    ) -> None:
        for peer in self._peers:
            self._send_append_entries(
                peer,
                effects,
                heartbeat_ctx=heartbeat_ctx,
                force_heartbeat=force_heartbeat,
            )

    def _notify_commit_to_peers(self, effects: list[RaftEffect]) -> set[NodeId]:
        """Broadcast an updated commit_index without spamming peers busy with pipelined writes.

        Peers that are idle (no in-flight writes) or have unsent entries get an AppendEntries
        immediately. Peers with unacked pipelined writes already in flight will receive the
        updated leader_commit on the next write or as soon as their in-flight queue drains.
        """
        notified: set[NodeId] = set()
        for peer in self._peers:
            has_inflight = bool(self._inflight.get(peer))
            has_unsent = self._next_index[peer] <= self._last_log_index()
            if not self._config.pipeline or not has_inflight or has_unsent:
                self._send_append_entries(peer, effects)
                notified.add(peer)
        return notified

    def _maybe_advance_commit_index(self, effects: list[RaftEffect]) -> bool:
        """Advance commit_index once a majority holds an entry from our current term (§5.4.2).

        Scanning backwards finds the newest index ``n`` stored on a majority of voters. We ONLY
        check entries where ``term == current_term`` (the Figure 8 rule): directly committing an
        older-term entry is unsafe because a future leader could still overwrite it. Once ``n``
        commits, every earlier entry before ``n`` is guaranteed safe and commits too.
        """
        quorum = self._quorum()
        # Dissertation §4.2.2: if the leader is committing its own removal, it is no longer in
        # self._voters, so it MUST NOT count itself toward the new configuration's majority.
        self_vote = 1 if self._node_id in self._voters else 0
        for n in range(self._last_log_index(), self._commit_index, -1):
            if self._term_at(n) != self._current_term:
                continue
            replicated = self_vote + sum(
                1 for peer in self._peers if self._match_index.get(peer, 0) >= n
            )
            if replicated >= quorum:
                self._commit_index = n
                self._committed_in_current_term = True
                self._apply_committed(effects)
                self._flush_waiting_read_index(effects)
                return True
        return False

    def _flush_waiting_read_index(self, effects: list[RaftEffect]) -> None:
        """Start queued ReadIndex rounds once leader has committed in current_term."""
        if not self._read_index_waiting_commit or not self._committed_in_current_term:
            return
        queued = list(self._read_index_waiting_commit)
        self._read_index_waiting_commit.clear()
        for barrier_id in queued:
            self._start_read_index_round(barrier_id, effects)

    def _start_read_index_round(self, barrier_id: int, effects: list[RaftEffect]) -> None:
        """Confirm leadership via a heartbeat round so a read needs no log write (§6.4).

        Why this is needed: a leader cut off by a network split might not know a newer leader
        was elected, so reading locally could return stale data. Instead we:
          1. Note ``read_index = commit_index`` (all prior committed writes are at or below it).
          2. Send a heartbeat tagged with a fresh ``round_id`` to all peers.
          3. Once a majority reply with ``heartbeat_ctx >= round_id`` in our term, we know we
             were still the true leader when ``read_index`` was noted, so once the app has
             applied up to ``read_index`` the read is guaranteed up to date.
        """
        read_index = self._commit_index
        acks: set[NodeId] = {self._node_id} if self._node_id in self._voters else set()
        if len(acks) >= self._quorum():
            effects.append(
                ReadBarrierReadyEffect(
                    barrier_id=barrier_id,
                    index=read_index,
                    last_command_index=self._last_applied_command_index,
                )
            )
            return
        self._read_index_round_seq += 1
        round_id = self._read_index_round_seq
        self._read_index_pending[barrier_id] = (read_index, round_id, acks)
        # Always send the ReadIndex heartbeat even if a peer's write pipeline window is full.
        self._send_append_entries_to_all(effects, heartbeat_ctx=round_id, force_heartbeat=True)

    def _record_read_index_ack(
        self,
        sender: NodeId,
        heartbeat_ctx: int,
        effects: list[RaftEffect],
    ) -> None:
        """Count a peer's heartbeat reply toward any ReadIndex rounds waiting for confirmation."""
        if heartbeat_ctx <= 0 or not self._read_index_pending or sender not in self._voters:
            return
        quorum = self._quorum()
        ready_ids: list[tuple[int, LogIndex]] = []
        for barrier_id, (read_index, round_id, acks) in self._read_index_pending.items():
            # A reply from a later round (>= round_id) also proves leadership for earlier rounds.
            if heartbeat_ctx >= round_id:
                acks.add(sender)
                if len(acks) >= quorum and self._last_applied >= read_index:
                    ready_ids.append((barrier_id, read_index))
        for barrier_id, read_index in ready_ids:
            self._read_index_pending.pop(barrier_id, None)
            effects.append(
                ReadBarrierReadyEffect(
                    barrier_id=barrier_id,
                    index=read_index,
                    last_command_index=self._last_applied_command_index,
                )
            )

    def _apply_committed(self, effects: list[RaftEffect]) -> None:
        """Hand newly committed entries to the app first, then wake up any waiting clients."""
        if self._commit_index <= self._last_applied:
            return
        start_off = self._offset(self._last_applied + 1)
        end_off = self._offset(self._commit_index) + 1
        to_apply = tuple(self._log[start_off:end_off])
        self._last_applied = self._commit_index
        # Apply entries to the app BEFORE telling clients their requests finished.
        effects.append(ApplyEntriesEffect(entries=to_apply))
        for entry in to_apply:
            if entry.kind is EntryKind.COMMAND:
                self._last_applied_command_index = entry.index
            pending = self._pending_proposals.pop(entry.index, None)
            if pending is not None:
                expected_term, proposal_id = pending
                # Make sure the committed entry is still ours (not overwritten by a newer leader).
                if expected_term == entry.term:
                    effects.append(
                        ProposalCommittedEffect(
                            proposal_id=proposal_id,
                            index=entry.index,
                            term=entry.term,
                        )
                    )
                else:
                    effects.append(
                        RejectProposalEffect(
                            proposal_id=proposal_id,
                            reason="leadership_lost",
                            leader_id=self._leader_id,
                        )
                    )
            pending_barrier = self._pending_read_barriers.pop(entry.index, None)
            if pending_barrier is not None:
                expected_term, barrier_id = pending_barrier
                if expected_term == entry.term:
                    effects.append(
                        ReadBarrierReadyEffect(
                            barrier_id=barrier_id,
                            index=entry.index,
                            last_command_index=self._last_applied_command_index,
                        )
                    )
                else:
                    effects.append(
                        RejectReadBarrierEffect(
                            barrier_id=barrier_id,
                            reason="leadership_lost",
                            leader_id=self._leader_id,
                        )
                    )
            pending_cfg = self._pending_config_changes.pop(entry.index, None)
            if pending_cfg is not None:
                expected_term, change_id, voters = pending_cfg
                if expected_term == entry.term:
                    effects.append(
                        ConfigChangeCommittedEffect(
                            change_id=change_id,
                            index=entry.index,
                            term=entry.term,
                            voters=voters,
                        )
                    )
                else:
                    effects.append(
                        RejectConfigChangeEffect(
                            change_id=change_id,
                            reason="leadership_lost",
                            leader_id=self._leader_id,
                        )
                    )

    def _handle_read_barrier(
        self,
        event: ReadBarrierEvent,
        effects: list[RaftEffect],
    ) -> None:
        if self._role is not Role.LEADER:
            effects.append(
                RejectReadBarrierEffect(
                    barrier_id=event.barrier_id,
                    reason="not_leader",
                    leader_id=self._leader_id,
                )
            )
            return

        if self._config.use_read_index:
            # Dissertation §6.4: a brand-new leader must commit at least one entry in its own
            # term before serving reads, so its commit_index definitely includes all old writes.
            if not self._committed_in_current_term:
                self._read_index_waiting_commit.append(event.barrier_id)
                return
            self._start_read_index_round(event.barrier_id, effects)
            return

        # Fallback when use_read_index=False: append and commit a dummy NOOP entry to prove
        # leadership (simpler, but writes one extra record to disk per read).
        entry = LogEntry(
            index=self._last_log_index() + 1,
            term=self._current_term,
            kind=EntryKind.NOOP,
        )
        self._log.append(entry)
        self._pending_read_barriers[entry.index] = (entry.term, event.barrier_id)
        effects.insert(0, PersistEffect(entries=(entry,)))

        if self._quorum() == 1:
            self._maybe_advance_commit_index(effects)
            return
        self._send_append_entries_to_all(effects)

    def _handle_client_proposal(
        self,
        event: ClientProposalEvent,
        effects: list[RaftEffect],
    ) -> None:
        self._handle_client_proposal_batch(
            ClientProposalBatchEvent(
                now_ms=event.now_ms,
                proposals=((event.proposal_id, event.command),),
            ),
            effects,
        )

    def _handle_client_proposal_batch(
        self,
        event: ClientProposalBatchEvent,
        effects: list[RaftEffect],
    ) -> None:
        """Append, persist, and replicate a batch of client proposals in one disk flush & RPC."""
        if not event.proposals:
            return
        if self._role is not Role.LEADER:
            for proposal_id, _ in event.proposals:
                effects.append(
                    RejectProposalEffect(
                        proposal_id=proposal_id,
                        reason="not_leader",
                        leader_id=self._leader_id,
                    )
                )
            return

        new_entries: list[LogEntry] = []
        next_idx = self._last_log_index() + 1
        for proposal_id, command in event.proposals:
            entry = LogEntry(
                index=next_idx,
                term=self._current_term,
                kind=EntryKind.COMMAND,
                command=command,
            )
            self._log.append(entry)
            self._pending_proposals[entry.index] = (entry.term, proposal_id)
            new_entries.append(entry)
            next_idx += 1

        # One atomic PersistEffect for the entire batch -> one WAL write + one fsync.
        effects.insert(0, PersistEffect(entries=tuple(new_entries)))

        if self._quorum() == 1:
            self._maybe_advance_commit_index(effects)
            return
        self._send_append_entries_to_all(effects)

    def _handle_take_snapshot(
        self,
        event: TakeSnapshotEvent,
        effects: list[RaftEffect],
    ) -> None:
        """Drop all log entries up through last_included_index and replace them with a snapshot."""
        idx = event.last_included_index
        if idx <= self._snapshot_index():
            return
        if idx > self._last_applied:
            raise ValueError(f"Cannot snapshot beyond last_applied: {idx} > {self._last_applied}")
        snap_term = self._term_at(idx)
        # Save the voter list that was active at ``idx`` inside the snapshot so we still know
        # who is in the cluster after deleting older CONFIG log entries.
        voters_at_idx = self._voters_at(idx)
        snap = Snapshot(
            last_included_index=idx,
            last_included_term=snap_term,
            data=event.data,
            voters=voters_at_idx,
        )
        tail = self._log[self._offset(idx) + 1 :]
        self._log = [LogEntry(index=idx, term=snap_term, kind=EntryKind.NOOP), *tail]
        self._snapshot = snap
        effects.insert(0, PersistEffect(snapshot=snap))

    def _handle_config_change(
        self,
        event: ConfigChangeEvent,
        effects: list[RaftEffect],
    ) -> None:
        """Add or remove a single voting server (Dissertation §4.1 + July 2015 Erratum).

        Two safety checks keep the cluster from ever electing two leaders at once:
          1. **Current-term commit (July 2015 Erratum)**: wait until this leader commits at
             least one entry in its own term before changing membership.
          2. **One change at a time (§4.1)**: refuse a new change while an earlier ``CONFIG``
             entry is still uncommitted, so the old and new majorities always share at least
             one overlapping voter.
        """
        if self._role is not Role.LEADER:
            effects.append(
                RejectConfigChangeEffect(
                    change_id=event.change_id,
                    reason="not_leader",
                    leader_id=self._leader_id,
                )
            )
            return
        if not self._committed_in_current_term:
            effects.append(
                RejectConfigChangeEffect(
                    change_id=event.change_id,
                    reason="no_current_term_commit",
                    leader_id=self._node_id,
                )
            )
            return
        if self._latest_config_index > self._commit_index:
            effects.append(
                RejectConfigChangeEffect(
                    change_id=event.change_id,
                    reason="config_change_in_progress",
                    leader_id=self._node_id,
                )
            )
            return

        target = event.target_node_id
        if event.action == "add":
            if target in self._voters:
                effects.append(
                    RejectConfigChangeEffect(
                        change_id=event.change_id,
                        reason="already_member",
                        leader_id=self._node_id,
                    )
                )
                return
            new_voters = tuple(sorted((*self._voters, target)))
        else:
            if target not in self._voters:
                effects.append(
                    RejectConfigChangeEffect(
                        change_id=event.change_id,
                        reason="not_member",
                        leader_id=self._node_id,
                    )
                )
                return
            if len(self._voters) <= 1:
                effects.append(
                    RejectConfigChangeEffect(
                        change_id=event.change_id,
                        reason="cannot_remove_last_member",
                        leader_id=self._node_id,
                    )
                )
                return
            new_voters = tuple(v for v in self._voters if v != target)

        entry = LogEntry(
            index=self._last_log_index() + 1,
            term=self._current_term,
            kind=EntryKind.CONFIG,
            command=encode_voters(new_voters),
        )
        self._log.append(entry)
        self._pending_config_changes[entry.index] = (entry.term, event.change_id, new_voters)
        # Activate new_voters immediately upon log append (§4.1).
        self._recompute_config_from_log()
        effects.insert(0, PersistEffect(entries=(entry,)))

        if self._maybe_advance_commit_index(effects):
            self._send_append_entries_to_all(effects)
            # Dissertation §4.2.2: step down immediately if we just committed our own removal.
            if self._role is Role.LEADER and self._node_id not in self._voters:
                self._become_follower(self._current_term, leader_id=None, effects=effects)
            return
        self._send_append_entries_to_all(effects)

    # --- RPC handlers ---

    def _handle_rpc(
        self,
        now_ms: int,
        sender: NodeId,
        message: RpcMessage,
        effects: list[RaftEffect],
    ) -> None:
        match message:
            case RequestVoteRequest():
                self._handle_request_vote(now_ms, sender, message, effects)
            case RequestVoteResponse():
                self._handle_request_vote_response(now_ms, sender, message, effects)
            case AppendEntriesRequest():
                self._handle_append_entries(now_ms, sender, message, effects)
            case AppendEntriesResponse():
                self._handle_append_entries_response(now_ms, sender, message, effects)
            case InstallSnapshotRequest():
                self._handle_install_snapshot(now_ms, sender, message, effects)
            case InstallSnapshotResponse():
                self._handle_install_snapshot_response(now_ms, sender, message, effects)

    def _handle_request_vote(
        self,
        now_ms: int,
        sender: NodeId,
        req: RequestVoteRequest,
        effects: list[RaftEffect],
    ) -> None:
        """Handle both §9.6 Pre-Vote checks and real Figure 2 RequestVote RPCs."""
        if req.pre_vote:
            # Never change current_term, voted_for, or disk state on a Pre-Vote (§9.6).
            # Also say "no" if we recently heard from a healthy leader.
            if self._node_id not in self._voters or self._has_recent_leader(now_ms):
                grant = False
            else:
                term_ok = req.term > self._current_term or (
                    req.term == self._current_term
                    and (self._voted_for is None or self._voted_for == req.candidate_id)
                )
                grant = term_ok and self._is_log_up_to_date(req.last_log_index, req.last_log_term)
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=RequestVoteResponse(
                        term=self._current_term,
                        vote_granted=grant,
                        pre_vote=True,
                    ),
                )
            )
            return

        if req.term < self._current_term:
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=RequestVoteResponse(
                        term=self._current_term,
                        vote_granted=False,
                        pre_vote=False,
                    ),
                )
            )
            return

        dirty = False
        if req.term > self._current_term:
            dirty = self._become_follower(req.term, leader_id=None, effects=effects)

        can_vote = self._node_id in self._voters and (
            self._voted_for is None or self._voted_for == req.candidate_id
        )
        up_to_date = self._is_log_up_to_date(req.last_log_index, req.last_log_term)
        grant = can_vote and up_to_date

        if grant:
            if self._voted_for != req.candidate_id:
                self._voted_for = req.candidate_id
                dirty = True
            # Figure 2: reset our election timer ONLY when we actually grant a vote. If we
            # reset it on rejections too, a node with an outdated log could keep nagging us
            # and stop us from ever starting our own election.
            self._arm_election_timer(effects)

        if dirty:
            # Save updated term/vote to disk BEFORE replying to the candidate.
            effects.insert(0, PersistEffect(hard_state=self.hard_state))

        effects.append(
            SendRpcEffect(
                peer_id=sender,
                message=RequestVoteResponse(
                    term=self._current_term,
                    vote_granted=grant,
                    pre_vote=False,
                ),
            )
        )

    def _handle_request_vote_response(
        self,
        now_ms: int,
        sender: NodeId,
        resp: RequestVoteResponse,
        effects: list[RaftEffect],
    ) -> None:
        if resp.term > self._current_term:
            dirty = self._become_follower(resp.term, leader_id=None, effects=effects)
            if dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            self._arm_election_timer(effects)
            return

        if resp.pre_vote:
            if not self._pre_voting or not resp.vote_granted or sender not in self._voters:
                return
            self._pre_votes_granted.add(sender)
            if len(self._pre_votes_granted) >= self._quorum():
                self._start_election(now_ms, effects)
            return

        if resp.term < self._current_term or self._role is not Role.CANDIDATE:
            return
        if not resp.vote_granted or sender not in self._voters:
            return

        self._votes_granted.add(sender)
        if len(self._votes_granted) >= self._quorum():
            self._become_leader(now_ms, effects)

    def _handle_append_entries(
        self,
        now_ms: int,
        sender: NodeId,
        req: AppendEntriesRequest,
        effects: list[RaftEffect],
    ) -> None:
        """Handle leader heartbeat / log replication (Figure 2)."""
        if req.term < self._current_term:
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=AppendEntriesResponse(term=self._current_term, success=False),
                )
            )
            return

        hs_dirty = self._become_follower(req.term, leader_id=req.leader_id, effects=effects)
        self._last_leader_contact_ms = now_ms
        self._arm_election_timer(effects)

        # If a delayed message starts earlier than our local snapshot, skip any entries we
        # already compacted away (or reply right away if the whole batch is already inside it).
        prev_log_index = req.prev_log_index
        prev_log_term = req.prev_log_term
        entries = req.entries
        snap_idx = self._snapshot_index()
        if prev_log_index < snap_idx:
            last_in_req = prev_log_index + len(entries)
            if last_in_req <= snap_idx:
                if hs_dirty:
                    effects.insert(0, PersistEffect(hard_state=self.hard_state))
                effects.append(
                    SendRpcEffect(
                        peer_id=sender,
                        message=AppendEntriesResponse(
                            term=self._current_term,
                            success=True,
                            match_index=snap_idx,
                            heartbeat_ctx=req.heartbeat_ctx,
                        ),
                    )
                )
                return
            skip = snap_idx - prev_log_index
            prev_log_index = snap_idx
            prev_log_term = entries[skip - 1].term
            entries = entries[skip:]

        # Check that our log matches the leader at prev_log_index (Figure 2 #2).
        # When it doesn't match, include a hint so the leader can jump back quickly instead of
        # stepping backwards one entry per round-trip (Students' Guide):
        # Case A: our log is too short -> tell the leader the next index we actually need.
        if prev_log_index > self._last_log_index():
            if hs_dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=AppendEntriesResponse(
                        term=self._current_term,
                        success=False,
                        conflict_term=None,
                        conflict_index=self._last_log_index() + 1,
                        heartbeat_ctx=req.heartbeat_ctx,
                    ),
                )
            )
            return

        # Case B: we have an entry at prev_log_index, but from a different term -> tell the
        # leader that conflicting term and the first index where it starts in our log.
        if self._term_at(prev_log_index) != prev_log_term:
            conflict_term = self._term_at(prev_log_index)
            first_idx = prev_log_index
            min_idx = snap_idx + 1
            while first_idx > min_idx and self._term_at(first_idx - 1) == conflict_term:
                first_idx -= 1
            if hs_dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=AppendEntriesResponse(
                        term=self._current_term,
                        success=False,
                        conflict_term=conflict_term,
                        conflict_index=first_idx,
                        heartbeat_ctx=req.heartbeat_ctx,
                    ),
                )
            )
            return

        # Merge incoming entries (Figure 2 #3/#4):
        # NEVER blindly chop off extra entries past the end of this message! If an older,
        # shorter message (like an empty heartbeat) arrives late out of order, chopping the tail
        # would erase already-committed entries. Only delete from the first index where an
        # existing entry actually has a *different* term than the leader's entry.
        truncate_from: LogIndex | None = None
        entries_to_append: tuple[LogEntry, ...] = ()
        for offset, entry in enumerate(entries):
            idx = prev_log_index + 1 + offset
            if idx <= self._last_log_index():
                if self._term_at(idx) != entry.term:
                    truncate_from = idx
                    del self._log[self._offset(idx) :]
                    entries_to_append = entries[offset:]
                    self._log.extend(entries_to_append)
                    break
            else:
                entries_to_append = entries[offset:]
                self._log.extend(entries_to_append)
                break

        if hs_dirty or truncate_from is not None or entries_to_append:
            if truncate_from is not None or entries_to_append:
                self._recompute_config_from_log()
            effects.insert(
                0,
                PersistEffect(
                    hard_state=self.hard_state if hs_dirty else None,
                    truncate_from=truncate_from,
                    entries=entries_to_append,
                ),
            )

        # Figure 2 #5: only advance commit_index up to last_new_index (the end of what THIS
        # message verified), never past it — extra entries further down our log might still be
        # stale entries from an old leader that haven't been checked yet.
        last_new_index = prev_log_index + len(entries)
        if req.leader_commit > self._commit_index:
            target_commit = min(req.leader_commit, last_new_index)
            if target_commit > self._commit_index:
                self._commit_index = target_commit
                self._apply_committed(effects)

        effects.append(
            SendRpcEffect(
                peer_id=sender,
                message=AppendEntriesResponse(
                    term=self._current_term,
                    success=True,
                    match_index=last_new_index,
                    heartbeat_ctx=req.heartbeat_ctx,
                ),
            )
        )

    def _handle_append_entries_response(
        self,
        now_ms: int,
        sender: NodeId,
        resp: AppendEntriesResponse,
        effects: list[RaftEffect],
    ) -> None:
        """Handle a follower's reply: advance commit_index on success, or step back on mismatch."""
        if resp.term > self._current_term:
            dirty = self._become_follower(resp.term, leader_id=None, effects=effects)
            if dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            self._arm_election_timer(effects)
            return

        if resp.term < self._current_term or self._role is not Role.LEADER:
            return
        if sender not in self._next_index:
            return

        # Any reply in our current term from a voting peer — even a log-mismatch rejection —
        # proves that peer still accepts us as leader, so it counts for Check-Quorum & ReadIndex.
        self._peer_last_ack_ms[sender] = now_ms

        if resp.success:
            # Peer confirmed it matches our log -> safe to enable pipelining for future writes.
            self._peer_probing[sender] = False
            inflight = self._inflight.get(sender)
            if inflight:
                while inflight and inflight[0] <= resp.match_index:
                    inflight.popleft()

            notified: set[NodeId] = set()
            # Only move match_index forward so an out-of-order older reply never pulls it back.
            if resp.match_index > self._match_index[sender]:
                self._match_index[sender] = min(resp.match_index, self._last_log_index())
                self._next_index[sender] = max(
                    self._next_index[sender],
                    self._match_index[sender] + 1,
                )
                if self._maybe_advance_commit_index(effects):
                    notified = self._notify_commit_to_peers(effects)
                    # Dissertation §4.2.2: step down once our own removal has committed.
                    if self._role is Role.LEADER and self._node_id not in self._voters:
                        self._become_follower(self._current_term, leader_id=None, effects=effects)
                        return

            # If this peer still has unsent entries waiting (e.g. its in-flight window just
            # opened up or it just exited probe mode), or its pipeline just drained while
            # commit_index moved ahead of what we last sent it, send the follow-up right away.
            if sender not in notified and (
                self._next_index[sender] <= self._last_log_index()
                or (
                    not self._inflight.get(sender)
                    and self._peer_commit_sent.get(sender, 0) < self._commit_index
                )
            ):
                self._send_append_entries(sender, effects)

            self._record_read_index_ack(sender, resp.heartbeat_ctx, effects)
            return

        # Log mismatch still confirms we are leader in this term for ReadIndex (§6.4).
        self._record_read_index_ack(sender, resp.heartbeat_ctx, effects)

        # Fast backtracking (Students' Guide): jump next_index back using the follower's hint:
        #   1. Follower reported a conflicting term: if we also have that term, jump right
        #      after our last entry of it; otherwise skip that whole term to conflict_index.
        #   2. Follower's log was simply shorter: jump directly to conflict_index (its len + 1).
        #   3. No hints provided: fall back to stepping back by 1.
        if resp.conflict_term is not None and resp.conflict_index is not None:
            last_with_term: LogIndex | None = None
            for idx in range(self._last_log_index(), self._snapshot_index(), -1):
                if self._term_at(idx) == resp.conflict_term:
                    last_with_term = idx
                    break
            new_next = last_with_term + 1 if last_with_term is not None else resp.conflict_index
        elif resp.conflict_index is not None:
            new_next = resp.conflict_index
        else:
            new_next = self._next_index[sender] - 1

        # Never step back past entries the follower already confirmed (match_index + 1).
        new_next = max(self._match_index[sender] + 1, min(new_next, self._last_log_index() + 1))
        if new_next < self._next_index[sender]:
            # Switch back to probe mode and clear stale in-flight tracking while backtracking.
            self._peer_probing[sender] = True
            inflight = self._inflight.get(sender)
            if inflight is not None:
                inflight.clear()
            self._next_index[sender] = new_next
            self._send_append_entries(sender, effects)

    def _handle_install_snapshot(
        self,
        now_ms: int,
        sender: NodeId,
        req: InstallSnapshotRequest,
        effects: list[RaftEffect],
    ) -> None:
        """Receive a snapshot from the leader (possibly in chunks) and catch up (Figure 13)."""
        if req.term < self._current_term:
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(term=self._current_term, last_included_index=0),
                )
            )
            return

        hs_dirty = self._become_follower(req.term, leader_id=req.leader_id, effects=effects)
        self._last_leader_contact_ms = now_ms
        self._arm_election_timer(effects)

        # Figure 13 #2-#5: reassemble chunked snapshot bytes. offset == 0 starts a fresh buffer;
        # follow-up chunks must belong to the same snapshot and arrive right where the last ended.
        meta = (req.last_included_index, req.last_included_term)
        if req.offset == 0:
            self._incoming_snapshot_meta = meta
            self._incoming_snapshot_buf = bytearray(req.data)
        elif self._incoming_snapshot_meta == meta and req.offset == len(
            self._incoming_snapshot_buf
        ):
            self._incoming_snapshot_buf.extend(req.data)
        else:
            if hs_dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(term=self._current_term, last_included_index=0),
                )
            )
            return

        if not req.done:
            if hs_dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(term=self._current_term, last_included_index=0),
                )
            )
            return

        full_data = bytes(self._incoming_snapshot_buf)
        self._incoming_snapshot_meta = None
        self._incoming_snapshot_buf = bytearray()

        # Ignore an older snapshot if we have already committed at or past its index (a late
        # network message must never roll our app state backwards).
        if req.last_included_index <= self._commit_index:
            if hs_dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            effects.append(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(
                        term=self._current_term,
                        last_included_index=max(self._snapshot_index(), self._commit_index),
                    ),
                )
            )
            return

        snap = Snapshot(
            last_included_index=req.last_included_index,
            last_included_term=req.last_included_term,
            data=full_data,
            voters=req.voters,
        )

        # Figure 13 #6 vs #7: if our log already matches the snapshot's last entry (same index
        # and term), keep any newer log entries after it; otherwise throw away our whole log.
        if (
            self._snapshot_index() <= snap.last_included_index <= self._last_log_index()
            and self._term_at(snap.last_included_index) == snap.last_included_term
        ):
            tail = self._log[self._offset(snap.last_included_index) + 1 :]
        else:
            tail = []

        self._log = [
            LogEntry(
                index=snap.last_included_index,
                term=snap.last_included_term,
                kind=EntryKind.NOOP,
            ),
            *tail,
        ]
        self._snapshot = snap
        self._commit_index = snap.last_included_index
        self._last_applied = snap.last_included_index
        self._last_applied_command_index = snap.last_included_index
        self._recompute_config_from_log()

        # Save the snapshot to disk BEFORE loading it into the app or replying to the leader.
        effects.insert(
            0,
            PersistEffect(
                hard_state=self.hard_state if hs_dirty else None,
                snapshot=snap,
            ),
        )
        effects.append(InstallSnapshotEffect(snapshot=snap))
        effects.append(
            SendRpcEffect(
                peer_id=sender,
                message=InstallSnapshotResponse(
                    term=self._current_term,
                    last_included_index=snap.last_included_index,
                ),
            )
        )

    def _handle_install_snapshot_response(
        self,
        now_ms: int,
        sender: NodeId,
        resp: InstallSnapshotResponse,
        effects: list[RaftEffect],
    ) -> None:
        """Update peer progress after it installs our snapshot, then send any newer log entries."""
        if resp.term > self._current_term:
            dirty = self._become_follower(resp.term, leader_id=None, effects=effects)
            if dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            self._arm_election_timer(effects)
            return

        if resp.term < self._current_term or self._role is not Role.LEADER:
            return
        if sender not in self._next_index:
            return

        self._peer_last_ack_ms[sender] = now_ms

        if resp.last_included_index > self._match_index[sender]:
            self._peer_probing[sender] = False
            inflight = self._inflight.get(sender)
            if inflight is not None:
                inflight.clear()
            self._match_index[sender] = min(resp.last_included_index, self._last_log_index())
            self._next_index[sender] = max(
                self._next_index[sender],
                self._match_index[sender] + 1,
            )
            if self._next_index[sender] <= self._last_log_index():
                self._send_append_entries(sender, effects)
