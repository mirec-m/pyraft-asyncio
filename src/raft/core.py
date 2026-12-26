"""Pure sans-I/O Raft consensus state machine (events -> effects)."""

from __future__ import annotations

import random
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

    def __post_init__(self) -> None:
        if self.heartbeat_interval_ms <= 0:
            raise ValueError("heartbeat_interval_ms must be > 0")
        if self.election_timeout_min_ms <= self.heartbeat_interval_ms:
            raise ValueError("election_timeout_min_ms must be > heartbeat_interval_ms")
        if self.election_timeout_max_ms < self.election_timeout_min_ms:
            raise ValueError("election_timeout_max_ms must be >= election_timeout_min_ms")
        if self.snapshot_threshold_entries is not None and self.snapshot_threshold_entries <= 0:
            raise ValueError("snapshot_threshold_entries must be > 0")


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
    """Client command submission (implemented in Slice 2+)."""

    now_ms: int
    proposal_id: int
    command: bytes


@dataclass(frozen=True, slots=True)
class ReadBarrierEvent:
    """Linearizable read barrier request (implemented in Slice 3+)."""

    now_ms: int
    barrier_id: int


@dataclass(frozen=True, slots=True)
class TakeSnapshotEvent:
    """Compact committed log entries up through last_included_index into a snapshot (§7)."""

    now_ms: int
    last_included_index: LogIndex
    data: bytes


RaftEvent = (
    StartEvent
    | ElectionTimeoutEvent
    | HeartbeatTimeoutEvent
    | RpcReceivedEvent
    | ClientProposalEvent
    | ReadBarrierEvent
    | TakeSnapshotEvent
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
)


class RaftCore:
    """Pure synchronous, deterministic Raft state machine."""

    def __init__(
        self,
        node_id: NodeId,
        peers: Sequence[NodeId],
        config: RaftConfig | None = None,
        persisted: PersistedState | None = None,
        rng: random.Random | None = None,
    ) -> None:
        peer_tuple = tuple(peers)
        if node_id in peer_tuple:
            raise ValueError(f"node_id {node_id!r} must not appear in peers")
        if len(set(peer_tuple)) != len(peer_tuple):
            raise ValueError("peers must contain unique node IDs")

        self._node_id = node_id
        self._peers = peer_tuple
        self._config = config if config is not None else RaftConfig()
        self._rng = rng if rng is not None else random.Random()

        # Log starts with sentinel at log[0] = (snapshot_index, snapshot_term).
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

        self._role: Role = Role.FOLLOWER
        self._leader_id: NodeId | None = None
        self._pre_voting: bool = False
        snap_idx = self._log[0].index
        self._commit_index: LogIndex = snap_idx
        self._last_applied: LogIndex = snap_idx

        self._next_index: dict[NodeId, LogIndex] = {}
        self._match_index: dict[NodeId, LogIndex] = {}
        self._votes_granted: set[NodeId] = set()
        self._pre_votes_granted: set[NodeId] = set()
        self._pending_proposals: dict[LogIndex, tuple[Term, int]] = {}
        self._pending_read_barriers: dict[LogIndex, tuple[Term, int]] = {}
        self._last_applied_command_index: LogIndex = snap_idx
        self._incoming_snapshot_meta: tuple[LogIndex, Term] | None = None
        self._incoming_snapshot_buf: bytearray = bytearray()

        self._election_timer_id: int = 0
        self._heartbeat_timer_id: int = 0
        self._last_leader_contact_ms: int | None = None

    @property
    def node_id(self) -> NodeId:
        return self._node_id

    @property
    def peers(self) -> tuple[NodeId, ...]:
        return self._peers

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
        )

    def step(self, event: RaftEvent) -> list[RaftEffect]:
        """Process a single event synchronously and return ordered side effects."""
        effects: list[RaftEffect] = []
        match event:
            case StartEvent():
                self._arm_election_timer(effects)
            case ElectionTimeoutEvent():
                if event.timer_id == self._election_timer_id and self._role is not Role.LEADER:
                    if self._config.pre_vote and self._peers:
                        self._start_pre_vote(effects)
                    else:
                        self._start_election(event.now_ms, effects)
            case HeartbeatTimeoutEvent():
                if event.timer_id == self._heartbeat_timer_id and self._role is Role.LEADER:
                    self._send_append_entries_to_all(effects)
                    self._arm_heartbeat_timer(effects)
            case RpcReceivedEvent():
                self._handle_rpc(event.now_ms, event.sender, event.message, effects)
            case ClientProposalEvent():
                self._handle_client_proposal(event, effects)
            case ReadBarrierEvent():
                self._handle_read_barrier(event, effects)
            case TakeSnapshotEvent():
                self._handle_take_snapshot(event, effects)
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
        return (len(self._peers) + 1) // 2 + 1

    def _is_log_up_to_date(self, last_log_index: LogIndex, last_log_term: Term) -> bool:
        """Raft §5.4.1 log up-to-dateness check."""
        my_term = self._last_log_term()
        if last_log_term != my_term:
            return last_log_term > my_term
        return last_log_index >= self._last_log_index()

    def _has_recent_leader(self, now_ms: int) -> bool:
        """True if leader contact occurred within election_timeout_min_ms (Pre-Vote §9.6)."""
        if self._role is Role.LEADER:
            return True
        if self._last_leader_contact_ms is None:
            return False
        return (now_ms - self._last_leader_contact_ms) < self._config.election_timeout_min_ms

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
        """Transition to FOLLOWER; returns True if durable HardState changed."""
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
        return dirty

    def _start_pre_vote(self, effects: list[RaftEffect]) -> None:
        """Initiate §9.6 Pre-Vote round without incrementing current_term or persisting."""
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
        """Transition to CANDIDATE, persist term+vote, and request votes (Figure 2)."""
        self._current_term += 1
        self._role = Role.CANDIDATE
        self._leader_id = None
        self._pre_voting = False
        self._voted_for = self._node_id
        self._votes_granted = {self._node_id}
        self._pre_votes_granted.clear()

        if len(self._votes_granted) >= self._quorum():
            self._become_leader(now_ms, effects, hard_state_dirty=True)
            return

        # Persist BEFORE sending any RequestVote RPC.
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
        self._role = Role.LEADER
        self._leader_id = self._node_id
        self._pre_voting = False
        self._votes_granted.clear()
        self._pre_votes_granted.clear()
        self._last_leader_contact_ms = now_ms

        next_idx = self._last_log_index() + 1
        self._next_index = dict.fromkeys(self._peers, next_idx)
        self._match_index = dict.fromkeys(self._peers, 0)

        noop_entries: tuple[LogEntry, ...] = ()
        if self._config.append_noop_on_election:
            noop = LogEntry(
                index=self._last_log_index() + 1,
                term=self._current_term,
                kind=EntryKind.NOOP,
            )
            self._log.append(noop)
            noop_entries = (noop,)
            # Send the new NOOP immediately to all peers.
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

    def _send_append_entries(self, peer: NodeId, effects: list[RaftEffect]) -> None:
        next_idx = self._next_index[peer]
        if next_idx <= self._snapshot_index():
            assert self._snapshot is not None
            snap_req = InstallSnapshotRequest(
                term=self._current_term,
                leader_id=self._node_id,
                last_included_index=self._snapshot.last_included_index,
                last_included_term=self._snapshot.last_included_term,
                offset=0,
                data=self._snapshot.data,
                done=True,
            )
            effects.append(SendRpcEffect(peer_id=peer, message=snap_req))
            return

        prev_idx = next_idx - 1
        prev_term = self._term_at(prev_idx)
        entries = self._entries_from(next_idx)
        req = AppendEntriesRequest(
            term=self._current_term,
            leader_id=self._node_id,
            prev_log_index=prev_idx,
            prev_log_term=prev_term,
            entries=entries,
            leader_commit=self._commit_index,
        )
        effects.append(SendRpcEffect(peer_id=peer, message=req))

    def _send_append_entries_to_all(self, effects: list[RaftEffect]) -> None:
        for peer in self._peers:
            self._send_append_entries(peer, effects)

    def _maybe_advance_commit_index(self, effects: list[RaftEffect]) -> bool:
        """Advance commit_index only for entries from current_term (Figure 8 rule)."""
        quorum = self._quorum()
        for n in range(self._last_log_index(), self._commit_index, -1):
            if self._term_at(n) != self._current_term:
                continue
            replicated = 1 + sum(1 for peer in self._peers if self._match_index[peer] >= n)
            if replicated >= quorum:
                self._commit_index = n
                self._apply_committed(effects)
                return True
        return False

    def _apply_committed(self, effects: list[RaftEffect]) -> None:
        if self._commit_index <= self._last_applied:
            return
        start_off = self._offset(self._last_applied + 1)
        end_off = self._offset(self._commit_index) + 1
        to_apply = tuple(self._log[start_off:end_off])
        self._last_applied = self._commit_index
        effects.append(ApplyEntriesEffect(entries=to_apply))
        for entry in to_apply:
            if entry.kind is EntryKind.COMMAND:
                self._last_applied_command_index = entry.index
            pending = self._pending_proposals.pop(entry.index, None)
            if pending is not None:
                expected_term, proposal_id = pending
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
        if self._role is not Role.LEADER:
            effects.append(
                RejectProposalEffect(
                    proposal_id=event.proposal_id,
                    reason="not_leader",
                    leader_id=self._leader_id,
                )
            )
            return

        entry = LogEntry(
            index=self._last_log_index() + 1,
            term=self._current_term,
            kind=EntryKind.COMMAND,
            command=event.command,
        )
        self._log.append(entry)
        self._pending_proposals[entry.index] = (entry.term, event.proposal_id)
        effects.insert(0, PersistEffect(entries=(entry,)))

        if self._quorum() == 1:
            self._maybe_advance_commit_index(effects)
            return
        self._send_append_entries_to_all(effects)

    def _handle_take_snapshot(
        self,
        event: TakeSnapshotEvent,
        effects: list[RaftEffect],
    ) -> None:
        idx = event.last_included_index
        if idx <= self._snapshot_index():
            return
        if idx > self._last_applied:
            raise ValueError(f"Cannot snapshot beyond last_applied: {idx} > {self._last_applied}")
        snap_term = self._term_at(idx)
        snap = Snapshot(last_included_index=idx, last_included_term=snap_term, data=event.data)
        tail = self._log[self._offset(idx) + 1 :]
        self._log = [LogEntry(index=idx, term=snap_term, kind=EntryKind.NOOP), *tail]
        self._snapshot = snap
        effects.insert(0, PersistEffect(snapshot=snap))

    def _handle_take_snapshot(
        self,
        event: TakeSnapshotEvent,
        effects: list[RaftEffect],
    ) -> None:
        idx = event.last_included_index
        if idx <= self._snapshot_index():
            return
        if idx > self._last_applied:
            raise ValueError(
                f"Cannot snapshot beyond last_applied: {idx} > {self._last_applied}"
            )
        snap_term = self._term_at(idx)
        snap = Snapshot(last_included_index=idx, last_included_term=snap_term, data=event.data)
        tail = self._log[self._offset(idx) + 1 :]
        self._log = [LogEntry(index=idx, term=snap_term, kind=EntryKind.NOOP), *tail]
        self._snapshot = snap
        effects.insert(0, PersistEffect(snapshot=snap))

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
                self._handle_append_entries_response(sender, message, effects)
            case InstallSnapshotRequest():
                self._handle_install_snapshot(now_ms, sender, message, effects)
            case InstallSnapshotResponse():
                self._handle_install_snapshot_response(sender, message, effects)

    def _handle_request_vote(
        self,
        now_ms: int,
        sender: NodeId,
        req: RequestVoteRequest,
        effects: list[RaftEffect],
    ) -> None:
        if req.pre_vote:
            # Never mutate current_term, voted_for, or persist on Pre-Vote (§9.6).
            if self._has_recent_leader(now_ms):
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

        can_vote = self._voted_for is None or self._voted_for == req.candidate_id
        up_to_date = self._is_log_up_to_date(req.last_log_index, req.last_log_term)
        grant = can_vote and up_to_date

        if grant:
            if self._voted_for != req.candidate_id:
                self._voted_for = req.candidate_id
                dirty = True
            self._arm_election_timer(effects)

        if dirty:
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
            if not self._pre_voting or not resp.vote_granted:
                return
            self._pre_votes_granted.add(sender)
            if len(self._pre_votes_granted) >= self._quorum():
                self._start_election(now_ms, effects)
            return

        if resp.term < self._current_term or self._role is not Role.CANDIDATE:
            return
        if not resp.vote_granted:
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

        # Handle stale/overlapping AppendEntries reaching behind our snapshot boundary.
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
                        ),
                    )
                )
                return
            skip = snap_idx - prev_log_index
            prev_log_index = snap_idx
            prev_log_term = entries[skip - 1].term
            entries = entries[skip:]

        # Consistency check at prev_log_index with fast-backtrack conflict hints.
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
                    ),
                )
            )
            return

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
                    ),
                )
            )
            return

        # Append only new/conflicting entries; preserve matching longer suffix on reordered RPCs.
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
            effects.insert(
                0,
                PersistEffect(
                    hard_state=self.hard_state if hs_dirty else None,
                    truncate_from=truncate_from,
                    entries=entries_to_append,
                ),
            )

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
                ),
            )
        )

    def _handle_append_entries_response(
        self,
        sender: NodeId,
        resp: AppendEntriesResponse,
        effects: list[RaftEffect],
    ) -> None:
        if resp.term > self._current_term:
            dirty = self._become_follower(resp.term, leader_id=None, effects=effects)
            if dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            self._arm_election_timer(effects)
            return

        if resp.term < self._current_term or self._role is not Role.LEADER:
            return

        if resp.success:
            if resp.match_index > self._match_index[sender]:
                self._match_index[sender] = min(resp.match_index, self._last_log_index())
                self._next_index[sender] = max(
                    self._next_index[sender],
                    self._match_index[sender] + 1,
                )
                if self._maybe_advance_commit_index(effects):
                    self._send_append_entries_to_all(effects)
            return

        # Rejection: 3-case fast backtracking (XLen / XTerm / XIndex / fallback).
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

        new_next = max(self._match_index[sender] + 1, min(new_next, self._last_log_index() + 1))
        if new_next < self._next_index[sender]:
            self._next_index[sender] = new_next
            self._send_append_entries(sender, effects)

    def _handle_install_snapshot(
        self,
        now_ms: int,
        sender: NodeId,
        req: InstallSnapshotRequest,
        effects: list[RaftEffect],
    ) -> None:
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

        # Figure 13 chunk reassembly.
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

        # Ignore stale snapshot that does not advance past already committed state.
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
        )

        # Figure 13 #6/#7: retain matching suffix if present, otherwise discard entire log.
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
        sender: NodeId,
        resp: InstallSnapshotResponse,
        effects: list[RaftEffect],
    ) -> None:
        if resp.term > self._current_term:
            dirty = self._become_follower(resp.term, leader_id=None, effects=effects)
            if dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            self._arm_election_timer(effects)
            return

        if resp.term < self._current_term or self._role is not Role.LEADER:
            return

        if resp.last_included_index > self._match_index[sender]:
            self._match_index[sender] = min(resp.last_included_index, self._last_log_index())
            self._next_index[sender] = max(
                self._next_index[sender],
                self._match_index[sender] + 1,
            )
            if self._next_index[sender] <= self._last_log_index():
                self._send_append_entries(sender, effects)
