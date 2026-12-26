"""Pure sans-I/O Raft consensus state machine (events -> effects)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from raft.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    EntryKind,
    HardState,
    LogEntry,
    LogIndex,
    NodeId,
    NodeStatus,
    PersistedState,
    RequestVoteRequest,
    RequestVoteResponse,
    Role,
    RpcMessage,
    Term,
)


@dataclass(frozen=True, slots=True)
class RaftConfig:
    """Timing and protocol options for a Raft node."""

    election_timeout_min_ms: int = 150
    election_timeout_max_ms: int = 300
    heartbeat_interval_ms: int = 50
    pre_vote: bool = True

    def __post_init__(self) -> None:
        if self.heartbeat_interval_ms <= 0:
            raise ValueError("heartbeat_interval_ms must be > 0")
        if self.election_timeout_min_ms <= self.heartbeat_interval_ms:
            raise ValueError("election_timeout_min_ms must be > heartbeat_interval_ms")
        if self.election_timeout_max_ms < self.election_timeout_min_ms:
            raise ValueError("election_timeout_max_ms must be >= election_timeout_min_ms")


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


RaftEvent = (
    StartEvent
    | ElectionTimeoutEvent
    | HeartbeatTimeoutEvent
    | RpcReceivedEvent
    | ClientProposalEvent
    | ReadBarrierEvent
)


# --- Output Effects ---


@dataclass(frozen=True, slots=True)
class PersistEffect:
    """Atomic persistence update; MUST complete before any subsequent SendRpcEffect."""

    hard_state: HardState | None = None
    truncate_from: LogIndex | None = None
    entries: tuple[LogEntry, ...] = ()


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


RaftEffect = (
    PersistEffect
    | SendRpcEffect
    | ResetElectionTimerEffect
    | CancelElectionTimerEffect
    | ResetHeartbeatTimerEffect
    | CancelHeartbeatTimerEffect
    | ApplyEntriesEffect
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

        # 1-indexed log with sentinel at index 0, term 0.
        self._log: list[LogEntry] = [LogEntry(index=0, term=0, kind=EntryKind.NOOP)]
        if persisted is not None:
            self._current_term: Term = persisted.hard_state.current_term
            self._voted_for: NodeId | None = persisted.hard_state.voted_for
            for expected_idx, entry in enumerate(persisted.entries, start=1):
                if entry.index != expected_idx:
                    raise ValueError(
                        f"Persisted log entries must be contiguous 1..N; "
                        f"expected index {expected_idx}, got {entry.index}"
                    )
                self._log.append(entry)
        else:
            self._current_term = 0
            self._voted_for = None

        self._role: Role = Role.FOLLOWER
        self._leader_id: NodeId | None = None
        self._pre_voting: bool = False
        self._commit_index: LogIndex = 0
        self._last_applied: LogIndex = 0

        self._next_index: dict[NodeId, LogIndex] = {}
        self._match_index: dict[NodeId, LogIndex] = {}
        self._votes_granted: set[NodeId] = set()
        self._pre_votes_granted: set[NodeId] = set()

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
                    self._broadcast_heartbeats(effects)
                    self._arm_heartbeat_timer(effects)
            case RpcReceivedEvent():
                self._handle_rpc(event.now_ms, event.sender, event.message, effects)
            case ClientProposalEvent() | ReadBarrierEvent():
                raise NotImplementedError("Client proposals and read barriers arrive in Slice 2+")
        return effects

    # --- Internal helpers ---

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

        # Persist BEFORE sending any RequestVote RPC.
        effects.insert(0, PersistEffect(hard_state=self.hard_state))

        if len(self._votes_granted) >= self._quorum():
            self._become_leader(now_ms, effects)
            return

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

    def _become_leader(self, now_ms: int, effects: list[RaftEffect]) -> None:
        self._role = Role.LEADER
        self._leader_id = self._node_id
        self._pre_voting = False
        self._votes_granted.clear()
        self._pre_votes_granted.clear()
        self._last_leader_contact_ms = now_ms

        next_idx = self._last_log_index() + 1
        self._next_index = dict.fromkeys(self._peers, next_idx)
        self._match_index = dict.fromkeys(self._peers, 0)

        self._election_timer_id += 1
        effects.append(CancelElectionTimerEffect())
        self._broadcast_heartbeats(effects)
        self._arm_heartbeat_timer(effects)

    def _broadcast_heartbeats(self, effects: list[RaftEffect]) -> None:
        last_idx = self._last_log_index()
        last_term = self._last_log_term()
        req = AppendEntriesRequest(
            term=self._current_term,
            leader_id=self._node_id,
            prev_log_index=last_idx,
            prev_log_term=last_term,
            entries=(),
            leader_commit=self._commit_index,
        )
        for peer in self._peers:
            effects.append(SendRpcEffect(peer_id=peer, message=req))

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
                self._handle_append_entries_response(message, effects)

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

        dirty = self._become_follower(req.term, leader_id=req.leader_id, effects=effects)
        self._last_leader_contact_ms = now_ms
        self._arm_election_timer(effects)

        if dirty:
            effects.insert(0, PersistEffect(hard_state=self.hard_state))

        # Slice 1 handles leader heartbeats; Slice 2 adds log consistency & replication.
        effects.append(
            SendRpcEffect(
                peer_id=sender,
                message=AppendEntriesResponse(
                    term=self._current_term,
                    success=True,
                    match_index=self._last_log_index(),
                ),
            )
        )

    def _handle_append_entries_response(
        self,
        resp: AppendEntriesResponse,
        effects: list[RaftEffect],
    ) -> None:
        if resp.term > self._current_term:
            dirty = self._become_follower(resp.term, leader_id=None, effects=effects)
            if dirty:
                effects.insert(0, PersistEffect(hard_state=self.hard_state))
            self._arm_election_timer(effects)
