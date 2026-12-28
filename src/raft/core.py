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
     ``voted_for``, log entries, or a snapshot change, ``_StepContext.finalize()`` inserts a
     single atomic ``PersistEffect`` at index 0 so the caller flushes it to disk *before*
     sending any network messages or replacing the app's state.
  2. **Apply to the app before answering clients**: ``ApplyEntriesEffect`` always comes before
     ``ProposalCommittedEffect``, ``ReadBarrierReadyEffect``, or
     ``ConfigChangeCommittedEffect`` so the app has already run the command before the client's
     ``await`` returns.

Spec references cited in comments below:
  - **Paper**: Ongaro & Ousterhout (2014), *In Search of an Understandable Consensus Algorithm
    (Extended Version)* — Figures 2, 7, 8, 13 and §§5, 7, 8, 9.6.
  - **Dissertation**: Ongaro (2014), *Consensus: Bridging Theory and Practice* — §4.1 (adding
    or removing one server at a time), §4.2.2 (leader removing itself), §4.2.3 (ignoring
    disruptive RequestVote from removed servers), §6.4 (ReadIndex), §9.6 (Pre-Vote and
    Check-Quorum), plus the July 2015 membership-change erratum.
  - **Students' Guide**: Jon Gjengset / MIT 6.824 *Students' Guide to Raft* — fast log conflict
    skipping and safely handling out-of-order ``AppendEntries`` messages.
"""

from __future__ import annotations

import logging
import random
from collections import deque
from collections.abc import Sequence
from typing import assert_never

from raft._state import _LeaderState, _RaftLog, _SnapshotReceiver, _StepContext
from raft.events import (
    ApplyEntriesEffect,
    CancelElectionTimerEffect,
    CancelHeartbeatTimerEffect,
    ClientProposalBatchEvent,
    ClientProposalEvent,
    ConfigChangeCommittedEffect,
    ConfigChangeEvent,
    ConfigRejectReason,
    ElectionTimeoutEvent,
    HeartbeatTimeoutEvent,
    InstallSnapshotEffect,
    PersistEffect,
    ProposalCommittedEffect,
    RaftConfig,
    RaftEffect,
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
    decode_voters,
    encode_voters,
)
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
    "RaftCore",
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


class RaftCore:
    """Pure synchronous, deterministic Raft consensus state machine.

    Feed events via ``step(event)`` and execute the returned ``RaftEffect`` list in order.
    """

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
        if not node_id:
            raise ValueError("node_id must be non-empty")
        peer_tuple = tuple(peers)
        if any(not p for p in peer_tuple):
            raise ValueError("peers must contain non-empty node IDs")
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

        self._log_state = _RaftLog(persisted)
        if persisted is not None:
            self._current_term: Term = persisted.hard_state.current_term
            self._voted_for: NodeId | None = persisted.hard_state.voted_for
        else:
            self._current_term = 0
            self._voted_for = None

        # In-memory Raft state (Figure 2). commit_index and last_applied start at snap_idx
        # because everything inside a saved snapshot is already committed and has already been
        # loaded into the app's StateMachine before RaftCore starts.
        self._role: Role = Role.FOLLOWER
        self._leader_id: NodeId | None = None
        self._pre_voting: bool = False
        snap_idx = self._log_state.snapshot_index
        self._commit_index: LogIndex = snap_idx
        self._last_applied: LogIndex = snap_idx
        # Highest user COMMAND index applied so far (ignores internal NOOP/CONFIG entries).
        self._last_applied_command_index: LogIndex = snap_idx
        # Log index of the newest CONFIG entry (0 if still on the startup voter list).
        self._latest_config_index: LogIndex = 0

        self._leader: _LeaderState | None = None
        self._votes_granted: set[NodeId] = set()
        self._pre_votes_granted: set[NodeId] = set()
        self._snapshot_rx = _SnapshotReceiver(max_bytes=self._config.max_snapshot_bytes)

        # Ever-increasing timer generations (1, 2, 3...) so if an old, already-reset or cancelled
        # timer callback fires late from the event queue, step() recognizes it and ignores it.
        self._election_timer_generation: int = 0
        self._heartbeat_timer_generation: int = 0
        # When we last heard from a valid leader (used by Pre-Vote §9.6 & §4.2.3 lease guard).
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
        return self._log_state.all_entries()

    @property
    def hard_state(self) -> HardState:
        return HardState(current_term=self._current_term, voted_for=self._voted_for)

    @property
    def next_index(self) -> dict[NodeId, LogIndex]:
        return dict(self._leader.next_index) if self._leader is not None else {}

    @property
    def match_index(self) -> dict[NodeId, LogIndex]:
        return dict(self._leader.match_index) if self._leader is not None else {}

    @property
    def snapshot_index(self) -> LogIndex:
        return self._log_state.snapshot_index

    @property
    def snapshot_term(self) -> Term:
        return self._log_state.snapshot_term

    @property
    def snapshot(self) -> Snapshot | None:
        return self._log_state.snapshot

    def status(self) -> NodeStatus:
        """Return a read-only diagnostic snapshot of this node's current consensus state."""
        return NodeStatus(
            node_id=self._node_id,
            role=self._role,
            current_term=self._current_term,
            leader_id=self._leader_id,
            commit_index=self._commit_index,
            last_applied=self._last_applied,
            last_log_index=self._log_state.last_index,
            last_log_term=self._log_state.last_term,
            snapshot_index=self._log_state.snapshot_index,
            snapshot_term=self._log_state.snapshot_term,
            voters=self._voters,
        )

    def step(self, event: RaftEvent) -> list[RaftEffect]:
        """Process a single event synchronously and return ordered side effects."""
        ctx = _StepContext()
        match event:
            case StartEvent():
                self._arm_election_timer(ctx)
            case ElectionTimeoutEvent():
                # Ignore stale timer generations, leader ticks, and non-voting/removed nodes (a
                # node that is not in _voters must never start elections or bump cluster terms).
                if (
                    event.timer_generation == self._election_timer_generation
                    and self._role is not Role.LEADER
                    and self._node_id in self._voters
                ):
                    if self._config.pre_vote and self._peers:
                        self._start_pre_vote(ctx)
                    else:
                        self._start_election(event.now_ms, ctx)
            case HeartbeatTimeoutEvent():
                if (
                    event.timer_generation == self._heartbeat_timer_generation
                    and self._role is Role.LEADER
                ):
                    if self._check_quorum_lost(event.now_ms):
                        # Leader lost contact with a majority; step down quietly (§9.6).
                        self._become_follower(self._current_term, leader_id=None, ctx=ctx)
                        self._arm_election_timer(ctx)
                    else:
                        self._send_append_entries_to_all(ctx, force_heartbeat=True)
                        self._arm_heartbeat_timer(ctx)
            case RpcReceivedEvent():
                self._handle_rpc(event.now_ms, event.sender, event.message, ctx)
            case ClientProposalEvent():
                self._handle_client_proposal(event, ctx)
            case ClientProposalBatchEvent():
                self._handle_client_proposal_batch(event, ctx)
            case ReadBarrierEvent():
                self._handle_read_barrier(event, ctx)
            case TakeSnapshotEvent():
                self._handle_take_snapshot(event, ctx)
            case ConfigChangeEvent():
                self._handle_config_change(event, ctx)
            case _:
                assert_never(event)
        return ctx.finalize(self.hard_state)

    # --- Internal helpers ---

    def _quorum(self) -> int:
        return len(self._voters) // 2 + 1

    def _voters_at(self, target_index: LogIndex) -> tuple[NodeId, ...]:
        """Compute active voters as of target_index (used for snapshots)."""
        snap = self._log_state.snapshot
        voters = snap.voters if (snap is not None and snap.voters) else self._initial_voters
        for entry in self._log_state.real_entries():
            if entry.index > target_index:
                break
            if entry.kind is EntryKind.CONFIG:
                voters = decode_voters(entry.command)
        return voters

    def _apply_config(
        self,
        voters: tuple[NodeId, ...],
        cfg_idx: LogIndex,
        *,
        grace_now_ms: int | None = None,
    ) -> None:
        """Activate a new voter list and synchronize leader tracking maps if leading."""
        self._voters = voters
        self._peers = tuple(v for v in voters if v != self._node_id)
        self._latest_config_index = cfg_idx
        if self._leader is not None:
            self._leader.sync_peers(
                self._peers,
                self._voters,
                self._log_state.last_index + 1,
                grace_now_ms=grace_now_ms,
            )

    def _recompute_config_from_log(self, *, grace_now_ms: int | None = None) -> None:
        """Apply the latest voter list found in our snapshot + log.

        Per Dissertation §4.1, a node switches to a new voter list the moment the ``CONFIG``
        entry is added to its log — NOT when it commits. Re-scanning on startup, snapshot
        install, or truncation covering ``_latest_config_index`` automatically undoes an
        uncommitted config change if a new leader overwrites it.
        """
        snap = self._log_state.snapshot
        if snap is not None and snap.voters:
            voters = snap.voters
            cfg_idx = self._log_state.snapshot_index
        else:
            voters = self._initial_voters
            cfg_idx = 0
        for entry in self._log_state.real_entries():
            if entry.kind is EntryKind.CONFIG:
                voters = decode_voters(entry.command)
                cfg_idx = entry.index
        self._apply_config(voters, cfg_idx, grace_now_ms=grace_now_ms)

    def _is_log_up_to_date(self, last_log_index: LogIndex, last_log_term: Term) -> bool:
        """Raft §5.4.1: candidate's log is at least as up-to-date if its last term is higher,
        or terms match and its log is at least as long.
        """
        my_term = self._log_state.last_term
        if last_log_term != my_term:
            return last_log_term > my_term
        return last_log_index >= self._log_state.last_index

    def _has_recent_leader(self, now_ms: int) -> bool:
        """True if we heard from a valid leader within ``election_timeout_min_ms``.

        Uses ``min_ms`` (the shortest time any healthy follower can time out) so rejecting
        disruptive Pre-Votes or non-voter RequestVotes inside this window never delays real
        failovers.
        """
        if self._role is Role.LEADER:
            return True
        if self._last_leader_contact_ms is None:
            return False
        return (now_ms - self._last_leader_contact_ms) < self._config.election_timeout_min_ms

    def _check_quorum_lost(self, now_ms: int) -> bool:
        """Check-Quorum (§9.6): True if the leader hasn't heard from a majority recently.

        Uses ``election_timeout_max_ms`` (rather than ``min_ms``) to avoid false step-downs
        from brief network jitter while still stepping down a partitioned leader within one
        election window.
        """
        if not self._config.check_quorum or self._leader is None:
            return False
        window = self._config.election_timeout_max_ms
        # Give a brand-new leader one full timeout window before expecting peer replies.
        if (now_ms - self._leader.elected_at_ms) < window:
            return False
        active = 1 if self._node_id in self._voters else 0
        for peer in self._peers:
            last_ack = self._leader.peer_last_ack_ms.get(peer)
            if last_ack is not None and (now_ms - last_ack) < window:
                active += 1
        return active < self._quorum()

    def _next_election_timeout_ms(self) -> int:
        return self._rng.randint(
            self._config.election_timeout_min_ms,
            self._config.election_timeout_max_ms,
        )

    def _arm_election_timer(self, ctx: _StepContext) -> None:
        self._election_timer_generation += 1
        ctx.emit(
            ResetElectionTimerEffect(
                delay_ms=self._next_election_timeout_ms(),
                timer_generation=self._election_timer_generation,
            )
        )

    def _arm_heartbeat_timer(self, ctx: _StepContext) -> None:
        self._heartbeat_timer_generation += 1
        ctx.emit(
            ResetHeartbeatTimerEffect(
                delay_ms=self._config.heartbeat_interval_ms,
                timer_generation=self._heartbeat_timer_generation,
            )
        )

    def _become_follower(
        self,
        term: Term,
        leader_id: NodeId | None,
        ctx: _StepContext,
    ) -> None:
        """Step down to FOLLOWER, discarding leader state and rejecting pending client calls.

        Marks ``ctx.mark_hard_state_dirty()`` whenever ``current_term`` advances so ``step()``
        is guaranteed to emit a ``PersistEffect`` before any outbound RPCs.
        """
        prev_leader = self._leader
        if term > self._current_term:
            self._current_term = term
            self._voted_for = None
            ctx.mark_hard_state_dirty()
            self._snapshot_rx.reset()
        elif self._role is not Role.FOLLOWER:
            self._snapshot_rx.reset()

        self._role = Role.FOLLOWER
        self._leader_id = leader_id
        self._pre_voting = False
        self._votes_granted.clear()
        self._pre_votes_granted.clear()
        self._leader = None

        if prev_leader is not None:
            self._heartbeat_timer_generation += 1
            ctx.emit(CancelHeartbeatTimerEffect())
            for _, proposal_id in prev_leader.pending_proposals.values():
                ctx.emit(
                    RejectProposalEffect(
                        proposal_id=proposal_id,
                        reason="leadership_lost",
                        leader_id=leader_id,
                    )
                )
            for _, barrier_id in prev_leader.pending_read_barriers.values():
                ctx.emit(
                    RejectReadBarrierEffect(
                        barrier_id=barrier_id,
                        reason="leadership_lost",
                        leader_id=leader_id,
                    )
                )
            for barrier_id in prev_leader.read_index_waiting_commit:
                ctx.emit(
                    RejectReadBarrierEffect(
                        barrier_id=barrier_id,
                        reason="leadership_lost",
                        leader_id=leader_id,
                    )
                )
            for barrier_id in prev_leader.read_index_pending:
                ctx.emit(
                    RejectReadBarrierEffect(
                        barrier_id=barrier_id,
                        reason="leadership_lost",
                        leader_id=leader_id,
                    )
                )
            for _, change_id, _ in prev_leader.pending_config_changes.values():
                ctx.emit(
                    RejectConfigChangeEffect(
                        change_id=change_id,
                        reason="leadership_lost",
                        leader_id=leader_id,
                    )
                )

    def _start_pre_vote(self, ctx: _StepContext) -> None:
        """Run a §9.6 Pre-Vote check ("would you vote for me?") without bumping our term.

        Stays a FOLLOWER and writes nothing to disk (including when Pre-Vote replies arrive).
        If this node is cut off from a healthy cluster, peers say "no" without increasing
        anyone's term — preventing a reconnecting node from forcing unnecessary re-elections.
        """
        self._role = Role.FOLLOWER
        self._leader_id = None
        self._pre_voting = True
        self._votes_granted.clear()
        self._pre_votes_granted = {self._node_id}
        self._snapshot_rx.reset()
        self._arm_election_timer(ctx)

        req = RequestVoteRequest(
            term=self._current_term + 1,
            candidate_id=self._node_id,
            last_log_index=self._log_state.last_index,
            last_log_term=self._log_state.last_term,
            pre_vote=True,
        )
        for peer in self._peers:
            ctx.emit(SendRpcEffect(peer_id=peer, message=req))

    def _start_election(self, now_ms: int, ctx: _StepContext) -> None:
        """Become a CANDIDATE, save new term + self-vote to disk, and ask peers for votes."""
        self._current_term += 1
        self._role = Role.CANDIDATE
        self._leader_id = None
        self._pre_voting = False
        self._voted_for = self._node_id
        self._votes_granted = {self._node_id}
        self._pre_votes_granted.clear()
        self._snapshot_rx.reset()
        ctx.mark_hard_state_dirty()

        if len(self._votes_granted) >= self._quorum():
            # Single-node cluster wins immediately with its own vote.
            self._become_leader(now_ms, ctx)
            return

        self._arm_election_timer(ctx)
        req = RequestVoteRequest(
            term=self._current_term,
            candidate_id=self._node_id,
            last_log_index=self._log_state.last_index,
            last_log_term=self._log_state.last_term,
            pre_vote=False,
        )
        for peer in self._peers:
            ctx.emit(SendRpcEffect(peer_id=peer, message=req))

    def _become_leader(self, now_ms: int, ctx: _StepContext) -> None:
        """Initialize leader state, optionally append a §8 NOOP entry, and send heartbeats."""
        self._role = Role.LEADER
        self._leader_id = self._node_id
        self._pre_voting = False
        self._votes_granted.clear()
        self._pre_votes_granted.clear()
        self._snapshot_rx.reset()
        self._last_leader_contact_ms = now_ms

        # Figure 2: assume peers are caught up (nextIndex = last_log_index + 1) and backtrack
        # if they disagree; matchIndex starts at 0 until each peer confirms what it has.
        # Every peer starts in probe mode until its first successful reply confirms a match.
        next_idx = self._log_state.last_index + 1
        self._leader = _LeaderState.initialize(peers=self._peers, next_idx=next_idx, now_ms=now_ms)

        # Raft §8: append an empty NOOP entry from our new term right after winning.
        # Because Raft forbids committing entries from *older* terms directly (Figure 8),
        # committing this current-term NOOP pulls along any uncommitted older entries, unlocks
        # fast ReadIndex reads (§6.4), and lets the leader accept membership changes safely.
        noop_appended = False
        if self._config.append_noop_on_election:
            noop = LogEntry(
                index=next_idx,
                term=self._current_term,
                kind=EntryKind.NOOP,
            )
            self._log_state.append(noop)
            ctx.record_entries((noop,))
            noop_appended = True

        if noop_appended:
            self._maybe_advance_commit_index(ctx)

        self._election_timer_generation += 1
        ctx.emit(CancelElectionTimerEffect())
        self._send_append_entries_to_all(ctx)
        self._arm_heartbeat_timer(ctx)

    def _send_snapshot_chunk(
        self,
        peer: NodeId,
        ctx: _StepContext,
        *,
        force_resend: bool = False,
    ) -> None:
        """Stream the compacted snapshot to ``peer`` in chunks of ``snapshot_chunk_bytes``.

        Tracks ``(snapshot_index, offset)`` in ``leader.snapshot_in_flight`` so:
          - Normal proposals do not duplicate an already in-flight chunk.
          - Heartbeat retries (``force_resend=True``) re-send the *current* chunk rather than
            restarting from byte 0 (preventing livelock on multi-chunk transfers).
          - If a newer snapshot replaced the old one, transfer restarts cleanly at offset 0.
        """
        leader = self._leader
        snap = self._log_state.snapshot
        if leader is None or snap is None:
            raise RuntimeError("Cannot send InstallSnapshot without leader state and snapshot")
        leader.peer_probing[peer] = True
        inflight = leader.inflight.get(peer)
        if inflight is not None:
            inflight.clear()

        existing = leader.snapshot_in_flight.get(peer)
        if existing is not None and existing[0] == snap.last_included_index:
            if not force_resend:
                return
            offset = existing[1]
        else:
            offset = 0

        if offset > len(snap.data):
            offset = 0
        leader.snapshot_in_flight[peer] = (snap.last_included_index, offset)

        chunk_size = self._config.snapshot_chunk_bytes
        chunk = snap.data[offset : offset + chunk_size]
        done = (offset + len(chunk)) >= len(snap.data)
        snap_req = InstallSnapshotRequest(
            term=self._current_term,
            leader_id=self._node_id,
            last_included_index=snap.last_included_index,
            last_included_term=snap.last_included_term,
            offset=offset,
            data=chunk,
            done=done,
            voters=snap.voters,
        )
        ctx.emit(SendRpcEffect(peer_id=peer, message=snap_req))

    def _send_append_entries(
        self,
        peer: NodeId,
        ctx: _StepContext,
        *,
        heartbeat_ctx: int | None = None,
        force_heartbeat: bool = False,
    ) -> None:
        """Send log entries to a peer (or stream our snapshot if that peer fell too far behind)."""
        leader = self._leader
        if leader is None:
            return
        next_idx = leader.next_index[peer]
        if next_idx <= self._log_state.snapshot_index:
            # We already deleted the old log entries this peer needs -> stream our snapshot (§7).
            # Heartbeats re-send the current chunk in case it was dropped; non-heartbeat calls
            # skip sending duplicate chunks while one is already in flight.
            self._send_snapshot_chunk(peer, ctx, force_resend=force_heartbeat)
            return

        # Tag every AppendEntries RPC (heartbeats and log replication) with the latest ReadIndex
        # round number so any reply in our term also helps complete waiting read barriers.
        read_ctx = heartbeat_ctx if heartbeat_ctx is not None else leader.read_index_round_seq
        prev_idx = next_idx - 1
        prev_term = self._log_state.term_at(prev_idx)
        entries = self._log_state.entries_from(
            next_idx,
            max_entries=self._config.max_entries_per_rpc,
            max_bytes=self._config.max_bytes_per_rpc,
        )

        can_pipeline = self._config.pipeline and not leader.peer_probing.get(peer, True)
        if can_pipeline and entries:
            inflight = leader.inflight.setdefault(peer, deque())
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
            heartbeat_ctx=read_ctx,
        )
        leader.peer_commit_sent[peer] = self._commit_index
        ctx.emit(SendRpcEffect(peer_id=peer, message=req))

        # Optimistic pipelining: advance next_index right after sending so the next proposal
        # sends only the newly appended entry instead of resending everything still in flight.
        if can_pipeline and entries:
            last_sent = entries[-1].index
            leader.next_index[peer] = last_sent + 1
            leader.inflight.setdefault(peer, deque()).append(last_sent)

    def _send_append_entries_to_all(
        self,
        ctx: _StepContext,
        *,
        heartbeat_ctx: int | None = None,
        force_heartbeat: bool = False,
    ) -> None:
        for peer in self._peers:
            self._send_append_entries(
                peer,
                ctx,
                heartbeat_ctx=heartbeat_ctx,
                force_heartbeat=force_heartbeat,
            )

    def _notify_commit_to_peers(self, ctx: _StepContext) -> set[NodeId]:
        """Broadcast an updated commit_index without spamming peers busy with pipelined writes."""
        leader = self._leader
        if leader is None:
            return set()
        notified: set[NodeId] = set()
        for peer in self._peers:
            has_inflight = bool(leader.inflight.get(peer))
            has_unsent = leader.next_index[peer] <= self._log_state.last_index
            if not self._config.pipeline or not has_inflight or has_unsent:
                self._send_append_entries(peer, ctx)
                notified.add(peer)
        return notified

    def _maybe_advance_commit_index(self, ctx: _StepContext) -> bool:
        """Advance commit_index once a majority holds an entry from our current term (§5.4.2).

        Scanning backwards finds the newest index ``n`` stored on a majority of voters. We ONLY
        check entries where ``term == current_term`` (the Figure 8 rule): directly committing an
        older-term entry is unsafe because a future leader could still overwrite it. Once ``n``
        commits, every earlier entry before ``n`` is guaranteed safe and commits too.
        """
        leader = self._leader
        if leader is None:
            return False
        quorum = self._quorum()
        # Dissertation §4.2.2: if the leader is committing its own removal, it is no longer in
        # self._voters, so it MUST NOT count itself toward the new configuration's majority.
        self_vote = 1 if self._node_id in self._voters else 0
        for n in range(self._log_state.last_index, self._commit_index, -1):
            if self._log_state.term_at(n) != self._current_term:
                continue
            replicated = self_vote + sum(
                1 for peer in self._peers if leader.match_index.get(peer, 0) >= n
            )
            if replicated >= quorum:
                self._commit_index = n
                leader.committed_in_current_term = True
                self._apply_committed(ctx)
                self._flush_waiting_read_index(ctx)
                return True
        return False

    def _flush_waiting_read_index(self, ctx: _StepContext) -> None:
        """Start queued ReadIndex rounds once leader has committed in current_term."""
        leader = self._leader
        if (
            leader is None
            or not leader.read_index_waiting_commit
            or not leader.committed_in_current_term
        ):
            return
        queued = list(leader.read_index_waiting_commit)
        leader.read_index_waiting_commit.clear()
        for barrier_id in queued:
            self._start_read_index_round(barrier_id, ctx)

    def _start_read_index_round(self, barrier_id: int, ctx: _StepContext) -> None:
        """Confirm leadership via a heartbeat round so a read needs no log write (§6.4)."""
        leader = self._leader
        if leader is None:
            return
        read_index = self._commit_index
        acks: set[NodeId] = {self._node_id} if self._node_id in self._voters else set()
        if len(acks) >= self._quorum():
            ctx.emit(
                ReadBarrierReadyEffect(
                    barrier_id=barrier_id,
                    index=read_index,
                    last_command_index=self._last_applied_command_index,
                )
            )
            return
        leader.read_index_round_seq += 1
        round_id = leader.read_index_round_seq
        leader.read_index_pending[barrier_id] = (read_index, round_id, acks)
        # Always send the ReadIndex heartbeat even if a peer's write pipeline window is full.
        self._send_append_entries_to_all(ctx, heartbeat_ctx=round_id, force_heartbeat=True)

    def _complete_ready_read_index(self, ctx: _StepContext) -> None:
        """Emit ReadBarrierReadyEffect for any ReadIndex rounds that already satisfy quorum."""
        leader = self._leader
        if leader is None or not leader.read_index_pending:
            return
        quorum = self._quorum()
        voter_set = set(self._voters)
        ready_ids: list[tuple[int, LogIndex]] = []
        for barrier_id, (read_index, _, acks) in leader.read_index_pending.items():
            voter_acks = sum(1 for v in acks if v in voter_set)
            if voter_acks >= quorum and self._last_applied >= read_index:
                ready_ids.append((barrier_id, read_index))
        for barrier_id, read_index in ready_ids:
            leader.read_index_pending.pop(barrier_id, None)
            ctx.emit(
                ReadBarrierReadyEffect(
                    barrier_id=barrier_id,
                    index=read_index,
                    last_command_index=self._last_applied_command_index,
                )
            )

    def _record_read_index_ack(
        self,
        sender: NodeId,
        heartbeat_ctx: int,
        ctx: _StepContext,
    ) -> None:
        """Count a peer's heartbeat reply toward any ReadIndex rounds waiting for confirmation."""
        leader = self._leader
        if (
            leader is None
            or heartbeat_ctx <= 0
            or not leader.read_index_pending
            or sender not in self._voters
        ):
            return
        for _, round_id, acks in leader.read_index_pending.values():
            # A reply from a later round (>= round_id) also proves leadership for earlier rounds.
            if heartbeat_ctx >= round_id:
                acks.add(sender)
        self._complete_ready_read_index(ctx)

    def _apply_committed(self, ctx: _StepContext) -> None:
        """Hand newly committed entries to the app first, then wake up any waiting clients."""
        if self._commit_index <= self._last_applied:
            return
        to_apply = self._log_state.slice_inclusive(self._last_applied + 1, self._commit_index)
        self._last_applied = self._commit_index
        # Apply entries to the app BEFORE telling clients their requests finished.
        ctx.emit(ApplyEntriesEffect(entries=to_apply))
        leader = self._leader
        for entry in to_apply:
            if entry.kind is EntryKind.COMMAND:
                self._last_applied_command_index = entry.index
            if leader is None:
                continue
            pending = leader.pending_proposals.pop(entry.index, None)
            if pending is not None:
                expected_term, proposal_id = pending
                # Make sure the committed entry is still ours (not overwritten by a newer leader).
                if expected_term == entry.term:
                    ctx.emit(
                        ProposalCommittedEffect(
                            proposal_id=proposal_id,
                            index=entry.index,
                            term=entry.term,
                        )
                    )
                else:
                    ctx.emit(
                        RejectProposalEffect(
                            proposal_id=proposal_id,
                            reason="leadership_lost",
                            leader_id=self._leader_id,
                        )
                    )
            pending_barrier = leader.pending_read_barriers.pop(entry.index, None)
            if pending_barrier is not None:
                expected_term, barrier_id = pending_barrier
                if expected_term == entry.term:
                    ctx.emit(
                        ReadBarrierReadyEffect(
                            barrier_id=barrier_id,
                            index=entry.index,
                            last_command_index=self._last_applied_command_index,
                        )
                    )
                else:
                    ctx.emit(
                        RejectReadBarrierEffect(
                            barrier_id=barrier_id,
                            reason="leadership_lost",
                            leader_id=self._leader_id,
                        )
                    )
            pending_cfg = leader.pending_config_changes.pop(entry.index, None)
            if pending_cfg is not None:
                expected_term, change_id, voters = pending_cfg
                if expected_term == entry.term:
                    ctx.emit(
                        ConfigChangeCommittedEffect(
                            change_id=change_id,
                            index=entry.index,
                            term=entry.term,
                            voters=voters,
                        )
                    )
                else:
                    ctx.emit(
                        RejectConfigChangeEffect(
                            change_id=change_id,
                            reason="leadership_lost",
                            leader_id=self._leader_id,
                        )
                    )

    def _handle_read_barrier(self, event: ReadBarrierEvent, ctx: _StepContext) -> None:
        leader = self._leader
        if self._role is not Role.LEADER or leader is None:
            ctx.emit(
                RejectReadBarrierEffect(
                    barrier_id=event.barrier_id,
                    reason="not_leader",
                    leader_id=self._leader_id,
                )
            )
            return

        if self._config.use_read_index:
            pending_total = len(leader.read_index_waiting_commit) + len(leader.read_index_pending)
            if pending_total >= self._config.max_pending_read_index:
                ctx.emit(
                    RejectReadBarrierEffect(
                        barrier_id=event.barrier_id,
                        reason="leadership_lost",
                        leader_id=self._node_id,
                    )
                )
                return
            # Dissertation §6.4: a brand-new leader must commit at least one entry in its own
            # term before serving reads, so its commit_index definitely includes all old writes.
            if not leader.committed_in_current_term:
                leader.read_index_waiting_commit.append(event.barrier_id)
                return
            self._start_read_index_round(event.barrier_id, ctx)
            return

        # Fallback when use_read_index=False: append and commit a dummy NOOP entry to prove
        # leadership (simpler, but writes one extra record to disk per read).
        entry = LogEntry(
            index=self._log_state.last_index + 1,
            term=self._current_term,
            kind=EntryKind.NOOP,
        )
        self._log_state.append(entry)
        leader.pending_read_barriers[entry.index] = (entry.term, event.barrier_id)
        ctx.record_entries((entry,))

        # Single-node cluster (we are the sole voter): commit locally without sending RPCs.
        if self._quorum() == 1 and self._node_id in self._voters:
            self._maybe_advance_commit_index(ctx)
            return
        self._send_append_entries_to_all(ctx)

    def _handle_client_proposal(self, event: ClientProposalEvent, ctx: _StepContext) -> None:
        self._handle_client_proposal_batch(
            ClientProposalBatchEvent(
                now_ms=event.now_ms,
                proposals=((event.proposal_id, event.command),),
            ),
            ctx,
        )

    def _handle_client_proposal_batch(
        self,
        event: ClientProposalBatchEvent,
        ctx: _StepContext,
    ) -> None:
        """Append, persist, and replicate a batch of client proposals in one disk flush & RPC."""
        if not event.proposals:
            return
        leader = self._leader
        if self._role is not Role.LEADER or leader is None:
            for proposal_id, _ in event.proposals:
                ctx.emit(
                    RejectProposalEffect(
                        proposal_id=proposal_id,
                        reason="not_leader",
                        leader_id=self._leader_id,
                    )
                )
            return

        new_entries: list[LogEntry] = []
        next_idx = self._log_state.last_index + 1
        for proposal_id, command in event.proposals:
            entry = LogEntry(
                index=next_idx,
                term=self._current_term,
                kind=EntryKind.COMMAND,
                command=command,
            )
            self._log_state.append(entry)
            leader.pending_proposals[entry.index] = (entry.term, proposal_id)
            new_entries.append(entry)
            next_idx += 1

        ctx.record_entries(new_entries)

        # Single-node cluster (we are the sole voter): commit locally without sending RPCs.
        if self._quorum() == 1 and self._node_id in self._voters:
            self._maybe_advance_commit_index(ctx)
            return
        self._send_append_entries_to_all(ctx)

    def _handle_take_snapshot(self, event: TakeSnapshotEvent, ctx: _StepContext) -> None:
        """Drop all log entries up through last_included_index and replace them with a snapshot."""
        idx = event.last_included_index
        if idx <= self._log_state.snapshot_index:
            return
        if idx > self._last_applied:
            raise ValueError(f"Cannot snapshot beyond last_applied: {idx} > {self._last_applied}")
        snap_term = self._log_state.term_at(idx)
        # Save the voter list active at ``idx`` inside the snapshot so we still know cluster
        # membership after deleting older CONFIG log entries.
        voters_at_idx = self._voters_at(idx)
        snap = Snapshot(
            last_included_index=idx,
            last_included_term=snap_term,
            data=event.data,
            voters=voters_at_idx,
        )
        self._log_state.compact(snap)
        if self._leader is not None:
            # Discard any stale in-flight snapshot offsets referencing the previous snapshot.
            self._leader.snapshot_in_flight.clear()
        ctx.record_snapshot(snap)

    def _handle_config_change(self, event: ConfigChangeEvent, ctx: _StepContext) -> None:
        """Add or remove a single voting server (Dissertation §4.1 + July 2015 Erratum)."""
        leader = self._leader
        if self._role is not Role.LEADER or leader is None:
            ctx.emit(
                RejectConfigChangeEffect(
                    change_id=event.change_id,
                    reason="not_leader",
                    leader_id=self._leader_id,
                )
            )
            return
        if not leader.committed_in_current_term:
            ctx.emit(
                RejectConfigChangeEffect(
                    change_id=event.change_id,
                    reason="no_current_term_commit",
                    leader_id=self._node_id,
                )
            )
            return
        if self._latest_config_index > self._commit_index:
            ctx.emit(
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
                ctx.emit(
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
                ctx.emit(
                    RejectConfigChangeEffect(
                        change_id=event.change_id,
                        reason="not_member",
                        leader_id=self._node_id,
                    )
                )
                return
            if len(self._voters) <= 1:
                ctx.emit(
                    RejectConfigChangeEffect(
                        change_id=event.change_id,
                        reason="cannot_remove_last_member",
                        leader_id=self._node_id,
                    )
                )
                return
            new_voters = tuple(v for v in self._voters if v != target)

        entry = LogEntry(
            index=self._log_state.last_index + 1,
            term=self._current_term,
            kind=EntryKind.CONFIG,
            command=encode_voters(new_voters),
        )
        self._log_state.append(entry)
        leader.pending_config_changes[entry.index] = (entry.term, event.change_id, new_voters)
        # Activate new_voters immediately upon log append (§4.1), granting any newly added peer
        # one Check-Quorum window before expecting its first reply.
        self._apply_config(
            new_voters,
            entry.index,
            grace_now_ms=event.now_ms if event.action == "add" else None,
        )
        # If removing a peer shrank the cluster (e.g., 2 -> 1), any in-flight ReadIndex whose
        # existing voter acks now satisfy the smaller quorum can complete immediately.
        self._complete_ready_read_index(ctx)
        ctx.record_entries((entry,))

        if self._maybe_advance_commit_index(ctx):
            # Notify peers of the committed removal BEFORE stepping down so they don't wait for
            # an election timeout, and do NOT arm an election timer since we are no longer a voter.
            self._send_append_entries_to_all(ctx)
            if self._role is Role.LEADER and self._node_id not in self._voters:
                self._become_follower(self._current_term, leader_id=None, ctx=ctx)
            return
        self._send_append_entries_to_all(ctx)

    # --- RPC handlers ---

    def _handle_rpc(
        self,
        now_ms: int,
        sender: NodeId,
        message: RpcMessage,
        ctx: _StepContext,
    ) -> None:
        match message:
            case RequestVoteRequest():
                self._handle_request_vote(now_ms, sender, message, ctx)
            case RequestVoteResponse():
                self._handle_request_vote_response(now_ms, sender, message, ctx)
            case AppendEntriesRequest():
                self._handle_append_entries(now_ms, sender, message, ctx)
            case AppendEntriesResponse():
                self._handle_append_entries_response(now_ms, sender, message, ctx)
            case InstallSnapshotRequest():
                self._handle_install_snapshot(now_ms, sender, message, ctx)
            case InstallSnapshotResponse():
                self._handle_install_snapshot_response(now_ms, sender, message, ctx)
            case _:
                assert_never(message)

    def _handle_request_vote(
        self,
        now_ms: int,
        sender: NodeId,
        req: RequestVoteRequest,
        ctx: _StepContext,
    ) -> None:
        """Handle both §9.6 Pre-Vote checks and real Figure 2 RequestVote RPCs."""
        if (
            sender != req.candidate_id
            or req.term < 0
            or req.last_log_index < 0
            or req.last_log_term < 0
        ):
            return

        if req.pre_vote:
            # Never change current_term, voted_for, or disk state on a Pre-Vote (§9.6).
            # Also say "no" if we recently heard from a healthy leader.
            if self._node_id not in self._voters or self._has_recent_leader(now_ms):
                grant = False
            else:
                # Pre-Vote probes (candidate.current_term + 1). If req.term == our current_term,
                # the candidate is catching up from a lower term and would only succeed in a real
                # election if we haven't already voted for someone else in this term.
                term_ok = req.term > self._current_term or (
                    req.term == self._current_term
                    and (self._voted_for is None or self._voted_for == req.candidate_id)
                )
                grant = term_ok and self._is_log_up_to_date(req.last_log_index, req.last_log_term)
            # Echo req.term on grants so the candidate can ignore delayed Pre-Vote grants from
            # earlier terms; return self._current_term on rejections (candidate term unchanged).
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=RequestVoteResponse(
                        term=req.term if grant else self._current_term,
                        vote_granted=grant,
                        pre_vote=True,
                    ),
                )
            )
            return

        # Dissertation §4.2.3: ignore disruptive real RequestVote RPCs from removed/non-voting
        # servers while we have a healthy leader so removed nodes cannot bump cluster terms.
        if sender not in self._voters and self._has_recent_leader(now_ms):
            return

        if req.term < self._current_term:
            ctx.emit(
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

        was_leader = self._role is Role.LEADER
        if req.term > self._current_term:
            self._become_follower(req.term, leader_id=None, ctx=ctx)

        can_vote = self._node_id in self._voters and (
            self._voted_for is None or self._voted_for == req.candidate_id
        )
        up_to_date = self._is_log_up_to_date(req.last_log_index, req.last_log_term)
        grant = can_vote and up_to_date

        if grant:
            if self._voted_for != req.candidate_id:
                self._voted_for = req.candidate_id
                ctx.mark_hard_state_dirty()
            # Figure 2: reset our election timer when we grant a vote.
            self._arm_election_timer(ctx)
        elif was_leader:
            # A leader cancelled its election timer upon election; if it just stepped down on a
            # higher-term RequestVote it rejected (e.g., stale candidate), it MUST re-arm its
            # election timer or no timers remain armed and the cluster livelocks.
            self._arm_election_timer(ctx)

        ctx.emit(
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
        ctx: _StepContext,
    ) -> None:
        if resp.term < 0 or sender not in self._voters:
            return

        if resp.pre_vote:
            # Pre-Vote replies never mutate current_term or disk state (§9.6). Verify
            # resp.term == current_term + 1 so delayed grants from earlier terms are ignored.
            if not self._pre_voting or not resp.vote_granted or resp.term != self._current_term + 1:
                return
            self._pre_votes_granted.add(sender)
            if len(self._pre_votes_granted) >= self._quorum():
                self._start_election(now_ms, ctx)
            return

        if resp.term > self._current_term:
            self._become_follower(resp.term, leader_id=None, ctx=ctx)
            self._arm_election_timer(ctx)
            return

        if resp.term < self._current_term or self._role is not Role.CANDIDATE:
            return
        if not resp.vote_granted:
            return

        self._votes_granted.add(sender)
        if len(self._votes_granted) >= self._quorum():
            self._become_leader(now_ms, ctx)

    @staticmethod
    def _is_valid_append_entries(sender: NodeId, req: AppendEntriesRequest) -> bool:
        """Validate AppendEntries structural invariants before mutating term or log."""
        if (
            sender != req.leader_id
            or req.term < 0
            or req.prev_log_index < 0
            or req.prev_log_term < 0
            or req.leader_commit < 0
            or req.heartbeat_ctx < 0
        ):
            return False
        for offset, entry in enumerate(req.entries):
            if entry.index != req.prev_log_index + 1 + offset or entry.term < 0:
                return False
            if entry.kind is EntryKind.CONFIG:
                try:
                    voters = decode_voters(entry.command)
                except ValueError:
                    return False
                if not voters:
                    return False
        return True

    def _handle_append_entries(
        self,
        now_ms: int,
        sender: NodeId,
        req: AppendEntriesRequest,
        ctx: _StepContext,
    ) -> None:
        """Handle leader heartbeat / log replication (Figure 2)."""
        if not self._is_valid_append_entries(sender, req):
            return
        if req.term < self._current_term:
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=AppendEntriesResponse(term=self._current_term, success=False),
                )
            )
            return

        self._become_follower(req.term, leader_id=req.leader_id, ctx=ctx)
        self._last_leader_contact_ms = now_ms
        self._arm_election_timer(ctx)

        # If a delayed message starts earlier than our local snapshot, skip any entries we
        # already compacted away (or reply right away if the whole batch is already inside it).
        prev_log_index = req.prev_log_index
        prev_log_term = req.prev_log_term
        entries = req.entries
        snap_idx = self._log_state.snapshot_index
        if prev_log_index < snap_idx:
            last_in_req = prev_log_index + len(entries)
            if last_in_req <= snap_idx:
                ctx.emit(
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
        # Case A: our log is too short -> tell the leader the next index we actually need.
        if prev_log_index > self._log_state.last_index:
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=AppendEntriesResponse(
                        term=self._current_term,
                        success=False,
                        conflict_term=None,
                        conflict_index=self._log_state.last_index + 1,
                        heartbeat_ctx=req.heartbeat_ctx,
                    ),
                )
            )
            return

        # Case B: we have an entry at prev_log_index, but from a different term -> tell the
        # leader that conflicting term and the first index where it starts in our log.
        if self._log_state.term_at(prev_log_index) != prev_log_term:
            conflict_term = self._log_state.term_at(prev_log_index)
            first_idx = prev_log_index
            min_idx = snap_idx + 1
            while first_idx > min_idx and self._log_state.term_at(first_idx - 1) == conflict_term:
                first_idx -= 1
            ctx.emit(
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
            if idx <= self._log_state.last_index:
                if self._log_state.term_at(idx) != entry.term:
                    if idx <= self._commit_index:
                        # Raft Safety invariant: committed entries can NEVER be overwritten.
                        # Refuse to truncate below commit_index on a corrupt/forged RPC.
                        logging.getLogger(__name__).warning(
                            "Node %s refusing to truncate committed entry at index %d (commit=%d)",
                            self._node_id,
                            idx,
                            self._commit_index,
                        )
                        return
                    truncate_from = idx
                    self._log_state.truncate_from(idx)
                    entries_to_append = entries[offset:]
                    self._log_state.extend(entries_to_append)
                    break
            else:
                entries_to_append = entries[offset:]
                self._log_state.extend(entries_to_append)
                break

        if truncate_from is not None:
            ctx.record_truncate(truncate_from)
        if entries_to_append:
            ctx.record_entries(entries_to_append)

        # Avoid O(N) full-log config scan on normal command appends: only rescan if truncation
        # wiped the latest CONFIG entry, otherwise apply any appended CONFIG entries directly.
        if truncate_from is not None and truncate_from <= self._latest_config_index:
            self._recompute_config_from_log()
        elif entries_to_append:
            last_cfg: LogEntry | None = None
            for entry in entries_to_append:
                if entry.kind is EntryKind.CONFIG:
                    last_cfg = entry
            if last_cfg is not None:
                self._apply_config(decode_voters(last_cfg.command), last_cfg.index)

        # Figure 2 #5: only advance commit_index up to last_new_index (the end of what THIS
        # message verified), never past it — extra entries further down our log might still be
        # stale entries from an old leader that haven't been checked yet.
        last_new_index = prev_log_index + len(entries)
        if req.leader_commit > self._commit_index:
            target_commit = min(req.leader_commit, last_new_index)
            if target_commit > self._commit_index:
                self._commit_index = target_commit
                self._apply_committed(ctx)

        ctx.emit(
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
        ctx: _StepContext,
    ) -> None:
        """Handle a follower's reply: advance commit_index on success, or step back on mismatch."""
        if resp.term < 0 or sender not in self._voters:
            return
        if resp.term > self._current_term:
            self._become_follower(resp.term, leader_id=None, ctx=ctx)
            self._arm_election_timer(ctx)
            return

        leader = self._leader
        if resp.term < self._current_term or self._role is not Role.LEADER or leader is None:
            return
        if sender not in leader.next_index:
            return

        # Any reply in our current term from a voting peer — even a log-mismatch rejection —
        # proves that peer still accepts us as leader, so it counts for Check-Quorum & ReadIndex.
        leader.peer_last_ack_ms[sender] = now_ms

        if resp.success:
            # Peer confirmed it matches our log -> safe to enable pipelining for future writes.
            leader.peer_probing[sender] = False
            inflight = leader.inflight.get(sender)
            if inflight:
                while inflight and inflight[0] <= resp.match_index:
                    inflight.popleft()

            notified: set[NodeId] = set()
            # Only move match_index forward so an out-of-order older reply never pulls it back.
            if resp.match_index > leader.match_index[sender]:
                leader.match_index[sender] = min(resp.match_index, self._log_state.last_index)
                leader.next_index[sender] = max(
                    leader.next_index[sender],
                    leader.match_index[sender] + 1,
                )
                if self._maybe_advance_commit_index(ctx):
                    notified = self._notify_commit_to_peers(ctx)
                    # Notify peers of the committed removal BEFORE stepping down so they don't
                    # wait for a timeout, and do NOT arm an election timer (no longer a voter).
                    if self._role is Role.LEADER and self._node_id not in self._voters:
                        self._become_follower(self._current_term, leader_id=None, ctx=ctx)
                        return

            # If this peer still has unsent entries waiting (e.g. its in-flight window just
            # opened up or it just exited probe mode), or its pipeline just drained while
            # commit_index moved ahead of what we last sent it, send the follow-up right away.
            if sender not in notified and (
                leader.next_index[sender] <= self._log_state.last_index
                or (
                    not leader.inflight.get(sender)
                    and leader.peer_commit_sent.get(sender, 0) < self._commit_index
                )
            ):
                self._send_append_entries(sender, ctx)

            self._record_read_index_ack(sender, resp.heartbeat_ctx, ctx)
            return

        # Log mismatch still confirms we are leader in this term for ReadIndex (§6.4).
        self._record_read_index_ack(sender, resp.heartbeat_ctx, ctx)

        # Fast backtracking (Students' Guide): jump next_index back using the follower's hint.
        if resp.conflict_term is not None and resp.conflict_index is not None:
            last_with_term = self._log_state.last_index_with_term(resp.conflict_term)
            new_next = last_with_term + 1 if last_with_term is not None else resp.conflict_index
        elif resp.conflict_index is not None:
            new_next = resp.conflict_index
        else:
            new_next = leader.next_index[sender] - 1

        # Never step back past entries the follower already confirmed (match_index + 1).
        new_next = max(
            leader.match_index[sender] + 1,
            min(new_next, self._log_state.last_index + 1),
        )
        if new_next < leader.next_index[sender]:
            # Switch back to probe mode and clear stale in-flight tracking while backtracking.
            leader.peer_probing[sender] = True
            inflight = leader.inflight.get(sender)
            if inflight is not None:
                inflight.clear()
            leader.next_index[sender] = new_next
            self._send_append_entries(sender, ctx)

    def _handle_install_snapshot(
        self,
        now_ms: int,
        sender: NodeId,
        req: InstallSnapshotRequest,
        ctx: _StepContext,
    ) -> None:
        """Receive a snapshot from the leader (possibly in chunks) and catch up (Figure 13)."""
        if (
            sender != req.leader_id
            or req.term < 0
            or req.last_included_index < 0
            or req.last_included_term < 0
            or req.offset < 0
            or any(not v for v in req.voters)
        ):
            return
        if req.term < self._current_term:
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(term=self._current_term, last_included_index=0),
                )
            )
            return

        self._become_follower(req.term, leader_id=req.leader_id, ctx=ctx)
        self._last_leader_contact_ms = now_ms
        self._arm_election_timer(ctx)

        # Figure 13 #2-#5: reassemble chunked snapshot bytes within max_snapshot_bytes.
        if not self._snapshot_rx.append_chunk(
            last_included_index=req.last_included_index,
            last_included_term=req.last_included_term,
            offset=req.offset,
            data=req.data,
        ):
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(term=self._current_term, last_included_index=0),
                )
            )
            return

        if not req.done:
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(
                        term=self._current_term,
                        last_included_index=0,
                        next_offset=len(self._snapshot_rx.buf),
                    ),
                )
            )
            return

        full_data = self._snapshot_rx.finish()

        # Ignore an older snapshot if we have already committed at or past its index (a late
        # network message must never roll our app state backwards).
        if req.last_included_index <= self._commit_index:
            ctx.emit(
                SendRpcEffect(
                    peer_id=sender,
                    message=InstallSnapshotResponse(
                        term=self._current_term,
                        last_included_index=max(self._log_state.snapshot_index, self._commit_index),
                    ),
                )
            )
            return

        snap = Snapshot(
            last_included_index=req.last_included_index,
            last_included_term=req.last_included_term,
            data=full_data,
            voters=tuple(sorted(set(req.voters))),
        )

        # Figure 13 #6 vs #7: if our log matches the snapshot's last entry, retain any newer
        # suffix; on mismatch, pass truncate_from=1 so durable storage discards ALL conflicting
        # pre- and post-snapshot entries (including in segmented WALs).
        kept_tail = self._log_state.install_snapshot(snap)
        self._commit_index = snap.last_included_index
        self._last_applied = snap.last_included_index
        self._last_applied_command_index = snap.last_included_index
        self._recompute_config_from_log()

        ctx.record_snapshot(snap, truncate_from=None if kept_tail else 1)
        ctx.emit(InstallSnapshotEffect(snapshot=snap))
        ctx.emit(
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
        ctx: _StepContext,
    ) -> None:
        """Advance chunked snapshot transfer or resume AppendEntries after installation."""
        if resp.term < 0 or sender not in self._voters:
            return
        if resp.term > self._current_term:
            self._become_follower(resp.term, leader_id=None, ctx=ctx)
            self._arm_election_timer(ctx)
            return

        leader = self._leader
        if resp.term < self._current_term or self._role is not Role.LEADER or leader is None:
            return
        if sender not in leader.next_index:
            return

        leader.peer_last_ack_ms[sender] = now_ms

        if resp.last_included_index == 0:
            snap = self._log_state.snapshot
            if resp.next_offset is None:
                # Follower rejected chunk (out-of-order, restarted, or oversized): clear
                # in-flight tracking so the next heartbeat restarts cleanly from offset 0.
                leader.snapshot_in_flight.pop(sender, None)
                return
            # Non-final chunk ack: advance offset only if strictly ahead of what we last sent
            # for the current snapshot, preventing duplicate acks from skipping chunks.
            if snap is not None and leader.next_index[sender] <= self._log_state.snapshot_index:
                in_flight = leader.snapshot_in_flight.get(sender)
                if (
                    in_flight is not None
                    and in_flight[0] == snap.last_included_index
                    and resp.next_offset > in_flight[1]
                    and resp.next_offset < len(snap.data)
                ):
                    leader.snapshot_in_flight[sender] = (snap.last_included_index, resp.next_offset)
                    self._send_snapshot_chunk(sender, ctx, force_resend=True)
            return

        leader.snapshot_in_flight.pop(sender, None)
        if resp.last_included_index > leader.match_index[sender]:
            leader.peer_probing[sender] = False
            inflight = leader.inflight.get(sender)
            if inflight is not None:
                inflight.clear()
            leader.match_index[sender] = min(resp.last_included_index, self._log_state.last_index)
            leader.next_index[sender] = max(
                leader.next_index[sender],
                leader.match_index[sender] + 1,
            )
            if leader.next_index[sender] <= self._log_state.last_index:
                self._send_append_entries(sender, ctx)
