"""Slice 1 tests: DES harness, leader election, §5.4.1 up-to-dateness, and §9.6 Pre-Vote.

This suite exercises Raft's leader election protocol at two levels:
- Direct unit steps on the sans-I/O `RaftCore` state machine for exact RPC/timer edge cases.
- Full multi-node clusters inside the deterministic discrete-event simulator (`SimulatedCluster`)
  for split votes, network partitions, crashes, and packet-loss chaos.
"""

from __future__ import annotations

import random

import pytest

from pyraft_asyncio.core import (
    ElectionTimeoutEvent,
    HeartbeatTimeoutEvent,
    PersistEffect,
    RaftConfig,
    RaftCore,
    ResetElectionTimerEffect,
    RpcReceivedEvent,
    SendRpcEffect,
    StartEvent,
)
from pyraft_asyncio.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    EntryKind,
    HardState,
    LogEntry,
    PersistedState,
    RequestVoteRequest,
    RequestVoteResponse,
    Role,
)
from tests.harness.des import NetworkConfig, SimulatedCluster


def _cmd(index: int, term: int, payload: bytes = b"x") -> LogEntry:
    """Create a minimal client COMMAND log entry for election unit tests."""
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=payload)


# --- Config & Constructor Validation ---


def test_raft_config_and_core_validation() -> None:
    """Reject nonsensical Raft timing configs and malformed peer/log inputs at startup.

    Why it matters: Raft's election stability relies on `heartbeat_interval < election_timeout_min
    <= election_timeout_max`. Allowing invalid timings would cause perpetual spurious elections,
    and duplicate peers or gapped logs would silently corrupt quorum math and log indexing.
    """
    with pytest.raises(ValueError, match="heartbeat_interval_ms"):
        RaftConfig(heartbeat_interval_ms=0)
    with pytest.raises(ValueError, match="election_timeout_min_ms"):
        RaftConfig(heartbeat_interval_ms=100, election_timeout_min_ms=100)
    with pytest.raises(ValueError, match="election_timeout_max_ms"):
        RaftConfig(election_timeout_min_ms=200, election_timeout_max_ms=150)

    # A node cannot list itself as a peer, repeat a peer ID, or boot with a gapped log (missing #1).
    with pytest.raises(ValueError, match="must not appear in peers"):
        RaftCore("n1", ["n1", "n2"])
    with pytest.raises(ValueError, match="unique"):
        RaftCore("n1", ["n2", "n2"])
    with pytest.raises(ValueError, match="contiguous"):
        RaftCore("n1", ["n2"], persisted=PersistedState(HardState(), (_cmd(2, 1),)))


# --- DES Harness Determinism & Fault Injection ---


def test_des_determinism_same_seed_identical_history() -> None:
    """Verify the discrete-event simulator produces bit-identical runs for the same RNG seed.

    Why it matters: Distributed bugs often depend on exact packet interleavings. Deterministic
    simulation guarantees that any failing chaos test can be replayed reliably during debugging.
    """

    def run_once(seed: int) -> tuple[str | None, int, int, list[tuple[str, str, int, bool]]]:
        cluster = SimulatedCluster(("n1", "n2", "n3"), seed=seed)
        cluster.start_all()
        assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
        cluster.run_for_ms(500)
        leader = cluster.single_leader()
        assert leader is not None
        summary = [(m.src, m.dst, m.message.term, m.dropped) for m in cluster.sent_messages]
        return leader, cluster.node(leader).current_term, cluster.now_ms, summary

    assert run_once(123) == run_once(123)


def test_des_asymmetric_link_drop() -> None:
    """Verify the simulator can drop traffic in one direction while allowing the reverse direction.

    Why it matters: Real networks frequently suffer one-way failures (e.g., asymmetric routing or
    half-broken firewalls). Accurate asymmetric fault injection is required to test Pre-Vote.
    """
    cluster = SimulatedCluster(("n1", "n2"), seed=7)
    cluster.start_all()
    cluster.drop_link("n1", "n2")
    cluster.inject_rpc("n1", "n2", AppendEntriesRequest(1, "n1", 0, 0, (), 0))
    # Verify _deliver_rpc honors asymmetric drop while reverse direction delivers.
    cluster._deliver_rpc("n1", "n2", AppendEntriesRequest(1, "n1", 0, 0, (), 0))
    cluster._deliver_rpc("n2", "n1", AppendEntriesRequest(1, "n2", 0, 0, (), 0))
    assert cluster.sent_messages[0].dropped is True
    assert cluster.sent_messages[1].dropped is False


# --- Initial Elections & Stability ---


@pytest.mark.parametrize("node_ids", [("n1",), ("n1", "n2", "n3"), ("n1", "n2", "n3", "n4", "n5")])
@pytest.mark.parametrize("pre_vote", [True, False])
def test_initial_election_and_stability(node_ids: tuple[str, ...], pre_vote: bool) -> None:
    """Elect one leader across 1-, 3-, and 5-node clusters and keep it stable under heartbeats.

    Why it matters: A single-node cluster must self-elect immediately without peers, and in
    multi-node clusters periodic leader heartbeats must keep resetting follower election timers so
    a healthy cluster does not waste availability on unnecessary re-elections.
    """
    cluster = SimulatedCluster(
        node_ids,
        seed=42,
        raft_config=RaftConfig(pre_vote=pre_vote),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    term = cluster.node(leader).current_term
    assert term >= 1

    # Leader must remain stable over many election timeout intervals (no spurious term bumps).
    cluster.run_for_ms(2_000)
    assert cluster.single_leader() == leader
    assert cluster.node(leader).current_term == term
    for nid in node_ids:
        assert cluster.node(nid).leader_id == leader
        if nid != leader:
            assert cluster.node(nid).role is Role.FOLLOWER


def test_split_vote_and_recovery() -> None:
    """Trigger a 4-way split vote via identical timeouts, then recover with staggered timers.

    Scenario: All 4 nodes share an identical 150ms election timeout, so every node becomes a
    candidate in term 1 at once, votes for itself, and nobody reaches the 3-vote majority.
    Staggered timeouts then break the symmetry so one candidate wins term 2+.

    Why it matters: Raft relies on randomized timeouts to break split votes. Without clean recovery
    from split votes, a cluster could livelock indefinitely with no leader.
    """
    # Force identical initial timeout on 4 nodes with pre_vote=False -> guaranteed split vote
    # in term 1, then switch to jittered timeouts so recovery converges cleanly.
    nodes = ("n1", "n2", "n3", "n4")
    same_timeout = RaftConfig(
        election_timeout_min_ms=150,
        election_timeout_max_ms=150,
        heartbeat_interval_ms=50,
        pre_vote=False,
    )
    cluster = SimulatedCluster(nodes, seed=11, raft_config=same_timeout)
    cluster.start_all()

    # After 160ms all 4 timed out simultaneously into term 1 -> split vote, no leader yet.
    cluster.run_for_ms(160)
    assert cluster.single_leader() is None
    assert all(cluster.node(n).current_term >= 1 for n in nodes)

    # Give each node a distinct timeout and restart (preserving durable HardState) to break the tie.
    for idx, nid in enumerate(nodes):
        cluster._configs[nid] = RaftConfig(
            election_timeout_min_ms=150 + idx * 40,
            election_timeout_max_ms=150 + idx * 40,
            heartbeat_interval_ms=50,
            pre_vote=False,
        )
        cluster.restart_node(nid)

    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=2_000)
    leader = cluster.single_leader()
    assert leader is not None
    assert cluster.node(leader).current_term >= 2


# --- §5.4.1 Log Up-to-Dateness ---


@pytest.mark.parametrize("pre_vote", [False, True])
def test_log_up_to_dateness_rules(pre_vote: bool) -> None:
    """Enforce Raft §5.4.1's log comparison rule for both real votes and Pre-Votes.

    Scenario: A voter holds log [(1, term 2), (2, term 2)]. A candidate requests a vote while
    advertising different `(last_log_index, last_log_term)` pairs.

    Why it matters: Raft guarantees Leader Completeness (every committed entry is present in every
    future leader's log) by refusing votes to stale candidates. Higher last-entry term always beats
    a longer log with a lower term; ties break by log length. Pre-Vote must evaluate the exact same
    rule without mutating term, `voted_for`, or disk state.
    """
    # Voter has log [(1, term 2), (2, term 2)].
    voter_persisted = PersistedState(HardState(current_term=2), (_cmd(1, 2), _cmd(2, 2)))
    req_term = 3

    def ask(last_idx: int, last_term: int) -> bool:
        voter = RaftCore(
            "v", ["c", "o"], config=RaftConfig(pre_vote=pre_vote), persisted=voter_persisted
        )
        voter.step(StartEvent(now_ms=0))
        effects = voter.step(
            RpcReceivedEvent(
                now_ms=10,
                sender="c",
                message=RequestVoteRequest(
                    term=req_term,
                    candidate_id="c",
                    last_log_index=last_idx,
                    last_log_term=last_term,
                    pre_vote=pre_vote,
                ),
            )
        )
        replies = [
            e.message
            for e in effects
            if isinstance(e, SendRpcEffect) and isinstance(e.message, RequestVoteResponse)
        ]
        assert len(replies) == 1
        assert replies[0].pre_vote is pre_vote
        if pre_vote:
            # Pre-Vote is read-only: it must never advance current_term, set voted_for, or persist.
            assert voter.current_term == 2
            assert voter.voted_for is None
            assert not any(isinstance(e, PersistEffect) for e in effects)
        return replies[0].vote_granted

    # Higher last_log_term wins even with a shorter log (term comparison comes first).
    assert ask(last_idx=1, last_term=3) is True
    # Lower last_log_term loses even with a much longer log.
    assert ask(last_idx=5, last_term=1) is False
    # Equal last_log_term breaks ties by length: shorter loses, equal or longer wins.
    assert ask(last_idx=1, last_term=2) is False
    assert ask(last_idx=2, last_term=2) is True
    assert ask(last_idx=4, last_term=2) is True


# --- Single Vote Per Term & Crash-Restart Persistence ---


def test_single_vote_per_term_idempotent_and_persisted_across_restart() -> None:
    """Verify a node votes for at most one candidate per term, even across a crash and reboot.

    Why it matters: Election Safety (at most one leader per term) depends on each server granting
    only one vote per term. If `voted_for` were lost on crash, a rebooted node could vote for a
    second candidate in the same term and allow two competing leaders simultaneously (split-brain).
    """
    cluster = SimulatedCluster(("n1", "n2", "n3"), seed=99)
    n1 = cluster.node("n1")
    n1.step(StartEvent(now_ms=0))

    # First candidate (n2) in term 2 gets n1's vote, persisted BEFORE the reply is sent.
    eff1 = n1.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n2",
            message=RequestVoteRequest(
                term=2, candidate_id="n2", last_log_index=0, last_log_term=0
            ),
        )
    )
    assert isinstance(eff1[0], PersistEffect)
    assert eff1[0].hard_state == HardState(current_term=2, voted_for="n2")
    cluster.storage("n1").apply_persist(eff1[0])
    rep1 = next(e.message for e in eff1 if isinstance(e, SendRpcEffect))
    assert rep1 == RequestVoteResponse(term=2, vote_granted=True, pre_vote=False)

    # Second candidate (n3) in the same term 2 must be rejected.
    eff2 = n1.step(
        RpcReceivedEvent(
            now_ms=11,
            sender="n3",
            message=RequestVoteRequest(
                term=2, candidate_id="n3", last_log_index=0, last_log_term=0
            ),
        )
    )
    rep2 = next(e.message for e in eff2 if isinstance(e, SendRpcEffect))
    assert rep2 == RequestVoteResponse(term=2, vote_granted=False, pre_vote=False)

    # Retransmitted RequestVote from n2 (e.g., if reply was dropped) is idempotently granted.
    eff3 = n1.step(
        RpcReceivedEvent(
            now_ms=12,
            sender="n2",
            message=RequestVoteRequest(
                term=2, candidate_id="n2", last_log_index=0, last_log_term=0
            ),
        )
    )
    rep3 = next(e.message for e in eff3 if isinstance(e, SendRpcEffect))
    assert rep3 == RequestVoteResponse(term=2, vote_granted=True, pre_vote=False)

    # Crash and restart n1 -> must STILL remember voted_for="n2" in term 2 and reject n3.
    cluster.crash_node("n1")
    cluster.restart_node("n1")
    assert cluster.node("n1").current_term == 2
    assert cluster.node("n1").voted_for == "n2"
    eff4 = cluster.node("n1").step(
        RpcReceivedEvent(
            now_ms=20,
            sender="n3",
            message=RequestVoteRequest(
                term=2, candidate_id="n3", last_log_index=0, last_log_term=0
            ),
        )
    )
    rep4 = next(e.message for e in eff4 if isinstance(e, SendRpcEffect))
    assert rep4 == RequestVoteResponse(term=2, vote_granted=False, pre_vote=False)


# --- Higher-Term Step-Down, Stale RPCs, Duplicate Votes & Stale Timers ---


def test_higher_term_step_down_on_all_rpc_types() -> None:
    """Ensure a leader immediately steps down to FOLLOWER upon seeing any RPC with a higher term.

    Scenario: Elect `n1` as leader in term 1, then deliver each of the four Raft RPC types
    (RequestVote req/resp and AppendEntries req/resp) carrying a higher term.

    Why it matters: Terms act as Raft's logical clock. If a deposed leader ignores a higher term in
    any RPC variant, it keeps acting as leader after a newer term has started, risking stale reads
    and client confusion.
    """

    def make_leader() -> RaftCore:
        core = RaftCore(
            "n1",
            ["n2", "n3"],
            config=RaftConfig(pre_vote=False),
            rng=random.Random(1),
        )
        start_eff = core.step(StartEvent(now_ms=0))
        timer_gen = next(
            e.timer_generation for e in start_eff if isinstance(e, ResetElectionTimerEffect)
        )
        core.step(ElectionTimeoutEvent(now_ms=200, timer_generation=timer_gen))
        core.step(
            RpcReceivedEvent(
                now_ms=205,
                sender="n2",
                message=RequestVoteResponse(term=1, vote_granted=True, pre_vote=False),
            )
        )
        assert core.role is Role.LEADER
        assert core.current_term == 1
        return core

    # 1. RequestVoteRequest with higher term and up-to-date log: step down AND grant vote.
    c1 = make_leader()
    c1_status = c1.status()
    eff = c1.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=RequestVoteRequest(
                term=5,
                candidate_id="n2",
                last_log_index=c1_status.last_log_index,
                last_log_term=c1_status.last_log_term,
            ),
        )
    )
    assert c1.role is Role.FOLLOWER
    assert c1.current_term == 5
    assert c1.voted_for == "n2"
    assert isinstance(eff[0], PersistEffect)

    # 2. RequestVoteResponse with higher term: step down and clear voted_for for the new term.
    c2 = make_leader()
    eff = c2.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=RequestVoteResponse(term=6, vote_granted=False, pre_vote=False),
        )
    )
    assert c2.role is Role.FOLLOWER
    assert c2.current_term == 6
    assert c2.voted_for is None
    assert isinstance(eff[0], PersistEffect)

    # 3. AppendEntriesRequest with higher term: step down and adopt the sender as leader.
    c3 = make_leader()
    eff = c3.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n3",
            message=AppendEntriesRequest(
                term=7,
                leader_id="n3",
                prev_log_index=0,
                prev_log_term=0,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    assert c3.role is Role.FOLLOWER
    assert c3.current_term == 7
    assert c3.leader_id == "n3"
    assert isinstance(eff[0], PersistEffect)

    # 4. AppendEntriesResponse with higher term: step down immediately.
    c4 = make_leader()
    eff = c4.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=AppendEntriesResponse(term=8, success=False),
        )
    )
    assert c4.role is Role.FOLLOWER
    assert c4.current_term == 8
    assert c4.voted_for is None
    assert isinstance(eff[0], PersistEffect)


def test_stale_rpcs_duplicate_votes_and_stale_timers() -> None:
    """Verify defensive handling of outdated RPCs, stale timer generations, and duplicate votes.

    Why it matters: Asynchronous networks routinely delay and duplicate packets, and event loops
    can fire timers that were superseded earlier. Counting a single peer's duplicated vote twice
    would elect a leader without a real majority, violating Election Safety.
    """
    core = RaftCore(
        "n1",
        ["n2", "n3", "n4", "n5"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=3, voted_for="n1"), ()),
        rng=random.Random(1),
    )
    start_eff = core.step(StartEvent(now_ms=0))
    old_timer = next(
        e.timer_generation for e in start_eff if isinstance(e, ResetElectionTimerEffect)
    )

    # Stale RequestVoteRequest (term 2 < current_term 3) is rejected with our current term.
    eff = core.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n2",
            message=RequestVoteRequest(
                term=2, candidate_id="n2", last_log_index=0, last_log_term=0
            ),
        )
    )
    assert next(e.message for e in eff if isinstance(e, SendRpcEffect)) == RequestVoteResponse(
        term=3, vote_granted=False, pre_vote=False
    )

    # Stale AppendEntriesRequest (term 2 < 3) is rejected so a deposed leader learns of term 3.
    eff = core.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n2",
            message=AppendEntriesRequest(
                term=2,
                leader_id="n2",
                prev_log_index=0,
                prev_log_term=0,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    assert next(e.message for e in eff if isinstance(e, SendRpcEffect)) == AppendEntriesResponse(
        term=3, success=False
    )

    # Superseded timer generations must be completely ignored.
    assert core.step(ElectionTimeoutEvent(now_ms=50, timer_generation=old_timer - 1)) == []
    assert core.step(HeartbeatTimeoutEvent(now_ms=50, timer_generation=999)) == []

    # Legitimate timeout starts a term-4 election (self-vote = 1 of 3 needed in a 5-node cluster).
    core.step(ElectionTimeoutEvent(now_ms=200, timer_generation=old_timer))
    assert core.role is Role.CANDIDATE
    assert core.current_term == 4

    # Delayed RequestVoteResponse from an older term (term 3) is ignored.
    assert (
        core.step(
            RpcReceivedEvent(
                now_ms=205,
                sender="n2",
                message=RequestVoteResponse(term=3, vote_granted=True, pre_vote=False),
            )
        )
        == []
    )

    # Duplicate votes from the SAME peer (n2) must NOT be double-counted to reach quorum of 3.
    for t in (210, 211, 212):
        core.step(
            RpcReceivedEvent(
                now_ms=t,
                sender="n2",
                message=RequestVoteResponse(term=4, vote_granted=True, pre_vote=False),
            )
        )
    assert core.role is Role.CANDIDATE

    # Receiving a same-term AppendEntries means another node won term 4 -> revert to FOLLOWER.
    eff = core.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n3",
            message=AppendEntriesRequest(
                term=4,
                leader_id="n3",
                prev_log_index=0,
                prev_log_term=0,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    assert core.status().role is Role.FOLLOWER
    assert core.leader_id == "n3"
    assert next(e.message for e in eff if isinstance(e, SendRpcEffect)) == AppendEntriesResponse(
        term=4, success=True, match_index=0
    )


# --- Pre-Vote (§9.6) & Asymmetric Partition Liveness ---


def test_pre_vote_isolated_follower_no_term_inflation_and_clean_heal() -> None:
    """Verify Pre-Vote (§9.6) stops an isolated follower from disrupting the cluster when it heals.

    Scenario: Isolate one follower in a 5-node cluster for 2 seconds, then reconnect it.

    Why it matters: In basic Raft without Pre-Vote, an isolated follower repeatedly times out and
    bumps its `current_term`. When the partition heals, its inflated term forces the healthy leader
    to step down and triggers a needless failover outage. Pre-Vote avoids incrementing the term
    unless a majority first confirms it would vote for the candidate.
    """
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=21, raft_config=RaftConfig(pre_vote=True))
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    term = cluster.node(leader).current_term
    victim = next(n for n in nodes if n != leader)

    cluster.isolate(victim)
    cluster.run_for_ms(2_000)

    # Isolated node sent pre-votes but NEVER inflated its term or voted_for.
    assert cluster.node(victim).current_term == term
    assert cluster.node(victim).pre_voting is True
    pre_votes = [
        m
        for m in cluster.sent_messages
        if m.src == victim and isinstance(m.message, RequestVoteRequest) and m.message.pre_vote
    ]
    assert len(pre_votes) >= 3
    assert cluster.single_leader() == leader
    assert cluster.node(leader).current_term == term

    # Healing causes ZERO disruption to leader or term.
    cluster.heal_all()
    cluster.run_for_ms(1_000)
    assert cluster.single_leader() == leader
    assert cluster.node(leader).current_term == term
    assert cluster.node(victim).pre_voting is False


def test_asymmetric_partition_preserves_liveness_with_pre_vote() -> None:
    """Verify Pre-Vote prevents a one-way partitioned follower from deposing a healthy leader.

    Scenario: Drop only `leader -> victim`, leaving `victim -> everyone` open. The victim stops
    receiving heartbeats, times out, and broadcasts Pre-Vote requests to the healthy cluster.

    Why it matters: Without Pre-Vote (and leader-lease rejection of Pre-Votes), the victim would
    keep starting real elections with higher terms and repeatedly knock the healthy leader offline.
    """
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(nodes, seed=33, raft_config=RaftConfig(pre_vote=True))
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    term = cluster.node(leader).current_term
    victim = next(n for n in nodes if n != leader)

    # One-way drop: leader -> victim blocked, victim -> everyone STILL delivered.
    cluster.drop_link(leader, victim)
    cluster.run_for_ms(3_000)

    # Healthy peers reject victim's Pre-Votes because they still hear heartbeats from `leader`.
    assert cluster.single_leader() == leader
    assert cluster.node(leader).current_term == term
    assert cluster.node(victim).current_term == term


def test_pre_vote_higher_term_catch_up_and_failover() -> None:
    """Ensure a node lagging at a lower term catches up under Pre-Vote and helps elect a new leader.

    Scenario: Boot `n1` and `n2` at term 5 while `n3` is behind at term 1, elect a leader, then
    crash that leader.

    Why it matters: Pre-Vote must not accidentally lock out lagging followers from learning the
    cluster's current term; otherwise after a leader crash the remaining nodes could fail to form
    a quorum.
    """
    nodes = ("n1", "n2", "n3")
    initial = {
        "n1": PersistedState(HardState(current_term=5), ()),
        "n2": PersistedState(HardState(current_term=5), ()),
        "n3": PersistedState(HardState(current_term=1), ()),
    }
    cluster = SimulatedCluster(
        nodes, seed=5, raft_config=RaftConfig(pre_vote=True), initial_storage=initial
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    first_leader = cluster.single_leader()
    assert first_leader is not None
    assert cluster.node("n3").current_term >= 5

    # Crash leader -> remaining two (including formerly lagging n3) elect a new leader.
    cluster.crash_node(first_leader)
    assert cluster.run_until(
        lambda: cluster.single_leader() is not None and cluster.single_leader() != first_leader,
        max_ms=3_000,
    )


# --- Faulty Network Chaos Elections & Leader Crash Failover ---


@pytest.mark.parametrize("node_ids", [("n1", "n2", "n3"), ("n1", "n2", "n3", "n4", "n5")])
@pytest.mark.parametrize("seed", list(range(10)))
def test_faulty_network_elections_seeded(node_ids: tuple[str, ...], seed: int) -> None:
    """Stress-test elections across 20 seeds under 15% packet loss, 15% duplication, and jitter.

    Why it matters: Proves both liveness (a leader still emerges despite heavy packet loss) and
    safety (the simulator's InvariantMonitor checks Election Safety after every single event).
    """
    cluster = SimulatedCluster(
        node_ids,
        seed=seed,
        raft_config=RaftConfig(pre_vote=True),
        network_config=NetworkConfig(
            min_delay_ms=5, max_delay_ms=40, drop_rate=0.15, dup_rate=0.15
        ),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=10_000)
    cluster.run_for_ms(1_000)
    # InvariantMonitor ran after every single step without raising.


def test_leader_crash_failover_five_nodes() -> None:
    """Crash the elected leader in a 5-node cluster and verify a successor wins a higher term.

    Why it matters: Leader failover is Raft's core availability guarantee; once heartbeats stop,
    a follower must time out and win a majority among the 4 survivors.
    """
    cluster = SimulatedCluster(("n1", "n2", "n3", "n4", "n5"), seed=77)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)
    old_leader = cluster.single_leader()
    assert old_leader is not None
    old_term = cluster.node(old_leader).current_term

    cluster.crash_node(old_leader)
    assert cluster.run_until(
        lambda: cluster.single_leader() is not None and cluster.single_leader() != old_leader,
        max_ms=3_000,
    )
    new_leader = cluster.single_leader()
    assert new_leader is not None
    assert cluster.node(new_leader).current_term > old_term
