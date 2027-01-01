"""Slice 2 tests: log replication, leader NOOP, Figure 7, fast backtracking, Figure 8.

Covers how Raft replicates client commands safely across crashes and message reordering:
- Happy-path replication, follower redirects, leadership-loss rejection, and election NOOPs (§8).
- Divergent-log repair for every scenario in Figure 7(a)-(f) of the Raft paper.
- Fast conflict backtracking (`XLen`, `XTerm`, `XIndex`) vs. 1-by-1 fallback.
- Protection against reordered/stale `AppendEntries` requests and responses.
- The Figure 8 (§5.4.2) rule forbidding direct commits of entries from prior terms.
"""

from __future__ import annotations

import random

import pytest

from pyraft_asyncio.core import (
    ClientProposalEvent,
    ElectionTimeoutEvent,
    PersistEffect,
    RaftConfig,
    RaftCore,
    RejectProposalEffect,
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
    RequestVoteResponse,
    Role,
)
from tests.harness.des import NetworkConfig, SimulatedCluster


def _cmd(index: int, term: int, payload: bytes | None = None) -> LogEntry:
    """Build a COMMAND LogEntry with an optional deterministic `t<term>-i<index>` payload."""
    data = payload if payload is not None else f"t{term}-i{index}".encode()
    return LogEntry(index=index, term=term, kind=EntryKind.COMMAND, command=data)


def _entries_from_terms(terms: list[int]) -> tuple[LogEntry, ...]:
    """Convert a list of per-slot terms (e.g. from Figure 7) into 1-indexed LogEntry objects."""
    return tuple(_cmd(idx, term) for idx, term in enumerate(terms, start=1))


def _make_leader_core(
    node_id: str,
    peers: list[str],
    term: int,
    entries: tuple[LogEntry, ...],
    *,
    append_noop_on_election: bool = False,
) -> RaftCore:
    """Elect node_id directly into LEADER state in `term` with given pre-existing entries.

    Used by unit tests to inspect exact `RaftCore` effects without running a full cluster.
    """
    persisted = PersistedState(HardState(current_term=term - 1), entries)
    core = RaftCore(
        node_id,
        peers,
        config=RaftConfig(pre_vote=False, append_noop_on_election=append_noop_on_election),
        persisted=persisted,
        rng=random.Random(1),
    )
    start_eff = core.step(StartEvent(now_ms=0))
    timer_gen = next(
        e.timer_generation for e in start_eff if isinstance(e, ResetElectionTimerEffect)
    )
    core.step(ElectionTimeoutEvent(now_ms=200, timer_generation=timer_gen))
    assert core.current_term == term
    last_idx = core.log[-1].index
    last_term = core.log[-1].term
    for peer in peers:
        if core.role is Role.LEADER:
            break
        core.step(
            RpcReceivedEvent(
                now_ms=205,
                sender=peer,
                message=RequestVoteResponse(term=term, vote_granted=True, pre_vote=False),
            )
        )
    assert core.role is Role.LEADER
    assert core.log[-1].index >= last_idx
    assert core.log[-1].term >= last_term
    return core


# --- Basic Replication, Redirects, Leadership Lost & Leader NOOP (§8) ---


@pytest.mark.parametrize("node_ids", [("n1",), ("n1", "n2", "n3"), ("n1", "n2", "n3", "n4", "n5")])
def test_basic_replication_and_persistence(node_ids: tuple[str, ...]) -> None:
    """Submit 5 commands and verify identical log replication, application, and disk persistence.

    Why it matters: Verifies Raft's baseline State Machine Safety guarantee -- every node applies
    the exact same command sequence in the exact same order and durably persists it to storage.
    """
    cluster = SimulatedCluster(node_ids, seed=42)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    commands = [f"cmd-{i}".encode() for i in range(5)]
    proposal_ids = [cluster.submit_to_leader(cmd) for cmd in commands]

    assert cluster.run_until(
        lambda: all(pid in cluster.committed_proposals for pid in proposal_ids),
        max_ms=3_000,
    )
    assert cluster.run_until(
        lambda: all(cluster.applied_commands(nid) == commands for nid in node_ids),
        max_ms=3_000,
    )

    leader = cluster.single_leader()
    assert leader is not None
    leader_log = cluster.node(leader).log
    # In-memory logs (index 0 is the sentinel entry) and persisted WAL entries must match exactly.
    for nid in node_ids:
        assert cluster.node(nid).log == leader_log
        assert tuple(cluster.storage(nid).entries) == leader_log[1:]


def test_follower_rejects_proposal_with_leader_hint() -> None:
    """Verify a follower rejects client writes and hints who the current leader is.

    Why it matters: Raft routes all writes through the leader. Returning `("not_leader", leader)`
    lets clients redirect immediately instead of polling every node blindly.
    """
    cluster = SimulatedCluster(("n1", "n2", "n3"), seed=10)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader is not None
    assert cluster.run_until(
        lambda: all(cluster.node(n).leader_id == leader for n in ("n1", "n2", "n3")),
        max_ms=1_000,
    )
    follower = next(n for n in ("n1", "n2", "n3") if n != leader)

    pid = cluster.submit(follower, b"nope")
    assert cluster.run_until(lambda: pid in cluster.rejected_proposals, max_ms=1_000)
    assert cluster.rejected_proposals[pid] == ("not_leader", leader)


def test_pending_proposal_rejected_on_leadership_loss() -> None:
    """Verify an uncommitted client proposal is rejected if the leader steps down mid-flight.

    Why it matters: Once deposed, the old leader does not know whether its uncommitted entry will
    be overwritten by the new leader. Rejecting pending callers with `leadership_lost` prevents
    client requests from hanging forever.
    """
    leader = _make_leader_core("n1", ["n2", "n3"], term=2, entries=())
    eff1 = leader.step(ClientProposalEvent(now_ms=210, proposal_id=7, command=b"in-flight"))
    assert isinstance(eff1[0], PersistEffect)

    # Higher-term AppendEntries forces step-down -> pending proposal 7 is rejected with new leader.
    eff2 = leader.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=AppendEntriesRequest(
                term=5,
                leader_id="n2",
                prev_log_index=0,
                prev_log_term=0,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    assert leader.role is Role.FOLLOWER
    assert RejectProposalEffect(proposal_id=7, reason="leadership_lost", leader_id="n2") in eff2


def test_leader_noop_auto_flushes_prior_term_entry() -> None:
    """Verify a newly elected leader's NOOP entry (§8) commits left-over entries from prior terms.

    Scenario: All 3 nodes start with an uncommitted term-1 command at index 1. A term-2 leader is
    elected with `append_noop_on_election=True` and no new client writes arrive.

    Why it matters: Because of the Figure 8 rule (§5.4.2), a leader cannot directly commit entries
    from older terms. Committing a NOOP in its own term safely flushes prior-term entries so an
    idle cluster never leaves committed work stuck unapplied.
    """
    # Pre-seed all 3 nodes with an uncommitted term-1 entry at index 1.
    prior = (_cmd(1, 1, b"legacy"),)
    initial = {nid: PersistedState(HardState(current_term=1), prior) for nid in ("n1", "n2", "n3")}
    cluster = SimulatedCluster(
        ("n1", "n2", "n3"),
        seed=17,
        raft_config=RaftConfig(pre_vote=True, append_noop_on_election=True),
        initial_storage=initial,
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    # Without ANY new client proposal, the term-2 leader's NOOP commits and flushes index 1.
    assert cluster.run_until(
        lambda: all(cluster.applied_commands(nid) == [b"legacy"] for nid in ("n1", "n2", "n3")),
        max_ms=3_000,
    )
    leader = cluster.single_leader()
    assert leader is not None
    assert cluster.node(leader).log[2].kind is EntryKind.NOOP
    assert cluster.node(leader).log[2].term >= 2
    assert cluster.node(leader).commit_index == 2


# --- Figure 7 (a)-(f) Log Divergence Convergence ---


@pytest.mark.parametrize(
    ("label", "follower_terms"),
    [
        ("a", [1, 1, 1, 4, 4, 5, 5, 6, 6]),
        ("b", [1, 1, 1, 4]),
        ("c", [1, 1, 1, 4, 4, 5, 5, 6, 6, 6, 6]),
        ("d", [1, 1, 1, 4, 4, 5, 5, 6, 6, 6, 7, 7]),
        ("e", [1, 1, 1, 4, 4, 4, 4]),
        ("f", [1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3]),
    ],
)
def test_figure_7_log_divergence_convergence(label: str, follower_terms: list[int]) -> None:
    """Repair all six divergent follower logs from Figure 7(a)-(f) of the Raft paper.

    Scenario: A newly elected term-8 leader holds `[1,1,1,4,4,5,5,6,6,6]` while a follower holds
    one of Figure 7's six crash-induced shapes: missing entries (a, b), extra uncommitted entries
    (c, d), or deeply diverged branches from failed leaders (e, f).

    Why it matters: After repeated crashes and partitions, followers can have arbitrary gaps or
    conflicting suffixes. The leader's `prev_log_index`/`prev_log_term` consistency check must
    locate the exact divergence point, overwrite conflicting entries, and never corrupt the shared
    prefix.
    """
    leader_terms = [1, 1, 1, 4, 4, 5, 5, 6, 6, 6]
    leader_entries = _entries_from_terms(leader_terms)
    follower_entries = _entries_from_terms(follower_terms)

    initial = {
        "n1": PersistedState(HardState(current_term=8, voted_for="n1"), leader_entries),
        "n2": PersistedState(HardState(current_term=7), follower_entries),
    }
    cluster = SimulatedCluster(
        ("n1", "n2"),
        seed=1,
        raft_config=RaftConfig(pre_vote=False, append_noop_on_election=False),
        initial_storage=initial,
    )
    # Elect n1 legitimately in term 8 (starting from term 7 -> election increments to term 8)
    # and use direct RPC exchange so n2 cannot interrupt n1.
    from pyraft_asyncio import RequestVoteResponse, ResetElectionTimerEffect

    leader = RaftCore(
        "n1",
        ["n2"],
        config=RaftConfig(pre_vote=False, append_noop_on_election=False),
        persisted=PersistedState(HardState(current_term=7), leader_entries),
        rng=random.Random(1),
    )
    start_effs = leader.step(StartEvent(now_ms=0))
    elec_timer = next(
        e.timer_generation for e in start_effs if isinstance(e, ResetElectionTimerEffect)
    )
    leader.step(ElectionTimeoutEvent(now_ms=200, timer_generation=elec_timer))
    leader_effects = leader.step(
        RpcReceivedEvent(
            now_ms=205,
            sender="n2",
            message=RequestVoteResponse(term=8, vote_granted=True, pre_vote=False),
        )
    )
    assert leader.role is Role.LEADER
    assert leader.current_term == 8

    follower = RaftCore(
        "n2",
        ["n1"],
        config=RaftConfig(pre_vote=False, append_noop_on_election=False),
        persisted=initial["n2"],
        rng=random.Random(2),
    )
    follower_storage = cluster.storage("n2")

    # Stale term response must be ignored cleanly.
    stale_effects = leader.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=7, success=False),
        )
    )
    assert not stale_effects

    def _pump(initial_effects: list[object]) -> None:
        """Deliver AppendEntries requests and replies back and forth until logs settle."""
        pending: list[tuple[str, str, AppendEntriesRequest | AppendEntriesResponse]] = [
            ("n1", e.peer_id, e.message)
            for e in initial_effects
            if isinstance(e, SendRpcEffect)
            and isinstance(e.message, (AppendEntriesRequest, AppendEntriesResponse))
        ]
        for _ in range(30):
            if not pending:
                break
            src, dst, msg = pending.pop(0)
            target = follower if dst == "n2" else leader
            effects = target.step(RpcReceivedEvent(now_ms=20, sender=src, message=msg))
            for eff in effects:
                if isinstance(eff, PersistEffect) and dst == "n2":
                    follower_storage.apply_persist(eff)
                elif isinstance(eff, SendRpcEffect) and isinstance(
                    eff.message, (AppendEntriesRequest, AppendEntriesResponse)
                ):
                    pending.append((dst, eff.peer_id, eff.message))

    _pump(list(leader_effects))
    assert follower.log[: len(leader_entries) + 1] == leader.log, f"Figure 7({label}) prefix"

    # For cases (c) and (d), follower has extra uncommitted entries past index 10.
    # Safe Raft preserves them on empty heartbeats; appending a new term-8 entry truncates them.
    if len(follower.log) > len(leader.log):
        prop_effects = leader.step(
            ClientProposalEvent(now_ms=30, proposal_id=1, command=b"new-term8")
        )
        _pump(list(prop_effects))
        expected_entries = (*leader_entries, _cmd(11, 8, b"new-term8"))
    else:
        expected_entries = leader_entries

    assert follower.log == leader.log, f"Figure 7({label}) mismatch"
    assert tuple(follower_storage.entries) == expected_entries


# --- Fast Conflict Backtracking (XLen / XTerm / XIndex / fallback) ---


def test_fast_backtrack_xlen() -> None:
    """Jump `next_index` straight to the follower's log length (`XLen`) when its log is too short.

    Scenario: Leader has 40 entries; follower only has 2. Leader probes at `prev_log_index=40`.

    Why it matters: Naive Raft decrements `next_index` by 1 per round trip (38 RTTs here).
    Returning `conflict_index = len(follower.log)` lets the leader skip straight from 41 to 3 in
    one RTT.
    """
    leader_entries = _entries_from_terms([1] * 40)
    follower_entries = _entries_from_terms([1, 1])

    leader = _make_leader_core("n1", ["n2", "n3"], term=2, entries=leader_entries)
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=2), follower_entries),
    )

    # Leader tries prev_log_index=40 -> follower returns conflict_term=None, conflict_index=3.
    eff_f = follower.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n1",
            message=AppendEntriesRequest(
                term=2,
                leader_id="n1",
                prev_log_index=40,
                prev_log_term=1,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    resp = next(e.message for e in eff_f if isinstance(e, SendRpcEffect))
    assert resp == AppendEntriesResponse(
        term=2, success=False, match_index=0, conflict_term=None, conflict_index=3
    )

    # Single rejected response jumps next_index straight from 41 -> 3.
    leader.step(RpcReceivedEvent(now_ms=215, sender="n2", message=resp))
    assert leader.next_index["n2"] == 3


def test_fast_backtrack_xterm_absent_in_leader() -> None:
    """Skip an entire conflicting term in one RTT when the leader does not contain `XTerm`.

    Scenario: Leader has `[1, 3, 3, ...]` while follower has `[1, 2, 2, ...]`. At index 11, the
    follower reports `conflict_term=2` starting at `conflict_index=2`.

    Why it matters: Because the leader has zero entries from term 2, every term-2 slot on the
    follower must be overwritten. Jumping straight to `conflict_index=2` skips 10 entries in 1 RTT.
    """
    leader_entries = _entries_from_terms([1] + [3] * 10)
    follower_entries = _entries_from_terms([1] + [2] * 25)

    leader = _make_leader_core("n1", ["n2", "n3"], term=4, entries=leader_entries)
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=4), follower_entries),
    )

    eff_f = follower.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n1",
            message=AppendEntriesRequest(
                term=4,
                leader_id="n1",
                prev_log_index=11,
                prev_log_term=3,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    resp = next(e.message for e in eff_f if isinstance(e, SendRpcEffect))
    assert resp == AppendEntriesResponse(
        term=4, success=False, match_index=0, conflict_term=2, conflict_index=2
    )

    leader.step(RpcReceivedEvent(now_ms=215, sender="n2", message=resp))
    assert leader.next_index["n2"] == 2


def test_fast_backtrack_xterm_present_in_leader() -> None:
    """Jump just past the leader's last entry of `XTerm` when both logs share that term.

    Scenario: Leader has `[t1, t2, t2, t4, t4]` and follower has `[t1, t2, t2, t2, t2, t2]`.
    At index 5, follower reports `conflict_term=2, conflict_index=2`.

    Why it matters: The leader also has term-2 entries up through index 3, so indices 1..3 already
    match. Setting `next_index = 4` avoids needlessly resending indices 2 and 3.
    """
    # Leader: [t1, t2, t2, t4, t4] (last index of term 2 is 3 -> next_index should jump to 4).
    leader_entries = _entries_from_terms([1, 2, 2, 4, 4])
    follower_entries = _entries_from_terms([1, 2, 2, 2, 2, 2])

    leader = _make_leader_core("n1", ["n2", "n3"], term=5, entries=leader_entries)
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=5), follower_entries),
    )

    eff_f = follower.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n1",
            message=AppendEntriesRequest(
                term=5,
                leader_id="n1",
                prev_log_index=5,
                prev_log_term=4,
                entries=(),
                leader_commit=0,
            ),
        )
    )
    resp = next(e.message for e in eff_f if isinstance(e, SendRpcEffect))
    assert resp == AppendEntriesResponse(
        term=5, success=False, match_index=0, conflict_term=2, conflict_index=2
    )

    leader.step(RpcReceivedEvent(now_ms=215, sender="n2", message=resp))
    assert leader.next_index["n2"] == 4


def test_fast_backtrack_fallback_decrement_when_no_hints() -> None:
    """Fall back to decrementing `next_index` by 1 if a rejection carries no conflict hints.

    Why it matters: Preserves compatibility with minimal Raft peers that do not populate
    `conflict_term` or `conflict_index`.
    """
    leader_entries = _entries_from_terms([1, 1, 1, 1, 1])
    leader = _make_leader_core("n1", ["n2", "n3"], term=2, entries=leader_entries)
    assert leader.next_index["n2"] == 6

    leader.step(
        RpcReceivedEvent(
            now_ms=215,
            sender="n2",
            message=AppendEntriesResponse(
                term=2, success=False, match_index=0, conflict_term=None, conflict_index=None
            ),
        )
    )
    assert leader.next_index["n2"] == 5


# --- Reordered Stale AppendEntries & Stale Reply Protection ---


def test_reordered_stale_append_entries_preserves_suffix_and_commit() -> None:
    """Do NOT truncate a follower's log or lower `commit_index` on a delayed, shorter AppendEntries.

    Scenario: Follower already has committed entries `[e1, e2, e3]`. A stale network packet arrives
    late carrying only `[e1]` with `leader_commit=1`.

    Why it matters: A classic Raft implementation bug is unconditionally slicing the follower's log
    to `prev_log_index + len(entries)`. Doing so on a reordered packet deletes committed entries!
    Raft §5.3 only truncates when an existing entry conflicts (same index, different term).
    """
    e1, e2, e3 = _cmd(1, 1, b"a"), _cmd(2, 1, b"b"), _cmd(3, 1, b"c")
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=1), (e1, e2, e3)),
    )
    # Advance commit_index to 3.
    follower.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n1",
            message=AppendEntriesRequest(
                term=1,
                leader_id="n1",
                prev_log_index=3,
                prev_log_term=1,
                entries=(),
                leader_commit=3,
            ),
        )
    )
    assert follower.commit_index == 3

    # Deliver stale shorter prefix carrying only e1 with leader_commit=1.
    effects = follower.step(
        RpcReceivedEvent(
            now_ms=20,
            sender="n1",
            message=AppendEntriesRequest(
                term=1,
                leader_id="n1",
                prev_log_index=0,
                prev_log_term=0,
                entries=(e1,),
                leader_commit=1,
            ),
        )
    )
    # Suffix [e2, e3] and commit_index=3 stay intact, and no redundant disk write occurs.
    assert follower.log == (follower.log[0], e1, e2, e3)
    assert follower.commit_index == 3
    assert not any(isinstance(e, PersistEffect) for e in effects)
    resp = next(e.message for e in effects if isinstance(e, SendRpcEffect))
    assert resp == AppendEntriesResponse(term=1, success=True, match_index=1)


def test_follower_commit_clamped_to_last_new_index() -> None:
    """Clamp follower `commit_index` to `min(leader_commit, last_new_index)` (Raft §5.3 Rule 5).

    Scenario: Follower holds unverified old entries at indices 2 and 3. A heartbeat from a term-2
    leader matches only `prev_log_index=1` but advertises `leader_commit=3`.

    Why it matters: Entries 2 and 3 on this follower might conflict with the leader's committed log.
    Advancing `commit_index` past the verified prefix (`last_new_index=1`) would apply wrong data!
    """
    e1, e2_old, e3_old = _cmd(1, 1), _cmd(2, 1), _cmd(3, 1)
    follower = RaftCore(
        "n2",
        ["n1", "n3"],
        config=RaftConfig(pre_vote=False),
        persisted=PersistedState(HardState(current_term=2), (e1, e2_old, e3_old)),
    )
    # Heartbeat matches only through index 1 with leader_commit=3 -> must clamp commit_index to 1.
    follower.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n1",
            message=AppendEntriesRequest(
                term=2,
                leader_id="n1",
                prev_log_index=1,
                prev_log_term=1,
                entries=(),
                leader_commit=3,
            ),
        )
    )
    assert follower.commit_index == 1
    assert follower.last_applied == 1


def test_leader_ignores_stale_append_entries_responses() -> None:
    """Ensure delayed AppendEntries replies never regress a leader's `match_index` or `next_index`.

    Why it matters: Network reordering can deliver an earlier reply after a later one already
    confirmed replication up to index 5. Regressing `match_index` or `next_index` wastes bandwidth
    and could break monotonic commit tracking.
    """
    entries = _entries_from_terms([1, 1, 1, 1, 1])
    leader = _make_leader_core("n1", ["n2", "n3"], term=2, entries=entries)

    # Confirm n2 matched all 5 entries.
    leader.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=2, success=True, match_index=5),
        )
    )
    assert leader.match_index["n2"] == 5
    assert leader.next_index["n2"] == 6

    # Stale success reply with lower match_index must NOT regress match_index/next_index.
    leader.step(
        RpcReceivedEvent(
            now_ms=211,
            sender="n2",
            message=AppendEntriesResponse(term=2, success=True, match_index=2),
        )
    )
    assert leader.match_index["n2"] == 5
    assert leader.next_index["n2"] == 6

    # Stale failure reply must NOT regress next_index below match_index + 1.
    leader.step(
        RpcReceivedEvent(
            now_ms=212,
            sender="n2",
            message=AppendEntriesResponse(term=2, success=False, conflict_index=1),
        )
    )
    assert leader.match_index["n2"] == 5
    assert leader.next_index["n2"] == 6


# --- Figure 8 Commit Rule (§5.4.2) ---


def test_figure_8_does_not_commit_prior_term_entry_directly() -> None:
    """Reproduce Raft Figure 8 (§5.4.2): never commit a prior-term entry by counting replicas alone.

    Scenario: A term-4 leader holds `(1, t1)` and `(2, t2)` and replicates index 2 onto a majority
    (3 of 5 nodes). It must leave `commit_index` at 0 until it replicates a NEW term-4 entry at
    index 3 onto a majority, which then commits indices 1, 2, and 3 together.

    Why it matters: Even when `(2, t2)` is on a majority, another node holding `(2, t3)` could win
    a future election and overwrite `(2, t2)`. Committing `(2, t2)` directly would cause data loss!
    """
    e1_t1 = _cmd(1, 1, b"e1")
    e2_t2 = _cmd(2, 2, b"e2-term2")

    leader = _make_leader_core("n1", ["n2", "n3", "n4", "n5"], term=4, entries=(e1_t1, e2_t2))
    assert leader.commit_index == 0

    # Replicate index 2 (term 2) to n2 and n3 -> now on MAJORITY (n1, n2, n3 = 3 of 5).
    leader.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=4, success=True, match_index=2),
        )
    )
    leader.step(
        RpcReceivedEvent(
            now_ms=211,
            sender="n3",
            message=AppendEntriesResponse(term=4, success=True, match_index=2),
        )
    )
    # Figure 8 rule: leader in term 4 MUST NOT commit entry from term 2 directly.
    assert leader.commit_index == 0
    assert leader.last_applied == 0

    # Now append a term-4 entry and replicate to majority -> commits indices 1, 2, AND 3 together.
    leader.step(ClientProposalEvent(now_ms=220, proposal_id=1, command=b"e3-term4"))
    leader.step(
        RpcReceivedEvent(
            now_ms=225,
            sender="n2",
            message=AppendEntriesResponse(term=4, success=True, match_index=3),
        )
    )
    eff = leader.step(
        RpcReceivedEvent(
            now_ms=226,
            sender="n3",
            message=AppendEntriesResponse(term=4, success=True, match_index=3),
        )
    )
    assert leader.commit_index == 3
    assert leader.last_applied == 3
    # Leader immediately broadcasts the updated commit_index=3 so followers apply too.
    assert any(
        isinstance(e, SendRpcEffect)
        and isinstance(e.message, AppendEntriesRequest)
        and e.message.leader_commit == 3
        for e in eff
    )


def test_figure_8_overwrite_by_higher_last_term_leader() -> None:
    """Complete Figure 8(c)-(d): a `(2, t3)` leader wins election and safely overwrites `(2, t2)`.

    Scenario: `n1, n2, n3` hold uncommitted `(2, t2)` (a majority!) while `n5` holds `(2, t3)`.
    `n5` times out first, wins the term-5 election because `t3 > t2` (§5.4.1), and replaces
    `(2, t2)` across all 5 nodes with `(2, t3)`.

    Why it matters: Proves why the Figure 8 rule above is mandatory -- overwriting `(2, t2)` is
    completely safe ONLY because the earlier term-4 leader refused to commit it.
    """
    e1_t1 = _cmd(1, 1, b"e1")
    e2_t2 = _cmd(2, 2, b"e2-term2")
    e2_t3 = _cmd(2, 3, b"e2-term3")

    # Figure 8(c)-(d): n1, n2, n3 have (2, t2) replicated on a majority (UNCOMMITTED);
    # n5 has (2, t3). n5 wins term 5 election and safely overwrites (2, t2) with (2, t3).
    initial = {
        "n1": PersistedState(HardState(current_term=4), (e1_t1, e2_t2)),
        "n2": PersistedState(HardState(current_term=4), (e1_t1, e2_t2)),
        "n3": PersistedState(HardState(current_term=4), (e1_t1, e2_t2)),
        "n4": PersistedState(HardState(current_term=4), (e1_t1,)),
        "n5": PersistedState(HardState(current_term=4), (e1_t1, e2_t3)),
    }
    # Give n5 a shorter timeout so it starts the term-5 election first.
    configs = {
        nid: RaftConfig(
            election_timeout_min_ms=150 if nid == "n5" else 400,
            election_timeout_max_ms=150 if nid == "n5" else 500,
            heartbeat_interval_ms=50,
            pre_vote=True,
            append_noop_on_election=True,
        )
        for nid in ("n1", "n2", "n3", "n4", "n5")
    }
    cluster = SimulatedCluster(
        ("n1", "n2", "n3", "n4", "n5"),
        seed=8,
        raft_config=configs,
        initial_storage=initial,
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=3_000)

    leader = cluster.single_leader()
    assert leader == "n5"
    assert cluster.run_until(
        lambda: all(
            len(cluster.node(nid).log) >= 3 and cluster.node(nid).log[2] == e2_t3
            for nid in ("n1", "n2", "n3", "n4", "n5")
        ),
        max_ms=3_000,
    )
    # All 5 nodes converge on e2_t3 and apply it cleanly with zero InvariantViolations.
    assert cluster.run_until(
        lambda: all(
            cluster.applied_commands(nid) == [b"e1", b"e2-term3"]
            for nid in ("n1", "n2", "n3", "n4", "n5")
        ),
        max_ms=3_000,
    )


# --- Faulty-Network Replication Chaos ---


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_faulty_network_replication_chaos(seed: int) -> None:
    """Replicate 15 commands across 5 nodes under 15% packet loss, 15% duplication, and jitter.

    Why it matters: Combines replication retries, out-of-order delivery, and transient re-elections
    while the DES InvariantMonitor validates Raft safety after every single step.
    """
    nodes = ("n1", "n2", "n3", "n4", "n5")
    cluster = SimulatedCluster(
        nodes,
        seed=seed,
        raft_config=RaftConfig(pre_vote=True, append_noop_on_election=True),
        network_config=NetworkConfig(
            min_delay_ms=5, max_delay_ms=40, drop_rate=0.15, dup_rate=0.15
        ),
    )
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=10_000)

    commands: list[bytes] = []
    proposal_ids: list[int] = []
    for i in range(15):
        # Re-check leader in case of transient re-election under drops.
        assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=5_000)
        cmd = f"chaos-{seed}-{i}".encode()
        pid = cluster.submit_to_leader(cmd)
        commands.append(cmd)
        proposal_ids.append(pid)
        cluster.run_for_ms(25)

    assert cluster.run_until(
        lambda: all(cluster.applied_commands(nid) == commands for nid in nodes),
        max_ms=15_000,
    )
