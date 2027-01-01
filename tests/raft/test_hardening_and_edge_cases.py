"""Comprehensive regression & fault-injection tests for Round 1 & Round 2 audit fixes.

This suite captures subtle protocol, security, storage, transport, and async
lifecycle edge cases uncovered during deep code audits of the Raft engine:
- Protocol & concurrency edge cases: leader step-down timer re-arming,
  Check-Quorum grace windows for newly added servers, ReadIndex quorum
  accounting across membership changes, 2-node leader self-removal, non-voter
  lease/sender spoofing guards, stale PreVote isolation, and chunked
  `InstallSnapshot` streaming under heartbeats and duplicate acks.
- Wire codec & resource safety: recursion-depth DoS, NaN/Infinity JSON,
  out-of-range integers, and duplicate/empty voter lists.
- Storage hardening: cross-format WAL collision detection (`FileWalStorage` vs
  `SegmentedWalStorage`), `StorageClosedError`, stale `.tmp` file sweeps,
  zeroed-tail vs mid-file-zero corruption, and `max_record_bytes` OOM guards.
- Transport hardening: TCP/UDP parameter validation, idempotent start/stop,
  oversize frame drops, stalled TCP write timeouts, UDP zero-chunk rejection,
  deterministic clock TTL expiry, and handler exception resilience.
- `RaftNode` lifecycle & invariants: eager validation, `CancelledError` waiter
  cleanup, `compact_log` error boundaries, concurrent `start()`, and
  effect-ordering checks in `RaftInvariantMonitor`.
"""

from __future__ import annotations

import asyncio
import random
import socket
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from pyraft_asyncio import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    ApplyEntriesEffect,
    AsyncioTcpTransport,
    AsyncioUdpTransport,
    ClientProposalEvent,
    ConfigChangeCommittedEffect,
    ConfigChangeEvent,
    ElectionTimeoutEvent,
    EntryKind,
    FileWalStorage,
    HardState,
    HeartbeatTimeoutEvent,
    InMemoryStorage,
    InstallSnapshotEffect,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LogEntry,
    LogIndex,
    NodeId,
    PersistedState,
    PersistEffect,
    ProposalCommittedEffect,
    RaftConfig,
    RaftCore,
    RaftError,
    RaftNode,
    ReadBarrierEvent,
    ReadBarrierReadyEffect,
    RequestVoteRequest,
    RequestVoteResponse,
    ResetElectionTimerEffect,
    ResetHeartbeatTimerEffect,
    Role,
    RpcMessage,
    RpcReceivedEvent,
    SegmentedWalStorage,
    SendRpcEffect,
    Snapshot,
    StartEvent,
    StorageClosedError,
    TakeSnapshotEvent,
    WalCorruptionError,
    __version__,
)
from pyraft_asyncio.transport.codec import decode_rpc, encode_rpc
from tests.harness.des import SimulatedCluster
from tests.harness.invariants import InvariantViolation, RaftInvariantMonitor


def _elect_leader(
    node_id: NodeId,
    peers: list[NodeId],
    *,
    config: RaftConfig | None = None,
    persisted: PersistedState | None = None,
    now_ms: int = 0,
) -> tuple[RaftCore, int]:
    """Drive RaftCore cleanly into LEADER role via public events, returning (core, hb_timer_gen).

    Avoids poking private attributes in tests: boots the node with `StartEvent`,
    triggers its election timeout, and feeds `RequestVoteResponse(vote_granted=True)`
    from peers until it transitions to `Role.LEADER`.
    """
    cfg = config if config is not None else RaftConfig(pre_vote=False)
    core = RaftCore(node_id, peers, config=cfg, persisted=persisted, rng=random.Random(1))
    s_eff = core.step(StartEvent(now_ms=now_ms))
    elec_gen = next(e.timer_generation for e in s_eff if isinstance(e, ResetElectionTimerEffect))
    effs = core.step(ElectionTimeoutEvent(now_ms=now_ms + 200, timer_generation=elec_gen))
    for peer in peers:
        if core.role is Role.LEADER:
            break
        effs = core.step(
            RpcReceivedEvent(
                now_ms=now_ms + 205,
                sender=peer,
                message=RequestVoteResponse(
                    term=core.current_term,
                    vote_granted=True,
                    pre_vote=False,
                ),
            )
        )
    assert core.role is Role.LEADER
    hb_id = next(e.timer_generation for e in effs if isinstance(e, ResetHeartbeatTimerEffect))
    return core, hb_id


# --- Protocol & Concurrency Regressions (R1-PROTO-4, 7, 8, 9, 10, 11, 12) ---


def test_leader_stepdown_on_rejected_higher_term_rv_rearms_election_timer() -> None:
    """R1-PROTO-4: Leader stepping down on stale higher-term RequestVote must arm election timer.

    Why this matters:
    Suppose a candidate `n3` with an outdated log (index 0) sends a higher-term
    `RequestVote(term=2)` to the current leader `n1`. Raft requires `n1` to
    step down to FOLLOWER in term 2 AND reject the vote (because `n3`'s log is
    stale). If `n1` forgot to emit `ResetElectionTimerEffect` on that rejected
    vote, it would sit as a follower with no active election timer forever --
    deadlocking the cluster if `n3` can never win an election.
    """
    leader, _ = _elect_leader("n1", ["n2", "n3"])
    assert leader.status().last_log_index == 1  # NOOP in term 1

    # Stale candidate n3 (log 0, term 0) sends higher-term RequestVote(term=2).
    effs = leader.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n3",
            message=RequestVoteRequest(
                term=2,
                candidate_id="n3",
                last_log_index=0,
                last_log_term=0,
                pre_vote=False,
            ),
        )
    )
    assert leader.role is Role.FOLLOWER
    assert leader.current_term == 2
    assert leader.next_index == {}
    assert leader.match_index == {}
    rv_resp = next(e.message for e in effs if isinstance(e, SendRpcEffect))
    assert rv_resp == RequestVoteResponse(term=2, vote_granted=False, pre_vote=False)
    assert any(isinstance(e, ResetElectionTimerEffect) for e in effs)


def test_check_quorum_grants_grace_window_to_newly_added_server() -> None:
    """R1-PROTO-7: Adding a server on an established leader must not trigger immediate step-down.

    Why this matters:
    Check-Quorum steps a leader down if a majority of voters have not replied
    within one `election_timeout_max_ms`. When a 1-node leader adds `n2` at
    t=1000 ms, `n2` has never sent an RPC yet. If `n2`'s last-contact time were
    initialized to 0 instead of `now_ms`, the very next heartbeat at t=1005 ms
    would falsely declare quorum lost and depose the leader before `n2` even
    had a chance to reply. After a full timeout window (t=1350 ms) with still
    no reply from `n2`, Check-Quorum *must* step down as expected.
    """
    leader, hb_id = _elect_leader(
        "n1",
        [],
        config=RaftConfig(
            election_timeout_min_ms=150,
            election_timeout_max_ms=300,
            heartbeat_interval_ms=50,
            check_quorum=True,
        ),
    )
    # Leader has been active well past election_timeout_max_ms (300ms).
    effs = leader.step(
        ConfigChangeEvent(now_ms=1000, change_id=1, action="add", target_node_id="n2")
    )
    assert leader.role is Role.LEADER
    assert leader.voters == ("n1", "n2")
    assert any(isinstance(e, SendRpcEffect) and e.peer_id == "n2" for e in effs)

    # Next heartbeat fires 5ms later before n2 can reply -> leader MUST stay leader!
    hb_effs = leader.step(HeartbeatTimeoutEvent(now_ms=1005, timer_generation=hb_id))
    assert leader.role is Role.LEADER
    hb_id2 = next(e.timer_generation for e in hb_effs if isinstance(e, ResetHeartbeatTimerEffect))

    # After the full grace window (> 300ms) with no reply from n2, Check-Quorum steps down.
    leader.step(HeartbeatTimeoutEvent(now_ms=1350, timer_generation=hb_id2))
    assert leader.status().role is Role.FOLLOWER


def test_read_index_does_not_count_removed_leader_or_follower_toward_quorum() -> None:
    """R1-PROTO-8: ReadIndex acks must only count current voting members after membership change.

    Why this matters:
    ReadIndex confirms leadership by collecting heartbeat acks from a quorum of
    voters. If a leader starts a ReadIndex round while voters are `{n1, n2, n3}`
    and then initiates self-removal (`voters = {n2, n3}`, quorum = 2), `n1` is
    no longer a voter. Counting `n1`'s implicit self-ack plus `n2` as 2-of-2
    would allow a stale read before `{n2, n3}` actually confirmed leadership!
    """
    leader, _ = _elect_leader("n1", ["n2", "n3"])
    # Commit initial NOOP (index 1).
    leader.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=1),
        )
    )
    # Start ReadIndex round while voters = (n1, n2, n3).
    r_effs = leader.step(ReadBarrierEvent(now_ms=215, barrier_id=7))
    ctx_id = next(
        e.message.heartbeat_ctx
        for e in r_effs
        if isinstance(e, SendRpcEffect) and isinstance(e.message, AppendEntriesRequest)
    )
    assert ctx_id > 0

    # Leader initiates self-removal: active voters immediately become (n2, n3), quorum = 2.
    leader.step(ConfigChangeEvent(now_ms=220, change_id=1, action="remove", target_node_id="n1"))
    assert leader.voters == ("n2", "n3")

    # Only n2 replies with heartbeat_ctx (1 of 2 voters in {n2, n3}); n1 is NOT a voter anymore,
    # so ReadBarrierReadyEffect MUST NOT fire yet!
    ack_n2 = leader.step(
        RpcReceivedEvent(
            now_ms=225,
            sender="n2",
            message=AppendEntriesResponse(
                term=1, success=True, match_index=1, heartbeat_ctx=ctx_id
            ),
        )
    )
    assert not any(isinstance(e, ReadBarrierReadyEffect) for e in ack_n2)

    # Once n3 also replies, both voters in {n2, n3} confirmed -> ReadBarrierReadyEffect fires!
    ack_n3 = leader.step(
        RpcReceivedEvent(
            now_ms=226,
            sender="n3",
            message=AppendEntriesResponse(
                term=1, success=True, match_index=1, heartbeat_ctx=ctx_id
            ),
        )
    )
    assert any(isinstance(e, ReadBarrierReadyEffect) and e.barrier_id == 7 for e in ack_n3)


def test_two_node_leader_self_removal_replicates_subsequent_proposals_and_reads() -> None:
    """R1-PROTO-9: In {n1, n2} -> {n2}, quorum()==1 must not skip replicating to n2.

    Why this matters:
    In a normal 1-node cluster `{n1}`, `quorum() == 1` means the leader can
    commit locally without sending `AppendEntries` to any peer. During leader
    self-removal from `{n1, n2}` to `{n2}`, `quorum()` is ALSO 1, yet `n1` is
    NOT in the voter set -- `n2` is! A naive `if quorum == 1: commit locally`
    shortcut would skip replicating to `n2` and commit entries that the sole
    surviving voter `n2` never received.
    """
    leader, _ = _elect_leader(
        "n1",
        ["n2"],
        config=RaftConfig(pre_vote=False, use_read_index=False),
    )
    # Commit initial NOOP so config change is permitted.
    leader.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=1),
        )
    )
    # Start self-removal: voters = ("n2",), quorum = 1, peers = ("n2",).
    leader.step(ConfigChangeEvent(now_ms=215, change_id=1, action="remove", target_node_id="n1"))
    assert leader.role is Role.LEADER
    assert leader.voters == ("n2",)

    # Proposal & log-based read barrier MUST replicate to n2 (not return early!).
    prop_effs = leader.step(ClientProposalEvent(now_ms=216, proposal_id=1, command=b"after-cfg"))
    assert any(isinstance(e, SendRpcEffect) and e.peer_id == "n2" for e in prop_effs)

    rb_effs = leader.step(ReadBarrierEvent(now_ms=217, barrier_id=1))
    assert any(isinstance(e, SendRpcEffect) and e.peer_id == "n2" for e in rb_effs)


def test_non_voter_lease_guard_and_sender_validation() -> None:
    """R1-PROTO-10 & R1-SEC-8: Guard non-voter RequestVote lease, replies, and sender identity.

    Why this matters:
    A decommissioned node that was removed from the cluster still knows peer
    addresses and will keep timing out and bumping its term (`term=99`).
    Without the Raft section 6 leader-lease guard and voter-membership checks,
    one removed or rogue node could repeatedly disrupt a healthy cluster by
    forcing the leader to step down. Likewise, an RPC whose transport `sender`
    does not match `candidate_id` or `leader_id` indicates spoofing/corruption
    and must be dropped before touching term state.
    """
    leader, _ = _elect_leader("n1", ["n2", "n3"])

    # 1. Removed / unknown non-voter sends real higher-term RequestVote while leader is active.
    assert (
        leader.step(
            RpcReceivedEvent(
                now_ms=220,
                sender="rogue",
                message=RequestVoteRequest(
                    term=99, candidate_id="rogue", last_log_index=99, last_log_term=99
                ),
            )
        )
        == []
    )
    assert leader.role is Role.LEADER
    assert leader.current_term == 1

    # 2. Non-voter sends higher-term AppendEntriesResponse / RequestVoteResponse / ISResponse.
    for msg in (
        AppendEntriesResponse(term=50, success=False),
        RequestVoteResponse(term=50, vote_granted=False, pre_vote=False),
        InstallSnapshotResponse(term=50, last_included_index=0),
    ):
        assert leader.step(RpcReceivedEvent(now_ms=221, sender="rogue", message=msg)) == []
    assert leader.role is Role.LEADER
    assert leader.current_term == 1

    # 3. Spoofed sender != candidate_id / leader_id is ignored.
    assert (
        leader.step(
            RpcReceivedEvent(
                now_ms=222,
                sender="n2",
                message=RequestVoteRequest(
                    term=10, candidate_id="n3", last_log_index=10, last_log_term=10
                ),
            )
        )
        == []
    )
    assert (
        leader.step(
            RpcReceivedEvent(
                now_ms=223,
                sender="n2",
                message=AppendEntriesRequest(
                    term=10,
                    leader_id="n3",
                    prev_log_index=0,
                    prev_log_term=0,
                    entries=(),
                    leader_commit=0,
                ),
            )
        )
        == []
    )
    assert leader.current_term == 1


def test_stale_prevote_reply_from_earlier_term_ignored_and_never_bumps_term() -> None:
    """R1-PROTO-11 & R1-COMMENTS-7: Stale PreVote grants from old terms cannot trigger elections.

    Why this matters:
    PreVote probes `current_term + 1` without incrementing the node's own term.
    Two subtle bugs can break it:
    1. A delayed PreVote grant from an earlier round (`term=2`) arriving during
       a newer round (`probing term=3`) could falsely count toward quorum.
    2. A higher-term PreVote *rejection* (`term=9`) must NEVER bump the node's
       `current_term` or emit a `PersistEffect`, because the entire point of
       PreVote is that partitioned nodes do not inflate cluster terms.
    """
    core = RaftCore("n1", ["n2", "n3"], config=RaftConfig(pre_vote=True), rng=random.Random(1))
    s_eff = core.step(StartEvent(now_ms=0))
    t1 = next(e.timer_generation for e in s_eff if isinstance(e, ResetElectionTimerEffect))

    # Advance to term 2 via leader heartbeat, then time out into PreVote probing term 3.
    hb_eff = core.step(
        RpcReceivedEvent(
            now_ms=50,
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
    t2 = next(e.timer_generation for e in hb_eff if isinstance(e, ResetElectionTimerEffect))
    assert t2 != t1
    core.step(ElectionTimeoutEvent(now_ms=500, timer_generation=t2))
    assert core.pre_voting is True
    assert core.current_term == 2

    # Delayed PreVote grant from term 1 (term=2 != current_term+1=3) must be ignored!
    assert (
        core.step(
            RpcReceivedEvent(
                now_ms=505,
                sender="n3",
                message=RequestVoteResponse(term=2, vote_granted=True, pre_vote=True),
            )
        )
        == []
    )
    assert core.role is Role.FOLLOWER
    assert core.current_term == 2

    # Higher-term PreVote rejection never mutates current_term or emits PersistEffect.
    rej_eff = core.step(
        RpcReceivedEvent(
            now_ms=506,
            sender="n3",
            message=RequestVoteResponse(term=9, vote_granted=False, pre_vote=True),
        )
    )
    assert rej_eff == []
    assert core.current_term == 2

    # Matching PreVote grant (term=3 == current_term+1) starts real election in term 3.
    go_eff = core.step(
        RpcReceivedEvent(
            now_ms=507,
            sender="n3",
            message=RequestVoteResponse(term=3, vote_granted=True, pre_vote=True),
        )
    )
    assert core.status().role is Role.CANDIDATE
    assert core.current_term == 3
    assert isinstance(go_eff[0], PersistEffect)


def test_chunked_leader_install_snapshot_and_bounded_append_entries() -> None:
    """R1-PROTO-12 & R1-SEC-5: Leader streams multi-chunk InstallSnapshot and caps AppendEntries.

    Why this matters:
    Production snapshots can be megabytes and catching-up logs can hold
    thousands of entries. Sending an entire log or snapshot in one gigantic RPC
    can blow past TCP/UDP frame limits or OOM the receiver. This test verifies:
    1. `AppendEntries` is capped at `max_entries_per_rpc=2`.
    2. An 80-byte snapshot streams to lagging peer `n3` in 3 chunks of <=32B.
    3. A follower rejects an incoming snapshot exceeding `max_snapshot_bytes`
       cleanly instead of buffering unbounded memory.
    """
    cfg = RaftConfig(
        pre_vote=False,
        snapshot_chunk_bytes=32,
        max_entries_per_rpc=2,
        max_snapshot_bytes=128,
    )
    leader, hb_id = _elect_leader("n1", ["n2"], config=cfg)
    follower = RaftCore("n2", ["n1"], config=cfg, rng=random.Random(2))
    follower.step(StartEvent(now_ms=0))

    # Append 4 entries on leader; max_entries_per_rpc=2 limits each AppendEntries to 2 entries.
    for i in range(1, 5):
        effs = leader.step(
            ClientProposalEvent(now_ms=210 + i, proposal_id=i, command=f"v{i}".encode())
        )
        ae_msgs = [
            e.message
            for e in effs
            if isinstance(e, SendRpcEffect) and isinstance(e.message, AppendEntriesRequest)
        ]
        assert all(len(m.entries) <= 2 for m in ae_msgs)

    # Mark all 5 entries (NOOP + 4 commands) committed via n2 ack, then snapshot 80 bytes (> 32).
    leader.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=5),
        )
    )
    snap_payload = b"S" * 80
    leader.step(TakeSnapshotEvent(now_ms=225, last_included_index=5, data=snap_payload))

    # Add lagging peer n3 (starts at next_index=6, backtracks to 1 <= snapshot_index=5).
    leader.step(ConfigChangeEvent(now_ms=230, change_id=1, action="add", target_node_id="n3"))
    lagged = RaftCore("n3", ["n1", "n2"], config=cfg, join=True, rng=random.Random(3))
    lagged.step(StartEvent(now_ms=0))

    # Force n3 backtrack to index 1 -> triggers chunked InstallSnapshot (32 + 32 + 16 = 80B).
    effs = leader.step(
        RpcReceivedEvent(
            now_ms=235,
            sender="n3",
            message=AppendEntriesResponse(term=1, success=False, conflict_index=1),
        )
    )
    chunks_sent = 0
    for _ in range(10):
        is_reqs = [
            e.message
            for e in effs
            if isinstance(e, SendRpcEffect)
            and e.peer_id == "n3"
            and isinstance(e.message, InstallSnapshotRequest)
        ]
        if not is_reqs:
            break
        chunks_sent += 1
        assert len(is_reqs[0].data) <= 32
        f_effs = lagged.step(
            RpcReceivedEvent(now_ms=240 + chunks_sent, sender="n1", message=is_reqs[0])
        )
        f_resps = [
            e.message
            for e in f_effs
            if isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotResponse)
        ]
        assert len(f_resps) == 1
        effs = leader.step(
            RpcReceivedEvent(now_ms=245 + chunks_sent, sender="n3", message=f_resps[0])
        )
    assert chunks_sent == 3
    assert lagged.snapshot is not None
    assert lagged.snapshot.data == snap_payload

    # Oversized snapshot (> max_snapshot_bytes=128) is cleanly rejected without OOM.
    huge_eff = lagged.step(
        RpcReceivedEvent(
            now_ms=300,
            sender="n1",
            message=InstallSnapshotRequest(
                term=2,
                leader_id="n1",
                last_included_index=10,
                last_included_term=2,
                offset=0,
                data=b"X" * 200,
                done=False,
            ),
        )
    )
    resp = next(e.message for e in huge_eff if isinstance(e, SendRpcEffect))
    assert resp == InstallSnapshotResponse(term=2, last_included_index=0)
    assert hb_id > 0


# --- Codec & Resource Safety Tests (R1-SEC-4, 13, 14; R1-API-11) ---


def test_codec_rejects_recursion_negative_ints_nan_duplicate_voters_and_bad_encode() -> None:
    """R1-SEC-4 / R1-SEC-13 / R1-API-11: Wire codec hardening against hostile/malformed inputs.

    Why this matters:
    Wire codecs sit directly on the network boundary. Python's `json.loads`
    allows non-standard `NaN`/`Infinity`, arbitrary-precision integers (e.g.
    `2**80`), and raises `RecursionError` on deeply nested brackets. The codec
    must normalize all of these into clean `ValueError` rejections and reject
    duplicate or empty voter IDs inside `InstallSnapshotRequest`.
    """
    with pytest.raises(TypeError, match="Unsupported RPC"):
        encode_rpc("n1", "not-an-rpc")  # type: ignore[arg-type]

    # Deeply nested JSON triggers RecursionError -> converted cleanly to ValueError.
    nested = (b"[" * 200_000) + (b"]" * 200_000)
    with pytest.raises(ValueError, match="Invalid RPC JSON"):
        decode_rpc(nested)

    # Non-standard JSON NaN/Infinity rejected.
    with pytest.raises(ValueError):
        decode_rpc(
            b'{"sender":"n1","msg":{"type":"rv_resp","term":NaN,"vote_granted":true,"pre_vote":false}}'
        )

    # Negative term / oversized integer rejected.
    with pytest.raises(ValueError, match="out of valid range"):
        decode_rpc(
            b'{"sender":"n1","msg":{"type":"rv_resp","term":-1,"vote_granted":true,"pre_vote":false}}'
        )
    huge_term = str(1 << 80).encode()
    with pytest.raises(ValueError, match="out of valid range"):
        decode_rpc(
            b'{"sender":"n1","msg":{"type":"rv_resp","term":'
            + huge_term
            + b',"vote_granted":true,"pre_vote":false}}'
        )

    # Duplicate or empty voters in InstallSnapshotRequest rejected.
    with pytest.raises(ValueError, match="duplicates"):
        decode_rpc(
            b'{"sender":"n1","msg":{"type":"is_req","term":1,"leader_id":"n1",'
            b'"last_included_index":1,"last_included_term":1,"offset":0,"data":"","done":true,'
            b'"voters":["n1","n1"]}}'
        )
    with pytest.raises(ValueError, match="non-empty"):
        decode_rpc(
            b'{"sender":"n1","msg":{"type":"is_req","term":1,"leader_id":"n1",'
            b'"last_included_index":1,"last_included_term":1,"offset":0,"data":"","done":true,'
            b'"voters":[""]}}'
        )


# --- Storage Hardening Tests (R1-API-4, 5, 9; R1-SEC-10, 14) ---


async def test_storage_cross_format_detection_closed_error_tmp_sweep_and_context_manager(
    tmp_path: Path,
) -> None:
    """R1-API-4, 5, 9 & R1-SEC-10, 14: WAL format collision, StorageClosedError, .tmp sweep.

    Why this matters:
    Accidental operator misconfiguration (opening a `FileWalStorage` directory
    with `SegmentedWalStorage` or vice versa) could silently look like an empty
    log and wipe a node's term/history if format collision detection didn't
    raise `WalCorruptionError`. Also verifies:
    - `async with` closes storage and raises `StorageClosedError` afterward.
    - Stale `.tmp` files and zeroed pre-allocated tails recover cleanly.
    - Calling `persist()` before `load()` on a non-empty segmented dir fails
      loudly instead of clobbering existing segments.
    - `max_record_bytes` rejects corrupt oversized length headers before OOM.
    """
    # 1. Context manager + StorageClosedError (subclass of both RaftError & RuntimeError).
    file_dir = tmp_path / "file_wal"
    async with FileWalStorage(file_dir, fsync=False) as wal:
        await wal.load()
        await wal.persist(
            hard_state=HardState(2, "n1"),
            entries=(LogEntry(1, 2, EntryKind.COMMAND, b"abc"),),
        )
    with pytest.raises(StorageClosedError) as exc_info:
        await wal.load()
    assert isinstance(exc_info.value, RaftError)
    assert isinstance(exc_info.value, RuntimeError)

    # 2. Opening SegmentedWalStorage on FileWalStorage dir raises WalCorruptionError.
    async with SegmentedWalStorage(file_dir, fsync=False) as wrong_seg:
        with pytest.raises(WalCorruptionError, match="format mismatch"):
            await wrong_seg.load()

    # 3. Opening FileWalStorage on SegmentedWalStorage dir raises WalCorruptionError.
    seg_dir = tmp_path / "seg_wal"
    async with SegmentedWalStorage(seg_dir, fsync=False) as seg:
        await seg.load()
        await seg.persist(hard_state=HardState(1, "n1"))
    async with FileWalStorage(seg_dir, fsync=False) as wrong_file:
        with pytest.raises(WalCorruptionError, match="format mismatch"):
            await wrong_file.load()

    # 4. Zeroed tail & stale .tmp files recover cleanly on FileWalStorage.
    (file_dir / "raft.wal.tmp").write_bytes(b"stale-tmp")
    (file_dir / "snapshot.tmp").write_bytes(b"stale-snap")
    with (file_dir / "raft.wal").open("ab") as f:
        f.write(b"\x00" * 16)
    async with FileWalStorage(file_dir, fsync=False) as wal2:
        loaded = await wal2.load()
        assert loaded.hard_state == HardState(2, "n1")
        assert len(loaded.entries) == 1
        assert not (file_dir / "raft.wal.tmp").exists()
        assert not (file_dir / "snapshot.tmp").exists()

    # 5. Pre-load persist() on existing SegmentedWalStorage raises RuntimeError.
    async with SegmentedWalStorage(seg_dir, fsync=False) as seg2:
        with pytest.raises(RuntimeError, match="load\\(\\) must be called"):
            await seg2.persist(hard_state=HardState(9, "n1"))

    # 6. max_record_bytes guard raises WalCorruptionError before OOM.
    async with FileWalStorage(file_dir, fsync=False, max_record_bytes=8) as tiny:
        with pytest.raises(WalCorruptionError, match="max_record_bytes"):
            await tiny.load()

    # 7. InMemoryStorage supports close() and async with.
    async with InMemoryStorage() as mem:
        await mem.persist(hard_state=HardState(1, "n1"))
        assert (await mem.load()).hard_state == HardState(1, "n1")


# --- Transport Hardening Tests (R1-API-3, 10; R1-SEC-6, 7, 12; R1-PROTO-12, 13) ---


async def test_tcp_transport_validation_idempotency_oversize_and_peer_lifecycle() -> None:
    """R1-API-3, 10 & R1-SEC-6, 12: TCP param validation, idempotent start/stop, peer removal.

    Why this matters:
    Verifies defensive boundaries on `AsyncioTcpTransport`: bad constructor
    bounds fail fast, calling `start()` twice does not rebind the listening
    port, outbound frames larger than `max_frame_bytes` are dropped locally
    without stalling the peer connection, `remove_peer_addr()` tears down the
    removed peer's sender task and queue, and `bound_port` fails after `stop()`.
    """
    with pytest.raises(ValueError, match="max_queue_size"):
        AsyncioTcpTransport("n1", "127.0.0.1", 0, {}, max_queue_size=0)
    with pytest.raises(ValueError, match="max_frame_bytes"):
        AsyncioTcpTransport("n1", "127.0.0.1", 0, {}, max_frame_bytes=0)
    with pytest.raises(ValueError, match="reconnect_delay_s"):
        AsyncioTcpTransport("n1", "127.0.0.1", 0, {}, reconnect_delay_s=-1.0)
    with pytest.raises(ValueError, match="listen_port"):
        AsyncioTcpTransport("n1", "127.0.0.1", 70000, {})

    async with AsyncioTcpTransport(
        "n1", "127.0.0.1", 0, {}, max_frame_bytes=128, max_connections=2
    ) as t1:
        port1 = t1.bound_port
        await t1.start()  # Idempotent start does not rebind.
        assert t1.bound_port == port1

        t1.update_peer_addr("n2", ("127.0.0.1", 1))
        # Oversized outbound frame is dropped immediately on sender side.
        before = t1.dropped_count
        t1.send(
            "n2",
            AppendEntriesRequest(
                term=1,
                leader_id="n1",
                prev_log_index=0,
                prev_log_term=0,
                entries=(LogEntry(1, 1, EntryKind.COMMAND, b"X" * 200),),
                leader_commit=0,
            ),
        )
        assert t1.dropped_count == before + 1

        # Removing peer cleans up sender task & queue.
        t1.remove_peer_addr("n2")
        before2 = t1.dropped_count
        t1.send("n2", RequestVoteResponse(term=1, vote_granted=True))
        assert t1.dropped_count == before2 + 1

    # After stop(), bound_port raises RuntimeError.
    with pytest.raises(RuntimeError, match="not been started"):
        _ = t1.bound_port


async def test_udp_transport_clock_ttl_expiry_zero_chunk_guard_and_handler_resilience() -> None:
    """R1-SEC-7 / R1-PROTO-13 / R1-MAINT-9: UDP zero-chunk rejection, TTL expiry, handler errors.

    Why this matters:
    Exercises three subtle UDP edge cases using an injectable `fake_clock`:
    1. A multi-part datagram carrying 0 payload bytes is rejected immediately
       (prevents empty-chunk reassembly table pollution).
    2. When a partial message with `msg_id=777` expires past `reassembly_timeout_s`,
       a later fragment reusing `msg_id=777` must replace the stale entry rather
       than splicing old and new bytes together.
    3. An exception thrown by the RPC handler must be caught and logged without
       killing the background UDP dispatch loop for subsequent messages.
    """
    now_t = [100.0]

    def fake_clock() -> float:
        return now_t[0]

    async with AsyncioUdpTransport(
        "n2",
        "127.0.0.1",
        0,
        {},
        reassembly_timeout_s=1.0,
        max_reassembly_bytes=512,
        clock=fake_clock,
    ) as recv:
        port = recv.bound_port
        await recv.start()  # Idempotent.
        assert recv.bound_port == port

        calls = 0
        second_ok = asyncio.Event()

        async def flaky_handler(sender: NodeId, msg: RpcMessage) -> None:
            nonlocal calls
            del sender, msg
            calls += 1
            if calls == 1:
                raise RuntimeError("transient handler boom")
            second_ok.set()

        recv.set_handler(flaky_handler)
        raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            dest = ("127.0.0.1", port)
            # 1. Zero-length chunk in multi-part message is rejected immediately.
            raw.sendto(struct.pack(">2sIHHI", b"RU", 500, 0, 10, zlib.crc32(b"")), dest)
            await asyncio.sleep(0.02)
            assert recv.inflight_reassemblies == 0

            # 2. Insert partial fragment at t=100.0, advance clock past TTL to 105.0, then send
            #    fragment with same msg_id -> expired entry replaced, not spliced!
            p0 = b"part-zero"
            raw.sendto(struct.pack(">2sIHHI", b"RU", 777, 0, 2, zlib.crc32(p0)) + p0, dest)
            await asyncio.sleep(0.02)
            assert recv.inflight_reassemblies == 1
            now_t[0] = 105.0
            p1 = b"part-one"
            raw.sendto(struct.pack(">2sIHHI", b"RU", 777, 1, 2, zlib.crc32(p1)) + p1, dest)
            await asyncio.sleep(0.02)
            # Only the fresh part 1 should be buffered (did not splice with expired part 0).
            assert recv.inflight_reassemblies == 1
            assert calls == 0

            # 3. Dispatch loop survives handler exception and processes subsequent RPCs.
            msg_bytes = encode_rpc("n1", RequestVoteResponse(term=1, vote_granted=True))
            pkt = struct.pack(">2sIHHI", b"RU", 888, 0, 1, zlib.crc32(msg_bytes)) + msg_bytes
            raw.sendto(pkt, dest)
            raw.sendto(pkt, dest)
            await asyncio.wait_for(second_ok.wait(), timeout=2.0)
            assert calls == 2
        finally:
            raw.close()

    with pytest.raises(RuntimeError, match="not been started"):
        _ = recv.bound_port


# --- RaftNode Ergonomics, Cancellation, Metadata & DES Invariants ---


async def test_raft_node_eager_validation_cancellation_cleanup_and_context_manager() -> None:
    """R1-API-4, 6, 8, 12 & R1-PROTO-14: Eager validation, CancelledError cleanup, __version__.

    Why this matters:
    Invalid cluster configurations (empty `node_id`, self listed in `peers`, or
    duplicate peers) would cause subtle quorum miscalculations if not rejected
    in `RaftNode.__init__`. Also verifies that when an application cancels an
    in-flight `submit()` or `read_barrier()` task, `RaftNode` removes its
    waiter entry from `_proposal_waiters` / `_barrier_waiters` so canceled
    requests never leak memory on long-running leaders.
    """
    assert isinstance(__version__, str) and __version__

    class _NoopSM:
        def apply(self, index: LogIndex, command: bytes) -> bytes:
            del index
            return command

        def snapshot(self) -> bytes:
            return b""

        def restore(self, last_included_index: LogIndex, data: bytes) -> None:
            del last_included_index, data

    class _DummyTransport:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def send(self, peer_id: NodeId, message: RpcMessage) -> None:
            del peer_id, message

        def set_handler(self, handler: Any) -> None:
            del handler

        def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
            del peer_id, addr

        def remove_peer_addr(self, peer_id: NodeId) -> None:
            del peer_id

    with pytest.raises(ValueError, match="non-empty"):
        RaftNode("", ["n2"], _NoopSM(), InMemoryStorage(), _DummyTransport())
    with pytest.raises(ValueError, match="must not appear in peers"):
        RaftNode("n1", ["n1", "n2"], _NoopSM(), InMemoryStorage(), _DummyTransport())
    with pytest.raises(ValueError, match="unique"):
        RaftNode("n1", ["n2", "n2"], _NoopSM(), InMemoryStorage(), _DummyTransport())

    # Single-node async with lifecycle + cancellation cleanup on submit/read_barrier.
    cfg = RaftConfig(
        election_timeout_min_ms=30,
        election_timeout_max_ms=40,
        heartbeat_interval_ms=10,
        pre_vote=False,
        check_quorum=False,
    )
    async with RaftNode(
        "n1", ["n2", "n3"], _NoopSM(), InMemoryStorage(), _DummyTransport(), config=cfg
    ) as node:
        assert node.is_running is True
        assert node.peers == ("n2", "n3")
        # Elect n1 with unreachable peers so submit/read_barrier stay pending.
        deadline = asyncio.get_running_loop().time() + 1.0
        while (
            node.status().role is not Role.CANDIDATE
            and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(0.01)
        await node._on_rpc(
            "n2", RequestVoteResponse(term=node.status().current_term, vote_granted=True)
        )
        while not node.is_leader and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert node.is_leader is True

        t_sub = asyncio.create_task(node.submit(b"cancel-me"))
        t_rb = asyncio.create_task(node.read_barrier())
        await asyncio.sleep(0.02)
        t_sub.cancel()
        t_rb.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_sub
        with pytest.raises(asyncio.CancelledError):
            await t_rb
        assert len(node._proposal_waiters) == 0
        assert len(node._barrier_waiters) == 0
    assert node.is_running is False


def test_invariant_monitor_and_des_submit_batch() -> None:
    """R1-MAINT-10: InvariantMonitor checks InstallSnapshot & apply ordering; DES submit_batch.

    Why this matters:
    Verifies two extra effect-ordering invariants enforced by
    `RaftInvariantMonitor`:
    1. A snapshot must be persisted to disk (`PersistEffect`) BEFORE installing
       it into the state machine (`InstallSnapshotEffect`).
    2. Committed entries must be applied to the state machine
       (`ApplyEntriesEffect`) BEFORE notifying waiting client futures
       (`ProposalCommittedEffect` or `ConfigChangeCommittedEffect`), otherwise
       a client reading right after `submit()` returns could see pre-apply state.
    Also smoke-tests the DES `submit_batch()` helper.
    """
    monitor = RaftInvariantMonitor()
    snap = Snapshot(1, 1, b"s")
    with pytest.raises(InvariantViolation, match="Persist-before-send"):
        monitor.check_step_effects(
            "n1", [InstallSnapshotEffect(snap), PersistEffect(snapshot=snap)]
        )
    with pytest.raises(InvariantViolation, match="Apply-before-notify"):
        monitor.check_step_effects(
            "n1",
            [
                ProposalCommittedEffect(proposal_id=1, index=1, term=1),
                ApplyEntriesEffect(entries=(LogEntry(1, 1, EntryKind.COMMAND, b"x"),)),
            ],
        )
    with pytest.raises(InvariantViolation, match="Apply-before-notify"):
        monitor.check_step_effects(
            "n1",
            [
                ConfigChangeCommittedEffect(change_id=1, index=1, term=1, voters=("n1",)),
                ApplyEntriesEffect(entries=(LogEntry(1, 1, EntryKind.CONFIG, b'["n1"]'),)),
            ],
        )

    cluster = SimulatedCluster(("n1", "n2", "n3"), seed=42)
    cluster.start_all()
    assert cluster.run_until(lambda: cluster.single_leader() is not None, max_ms=2_000)
    leader = cluster.single_leader()
    assert leader is not None
    pids = cluster.submit_batch(leader, [b"b1", b"b2", b"b3"])
    assert cluster.run_until(
        lambda: all(p in cluster.committed_proposals for p in pids),
        max_ms=2_000,
    )
    assert cluster.applied_commands(leader) == [b"b1", b"b2", b"b3"]


# --- Round 2 Polish Pass Regression Tests (Items #1-#5) ---


def test_chunked_snapshot_survives_heartbeats_duplicate_acks_and_rejections() -> None:
    """Item #1: Heartbeats don't reset chunk offset to 0; duplicate/rejected replies stay safe.

    Why this matters:
    Streaming a multi-chunk `InstallSnapshot` across a real network competes
    with periodic heartbeats, new client proposals, and duplicate/delayed RPC
    acks. If a heartbeat reset the peer's transfer offset back to 0, large
    snapshots would livelock forever. If a duplicate ack advanced the offset
    twice, chunks would be skipped and corrupt the snapshot. This test steps
    through all 3 chunks (0 -> 32 -> 64 -> 80) while injecting a proposal, a
    heartbeat retry, and duplicate acks/chunks in the middle.
    """
    cfg = RaftConfig(pre_vote=False, snapshot_chunk_bytes=32, check_quorum=False)
    leader, hb_id = _elect_leader("n1", ["n2"], config=cfg)
    for i in range(1, 4):
        leader.step(ClientProposalEvent(now_ms=210 + i, proposal_id=i, command=f"v{i}".encode()))
    leader.step(
        RpcReceivedEvent(
            now_ms=220,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=4),
        )
    )
    snap_data = b"A" * 32 + b"B" * 32 + b"C" * 16  # 80 bytes = 3 chunks
    leader.step(TakeSnapshotEvent(now_ms=225, last_included_index=4, data=snap_data))
    leader.step(ConfigChangeEvent(now_ms=230, change_id=1, action="add", target_node_id="n3"))
    lagged = RaftCore("n3", ["n1", "n2"], config=cfg, join=True, rng=random.Random(3))
    lagged.step(StartEvent(now_ms=0))

    # Trigger chunk 0 (offset=0, len=32).
    eff0 = leader.step(
        RpcReceivedEvent(
            now_ms=235,
            sender="n3",
            message=AppendEntriesResponse(term=1, success=False, conflict_index=1),
        )
    )
    req0 = next(
        e.message
        for e in eff0
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n3"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert req0.offset == 0 and req0.done is False

    # A new client proposal mid-transfer MUST NOT send a duplicate chunk 0.
    prop_eff = leader.step(ClientProposalEvent(now_ms=236, proposal_id=99, command=b"extra"))
    assert not any(
        isinstance(e, SendRpcEffect)
        and e.peer_id == "n3"
        and isinstance(e.message, InstallSnapshotRequest)
        for e in prop_eff
    )

    # Follower accepts chunk 0 -> replies with next_offset=32.
    f0 = lagged.step(RpcReceivedEvent(now_ms=240, sender="n1", message=req0))
    resp0 = next(
        e.message
        for e in f0
        if isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotResponse)
    )
    assert resp0 == InstallSnapshotResponse(term=1, last_included_index=0, next_offset=32)

    # Leader receives resp0 -> sends chunk 1 (offset=32).
    eff1 = leader.step(RpcReceivedEvent(now_ms=245, sender="n3", message=resp0))
    req1 = next(
        e.message
        for e in eff1
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n3"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert req1.offset == 32 and req1.data == b"B" * 32

    # Heartbeat fires while chunk 1 is in flight -> MUST resend offset=32 (NOT reset to 0!).
    hb_eff = leader.step(HeartbeatTimeoutEvent(now_ms=260, timer_generation=hb_id))
    req1_retry = next(
        e.message
        for e in hb_eff
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n3"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert req1_retry.offset == 32

    # Duplicate resp0 (stale next_offset=32 <= current offset=32) MUST be ignored (no skip!).
    dup_eff = leader.step(RpcReceivedEvent(now_ms=262, sender="n3", message=resp0))
    assert not any(
        isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotRequest)
        for e in dup_eff
    )

    # Follower receives chunk 1 AND duplicate retry idempotently -> replies next_offset=64.
    f1 = lagged.step(RpcReceivedEvent(now_ms=265, sender="n1", message=req1))
    f1_dup = lagged.step(RpcReceivedEvent(now_ms=266, sender="n1", message=req1_retry))
    resp1 = next(
        e.message
        for e in f1
        if isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotResponse)
    )
    resp1_dup = next(
        e.message
        for e in f1_dup
        if isinstance(e, SendRpcEffect) and isinstance(e.message, InstallSnapshotResponse)
    )
    assert resp1 == InstallSnapshotResponse(term=1, last_included_index=0, next_offset=64)
    assert resp1_dup == resp1

    # Leader sends final chunk 2 (offset=64, done=True) and follower installs full snapshot!
    eff2 = leader.step(RpcReceivedEvent(now_ms=270, sender="n3", message=resp1))
    req2 = next(
        e.message
        for e in eff2
        if isinstance(e, SendRpcEffect)
        and e.peer_id == "n3"
        and isinstance(e.message, InstallSnapshotRequest)
    )
    assert req2.offset == 64 and req2.done is True
    f2 = lagged.step(RpcReceivedEvent(now_ms=275, sender="n1", message=req2))
    assert any(isinstance(e, InstallSnapshotEffect) for e in f2)
    assert lagged.snapshot is not None
    assert lagged.snapshot.data == snap_data


def test_refuse_truncating_committed_entries_and_read_index_2_to_1_shrink() -> None:
    """Item #5: Refuse truncating committed entries; 2->1 shrink completes waiting ReadIndex.

    Why this matters:
    Covers two defensive edge cases:
    1. Even if a broken/forged peer sends a higher-term `AppendEntries`
       claiming a conflicting entry at an index <= `commit_index`, a follower
       must NEVER truncate an already-committed entry (defense-in-depth for
       State Machine Safety).
    2. When a 2-node cluster `{n1, n2}` has a ReadIndex barrier waiting for
       `n2`'s heartbeat ack and then shrinks to `{n1}`, `n1` alone is now a
       quorum of 1, so the waiting ReadIndex must unblock immediately instead
       of hanging forever waiting for removed peer `n2`.
    """
    # 1. Committed entry must never be truncated by a corrupt/forged higher-term AppendEntries.
    follower = RaftCore("n2", ["n1", "n3"], config=RaftConfig(pre_vote=False))
    follower.step(StartEvent(now_ms=0))
    follower.step(
        RpcReceivedEvent(
            now_ms=10,
            sender="n1",
            message=AppendEntriesRequest(
                term=1,
                leader_id="n1",
                prev_log_index=0,
                prev_log_term=0,
                entries=(LogEntry(1, 1, EntryKind.COMMAND, b"committed"),),
                leader_commit=1,
            ),
        )
    )
    assert follower.commit_index == 1

    # Forged AppendEntries tries to overwrite committed index 1 with a different term.
    follower.step(
        RpcReceivedEvent(
            now_ms=20,
            sender="n3",
            message=AppendEntriesRequest(
                term=5,
                leader_id="n3",
                prev_log_index=0,
                prev_log_term=0,
                entries=(LogEntry(1, 5, EntryKind.COMMAND, b"evil"),),
                leader_commit=1,
            ),
        )
    )
    assert follower.log[1] == LogEntry(1, 1, EntryKind.COMMAND, b"committed")
    assert follower.commit_index == 1

    # 2. Shrinking 2-node cluster {n1, n2} -> {n1} completes waiting ReadIndex immediately.
    leader, _ = _elect_leader("n1", ["n2"])
    leader.step(
        RpcReceivedEvent(
            now_ms=210,
            sender="n2",
            message=AppendEntriesResponse(term=1, success=True, match_index=1),
        )
    )
    leader.step(ReadBarrierEvent(now_ms=215, barrier_id=42))
    shrink_eff = leader.step(
        ConfigChangeEvent(now_ms=220, change_id=1, action="remove", target_node_id="n2")
    )
    assert any(isinstance(e, ReadBarrierReadyEffect) and e.barrier_id == 42 for e in shrink_eff)


async def test_manual_compact_log_error_boundaries_and_concurrent_start_stop() -> None:
    """Item #3 & #5: compact_log SM error survives, persist error trips fatal; start/stop lock.

    Why this matters:
    Distinguishes recoverable application errors from unrecoverable durability
    errors during `compact_log()`:
    - If `state_machine.snapshot()` raises *before* `RaftCore.step()` mutates
      log state, the Raft actor is still 100% consistent and must keep running.
    - If `storage.persist(snapshot=...)` fails *after* `RaftCore.step()` already
      compacted its in-memory log, disk and memory have diverged, so the actor
      must trip its fatal error boundary and stop cleanly.
    Also verifies concurrent `start()` calls serialize cleanly via the lifecycle lock.
    """

    class _ToggleSM:
        def __init__(self) -> None:
            self.fail_snapshot = False

        def apply(self, index: LogIndex, command: bytes) -> bytes:
            del index
            return command

        def snapshot(self) -> bytes:
            if self.fail_snapshot:
                raise ValueError("serialization bug")
            return b"snap-ok"

        def restore(self, last_included_index: LogIndex, data: bytes) -> None:
            del last_included_index, data

    class _FailSnapStorage(InMemoryStorage):
        def __init__(self) -> None:
            super().__init__()
            self.fail_snapshot_persist = False

        async def persist(
            self,
            hard_state: HardState | None = None,
            truncate_from: LogIndex | None = None,
            entries: Any = (),
            snapshot: Snapshot | None = None,
        ) -> None:
            if self.fail_snapshot_persist and snapshot is not None:
                raise OSError("snapshot disk full")
            await super().persist(
                hard_state=hard_state,
                truncate_from=truncate_from,
                entries=entries,
                snapshot=snapshot,
            )

    class _DummyTransport:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def send(self, peer_id: NodeId, message: RpcMessage) -> None:
            del peer_id, message

        def set_handler(self, handler: Any) -> None:
            del handler

        def update_peer_addr(self, peer_id: NodeId, addr: tuple[str, int]) -> None:
            del peer_id, addr

        def remove_peer_addr(self, peer_id: NodeId) -> None:
            del peer_id

    tick_ms = [100]
    sm = _ToggleSM()
    storage = _FailSnapStorage()
    node = RaftNode(
        "n1",
        [],
        sm,
        storage,
        _DummyTransport(),
        config=RaftConfig(
            election_timeout_min_ms=20,
            election_timeout_max_ms=30,
            heartbeat_interval_ms=10,
        ),
        clock=lambda: tick_ms[0],
    )
    # Concurrent start() calls wait on lifecycle lock and both succeed cleanly.
    await asyncio.gather(node.start(), node.start())
    assert node.is_running is True
    deadline = asyncio.get_running_loop().time() + 1.0
    while not node.is_leader and asyncio.get_running_loop().time() < deadline:
        tick_ms[0] += 5
        await asyncio.sleep(0.01)
    assert node.is_leader is True
    await node.submit(b"cmd-1", timeout=1.0)

    # 1. state_machine.snapshot() error fails compact_log() WITHOUT killing the actor.
    sm.fail_snapshot = True
    with pytest.raises(ValueError, match="serialization bug"):
        await node.compact_log(timeout=1.0)
    assert node.is_running is True
    assert node.fatal_error is None
    await node.submit(b"cmd-2", timeout=1.0)

    # 2. storage.persist(snapshot=...) error AFTER core.step() MUST trip fatal boundary.
    sm.fail_snapshot = False
    storage.fail_snapshot_persist = True
    with pytest.raises(OSError, match="snapshot disk full"):
        await node.compact_log(timeout=1.0)
    assert node.is_running is False
    assert isinstance(node.fatal_error, OSError)
    with pytest.raises(OSError, match="snapshot disk full"):
        await node.stop()


async def test_wal_fresh_dir_multi_persist_and_mid_file_zero_corruption(tmp_path: Path) -> None:
    """Item #4: Fresh-dir multi-persist works without load(); mid-file zeroing raises error.

    Why this matters:
    1. On a brand-new empty directory, callers should be able to call `persist()`
       multiple times (including a snapshot) without having called `load()` first.
    2. While trailing zero bytes at EOF can happen from filesystem preallocation
       during a crash, a zeroed header *in the middle* of a WAL followed by
       non-zero bytes indicates serious disk corruption and must raise
       `WalCorruptionError` rather than silently truncating valid later records.
    """
    # Fresh FileWalStorage & SegmentedWalStorage allow multiple persists without prior load().
    async with FileWalStorage(tmp_path / "fresh_file", fsync=False) as fw:
        await fw.persist(
            hard_state=HardState(1, "n1"), entries=(LogEntry(1, 1, EntryKind.COMMAND, b"a"),)
        )
        await fw.persist(entries=(LogEntry(2, 1, EntryKind.COMMAND, b"b"),))
        await fw.persist(snapshot=Snapshot(2, 1, b"s2"))
        loaded_f = await fw.load()
        assert loaded_f.snapshot == Snapshot(2, 1, b"s2")

    async with SegmentedWalStorage(tmp_path / "fresh_seg", fsync=False) as sw:
        await sw.persist(
            hard_state=HardState(1, "n1"), entries=(LogEntry(1, 1, EntryKind.COMMAND, b"a"),)
        )
        await sw.persist(entries=(LogEntry(2, 1, EntryKind.COMMAND, b"b"),))
        await sw.persist(snapshot=Snapshot(2, 1, b"s2"))
        loaded_s = await sw.load()
        assert loaded_s.snapshot == Snapshot(2, 1, b"s2")

    # Mid-file zeroed header followed by non-zero bytes MUST raise WalCorruptionError.
    corrupt_dir = tmp_path / "mid_zero"
    async with FileWalStorage(corrupt_dir, fsync=False) as w:
        await w.load()
        await w.persist(hard_state=HardState(1, "n1"))
    with (corrupt_dir / "raft.wal").open("ab") as f:
        f.write(b"\x00" * 8 + b"trailing-nonzero-record")
    async with FileWalStorage(corrupt_dir, fsync=False) as w2:
        with pytest.raises(WalCorruptionError, match="mid-file zeroed header"):
            await w2.load()


async def test_tcp_stalled_write_timeout_aborts_without_hanging_stop() -> None:
    """Item #2: Stalled TCP peer triggers write_timeout_s and aborts cleanly without hanging.

    Why this matters:
    If a peer's process freezes (e.g., SIGSTOP or dead network middlebox) with
    a full TCP receive window, `writer.drain()` could block indefinitely and
    hang `transport.stop()` during node shutdown. Bound `write_timeout_s` plus
    clean task cancellation guarantees `stop()` finishes promptly even against
    a socket that accepts connections and never reads a single byte.
    """
    # Bind a raw socket that accepts a connection and never reads (fills receive window).
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    port = srv_sock.getsockname()[1]

    t = AsyncioTcpTransport(
        "n1",
        "127.0.0.1",
        0,
        {"n2": ("127.0.0.1", port)},
        write_timeout_s=0.05,
        reconnect_delay_s=0.01,
        max_frame_bytes=2 * 1024 * 1024,
    )
    accepted: socket.socket | None = None
    try:
        await t.start()
        # Send enough payload to trigger connect + write; then stop() must finish promptly.
        msg = AppendEntriesRequest(
            term=1,
            leader_id="n1",
            prev_log_index=0,
            prev_log_term=0,
            entries=(LogEntry(1, 1, EntryKind.COMMAND, b"Z" * 1024),),
            leader_commit=0,
        )
        t.send("n2", msg)
        loop = asyncio.get_running_loop()
        srv_sock.setblocking(False)
        accepted, _ = await asyncio.wait_for(loop.sock_accept(srv_sock), timeout=1.0)
        await asyncio.wait_for(t.stop(), timeout=1.0)
    finally:
        if accepted is not None:
            accepted.close()
        srv_sock.close()
