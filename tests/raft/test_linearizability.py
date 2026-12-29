"""Positive and negative self-tests for the per-key LinearizabilityChecker.

Linearizability (strong consistency) requires that every concurrent client
operation appear to execute atomically at a single point in time somewhere
between its invocation (`invoke_ns`) and its completion (`complete_ns`),
matching a single sequential key-value store.

Before trusting `check_kv_linearizability` as an oracle in our chaos fuzzer,
we test the checker itself with both:
- Valid concurrent histories (to rule out false positives).
- Known-illegal histories like stale reads, rollbacks, and double-winning CAS
  (to prove the checker actually catches consistency bugs).
- Indeterminate writes (from timeouts/crashes) that may or may not have
  committed.
"""

from __future__ import annotations

from kv_app.commands import CasResult, DeleteResult, PutResult, VersionedValue
from tests.harness.linearizability import HistoryOp, check_kv_linearizability


def test_valid_concurrent_multi_key_history() -> None:
    """Verify a legal multi-key concurrent history passes linearizability.

    Why this matters:
    Overlapping operations (like a `get` running concurrently with a `put`) can
    legally serialize in either order, and keys in our KV store share a single
    global monotonic version counter (so key 'b' can start at version 3 even
    though it has never been written before). The checker must accept all valid
    interleavings without raising false alarms.
    """
    history = [
        # Key a: concurrent put v1 [10, 30] and get [15, 25] returning None.
        # Valid linearization: place the get at t=16 (before put takes effect at t=26).
        HistoryOp(1, "a", "put", (b"v1",), 10, 30, PutResult(None, 1)),
        HistoryOp(2, "a", "get", (), 15, 25, None),
        # Strictly after put v1 completed (40 > 30), any read must observe v1.
        HistoryOp(3, "a", "get", (), 40, 50, VersionedValue(b"v1", 1)),
        # Sequential CAS (expected version 1 -> version 2) followed by delete.
        HistoryOp(4, "a", "cas", (1, b"v2"), 60, 80, CasResult(True, VersionedValue(b"v2", 2))),
        HistoryOp(5, "a", "delete", (), 90, 110, DeleteResult(True, VersionedValue(b"v2", 2))),
        # Key b: independent key using global version 3 (versions are cluster-wide,
        # not per-key, so the checker must allow gaps in per-key version numbers).
        HistoryOp(6, "b", "put", (b"x",), 10, 20, PutResult(None, 3)),
        HistoryOp(7, "b", "get", (), 25, 35, VersionedValue(b"x", 3)),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is True


def test_negative_catches_stale_read() -> None:
    """Verify the checker catches a stale read served after a newer write completes.

    Why this matters:
    A classic Raft bug is serving reads directly from a partitioned leader's
    local state machine without a ReadIndex / lease quorum check. That lets a
    client write `v2` on the new leader and then read stale `v1` from the old
    leader, violating linearizability.
    """
    history = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 20, PutResult(None, 1)),
        HistoryOp(2, "k", "put", (b"v2",), 30, 40, PutResult(VersionedValue(b"v1", 1), 2)),
        # Strictly after v2 completed (50 > 40), reading v1 violates linearizability!
        HistoryOp(3, "k", "get", (), 50, 60, VersionedValue(b"v1", 1)),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is False
    assert result.failing_key == "k"


def test_negative_catches_cyclic_read_after_write() -> None:
    """Verify the checker catches non-monotonic reads (observing a rollback).

    Why this matters:
    Even when two writes overlap in time (`put(a)` and `put(b)`), once a client
    observes `b` (version 2), the system has crossed the linearization point of
    `put(b)`. A subsequent read starting strictly later cannot travel backward
    in time to observe `a` (version 1).
    """
    history = [
        HistoryOp(1, "k", "put", (b"a",), 10, 20, PutResult(None, 1)),
        HistoryOp(2, "k", "put", (b"b",), 15, 25, PutResult(VersionedValue(b"a", 1), 2)),
        # Client reads b at [30, 40] (proves b happened after a), then strictly later
        # at [50, 60] reads a (impossible rollback!).
        HistoryOp(3, "k", "get", (), 30, 40, VersionedValue(b"b", 2)),
        HistoryOp(4, "k", "get", (), 50, 60, VersionedValue(b"a", 1)),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is False
    assert result.failing_key == "k"


def test_negative_catches_double_winning_cas() -> None:
    """Verify the checker rejects two concurrent compare-and-swap ops both winning.

    Why this matters:
    Distributed locks and leader leases are often built on `CAS(expected=None,
    new=owner)`. If split-brain or broken state-machine ordering lets two
    clients both succeed on `expected=None`, both believe they hold the lock.
    """
    history = [
        HistoryOp(
            1, "lock", "cas", (None, b"c1"), 10, 30, CasResult(True, VersionedValue(b"c1", 1))
        ),
        HistoryOp(
            2, "lock", "cas", (None, b"c2"), 15, 35, CasResult(True, VersionedValue(b"c2", 2))
        ),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is False
    assert result.failing_key == "lock"


def test_indeterminate_operations_applied_or_skipped() -> None:
    """Verify handling of indeterminate writes (e.g., leader crashed mid-request).

    Why this matters:
    When a leader crashes or loses leadership before replying to a client, the
    write's outcome is genuinely unknown: it might have replicated to a quorum
    and committed, OR it might have been discarded. A sound linearizability
    checker must allow either outcome, while still rejecting impossible states
    such as phantom values or inconsistent versions across subsequent reads.
    """
    # Case 1: Indeterminate put DID take effect (observed by subsequent get).
    h_applied = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"v1", 1)),
    ]
    assert check_kv_linearizability(h_applied).ok is True

    # Case 2: Indeterminate put did NOT take effect (subsequent get still sees None).
    h_skipped = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, None),
    ]
    assert check_kv_linearizability(h_skipped).ok is True

    # Case 3: Indeterminate put succeeded with a higher global version (e.g. version=4
    # because writes to other keys incremented the global version counter). Both reads
    # agree on version 4, so the history is linearizable.
    h_skipped_ver = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"v1", 4)),
        HistoryOp(3, "k", "get", (), 60, 70, VersionedValue(b"v1", 4)),
    ]
    assert check_kv_linearizability(h_skipped_ver).ok is True

    # Case 4: Two reads after a single indeterminate put observe DIFFERENT versions (2 vs 3).
    # That is impossible unless the write applied twice or nodes diverged -> must fail!
    h_version_drift = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"v1", 2)),
        HistoryOp(3, "k", "get", (), 60, 70, VersionedValue(b"v1", 3)),
    ]
    assert check_kv_linearizability(h_version_drift).ok is False

    # Case 5: Indeterminate put cannot justify an arbitrary value that was never written.
    h_bad = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"ghost", 99)),
    ]
    res = check_kv_linearizability(h_bad)
    assert res.ok is False
    assert res.failing_key == "k"
