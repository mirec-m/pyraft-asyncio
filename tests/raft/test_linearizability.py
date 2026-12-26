"""Positive and negative self-tests for the per-key LinearizabilityChecker."""

from __future__ import annotations

from kv_app.commands import CasResult, DeleteResult, PutResult, VersionedValue
from tests.harness.linearizability import HistoryOp, check_kv_linearizability


def test_valid_concurrent_multi_key_history() -> None:
    history = [
        # Key a: concurrent put v1 and get returning None (valid linearization: get before put)
        HistoryOp(1, "a", "put", (b"v1",), 10, 30, PutResult(None, 1)),
        HistoryOp(2, "a", "get", (), 15, 25, None),
        # Strictly after put v1 completes, get sees v1
        HistoryOp(3, "a", "get", (), 40, 50, VersionedValue(b"v1", 1)),
        # CAS update & delete
        HistoryOp(4, "a", "cas", (1, b"v2"), 60, 80, CasResult(True, VersionedValue(b"v2", 2))),
        HistoryOp(5, "a", "delete", (), 90, 110, DeleteResult(True, VersionedValue(b"v2", 2))),
        # Key b: independent global version 3
        HistoryOp(6, "b", "put", (b"x",), 10, 20, PutResult(None, 3)),
        HistoryOp(7, "b", "get", (), 25, 35, VersionedValue(b"x", 3)),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is True


def test_negative_catches_stale_read() -> None:
    history = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 20, PutResult(None, 1)),
        HistoryOp(2, "k", "put", (b"v2",), 30, 40, PutResult(VersionedValue(b"v1", 1), 2)),
        # Strictly after v2 completed, reading v1 violates linearizability!
        HistoryOp(3, "k", "get", (), 50, 60, VersionedValue(b"v1", 1)),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is False
    assert result.failing_key == "k"


def test_negative_catches_cyclic_read_after_write() -> None:
    history = [
        HistoryOp(1, "k", "put", (b"a",), 10, 20, PutResult(None, 1)),
        HistoryOp(2, "k", "put", (b"b",), 15, 25, PutResult(VersionedValue(b"a", 1), 2)),
        # Client reads b (proves b happened), then strictly later reads a (impossible rollback!)
        HistoryOp(3, "k", "get", (), 30, 40, VersionedValue(b"b", 2)),
        HistoryOp(4, "k", "get", (), 50, 60, VersionedValue(b"a", 1)),
    ]
    result = check_kv_linearizability(history)
    assert result.ok is False
    assert result.failing_key == "k"


def test_negative_catches_double_winning_cas() -> None:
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
    # Indeterminate put DID take effect (observed by subsequent get)
    h_applied = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"v1", 1)),
    ]
    assert check_kv_linearizability(h_applied).ok is True

    # Indeterminate put did NOT take effect (subsequent get sees None)
    h_skipped = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, None),
    ]
    assert check_kv_linearizability(h_skipped).ok is True

    # Indeterminate put with globally skipped version (e.g. version=4 due to other keys) passes
    h_skipped_ver = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"v1", 4)),
        HistoryOp(3, "k", "get", (), 60, 70, VersionedValue(b"v1", 4)),
    ]
    assert check_kv_linearizability(h_skipped_ver).ok is True

    # Two reads after a single indeterminate put cannot observe different versions!
    h_version_drift = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"v1", 2)),
        HistoryOp(3, "k", "get", (), 60, 70, VersionedValue(b"v1", 3)),
    ]
    assert check_kv_linearizability(h_version_drift).ok is False

    # Indeterminate put followed by impossible value still FAILS
    h_bad = [
        HistoryOp(1, "k", "put", (b"v1",), 10, 30, None, indeterminate=True),
        HistoryOp(2, "k", "get", (), 40, 50, VersionedValue(b"ghost", 99)),
    ]
    res = check_kv_linearizability(h_bad)
    assert res.ok is False
    assert res.failing_key == "k"
