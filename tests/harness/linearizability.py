"""Per-key compositional linearizability checker for KV operation histories.

What is Linearizability?
------------------------
Even though multiple clients talk to a distributed cluster concurrently over a
network (with retries, leader failovers, and overlapping requests), a
**linearizable** system behaves *as if* there were only one single computer
executing one operation at a time:

- Every operation must appear to take effect instantaneously at some single
  moment (its "linearization point") strictly between when the client started
  the call (`invoke_ns`) and when the client got its answer (`complete_ns`).
- Therefore, if operation A *finishes* before operation B *starts*
  (`A.complete_ns < B.invoke_ns`), B MUST see A's effect (real-time ordering).
  For example, if `put("x", b"1")` completes at t=10ms, a `get("x")` that starts
  at t=12ms can never return `None` (a stale read).
- If two operations overlap in time, *either* ordering is legal as long as the
  observed return values are consistent with that sequential order.

Why check one key at a time (Compositionality)?
-----------------------------------------------
Linearizability is a *local* (compositional) property (Herlihy & Wing, 1990):
because each KV operation touches only one key, the full multi-key history is
linearizable if and only if each key's sub-history is linearizable on its own.
Partitioning by key turns one huge exponential search into small fast searches.

How does the checker work (Wing & Gong Backtracking)?
-----------------------------------------------------
For a single key, `_check_single_key()` runs a memoized depth-first search
(DFS) trying to build a valid sequential ordering of all operations:
- At each step, let `min_complete` be the earliest `complete_ns` among all
  still-unplaced operations. Any operation with `invoke_ns <= min_complete` can
  legally go next (no other remaining operation finished strictly before it).
- We simulate applying that candidate operation to an abstract single-key model
  (`_apply_if_valid`). If its recorded return value matches, we recurse on the
  remaining bitmask of operations; otherwise we backtrack and try another.
- **Indeterminate operations** (e.g., a client write that timed out during a
  leader crash) might have either never taken effect *or* succeeded on the
  cluster without the client hearing back. The DFS explores both possibilities,
  leaving the key's version number unbound (`None`, bounded below by `floor`)
  until a subsequent operation observes and binds it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from kv_app.commands import CasResult, DeleteResult, PutResult, VersionedValue


@dataclass(frozen=True, slots=True)
class HistoryOp:
    """Single client operation invocation/completion record.

    Attributes:
        op_id: Unique identifier for this operation in the test run.
        key: KV key targeted by the operation.
        kind: Operation type (`"get"`, `"put"`, `"delete"`, or `"cas"`).
        args: Positional operation arguments (e.g., `(value,)` for put,
            `(expected_version, new_value)` for cas, `()` for get/delete).
        invoke_ns: Monotonic timestamp right before the client call began.
        complete_ns: Monotonic timestamp right after the client call returned.
        result: Return value observed by the client (or `None` if indeterminate).
        indeterminate: True when the call ended in an ambiguous error (such as
            `ClusterUnavailableError` or timeout) where the cluster *may or may
            not* have committed the write.
    """

    op_id: int
    key: str
    kind: Literal["get", "put", "delete", "cas"]
    args: tuple[Any, ...]
    invoke_ns: int
    complete_ns: int
    result: Any
    indeterminate: bool = False


@dataclass(frozen=True, slots=True)
class LinearizabilityResult:
    """Outcome of checking linearizability across all keys in a history."""

    ok: bool
    failing_key: str | None = None
    detail: str = ""


# Abstract sequential model state for a single key:
#   (exists, value, bound_version_or_None_if_indeterminate, version_floor)
#
# Why track `version_floor` separately from `bound_version`?
# Our KV store assigns strictly increasing version numbers across mutations, but
# an indeterminate write (whose response was lost) does not tell us the exact
# version number it received. We set `bound_version = None` and remember that
# the true version must be strictly greater than `version_floor`. The next
# operation that reads or mutates the key binds that exact version.
_KeyState = tuple[bool, bytes | None, int | None, int]


def _matches_current(
    observed: VersionedValue | None,
    exists: bool,
    val: bytes | None,
    ver: int | None,
    floor: int,
) -> tuple[bool, int | None, int]:
    """Check if `observed` matches `(exists, val, ver, floor)`, binding `ver` if unbound.

    Returns `(matches, resolved_version, updated_floor)`.
    """
    if not exists:
        return (observed is None, None, floor)
    if observed is None or observed.value != val:
        return (False, ver, floor)
    if ver is not None:
        return (observed.version == ver, ver, floor)
    # Unbound version from an indeterminate write: must be strictly > floor; bind it now.
    if observed.version <= floor:
        return (False, ver, floor)
    return (True, observed.version, observed.version)


def _apply_if_valid(op: HistoryOp, state: _KeyState) -> _KeyState | None:
    """Return next per-key state if `op` can linearize right now with `op.result`, else None.

    Acts as the sequential specification of a single-machine KV store: given the
    current state of `op.key`, verify whether executing `op` right now would
    legally produce `op.result`, and if so return the resulting post-state.
    """
    exists, val, ver, floor = state

    if op.kind == "get":
        ok, bound_ver, new_floor = _matches_current(op.result, exists, val, ver, floor)
        if not ok:
            return None
        return (exists, val, bound_ver, new_floor)

    if op.kind == "put":
        (new_val,) = op.args
        res = op.result
        if not isinstance(res, PutResult):
            return None
        # `put` returns the previous value and allocates a strictly higher version.
        ok, _, new_floor = _matches_current(res.previous, exists, val, ver, floor)
        if not ok or res.version <= new_floor:
            return None
        return (True, new_val, res.version, res.version)

    if op.kind == "delete":
        res = op.result
        if not isinstance(res, DeleteResult):
            return None
        if res.existed != exists:
            return None
        ok, _, new_floor = _matches_current(res.previous, exists, val, ver, floor)
        if not ok:
            return None
        return (False, None, None, new_floor)

    if op.kind == "cas":
        expected_version, new_val = op.args
        res = op.result
        if not isinstance(res, CasResult):
            return None
        if not exists:
            # Key is absent: CAS succeeds iff expected_version is None (create-if-absent).
            if expected_version is None:
                if not res.swapped or res.current is None:
                    return None
                if res.current.value != new_val or res.current.version <= floor:
                    return None
                return (True, new_val, res.current.version, res.current.version)
            if res.swapped or res.current is not None:
                return None
            return state

        # Key currently exists with a known version number.
        if ver is not None:
            matched = expected_version == ver
            if matched:
                if not res.swapped or res.current is None:
                    return None
                if res.current.value != new_val or res.current.version <= floor:
                    return None
                return (True, new_val, res.current.version, res.current.version)
            ok, _, _ = _matches_current(res.current, exists, val, ver, floor)
            if res.swapped or not ok:
                return None
            return state

        # Key exists with unbound version (> floor) from an earlier indeterminate write.
        if res.swapped:
            # For CAS to have swapped, the unbound version must have equaled
            # expected_version (which therefore must be > floor), and the new
            # version must be strictly greater than expected_version.
            if expected_version is None or expected_version <= floor or res.current is None:
                return None
            if res.current.value != new_val or res.current.version <= expected_version:
                return None
            return (True, new_val, res.current.version, res.current.version)
        # Failed CAS observes the current VersionedValue, which binds the version
        # and must prove that expected_version did not match it.
        ok, bound_ver, new_floor = _matches_current(res.current, exists, val, ver, floor)
        if not ok or (bound_ver is not None and expected_version == bound_ver):
            return None
        return (exists, val, bound_ver, new_floor)

    raise ValueError(f"Unknown op kind: {op.kind!r}")


def _check_single_key(key: str, ops: Sequence[HistoryOp]) -> LinearizabilityResult:
    """Memoized Wing & Gong DFS for a single key's operations.

    State space:
    - `remaining`: bitmask where bit `i` is 1 if `ops[i]` has not been placed yet.
    - `state`: current abstract `_KeyState` after all already-placed ops.
    - `visited`: set of dead-end `(remaining, state)` pairs already proven to
      have no valid completion, preventing redundant exponential re-exploration.
    """
    n = len(ops)
    if n == 0:
        return LinearizabilityResult(ok=True)

    full_mask = (1 << n) - 1
    initial: _KeyState = (False, None, None, 0)
    visited: set[tuple[int, _KeyState]] = set()

    def _dfs(remaining: int, state: _KeyState) -> bool:
        if remaining == 0:
            return True
        memo_key = (remaining, state)
        if memo_key in visited:
            return False

        # Find earliest completion time among remaining ops. Any op that started
        # after `min_complete` CANNOT linearize next, because the op finishing at
        # `min_complete` finished strictly before it even started.
        min_complete: int | None = None
        for i in range(n):
            if remaining & (1 << i):
                c = ops[i].complete_ns
                if min_complete is None or c < min_complete:
                    min_complete = c
        assert min_complete is not None

        for i in range(n):
            bit = 1 << i
            if not (remaining & bit):
                continue
            op = ops[i]
            if op.indeterminate:
                # Branch 1: the timed-out / failed op never took effect on the cluster.
                if _dfs(remaining ^ bit, state):
                    return True
                # Branch 2: the write DID commit during its interval, with an
                # unknown version > floor (left unbound as None until observed).
                if op.invoke_ns <= min_complete and op.kind in ("put", "delete", "cas"):
                    min_floor = state[3] + 1 if (state[0] and state[2] is None) else state[3]
                    if op.kind == "put":
                        (new_val,) = op.args
                        if _dfs(remaining ^ bit, (True, new_val, None, min_floor)):
                            return True
                    elif op.kind == "delete":
                        if _dfs(remaining ^ bit, (False, None, None, min_floor)):
                            return True
                    elif op.kind == "cas":
                        expected_version, new_val = op.args
                        can_match = (
                            (expected_version is None and not state[0])
                            or (state[0] and state[2] is not None and expected_version == state[2])
                            or (
                                state[0]
                                and state[2] is None
                                and expected_version is not None
                                and expected_version > state[3]
                            )
                        )
                        next_floor = (
                            expected_version
                            if (state[0] and state[2] is None and expected_version is not None)
                            else min_floor
                        )
                        if can_match and _dfs(remaining ^ bit, (True, new_val, None, next_floor)):
                            return True
                continue

            # Normal completed operation: can only linearize next if its interval
            # overlaps (or precedes) the earliest-finishing remaining operation.
            if op.invoke_ns > min_complete:
                continue
            next_state = _apply_if_valid(op, state)
            if next_state is not None and _dfs(remaining ^ bit, next_state):
                return True

        visited.add(memo_key)
        return False

    if _dfs(full_mask, initial):
        return LinearizabilityResult(ok=True)
    return LinearizabilityResult(
        ok=False,
        failing_key=key,
        detail=f"No valid linearization found for key {key!r} ({n} ops)",
    )


def check_kv_linearizability(history: Sequence[HistoryOp]) -> LinearizabilityResult:
    """Check per-key compositional linearizability of a KV operation history.

    Groups operations by `op.key` and runs `_check_single_key` on each key
    independently, returning the first failure found (or `ok=True` if every key
    has a valid linearization).
    """
    by_key: dict[str, list[HistoryOp]] = defaultdict(list)
    for op in history:
        by_key[op.key].append(op)

    for key, ops in by_key.items():
        res = _check_single_key(key, ops)
        if not res.ok:
            return res
    return LinearizabilityResult(ok=True)
