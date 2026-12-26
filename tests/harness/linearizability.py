"""Per-key compositional linearizability checker for KV operation histories."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from kv_app.commands import CasResult, DeleteResult, PutResult, VersionedValue


@dataclass(frozen=True, slots=True)
class HistoryOp:
    """Single client operation invocation/completion record."""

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


# Model state per key: (exists, value, version, version_floor)
_KeyState = tuple[bool, bytes | None, int | None, int]


def _apply_if_valid(op: HistoryOp, state: _KeyState) -> _KeyState | None:
    """Return next per-key state if `op` can linearize right now with `op.result`, else None."""
    exists, val, ver, floor = state
    current = VersionedValue(val, ver) if exists and val is not None and ver is not None else None

    if op.kind == "get":
        if op.result != current:
            return None
        return state

    if op.kind == "put":
        (new_val,) = op.args
        res = op.result
        if not isinstance(res, PutResult):
            return None
        if res.previous != current or res.version <= floor:
            return None
        return (True, new_val, res.version, res.version)

    if op.kind == "delete":
        res = op.result
        if not isinstance(res, DeleteResult):
            return None
        if res.existed != exists or res.previous != current:
            return None
        return (False, None, None, floor)

    if op.kind == "cas":
        expected_version, new_val = op.args
        res = op.result
        if not isinstance(res, CasResult):
            return None
        matched = (expected_version is None and current is None) or (
            current is not None and expected_version == current.version
        )
        if matched:
            if not res.swapped or res.current is None:
                return None
            if res.current.value != new_val or res.current.version <= floor:
                return None
            return (True, new_val, res.current.version, res.current.version)
        if res.swapped or res.current != current:
            return None
        return state

    raise ValueError(f"Unknown op kind: {op.kind!r}")


def _check_single_key(key: str, ops: Sequence[HistoryOp]) -> LinearizabilityResult:
    """Memoized Wing & Gong DFS for a single key's operations."""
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

        # Find earliest completion time among remaining non-indeterminate (or all) ops.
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
                # Indeterminate ops may take effect at any valid point OR never take effect.
                if _dfs(remaining ^ bit, state):
                    return True
                if op.invoke_ns <= min_complete and op.kind in ("put", "delete", "cas"):
                    # Could have mutated to an unknown version > floor (for put/cas) or deleted.
                    if op.kind == "put":
                        (new_val,) = op.args
                        if _dfs(remaining ^ bit, (True, new_val, state[3] + 1, state[3] + 1)):
                            return True
                    elif op.kind == "delete":
                        if _dfs(remaining ^ bit, (False, None, None, state[3])):
                            return True
                    elif op.kind == "cas":
                        expected_version, new_val = op.args
                        matched = (expected_version is None and not state[0]) or (
                            state[0] and expected_version == state[2]
                        )
                        if matched and _dfs(
                            remaining ^ bit, (True, new_val, state[3] + 1, state[3] + 1)
                        ):
                            return True
                continue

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
    """Check per-key compositional linearizability of a KV operation history."""
    by_key: dict[str, list[HistoryOp]] = defaultdict(list)
    for op in history:
        by_key[op.key].append(op)

    for key, ops in by_key.items():
        res = _check_single_key(key, ops)
        if not res.ok:
            return res
    return LinearizabilityResult(ok=True)
