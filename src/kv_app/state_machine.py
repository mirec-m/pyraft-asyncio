"""Synchronous in-memory KV state machine with client session deduplication."""

from __future__ import annotations

from kv_app.commands import (
    CasCommand,
    CasResult,
    DeleteCommand,
    DeleteResult,
    KVResult,
    PutCommand,
    PutResult,
    StaleRequestResult,
    VersionedValue,
    decode_command,
    encode_result,
    validate_key,
)
from raft.interfaces import StateMachine
from raft.types import LogIndex


class KVStateMachine(StateMachine):
    """Deterministic key-value state machine driven strictly by Raft log replay."""

    def __init__(self) -> None:
        self._store: dict[str, VersionedValue] = {}
        self._next_version: int = 1
        self._sessions: dict[str, tuple[int, bytes]] = {}
        self._last_applied: LogIndex = 0

    @property
    def last_applied(self) -> LogIndex:
        """Highest Raft log index applied to this state machine."""
        return self._last_applied

    def get_local(self, key: str) -> VersionedValue | None:
        """Read current local value for key (caller must ensure read barrier first)."""
        validate_key(key)
        return self._store.get(key)

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        """Apply a committed Raft log entry strictly in monotonic index order."""
        if index <= self._last_applied:
            raise ValueError(f"Non-monotonic log index: {index} <= {self._last_applied}")
        cmd = decode_command(command)
        self._last_applied = index

        cached = self._sessions.get(cmd.client_id)
        if cached is not None:
            last_seq, cached_bytes = cached
            if cmd.seq_num == last_seq:
                return cached_bytes
            if cmd.seq_num < last_seq:
                return encode_result(
                    StaleRequestResult(
                        client_id=cmd.client_id,
                        seq_num=cmd.seq_num,
                        last_applied_seq=last_seq,
                    )
                )

        result: KVResult
        match cmd:
            case PutCommand():
                previous = self._store.get(cmd.key)
                version = self._allocate_version()
                self._store[cmd.key] = VersionedValue(value=cmd.value, version=version)
                result = PutResult(previous=previous, version=version)
            case DeleteCommand():
                previous = self._store.pop(cmd.key, None)
                result = DeleteResult(existed=previous is not None, previous=previous)
            case CasCommand():
                current = self._store.get(cmd.key)
                matched = (cmd.expected_version is None and current is None) or (
                    current is not None and cmd.expected_version == current.version
                )
                if matched:
                    version = self._allocate_version()
                    updated = VersionedValue(value=cmd.new_value, version=version)
                    self._store[cmd.key] = updated
                    result = CasResult(swapped=True, current=updated)
                else:
                    result = CasResult(swapped=False, current=current)

        encoded = encode_result(result)
        self._sessions[cmd.client_id] = (cmd.seq_num, encoded)
        return encoded

    def _allocate_version(self) -> int:
        version = self._next_version
        self._next_version += 1
        return version
