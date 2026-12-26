"""Synchronous in-memory KV state machine with client session deduplication."""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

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
from kv_app.errors import CodecError, InvalidKeyError, InvalidValueError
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

    def snapshot(self) -> bytes:
        """Serialize store, next_version, and client dedup sessions deterministically."""
        payload = {
            "next_version": self._next_version,
            "store": {
                k: {
                    "value": base64.b64encode(v.value).decode("ascii"),
                    "version": v.version,
                }
                for k, v in self._store.items()
            },
            "sessions": {
                cid: [seq, base64.b64encode(res_bytes).decode("ascii")]
                for cid, (seq, res_bytes) in self._sessions.items()
            },
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        """Restore complete KV state machine from snapshot bytes."""
        try:
            obj: Any = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise CodecError("Snapshot is not valid UTF-8 JSON") from exc
        if not isinstance(obj, dict):
            raise CodecError("Snapshot JSON must be an object")

        next_version = obj.get("next_version")
        raw_store = obj.get("store")
        raw_sessions = obj.get("sessions")
        if type(next_version) is not int or next_version < 1:
            raise CodecError("Snapshot next_version must be an int >= 1")
        if not isinstance(raw_store, dict) or not isinstance(raw_sessions, dict):
            raise CodecError("Snapshot store and sessions must be objects")

        new_store: dict[str, VersionedValue] = {}
        for key, raw_val in raw_store.items():
            if not isinstance(raw_val, dict):
                raise CodecError("Snapshot store entry must be an object")
            b64_val = raw_val.get("value")
            ver = raw_val.get("version")
            if not isinstance(b64_val, str) or type(ver) is not int or ver < 1:
                raise CodecError("Snapshot store entry has invalid value/version")
            try:
                validate_key(key)
                raw_bytes = base64.b64decode(b64_val.encode("ascii"), validate=True)
                new_store[key] = VersionedValue(value=raw_bytes, version=ver)
            except (
                InvalidKeyError,
                InvalidValueError,
                UnicodeEncodeError,
                binascii.Error,
                ValueError,
            ) as exc:
                raise CodecError(str(exc)) from exc

        new_sessions: dict[str, tuple[int, bytes]] = {}
        for cid, raw_sess in raw_sessions.items():
            if (
                not isinstance(cid, str)
                or not cid
                or not isinstance(raw_sess, list)
                or len(raw_sess) != 2
                or type(raw_sess[0]) is not int
                or raw_sess[0] < 1
                or not isinstance(raw_sess[1], str)
            ):
                raise CodecError("Snapshot session entry is malformed")
            try:
                cached = base64.b64decode(raw_sess[1].encode("ascii"), validate=True)
            except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
                raise CodecError("Snapshot session result is not valid base64") from exc
            new_sessions[cid] = (raw_sess[0], cached)

        self._store = new_store
        self._next_version = next_version
        self._sessions = new_sessions
        self._last_applied = last_included_index
