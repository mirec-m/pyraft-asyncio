"""Shared strict JSON/base64 LogEntry serialization helpers used by WAL and wire codec."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from raft.types import EntryKind, LogEntry

MAX_PROTOCOL_INT = (1 << 63) - 1


def encode_log_entry_dict(entry: LogEntry) -> dict[str, Any]:
    """Encode a ``LogEntry`` to a JSON-serializable dictionary."""
    return {
        "index": entry.index,
        "term": entry.term,
        "kind": entry.kind.value,
        "command": base64.b64encode(entry.command).decode("ascii"),
    }


def decode_log_entry_dict(
    raw_entry: object,
    *,
    error_cls: type[Exception] = ValueError,
    context: str = "Log entry",
) -> LogEntry:
    """Decode and strictly validate a ``LogEntry`` dictionary."""
    if not isinstance(raw_entry, dict):
        raise error_cls(f"{context} must be an object")
    idx = raw_entry.get("index")
    entry_term = raw_entry.get("term")
    raw_kind = raw_entry.get("kind")
    raw_cmd = raw_entry.get("command")
    # Use exact type check (not isinstance) because bool subclasses int in Python.
    if type(idx) is not int or type(entry_term) is not int:
        raise error_cls(f"{context} index/term must be ints")
    if not (0 <= idx <= MAX_PROTOCOL_INT) or not (0 <= entry_term <= MAX_PROTOCOL_INT):
        raise error_cls(f"{context} index/term out of valid range")
    if not isinstance(raw_kind, str):
        raise error_cls(f"{context} kind must be a str")
    try:
        kind = EntryKind(raw_kind)
    except ValueError as exc:
        raise error_cls(f"{context} has invalid kind {raw_kind!r}") from exc
    if not isinstance(raw_cmd, str):
        raise error_cls(f"{context} command must be base64 str")
    try:
        cmd = base64.b64decode(raw_cmd.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise error_cls(f"{context} command is not valid base64") from exc
    return LogEntry(index=idx, term=entry_term, kind=kind, command=cmd)
