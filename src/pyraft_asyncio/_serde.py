"""Shared strict JSON/base64 LogEntry serialization helpers used by WAL and wire codec.

Both disk persistence (``raft.storage``) and peer-to-peer RPCs (``raft.transport.codec``) need
to serialize ``LogEntry`` records without third-party dependencies. Keeping the encoder and
strict validator here guarantees both layers agree on exact field names, integer ranges, and
base64 encoding for arbitrary binary ``command`` bytes (JSON strings can only carry UTF-8 text).
"""

from __future__ import annotations

import base64
import binascii
from typing import Any

from pyraft_asyncio.types import EntryKind, LogEntry

# Cap protocol integers at signed 64-bit max (2^63 - 1) so malformed network/disk payloads
# containing huge Python arbitrary-precision ints cannot waste memory or break interoperability.
MAX_PROTOCOL_INT = (1 << 63) - 1


def encode_log_entry_dict(entry: LogEntry) -> dict[str, Any]:
    """Encode a ``LogEntry`` into a JSON-serializable dict with base64-encoded command bytes."""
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
    """Decode and strictly validate a ``LogEntry`` dictionary.

    Raises ``error_cls`` (``WalCorruptionError`` for disk WALs, ``ValueError`` for network
    RPCs) if any field is missing, has the wrong type, falls outside ``[0, MAX_PROTOCOL_INT]``,
    or contains invalid base64.
    """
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
