"""KV store command/result types, validation rules, and strict JSON/base64 codec.

Why does a Raft application need a strict, deterministic codec?
Raft treats every log entry as opaque ``bytes`` and replicates those exact bytes
to every node in the cluster. Each replica independently decodes and applies the
committed entry to its own state machine (including after restarts or crash
recovery). Because every node must reach the exact same state:

- Encoding is canonical (``sort_keys=True``, compact separators) so identical
  commands produce identical byte sequences.
- Arbitrary binary values are base64-encoded so JSON stays strictly UTF-8 safe.
- Decoding enforces exact field names and strict Python types (for example,
  rejecting ``True`` where an ``int`` is expected) so corrupted or unexpected
  payloads fail loudly with ``CodecError`` instead of silently diverging.
"""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any

from kv_app.errors import CodecError, InvalidKeyError, InvalidValueError

# Upper bounds keep individual Raft log entries reasonably sized so one huge
# write cannot starve heartbeats or blow out memory/WAL buffers.
MAX_KEY_BYTES = 256
MAX_VALUE_BYTES = 64 * 1024


def _is_strict_int(value: Any) -> bool:
    """Return True iff value is an int and NOT a bool.

    In Python, ``bool`` subclasses ``int`` (so ``isinstance(True, int)`` is
    True). Checking exact ``type(value) is int`` prevents booleans from
    sneaking into version numbers or sequence numbers.
    """
    return type(value) is int


def validate_key(key: str) -> None:
    """Validate that key is a non-empty UTF-8 string without NUL bytes and within size limit."""
    if not isinstance(key, str):
        raise InvalidKeyError(f"Key must be a str, got {type(key).__name__}")
    if not key:
        raise InvalidKeyError("Key must not be empty")
    if "\x00" in key:
        raise InvalidKeyError("Key must not contain NUL bytes")
    try:
        # Measure the UTF-8 byte length rather than character count because
        # multi-byte characters take more space in the replicated log.
        encoded = key.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidKeyError("Key must be valid UTF-8") from exc
    if len(encoded) > MAX_KEY_BYTES:
        raise InvalidKeyError(f"Key exceeds maximum size of {MAX_KEY_BYTES} UTF-8 bytes")


def validate_value(value: bytes) -> None:
    """Validate that value is raw bytes within the maximum size limit."""
    if not isinstance(value, bytes):
        raise InvalidValueError(f"Value must be bytes, got {type(value).__name__}")
    if len(value) > MAX_VALUE_BYTES:
        raise InvalidValueError(f"Value exceeds maximum size of {MAX_VALUE_BYTES} bytes")


def validate_session(client_id: str, seq_num: int) -> None:
    """Validate client session identifier and strictly positive sequence number.

    Every mutating command carries ``(client_id, seq_num)`` so the state
    machine can recognize and deduplicate retries if a client loses contact
    with the leader mid-request. Sequence numbers start at 1.
    """
    if not isinstance(client_id, str) or not client_id:
        raise ValueError("client_id must be a non-empty str")
    if not _is_strict_int(seq_num) or seq_num < 1:
        raise ValueError("seq_num must be a positive int (not bool)")


def validate_expected_version(expected_version: int | None) -> None:
    """Validate CAS expected_version is None or a positive strict int.

    ``None`` means "only create the key if it does not currently exist"; a
    positive integer means "only update the key if its version still matches".
    """
    if expected_version is not None and (
        not _is_strict_int(expected_version) or expected_version < 1
    ):
        raise ValueError("expected_version must be None or a positive int (not bool)")


def validate_version(version: int) -> None:
    """Validate a positive strict int version."""
    if not _is_strict_int(version) or version < 1:
        raise ValueError("version must be a positive int (not bool)")


@dataclass(frozen=True, slots=True)
class PutCommand:
    """Unconditionally set ``key`` to ``value`` and assign a fresh version.

    Frozen dataclasses keep commands immutable once validated, and every
    mutating command carries ``client_id`` + ``seq_num`` for at-most-once
    deduplication on retry.
    """

    key: str
    value: bytes
    client_id: str
    seq_num: int

    def __post_init__(self) -> None:
        validate_key(self.key)
        validate_value(self.value)
        validate_session(self.client_id, self.seq_num)


@dataclass(frozen=True, slots=True)
class DeleteCommand:
    """Delete ``key`` if it currently exists (no-op if absent)."""

    key: str
    client_id: str
    seq_num: int

    def __post_init__(self) -> None:
        validate_key(self.key)
        validate_session(self.client_id, self.seq_num)


@dataclass(frozen=True, slots=True)
class CasCommand:
    """Conditionally set ``key`` to ``new_value`` iff its version matches ``expected_version``.

    Compare-And-Swap (CAS) enables optimistic concurrency control without
    distributed locks:
    - ``expected_version=None`` succeeds only when ``key`` does not exist
      (atomic create-if-absent).
    - ``expected_version=v`` succeeds only when ``key`` exists with
      ``current.version == v`` (atomic update-if-unchanged).
    """

    key: str
    expected_version: int | None
    new_value: bytes
    client_id: str
    seq_num: int

    def __post_init__(self) -> None:
        validate_key(self.key)
        validate_expected_version(self.expected_version)
        validate_value(self.new_value)
        validate_session(self.client_id, self.seq_num)


# Union of all replicated write commands accepted by KVStateMachine.apply().
KVCommand = PutCommand | DeleteCommand | CasCommand


@dataclass(frozen=True, slots=True)
class VersionedValue:
    """Stored value paired with its monotonically increasing version.

    Every successful ``PutCommand`` or ``CasCommand`` allocates the next
    strictly increasing integer version in the state machine. Even if a key is
    overwritten with the same bytes or deleted and recreated, its new version
    is guaranteed to be strictly higher, avoiding the CAS ABA problem.
    """

    value: bytes
    version: int

    def __post_init__(self) -> None:
        validate_value(self.value)
        validate_version(self.version)


@dataclass(frozen=True, slots=True)
class PutResult:
    """Result of applying a PutCommand (prior value if any, plus new version)."""

    previous: VersionedValue | None
    version: int

    def __post_init__(self) -> None:
        validate_version(self.version)


@dataclass(frozen=True, slots=True)
class DeleteResult:
    """Result of applying a DeleteCommand (whether the key existed and its old value)."""

    existed: bool
    previous: VersionedValue | None


@dataclass(frozen=True, slots=True)
class CasResult:
    """Result of applying a CasCommand.

    ``swapped`` is True if the write succeeded; ``current`` always reports the
    key's state immediately after the command ran (the newly written value on
    success, or the conflicting existing value / ``None`` on failure).
    """

    swapped: bool
    current: VersionedValue | None


@dataclass(frozen=True, slots=True)
class StaleRequestResult:
    """Returned when a command's seq_num is older than the client's last applied seq_num.

    Rather than raising inside ``StateMachine.apply()`` (which would abort log
    replay on every replica), the state machine encodes this typed result and
    lets the server layer convert it into ``StaleSequenceError`` for the caller.
    """

    client_id: str
    seq_num: int
    last_applied_seq: int

    def __post_init__(self) -> None:
        validate_session(self.client_id, self.seq_num)
        if not _is_strict_int(self.last_applied_seq) or self.last_applied_seq < self.seq_num:
            raise ValueError("last_applied_seq must be a strict int >= seq_num")


# Union of all serialized results returned by KVStateMachine.apply().
KVResult = PutResult | DeleteResult | CasResult | StaleRequestResult


def _b64encode_bytes(data: bytes) -> str:
    """Encode raw bytes to an ASCII base64 string for safe embedding in JSON."""
    return base64.b64encode(data).decode("ascii")


def _b64decode_bytes(raw: Any, field: str) -> bytes:
    """Strictly decode an ASCII base64 string back to raw bytes.

    Using ``validate=True`` rejects stray whitespace or non-base64 characters
    that Python's default base64 decoder would silently ignore.
    """
    if not isinstance(raw, str):
        raise CodecError(f"Field {field!r} must be a base64 string")
    try:
        decoded = base64.b64decode(raw.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        raise CodecError(f"Field {field!r} is not valid base64") from exc
    return decoded


def _parse_json_object(data: bytes) -> dict[str, Any]:
    """Decode UTF-8 JSON bytes and ensure the top-level value is a JSON object."""
    if not isinstance(data, bytes):
        raise CodecError("Payload must be bytes")
    try:
        text = data.decode("utf-8")
        obj = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise CodecError("Payload is not valid UTF-8 JSON") from exc
    if not isinstance(obj, dict):
        raise CodecError("Payload JSON must be an object")
    return obj


def _check_exact_keys(obj: dict[str, Any], expected: frozenset[str], kind: str) -> None:
    """Reject payloads with missing or unexpected fields to prevent silent schema drift."""
    keys = frozenset(obj.keys())
    if keys != expected:
        missing = expected - keys
        extra = keys - expected
        raise CodecError(
            f"Invalid fields for {kind}: missing={sorted(missing)}, extra={sorted(extra)}"
        )


def _encode_versioned(val: VersionedValue | None) -> dict[str, Any] | None:
    """Convert an optional VersionedValue into a JSON-serializable dict (or None)."""
    if val is None:
        return None
    return {"value": _b64encode_bytes(val.value), "version": val.version}


def _decode_versioned(raw: Any, field: str) -> VersionedValue | None:
    """Parse and validate an optional VersionedValue dict from decoded JSON."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise CodecError(f"Field {field!r} must be an object or null")
    _check_exact_keys(raw, frozenset({"value", "version"}), field)
    value = _b64decode_bytes(raw["value"], f"{field}.value")
    version = raw["version"]
    if not _is_strict_int(version) or version < 1:
        raise CodecError(f"Field '{field}.version' must be a positive int")
    try:
        return VersionedValue(value=value, version=version)
    except (InvalidValueError, ValueError) as exc:
        raise CodecError(str(exc)) from exc


def _require_str(raw: Any, field: str) -> str:
    """Assert that a decoded JSON field is a ``str``."""
    if not isinstance(raw, str):
        raise CodecError(f"Field {field!r} must be a str")
    return raw


def _require_strict_int(raw: Any, field: str, minimum: int = 1) -> int:
    """Assert that a decoded JSON field is a true ``int`` (not ``bool``) >= ``minimum``."""
    if type(raw) is not int or raw < minimum:
        raise CodecError(f"Field {field!r} must be an int >= {minimum}")
    return raw


def _require_bool(raw: Any, field: str) -> bool:
    """Assert that a decoded JSON field is a ``bool``."""
    if type(raw) is not bool:
        raise CodecError(f"Field {field!r} must be a bool")
    return raw


def encode_command(cmd: KVCommand) -> bytes:
    """Serialize a KVCommand to deterministic, compact UTF-8 JSON bytes.

    ``separators=(",", ":")`` strips whitespace and ``sort_keys=True`` fixes
    key ordering so the same command always produces identical log bytes.
    """
    payload: dict[str, Any]
    match cmd:
        case PutCommand():
            payload = {
                "op": "put",
                "key": cmd.key,
                "value": _b64encode_bytes(cmd.value),
                "client_id": cmd.client_id,
                "seq_num": cmd.seq_num,
            }
        case DeleteCommand():
            payload = {
                "op": "delete",
                "key": cmd.key,
                "client_id": cmd.client_id,
                "seq_num": cmd.seq_num,
            }
        case CasCommand():
            payload = {
                "op": "cas",
                "key": cmd.key,
                "expected_version": cmd.expected_version,
                "new_value": _b64encode_bytes(cmd.new_value),
                "client_id": cmd.client_id,
                "seq_num": cmd.seq_num,
            }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_command(data: bytes) -> KVCommand:
    """Deserialize strict UTF-8 JSON bytes into a validated KVCommand.

    Re-runs all key, value, version, and session checks via the command
    dataclasses so every replica validates entries the same way.
    """
    obj = _parse_json_object(data)
    op = obj.get("op")
    try:
        if op == "put":
            _check_exact_keys(obj, frozenset({"op", "key", "value", "client_id", "seq_num"}), "put")
            return PutCommand(
                key=_require_str(obj["key"], "key"),
                value=_b64decode_bytes(obj["value"], "value"),
                client_id=_require_str(obj["client_id"], "client_id"),
                seq_num=_require_strict_int(obj["seq_num"], "seq_num"),
            )
        if op == "delete":
            _check_exact_keys(obj, frozenset({"op", "key", "client_id", "seq_num"}), "delete")
            return DeleteCommand(
                key=_require_str(obj["key"], "key"),
                client_id=_require_str(obj["client_id"], "client_id"),
                seq_num=_require_strict_int(obj["seq_num"], "seq_num"),
            )
        if op == "cas":
            _check_exact_keys(
                obj,
                frozenset({"op", "key", "expected_version", "new_value", "client_id", "seq_num"}),
                "cas",
            )
            raw_expected = obj["expected_version"]
            expected_version: int | None
            if raw_expected is None:
                expected_version = None
            else:
                expected_version = _require_strict_int(raw_expected, "expected_version")
            return CasCommand(
                key=_require_str(obj["key"], "key"),
                expected_version=expected_version,
                new_value=_b64decode_bytes(obj["new_value"], "new_value"),
                client_id=_require_str(obj["client_id"], "client_id"),
                seq_num=_require_strict_int(obj["seq_num"], "seq_num"),
            )
    except (InvalidKeyError, InvalidValueError, ValueError) as exc:
        raise CodecError(str(exc)) from exc
    raise CodecError(f"Unknown command op: {op!r}")


def encode_result(res: KVResult) -> bytes:
    """Serialize a KVResult to deterministic, compact UTF-8 JSON bytes.

    Results are returned as ``bytes`` from ``KVStateMachine.apply()`` and
    cached verbatim in the per-client deduplication table so retried commands
    and snapshots always carry identical serialized responses.
    """
    payload: dict[str, Any]
    match res:
        case PutResult():
            payload = {
                "type": "put",
                "previous": _encode_versioned(res.previous),
                "version": res.version,
            }
        case DeleteResult():
            payload = {
                "type": "delete",
                "existed": res.existed,
                "previous": _encode_versioned(res.previous),
            }
        case CasResult():
            payload = {
                "type": "cas",
                "swapped": res.swapped,
                "current": _encode_versioned(res.current),
            }
        case StaleRequestResult():
            payload = {
                "type": "stale",
                "client_id": res.client_id,
                "seq_num": res.seq_num,
                "last_applied_seq": res.last_applied_seq,
            }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_result(data: bytes) -> KVResult:
    """Deserialize strict UTF-8 JSON bytes into a validated KVResult."""
    obj = _parse_json_object(data)
    res_type = obj.get("type")
    try:
        if res_type == "put":
            _check_exact_keys(obj, frozenset({"type", "previous", "version"}), "put_result")
            return PutResult(
                previous=_decode_versioned(obj["previous"], "previous"),
                version=_require_strict_int(obj["version"], "version"),
            )
        if res_type == "delete":
            _check_exact_keys(obj, frozenset({"type", "existed", "previous"}), "delete_result")
            return DeleteResult(
                existed=_require_bool(obj["existed"], "existed"),
                previous=_decode_versioned(obj["previous"], "previous"),
            )
        if res_type == "cas":
            _check_exact_keys(obj, frozenset({"type", "swapped", "current"}), "cas_result")
            return CasResult(
                swapped=_require_bool(obj["swapped"], "swapped"),
                current=_decode_versioned(obj["current"], "current"),
            )
        if res_type == "stale":
            _check_exact_keys(
                obj,
                frozenset({"type", "client_id", "seq_num", "last_applied_seq"}),
                "stale_result",
            )
            return StaleRequestResult(
                client_id=_require_str(obj["client_id"], "client_id"),
                seq_num=_require_strict_int(obj["seq_num"], "seq_num"),
                last_applied_seq=_require_strict_int(obj["last_applied_seq"], "last_applied_seq"),
            )
    except ValueError as exc:
        raise CodecError(str(exc)) from exc
    raise CodecError(f"Unknown result type: {res_type!r}")
