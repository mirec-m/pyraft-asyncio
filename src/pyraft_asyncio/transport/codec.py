"""Stdlib JSON/base64 wire codec for Raft RPC messages.

Every peer-to-peer RPC (over either TCP or UDP) is serialized as a compact UTF-8 JSON object:

    {"sender": "<sender_node_id>", "msg": {"type": "<short_tag>", ...fields...}}

Because JSON strings only carry UTF-8 text, raw binary fields (``LogEntry.command`` and
``InstallSnapshotRequest.data``) are base64-encoded.

Why ``decode_rpc`` validates every field so strictly:
    Network bytes are untrusted input — a buggy peer, misconfigured client, or corrupted packet
    could send negative indices, booleans where ints are expected (in Python ``isinstance(True,
    int)`` is ``True``), non-standard JSON floats (``NaN`` / ``Infinity``), or oversized ints.
    Rejecting malformed messages at the codec boundary keeps ``RaftCore``'s invariants safe.
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any, NoReturn

from pyraft_asyncio._serde import (
    MAX_PROTOCOL_INT,
    decode_log_entry_dict,
    encode_log_entry_dict,
)
from pyraft_asyncio.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    NodeId,
    RequestVoteRequest,
    RequestVoteResponse,
    RpcMessage,
)


def _reject_json_constant(token: str) -> NoReturn:
    """Reject non-standard JSON tokens (``NaN``, ``Infinity``, ``-Infinity``)."""
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def _require_str(raw: object, field: str, *, allow_empty: bool = True) -> str:
    """Validate that ``raw`` is a ``str`` (and non-empty when ``allow_empty=False``)."""
    if not isinstance(raw, str):
        raise ValueError(f"Field {field!r} must be a str")
    if not allow_empty and not raw:
        raise ValueError(f"Field {field!r} must be non-empty")
    return raw


def _require_int(raw: object, field: str) -> int:
    """Validate that ``raw`` is a true ``int`` (not ``bool``) in ``[0, MAX_PROTOCOL_INT]``."""
    # Use exact type check (not isinstance) because bool subclasses int in Python.
    if type(raw) is not int:
        raise ValueError(f"Field {field!r} must be an int")
    if not (0 <= raw <= MAX_PROTOCOL_INT):
        raise ValueError(f"Field {field!r} out of valid range [0, {MAX_PROTOCOL_INT}]")
    return raw


def _require_opt_int(raw: object, field: str) -> int | None:
    """Validate that ``raw`` is ``None`` or a non-negative protocol ``int``."""
    if raw is None:
        return None
    if type(raw) is not int:
        raise ValueError(f"Field {field!r} must be an int or null")
    if not (0 <= raw <= MAX_PROTOCOL_INT):
        raise ValueError(f"Field {field!r} out of valid range [0, {MAX_PROTOCOL_INT}]")
    return raw


def _require_bool(raw: object, field: str) -> bool:
    """Validate that ``raw`` is strictly a ``bool`` (not ``0`` or ``1``)."""
    if type(raw) is not bool:
        raise ValueError(f"Field {field!r} must be a bool")
    return raw


def encode_rpc(sender: NodeId, message: RpcMessage) -> bytes:
    """Serialize ``(sender, message)`` to compact UTF-8 JSON bytes for wire transmission."""
    body: dict[str, Any]
    match message:
        case RequestVoteRequest():
            body = {
                "type": "rv_req",
                "term": message.term,
                "candidate_id": message.candidate_id,
                "last_log_index": message.last_log_index,
                "last_log_term": message.last_log_term,
                "pre_vote": message.pre_vote,
            }
        case RequestVoteResponse():
            body = {
                "type": "rv_resp",
                "term": message.term,
                "vote_granted": message.vote_granted,
                "pre_vote": message.pre_vote,
            }
        case AppendEntriesRequest():
            body = {
                "type": "ae_req",
                "term": message.term,
                "leader_id": message.leader_id,
                "prev_log_index": message.prev_log_index,
                "prev_log_term": message.prev_log_term,
                "entries": [encode_log_entry_dict(e) for e in message.entries],
                "leader_commit": message.leader_commit,
                "heartbeat_ctx": message.heartbeat_ctx,
            }
        case AppendEntriesResponse():
            body = {
                "type": "ae_resp",
                "term": message.term,
                "success": message.success,
                "match_index": message.match_index,
                "conflict_term": message.conflict_term,
                "conflict_index": message.conflict_index,
                "heartbeat_ctx": message.heartbeat_ctx,
            }
        case InstallSnapshotRequest():
            body = {
                "type": "is_req",
                "term": message.term,
                "leader_id": message.leader_id,
                "last_included_index": message.last_included_index,
                "last_included_term": message.last_included_term,
                "offset": message.offset,
                "data": base64.b64encode(message.data).decode("ascii"),
                "done": message.done,
                "voters": list(message.voters),
            }
        case InstallSnapshotResponse():
            body = {
                "type": "is_resp",
                "term": message.term,
                "last_included_index": message.last_included_index,
                "next_offset": message.next_offset,
            }
        case _:
            raise TypeError(f"Unsupported RPC message type: {type(message).__name__}")
    envelope = {"sender": sender, "msg": body}
    return json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_rpc(data: bytes) -> tuple[NodeId, RpcMessage]:
    """Deserialize and strictly validate UTF-8 JSON wire bytes into ``(sender, RpcMessage)``.

    Raises ``ValueError`` if the payload is not valid UTF-8 JSON, is missing required fields,
    has unexpected types or out-of-range integers, or uses an unknown ``type`` tag.
    """
    try:
        envelope = json.loads(data.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid RPC JSON payload") from exc
    if not isinstance(envelope, dict):
        raise ValueError("RPC envelope must be an object")

    sender = _require_str(envelope.get("sender"), "sender", allow_empty=False)
    body = envelope.get("msg")
    if not isinstance(body, dict):
        raise ValueError("RPC msg must be an object")

    msg_type = body.get("type")
    if msg_type == "rv_req":
        return sender, RequestVoteRequest(
            term=_require_int(body.get("term"), "term"),
            candidate_id=_require_str(body.get("candidate_id"), "candidate_id", allow_empty=False),
            last_log_index=_require_int(body.get("last_log_index"), "last_log_index"),
            last_log_term=_require_int(body.get("last_log_term"), "last_log_term"),
            pre_vote=_require_bool(body.get("pre_vote"), "pre_vote"),
        )
    if msg_type == "rv_resp":
        return sender, RequestVoteResponse(
            term=_require_int(body.get("term"), "term"),
            vote_granted=_require_bool(body.get("vote_granted"), "vote_granted"),
            pre_vote=_require_bool(body.get("pre_vote"), "pre_vote"),
        )
    if msg_type == "ae_req":
        raw_entries = body.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("Field 'entries' must be a list")
        entries = [decode_log_entry_dict(raw_entry) for raw_entry in raw_entries]
        return sender, AppendEntriesRequest(
            term=_require_int(body.get("term"), "term"),
            leader_id=_require_str(body.get("leader_id"), "leader_id", allow_empty=False),
            prev_log_index=_require_int(body.get("prev_log_index"), "prev_log_index"),
            prev_log_term=_require_int(body.get("prev_log_term"), "prev_log_term"),
            entries=tuple(entries),
            leader_commit=_require_int(body.get("leader_commit"), "leader_commit"),
            heartbeat_ctx=_require_int(body.get("heartbeat_ctx", 0), "heartbeat_ctx"),
        )
    if msg_type == "ae_resp":
        return sender, AppendEntriesResponse(
            term=_require_int(body.get("term"), "term"),
            success=_require_bool(body.get("success"), "success"),
            match_index=_require_int(body.get("match_index"), "match_index"),
            conflict_term=_require_opt_int(body.get("conflict_term"), "conflict_term"),
            conflict_index=_require_opt_int(body.get("conflict_index"), "conflict_index"),
            heartbeat_ctx=_require_int(body.get("heartbeat_ctx", 0), "heartbeat_ctx"),
        )
    if msg_type == "is_req":
        raw_data = body.get("data")
        if not isinstance(raw_data, str):
            raise ValueError("Field 'data' must be base64 str")
        try:
            snap_bytes = base64.b64decode(raw_data.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
            raise ValueError("Field 'data' is not valid base64") from exc
        raw_voters = body.get("voters", [])
        if not isinstance(raw_voters, list) or not all(
            isinstance(v, str) and v for v in raw_voters
        ):
            raise ValueError("Field 'voters' must be a list of non-empty str")
        if len(set(raw_voters)) != len(raw_voters):
            raise ValueError("Field 'voters' must not contain duplicates")
        return sender, InstallSnapshotRequest(
            term=_require_int(body.get("term"), "term"),
            leader_id=_require_str(body.get("leader_id"), "leader_id", allow_empty=False),
            last_included_index=_require_int(
                body.get("last_included_index"), "last_included_index"
            ),
            last_included_term=_require_int(body.get("last_included_term"), "last_included_term"),
            offset=_require_int(body.get("offset"), "offset"),
            data=snap_bytes,
            done=_require_bool(body.get("done"), "done"),
            voters=tuple(sorted(raw_voters)),
        )
    if msg_type == "is_resp":
        return sender, InstallSnapshotResponse(
            term=_require_int(body.get("term"), "term"),
            last_included_index=_require_int(
                body.get("last_included_index"), "last_included_index"
            ),
            next_offset=_require_opt_int(body.get("next_offset"), "next_offset"),
        )
    raise ValueError(f"Unknown RPC message type: {msg_type!r}")
