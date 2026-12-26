"""Stdlib JSON/base64 wire codec for Raft RPC messages."""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from raft.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    EntryKind,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LogEntry,
    NodeId,
    RequestVoteRequest,
    RequestVoteResponse,
    RpcMessage,
)


def _require_str(raw: Any, field: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Field {field!r} must be a str")
    return raw


def _require_int(raw: Any, field: str) -> int:
    if type(raw) is not int:
        raise ValueError(f"Field {field!r} must be an int")
    return raw


def _require_opt_int(raw: Any, field: str) -> int | None:
    if raw is None:
        return None
    if type(raw) is not int:
        raise ValueError(f"Field {field!r} must be an int or null")
    return raw


def _require_bool(raw: Any, field: str) -> bool:
    if type(raw) is not bool:
        raise ValueError(f"Field {field!r} must be a bool")
    return raw


def encode_rpc(sender: NodeId, message: RpcMessage) -> bytes:
    """Serialize `(sender, message)` to UTF-8 JSON bytes."""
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
                "entries": [
                    {
                        "index": e.index,
                        "term": e.term,
                        "kind": e.kind.value,
                        "command": base64.b64encode(e.command).decode("ascii"),
                    }
                    for e in message.entries
                ],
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
            }
    envelope = {"sender": sender, "msg": body}
    return json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_rpc(data: bytes) -> tuple[NodeId, RpcMessage]:
    """Deserialize UTF-8 JSON bytes into `(sender, RpcMessage)`."""
    try:
        envelope = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("Invalid RPC JSON payload") from exc
    if not isinstance(envelope, dict):
        raise ValueError("RPC envelope must be an object")

    sender = _require_str(envelope.get("sender"), "sender")
    body = envelope.get("msg")
    if not isinstance(body, dict):
        raise ValueError("RPC msg must be an object")

    msg_type = body.get("type")
    if msg_type == "rv_req":
        return sender, RequestVoteRequest(
            term=_require_int(body.get("term"), "term"),
            candidate_id=_require_str(body.get("candidate_id"), "candidate_id"),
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
        entries: list[LogEntry] = []
        for raw_entry in raw_entries:
            if not isinstance(raw_entry, dict):
                raise ValueError("Log entry must be an object")
            raw_cmd = raw_entry.get("command")
            if not isinstance(raw_cmd, str):
                raise ValueError("Log entry command must be base64 str")
            try:
                cmd = base64.b64decode(raw_cmd.encode("ascii"), validate=True)
            except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
                raise ValueError("Log entry command is not valid base64") from exc
            entries.append(
                LogEntry(
                    index=_require_int(raw_entry.get("index"), "index"),
                    term=_require_int(raw_entry.get("term"), "term"),
                    kind=EntryKind(_require_str(raw_entry.get("kind"), "kind")),
                    command=cmd,
                )
            )
        return sender, AppendEntriesRequest(
            term=_require_int(body.get("term"), "term"),
            leader_id=_require_str(body.get("leader_id"), "leader_id"),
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
        if not isinstance(raw_voters, list) or not all(isinstance(v, str) for v in raw_voters):
            raise ValueError("Field 'voters' must be a list of str")
        return sender, InstallSnapshotRequest(
            term=_require_int(body.get("term"), "term"),
            leader_id=_require_str(body.get("leader_id"), "leader_id"),
            last_included_index=_require_int(
                body.get("last_included_index"), "last_included_index"
            ),
            last_included_term=_require_int(body.get("last_included_term"), "last_included_term"),
            offset=_require_int(body.get("offset"), "offset"),
            data=snap_bytes,
            done=_require_bool(body.get("done"), "done"),
            voters=tuple(raw_voters),
        )
    if msg_type == "is_resp":
        return sender, InstallSnapshotResponse(
            term=_require_int(body.get("term"), "term"),
            last_included_index=_require_int(
                body.get("last_included_index"), "last_included_index"
            ),
        )
    raise ValueError(f"Unknown RPC message type: {msg_type!r}")
