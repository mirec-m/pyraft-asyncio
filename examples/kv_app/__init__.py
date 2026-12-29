"""Linearizable replicated key-value store sample application.

This package is a complete reference example showing how to build a real,
linearizable distributed application on top of ``pyraft-asyncio``.

Architecture at a glance (bottom to top):
1. ``errors``: Typed application exceptions (validation, codec, timeout,
   cluster unavailability, and stale client sequence numbers).
2. ``commands``: Validated command/result dataclasses and a strict,
   deterministic JSON/base64 wire codec. Raft only replicates opaque ``bytes``,
   so the application defines how operations are serialized into log entries.
3. ``state_machine``: ``KVStateMachine``, a deterministic in-memory store that
   executes committed Raft log entries, tracks monotonic versions for
   Compare-And-Swap (CAS), deduplicates retried writes via client sessions, and
   serializes all of that state in snapshots.
4. ``server``: ``KVNode``, the server-side adapter that submits encoded writes
   through ``RaftNodeProtocol`` and guards reads with ``read_barrier()`` so
   every ``get()`` is strictly linearizable.
5. ``client``: ``KVClient``, an async client with leader-hint routing,
   per-client mutation serialization, and safe automatic retries using a stable
   ``(client_id, seq_num)`` pair.
"""

from kv_app.client import KVClient
from kv_app.commands import (
    MAX_KEY_BYTES,
    MAX_VALUE_BYTES,
    CasCommand,
    CasResult,
    DeleteCommand,
    DeleteResult,
    KVCommand,
    KVResult,
    PutCommand,
    PutResult,
    StaleRequestResult,
    VersionedValue,
    decode_command,
    decode_result,
    encode_command,
    encode_result,
)
from kv_app.errors import (
    ClusterUnavailableError,
    CodecError,
    InvalidKeyError,
    InvalidValueError,
    KVError,
    KVTimeoutError,
    StaleSequenceError,
)
from kv_app.server import KVNode
from kv_app.state_machine import KVStateMachine

__all__ = [
    "MAX_KEY_BYTES",
    "MAX_VALUE_BYTES",
    "CasCommand",
    "CasResult",
    "ClusterUnavailableError",
    "CodecError",
    "DeleteCommand",
    "DeleteResult",
    "InvalidKeyError",
    "InvalidValueError",
    "KVClient",
    "KVCommand",
    "KVError",
    "KVNode",
    "KVResult",
    "KVStateMachine",
    "KVTimeoutError",
    "PutCommand",
    "PutResult",
    "StaleRequestResult",
    "StaleSequenceError",
    "VersionedValue",
    "decode_command",
    "decode_result",
    "encode_command",
    "encode_result",
]
