"""Async KVClient with leader routing, single-in-flight session lock, and retries.

In a Raft cluster, only the current leader accepts writes and linearizable
reads, and leadership can move to another node at any time. ``KVClient`` hides
that complexity behind three key mechanisms:

1. **Leader caching & redirection**: Remembers the last node that acted as
   leader (``_leader_hint``). If a request hits a follower or deposed leader,
   the error's ``leader_id`` hint immediately redirects the next attempt, or
   the client round-robins across nodes while an election is underway.
2. **Per-client mutation serialization (``_mutation_lock``)**: The state machine
   only caches the response for each client's single highest ``seq_num``.
   Allowing only one write in flight per ``KVClient`` guarantees sequence
   numbers are committed in order and an older retry can never arrive after a
   newer sequence number (which would cause ``StaleSequenceError``).
3. **Idempotent retries with the same ``seq_num``**: When a write fails with an
   ambiguous error like ``LeadershipLostError`` or ``ProposalTimeoutError``,
   the write may already have committed on the cluster. Reusing the exact same
   ``(client_id, seq_num)`` on every retry lets ``KVStateMachine`` deduplicate
   it and return the original result without applying the write twice.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import TypeVar

from kv_app.commands import (
    CasResult,
    DeleteResult,
    PutResult,
    VersionedValue,
    validate_expected_version,
    validate_key,
    validate_value,
)
from kv_app.errors import ClusterUnavailableError
from kv_app.server import KVNode
from pyraft_asyncio.types import (
    LeadershipLostError,
    NodeId,
    NodeStoppedError,
    NotLeaderError,
    ProposalTimeoutError,
)

T = TypeVar("T")


class KVClient:
    """Client session speaking to a cluster of KVNodes with at-most-once mutations.

    Each ``KVClient`` instance represents one Raft client session with a unique
    ``client_id``. If your application wants concurrent writes in flight at the
    same time, create multiple ``KVClient`` instances (one per worker/session).
    """

    def __init__(
        self,
        nodes: Mapping[NodeId, KVNode],
        client_id: str | None = None,
        max_retries: int = 5,
        retry_delay: float = 0.005,
        request_timeout: float = 1.0,
    ) -> None:
        if not nodes:
            raise ValueError("nodes must be non-empty")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if retry_delay < 0:
            raise ValueError("retry_delay must be >= 0")
        if request_timeout <= 0:
            raise ValueError("request_timeout must be > 0")

        self._nodes = dict(nodes)
        self._node_ids = list(nodes.keys())
        # Auto-generate a globally unique client_id unless the caller supplies
        # a stable one (e.g., for testing or explicit session resumption).
        self.client_id = client_id if client_id is not None else str(uuid.uuid4())
        if not self.client_id:
            raise ValueError("client_id must be non-empty")
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._request_timeout = request_timeout
        # Cached ID of the node we believe is currently leader (None if unknown).
        self._leader_hint: NodeId | None = None
        # Round-robin cursor used to probe nodes when _leader_hint is unknown.
        self._next_idx: int = 0
        # Monotonically increasing per-client sequence number for mutations.
        self._seq_num: int = 0
        # Serializes mutations from this client so only one seq_num is in flight
        # at a time, matching KVStateMachine's single-entry session cache.
        self._mutation_lock = asyncio.Lock()

    async def put(self, key: str, value: bytes) -> PutResult:
        """Set ``key`` to ``value`` with automatic leader routing and safe retries."""
        # Validate inputs up front so invalid arguments fail immediately without
        # waiting on _mutation_lock or consuming a sequence number.
        validate_key(key)
        validate_value(value)
        async with self._mutation_lock:
            # Allocate seq_num once; every retry inside _execute_with_retry
            # reuses this exact seq_num so the state machine can deduplicate.
            seq_num = self._allocate_seq()
            return await self._execute_with_retry(
                lambda node: node.put(
                    key=key,
                    value=value,
                    client_id=self.client_id,
                    seq_num=seq_num,
                    timeout=self._request_timeout,
                )
            )

    async def delete(self, key: str) -> DeleteResult:
        """Delete ``key`` if present, with automatic leader routing and safe retries."""
        validate_key(key)
        async with self._mutation_lock:
            seq_num = self._allocate_seq()
            return await self._execute_with_retry(
                lambda node: node.delete(
                    key=key,
                    client_id=self.client_id,
                    seq_num=seq_num,
                    timeout=self._request_timeout,
                )
            )

    async def cas(
        self,
        key: str,
        expected_version: int | None,
        new_value: bytes,
    ) -> CasResult:
        """Conditionally update ``key`` iff its version matches ``expected_version``."""
        validate_key(key)
        validate_expected_version(expected_version)
        validate_value(new_value)
        async with self._mutation_lock:
            seq_num = self._allocate_seq()
            return await self._execute_with_retry(
                lambda node: node.cas(
                    key=key,
                    expected_version=expected_version,
                    new_value=new_value,
                    client_id=self.client_id,
                    seq_num=seq_num,
                    timeout=self._request_timeout,
                )
            )

    async def get(self, key: str) -> VersionedValue | None:
        """Perform a linearizable read of ``key``.

        Reads do not mutate state or consume a ``seq_num``, so they intentionally
        bypass ``_mutation_lock`` and can run concurrently with other reads or
        writes on the same ``KVClient``.
        """
        validate_key(key)
        return await self._execute_with_retry(
            lambda node: node.get(key=key, timeout=self._request_timeout)
        )

    def _allocate_seq(self) -> int:
        """Increment and return the next strictly positive sequence number."""
        self._seq_num += 1
        return self._seq_num

    def _pick_node(self) -> NodeId:
        """Choose the cached leader if known, otherwise probe nodes round-robin."""
        if self._leader_hint is not None and self._leader_hint in self._nodes:
            return self._leader_hint
        node_id = self._node_ids[self._next_idx % len(self._node_ids)]
        self._next_idx += 1
        return node_id

    def _advance_past(self, failed_node_id: NodeId) -> None:
        """Clear a stale leader hint and advance round-robin past ``failed_node_id``."""
        if self._leader_hint == failed_node_id:
            self._leader_hint = None
        if self._node_ids[self._next_idx % len(self._node_ids)] == failed_node_id:
            self._next_idx += 1

    async def _execute_with_retry(self, op: Callable[[KVNode], Awaitable[T]]) -> T:
        """Run ``op`` against the cluster, following leader redirects and retrying transient errors.

        Non-retryable application errors (like ``StaleSequenceError``,
        ``CodecError``, or validation errors) propagate immediately rather than
        being swallowed by the retry loop.
        """
        last_error: Exception | None = None
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            node_id = self._pick_node()
            node = self._nodes[node_id]
            try:
                result = await op(node)
                # Success confirms this node is currently the leader.
                self._leader_hint = node_id
                return result
            except NotLeaderError as exc:
                # Hit a follower/candidate. Follow its leader hint if it knows
                # who the current leader is; otherwise try the next peer.
                last_error = exc
                if exc.leader_id is not None and exc.leader_id in self._nodes:
                    self._leader_hint = exc.leader_id
                else:
                    self._advance_past(node_id)
            except (LeadershipLostError, ProposalTimeoutError, NodeStoppedError) as exc:
                # Ambiguous or transient failure (election, timeout, or stopped
                # node). Safe to retry because mutations keep the same seq_num.
                last_error = exc
                if isinstance(exc, LeadershipLostError) and (
                    exc.leader_id is not None and exc.leader_id in self._nodes
                ):
                    self._leader_hint = exc.leader_id
                else:
                    self._advance_past(node_id)

            if attempt < attempts - 1 and self._retry_delay > 0:
                await asyncio.sleep(self._retry_delay)

        raise ClusterUnavailableError(
            f"KV cluster unavailable after {attempts} attempts; last error: {last_error}"
        ) from last_error
