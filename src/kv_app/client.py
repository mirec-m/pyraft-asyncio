"""Async KVClient with leader routing, single-in-flight session lock, and retries."""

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
from raft.types import (
    LeadershipLostError,
    NodeId,
    NodeStoppedError,
    NotLeaderError,
    ProposalTimeoutError,
)

T = TypeVar("T")


class KVClient:
    """Client session speaking to a cluster of KVNodes with at-most-once mutations."""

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
        self.client_id = client_id if client_id is not None else str(uuid.uuid4())
        if not self.client_id:
            raise ValueError("client_id must be non-empty")
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._request_timeout = request_timeout
        self._leader_hint: NodeId | None = None
        self._next_idx: int = 0
        self._seq_num: int = 0
        self._mutation_lock = asyncio.Lock()

    async def put(self, key: str, value: bytes) -> PutResult:
        validate_key(key)
        validate_value(value)
        async with self._mutation_lock:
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
        validate_key(key)
        return await self._execute_with_retry(
            lambda node: node.get(key=key, timeout=self._request_timeout)
        )

    def _allocate_seq(self) -> int:
        self._seq_num += 1
        return self._seq_num

    def _pick_node(self) -> NodeId:
        if self._leader_hint is not None and self._leader_hint in self._nodes:
            return self._leader_hint
        node_id = self._node_ids[self._next_idx % len(self._node_ids)]
        self._next_idx += 1
        return node_id

    def _advance_past(self, failed_node_id: NodeId) -> None:
        if self._leader_hint == failed_node_id:
            self._leader_hint = None
        if self._node_ids[self._next_idx % len(self._node_ids)] == failed_node_id:
            self._next_idx += 1

    async def _execute_with_retry(self, op: Callable[[KVNode], Awaitable[T]]) -> T:
        last_error: Exception | None = None
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            node_id = self._pick_node()
            node = self._nodes[node_id]
            try:
                result = await op(node)
                self._leader_hint = node_id
                return result
            except NotLeaderError as exc:
                last_error = exc
                if exc.leader_id is not None and exc.leader_id in self._nodes:
                    self._leader_hint = exc.leader_id
                else:
                    self._advance_past(node_id)
            except (LeadershipLostError, ProposalTimeoutError, NodeStoppedError) as exc:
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
