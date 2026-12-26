"""Server-side KVNode adapter binding a RaftNodeProtocol to a KVStateMachine."""

from __future__ import annotations

from kv_app.commands import (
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
    decode_result,
    encode_command,
    validate_key,
)
from kv_app.errors import StaleSequenceError
from kv_app.state_machine import KVStateMachine
from raft.interfaces import RaftNodeProtocol
from raft.types import NodeId, NodeStatus


class KVNode:
    """Exposes linearizable KV operations backed by a Raft consensus node."""

    def __init__(
        self,
        node_id: NodeId,
        raft: RaftNodeProtocol,
        state_machine: KVStateMachine,
    ) -> None:
        self.node_id = node_id
        self._raft = raft
        self._state_machine = state_machine

    def status(self) -> NodeStatus:
        """Return read-only Raft node diagnostics."""
        return self._raft.status()

    async def put(
        self,
        key: str,
        value: bytes,
        client_id: str,
        seq_num: int,
        timeout: float | None = None,
    ) -> PutResult:
        cmd = PutCommand(key=key, value=value, client_id=client_id, seq_num=seq_num)
        result = await self._submit_command(cmd, timeout=timeout)
        if not isinstance(result, PutResult):
            raise TypeError(f"Expected PutResult, got {type(result).__name__}")
        return result

    async def delete(
        self,
        key: str,
        client_id: str,
        seq_num: int,
        timeout: float | None = None,
    ) -> DeleteResult:
        cmd = DeleteCommand(key=key, client_id=client_id, seq_num=seq_num)
        result = await self._submit_command(cmd, timeout=timeout)
        if not isinstance(result, DeleteResult):
            raise TypeError(f"Expected DeleteResult, got {type(result).__name__}")
        return result

    async def cas(
        self,
        key: str,
        expected_version: int | None,
        new_value: bytes,
        client_id: str,
        seq_num: int,
        timeout: float | None = None,
    ) -> CasResult:
        cmd = CasCommand(
            key=key,
            expected_version=expected_version,
            new_value=new_value,
            client_id=client_id,
            seq_num=seq_num,
        )
        result = await self._submit_command(cmd, timeout=timeout)
        if not isinstance(result, CasResult):
            raise TypeError(f"Expected CasResult, got {type(result).__name__}")
        return result

    async def get(self, key: str, timeout: float | None = None) -> VersionedValue | None:
        validate_key(key)
        barrier_index = await self._raft.read_barrier(timeout=timeout)
        if self._state_machine.last_applied < barrier_index:
            raise RuntimeError(
                f"Read barrier violated: last_applied ({self._state_machine.last_applied}) "
                f"< barrier_index ({barrier_index})"
            )
        return self._state_machine.get_local(key)

    async def _submit_command(self, cmd: KVCommand, timeout: float | None) -> KVResult:
        apply_result = await self._raft.submit(encode_command(cmd), timeout=timeout)
        result = decode_result(apply_result.result)
        if isinstance(result, StaleRequestResult):
            raise StaleSequenceError(
                client_id=result.client_id,
                seq_num=result.seq_num,
                last_applied_seq=result.last_applied_seq,
            )
        return result
