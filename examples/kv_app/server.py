"""Server-side KVNode adapter binding a RaftNodeProtocol to a KVStateMachine.

``KVNode`` is the thin application-facing service running on each cluster node:
- Writes (``put``, ``delete``, ``cas``) encode a typed command into bytes,
  submit it to Raft for replication, and decode the state machine's reply.
- Reads (``get``) do NOT append a log entry; instead they use Raft's
  ``read_barrier()`` (ReadIndex) so reads stay strictly linearizable without
  paying the disk/replication cost of a write.
"""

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
from pyraft_asyncio.interfaces import RaftNodeProtocol
from pyraft_asyncio.types import NodeId, NodeStatus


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
        """Return read-only Raft node diagnostics (role, term, commit index, etc.)."""
        return self._raft.status()

    async def put(
        self,
        key: str,
        value: bytes,
        client_id: str,
        seq_num: int,
        timeout: float | None = None,
    ) -> PutResult:
        """Replicate and apply a PutCommand through Raft.

        Raises ``NotLeaderError`` if this node is not the leader, or
        ``LeadershipLostError`` / ``ProposalTimeoutError`` if leadership is
        ambiguous before the entry commits.
        """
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
        """Replicate and apply a DeleteCommand through Raft."""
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
        """Replicate and apply a Compare-And-Swap command through Raft."""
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
        """Perform a strictly linearizable read of ``key`` using Raft ReadIndex.

        Why can't we just call ``self._state_machine.get_local(key)`` directly?
        Even if this node *thinks* it is the leader, it might be isolated by a
        network partition while another leader has already committed newer
        writes. Serving local state in that window would return stale data and
        violate linearizability.

        Instead, ``read_barrier()`` executes Raft's ReadIndex protocol:
        1. Records the current commit index (``barrier_index``).
        2. Exchanges a round of heartbeats with a majority of peers to prove
           this node is still the valid leader.
        3. Waits until the local state machine has applied at least up to
           ``barrier_index``.

        Once ``read_barrier()`` returns, we defensively verify
        ``state_machine.last_applied >= barrier_index`` and read locally,
        guaranteeing we observe every write committed before the read began.
        """
        validate_key(key)
        barrier_index = await self._raft.read_barrier(timeout=timeout)
        if self._state_machine.last_applied < barrier_index:
            raise RuntimeError(
                f"Read barrier violated: last_applied ({self._state_machine.last_applied}) "
                f"< barrier_index ({barrier_index})"
            )
        return self._state_machine.get_local(key)

    async def _submit_command(self, cmd: KVCommand, timeout: float | None) -> KVResult:
        """Encode ``cmd``, submit it to Raft, and decode the state machine's result."""
        apply_result = await self._raft.submit(encode_command(cmd), timeout=timeout)
        result = decode_result(apply_result.result)
        # The state machine encodes stale sequence numbers as a normal result
        # value so log replay never crashes; translate it to an exception here
        # at the server API boundary.
        if isinstance(result, StaleRequestResult):
            raise StaleSequenceError(
                client_id=result.client_id,
                seq_num=result.seq_num,
                last_applied_seq=result.last_applied_seq,
            )
        return result
