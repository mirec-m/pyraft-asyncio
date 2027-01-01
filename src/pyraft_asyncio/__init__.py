"""Standard-compliant Python 3.12+ asyncio Raft consensus library.

Quick Start Map:
  Most applications only need three things: implement ``StateMachine``, pick a ``Storage``
  (``FileWalStorage`` or ``SegmentedWalStorage``) and a ``Transport`` (``AsyncioTcpTransport``
  or ``AsyncioUdpTransport``), and wire them into ``RaftNode``.

Public API Overview:
  - **High-Level Asyncio Runtime**: ``RaftNode``, ``RaftConfig``, ``StateMachine``,
    ``Storage``, ``Transport``, ``RaftNodeProtocol``, ``ApplyResult``, ``NodeStatus``,
    ``Role``, ``Snapshot``, ``HardState``, ``LogEntry``, ``EntryKind``, ``PersistedState``,
    ``ConfigRejectReason``.
  - **Built-In Storage & Transports**: ``FileWalStorage``, ``SegmentedWalStorage``,
    ``InMemoryStorage``, ``AsyncioTcpTransport``, ``AsyncioUdpTransport``.
  - **Exceptions**: ``RaftError``, ``NotLeaderError``, ``LeadershipLostError``,
    ``ProposalTimeoutError``, ``NodeStoppedError``, ``ConfigChangeError``,
    ``WalCorruptionError``, ``StorageClosedError``.
  - **Advanced Sans-I/O Core**: ``RaftCore`` (pure state machine with no I/O), ``RaftEvent``,
    ``RaftEffect``, all ``*Event`` / ``*Effect`` / ``*Request`` / ``*Response`` dataclasses,
    ``encode_voters``, and ``decode_voters``.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from pyraft_asyncio.core import (
    ApplyEntriesEffect,
    CancelElectionTimerEffect,
    CancelHeartbeatTimerEffect,
    ClientProposalBatchEvent,
    ClientProposalEvent,
    ConfigChangeCommittedEffect,
    ConfigChangeEvent,
    ConfigRejectReason,
    ElectionTimeoutEvent,
    HeartbeatTimeoutEvent,
    InstallSnapshotEffect,
    PersistEffect,
    ProposalCommittedEffect,
    RaftConfig,
    RaftCore,
    RaftEffect,
    RaftEvent,
    ReadBarrierEvent,
    ReadBarrierReadyEffect,
    RejectConfigChangeEffect,
    RejectProposalEffect,
    RejectReadBarrierEffect,
    ResetElectionTimerEffect,
    ResetHeartbeatTimerEffect,
    RpcReceivedEvent,
    SendRpcEffect,
    StartEvent,
    TakeSnapshotEvent,
    decode_voters,
    encode_voters,
)
from pyraft_asyncio.interfaces import RaftNodeProtocol, StateMachine, Storage, Transport
from pyraft_asyncio.node import RaftNode
from pyraft_asyncio.storage import (
    FileWalStorage,
    InMemoryStorage,
    SegmentedWalStorage,
    WalCorruptionError,
)
from pyraft_asyncio.transport import AsyncioTcpTransport, AsyncioUdpTransport
from pyraft_asyncio.types import (
    AppendEntriesRequest,
    AppendEntriesResponse,
    ApplyResult,
    ConfigChangeError,
    EntryKind,
    HardState,
    InstallSnapshotRequest,
    InstallSnapshotResponse,
    LeadershipLostError,
    LogEntry,
    LogIndex,
    NodeId,
    NodeStatus,
    NodeStoppedError,
    NotLeaderError,
    PersistedState,
    ProposalTimeoutError,
    RaftError,
    RequestVoteRequest,
    RequestVoteResponse,
    Role,
    RpcMessage,
    Snapshot,
    StorageClosedError,
    Term,
)

try:
    __version__ = _pkg_version("pyraft-asyncio")
except PackageNotFoundError:  # pragma: no cover - source checkout without installed dist-info
    __version__ = "0.3.0"

__all__ = [
    "AppendEntriesRequest",
    "AppendEntriesResponse",
    "ApplyEntriesEffect",
    "ApplyResult",
    "AsyncioTcpTransport",
    "AsyncioUdpTransport",
    "CancelElectionTimerEffect",
    "CancelHeartbeatTimerEffect",
    "ClientProposalBatchEvent",
    "ClientProposalEvent",
    "ConfigChangeCommittedEffect",
    "ConfigChangeError",
    "ConfigChangeEvent",
    "ConfigRejectReason",
    "ElectionTimeoutEvent",
    "EntryKind",
    "FileWalStorage",
    "HardState",
    "HeartbeatTimeoutEvent",
    "InMemoryStorage",
    "InstallSnapshotEffect",
    "InstallSnapshotRequest",
    "InstallSnapshotResponse",
    "LeadershipLostError",
    "LogEntry",
    "LogIndex",
    "NodeId",
    "NodeStatus",
    "NodeStoppedError",
    "NotLeaderError",
    "PersistEffect",
    "PersistedState",
    "ProposalCommittedEffect",
    "ProposalTimeoutError",
    "RaftConfig",
    "RaftCore",
    "RaftEffect",
    "RaftError",
    "RaftEvent",
    "RaftNode",
    "RaftNodeProtocol",
    "ReadBarrierEvent",
    "ReadBarrierReadyEffect",
    "RejectConfigChangeEffect",
    "RejectProposalEffect",
    "RejectReadBarrierEffect",
    "RequestVoteRequest",
    "RequestVoteResponse",
    "ResetElectionTimerEffect",
    "ResetHeartbeatTimerEffect",
    "Role",
    "RpcMessage",
    "RpcReceivedEvent",
    "SegmentedWalStorage",
    "SendRpcEffect",
    "Snapshot",
    "StartEvent",
    "StateMachine",
    "Storage",
    "StorageClosedError",
    "TakeSnapshotEvent",
    "Term",
    "Transport",
    "WalCorruptionError",
    "__version__",
    "decode_voters",
    "encode_voters",
]
