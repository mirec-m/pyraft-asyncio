"""Shared fixtures for KV application tests (parameterized for future real Raft backend).

Provides a ready-to-use 3-node KV cluster (`n1`, `n2`, `n3`) backed by
`FakeRaftCluster` with `n1` pre-elected as leader. Parameterizing the fixture
keeps the KV integration test suite decoupled from any specific Raft backend.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

import pytest

from kv_app import KVNode, KVStateMachine
from pyraft_asyncio.types import NodeId
from tests.harness.fake_raft import FakeRaftCluster


@dataclass
class KVClusterFixture:
    """Bundle of a fake Raft cluster, its KVNode wrappers, and underlying state machines."""

    backend: str
    cluster: FakeRaftCluster
    kv_nodes: dict[NodeId, KVNode]
    state_machines: dict[NodeId, KVStateMachine]


@pytest.fixture(params=["fake"])
async def kv_cluster(request: pytest.FixtureRequest) -> AsyncIterator[KVClusterFixture]:
    """Spin up a 3-node in-memory KV cluster with n1 as leader, then cleanly stop it."""
    backend: str = request.param
    assert backend == "fake"
    node_ids = ("n1", "n2", "n3")
    state_machines = {node_id: KVStateMachine() for node_id in node_ids}
    cluster = FakeRaftCluster(state_machines)
    await cluster.start_all()
    cluster.elect_leader("n1")
    kv_nodes = {
        node_id: KVNode(node_id=node_id, raft=cluster.nodes[node_id], state_machine=sm)
        for node_id, sm in state_machines.items()
    }
    try:
        yield KVClusterFixture(
            backend=backend,
            cluster=cluster,
            kv_nodes=kv_nodes,
            state_machines=state_machines,
        )
    finally:
        await cluster.stop_all()
