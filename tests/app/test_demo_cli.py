"""End-to-end tests for the interactive CLI demo (DemoCluster + DemoShell).

Exercises the single-process interactive CLI demo against a real asyncio Raft
cluster to make sure user-facing command parsing, formatted output, leader
failover, snapshotting, log catch-up, dynamic node add/remove, and error
messages all work smoothly together.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from demo_cli import DemoCluster, DemoShell
from pyraft_asyncio import RaftConfig


def _fast_config() -> RaftConfig:
    """Return aggressive Raft timers so elections and failover finish in milliseconds."""
    return RaftConfig(
        heartbeat_interval_ms=30,
        election_timeout_min_ms=100,
        election_timeout_max_ms=200,
    )


async def test_demo_cli_kv_failover_snapshot_and_membership(tmp_path: Path) -> None:
    """Walk through a full interactive demo session: CRUD, CAS, failover, snapshots, join/remove."""
    cluster = DemoCluster(num_nodes=3, data_dir=tmp_path / "demo", config=_fast_config())
    shell = DemoShell(cluster)
    await cluster.start()
    try:
        # Basic inspection & help.
        assert "Available commands:" in await shell.execute("help")
        status_out = await shell.execute("status")
        assert "n1" in status_out and "n2" in status_out and "n3" in status_out
        assert "leader" in status_out

        # KV operations: put, get, cas (miss + hit), delete, keys.
        put_out = await shell.execute('put greeting "hello raft"')
        assert "OK: greeting = 'hello raft' (version 1)" in put_out

        get_out = await shell.execute("get greeting")
        assert "greeting = 'hello raft' (version 1)" in get_out

        cas_miss = await shell.execute('cas greeting 99 "nope"')
        assert "CAS FAILED" in cas_miss

        cas_hit = await shell.execute('cas greeting 1 "hello world"')
        assert "SWAPPED: greeting = 'hello world' (version 2)" in cas_hit

        keys_out = await shell.execute("keys")
        assert "greeting = 'hello world' (v2)" in keys_out

        # Kill current leader and verify automatic failover + linearizable read.
        old_leader = cluster.find_leader_id()
        assert old_leader is not None
        kill_out = await shell.execute("kill-leader")
        assert f"Killed {old_leader}" in kill_out

        wait_out = await shell.execute("wait-leader 5")
        assert "Leader ready:" in wait_out
        new_leader = cluster.find_leader_id()
        assert new_leader is not None and new_leader != old_leader

        # Write while old_leader is down, then restart old_leader and verify catch-up.
        assert "OK: after_failover = 'yes'" in await shell.execute("put after_failover yes")
        assert "STOPPED" in await shell.execute("status")

        restart_out = await shell.execute(f"restart {old_leader}")
        assert f"Restarted {old_leader}" in restart_out

        # Snapshot all running nodes and verify compaction reports an index.
        snap_out = await shell.execute("snapshot")
        assert "compacted up to index=" in snap_out

        # Wait briefly for restarted node to replicate/catch up and check local keys.
        for _ in range(50):
            keys_old = await shell.execute(f"keys {old_leader}")
            if "after_failover = 'yes'" in keys_old:
                break
            await asyncio.sleep(0.05)
        assert "after_failover = 'yes'" in await shell.execute(f"keys {old_leader}")

        # Dynamic membership: add n4 and remove n4.
        add_out = await shell.execute("add-node n4")
        assert "Added n4" in add_out and "n4" in add_out

        rm_out = await shell.execute("remove-node n4")
        assert "Removed n4" in rm_out

        # Delete & quit.
        del_out = await shell.execute("delete greeting")
        assert "Deleted greeting" in del_out
        assert "(not found)" in await shell.execute("get greeting")

        assert not shell.should_exit
        assert "Shutting down" in await shell.execute("quit")
        assert shell.should_exit
    finally:
        await cluster.stop()


async def test_demo_shell_handles_invalid_commands_gracefully(tmp_path: Path) -> None:
    """Verify blank lines, malformed quotes, missing args, and bad node IDs return clean errors."""
    cluster = DemoCluster(num_nodes=1, data_dir=tmp_path / "single", config=_fast_config())
    shell = DemoShell(cluster)
    await cluster.start()
    try:
        assert await shell.execute("   ") == ""
        assert "Parse error:" in await shell.execute('put key "unterminated')
        assert "Usage: put" in await shell.execute("put only_one_arg")
        assert "Usage: cas" in await shell.execute("cas k 1")
        assert "Error: Unknown node" in await shell.execute("kill nope")
        assert "Unknown command" in await shell.execute("foobar")
    finally:
        await cluster.stop()
