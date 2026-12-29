"""Real multi-process integration tests spawning standalone kv_server.py OS processes.

Why test across real OS processes?
----------------------------------
In-process asyncio tests share one Python interpreter and event loop. Spawning
separate `kv_server.py` OS processes exercises the full production deployment
boundary: real HTTP client APIs, HTTP 421 follower-to-leader redirects, real
inter-process TCP Raft RPCs, `SIGKILL` (`kill -9`) crash recovery from on-disk
segmented WAL/snapshots, and dynamic cluster membership (`--join` + peer address
propagation across independent processes).
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from kv_cli import RemoteKVClient, RemoteShell
from kv_http import http_json_request

_SERVER_SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "kv_server.py"


def _free_ports(count: int) -> list[int]:
    """Reserve ``count`` distinct ephemeral localhost ports at once.

    All sockets are kept open until every port is allocated so the OS cannot
    hand back the same port twice before we release them for the child servers.
    """
    sockets: list[socket.socket] = []
    try:
        ports: list[int] = []
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            sockets.append(s)
            ports.append(int(s.getsockname()[1]))
        return ports
    finally:
        for s in sockets:
            s.close()


def _spawn_server(
    node_id: str,
    cluster_file: Path,
    data_dir: Path,
    *,
    join: bool = False,
    raft_addr: str | None = None,
    client_addr: str | None = None,
) -> subprocess.Popen[bytes]:
    """Launch a standalone `examples/kv_server.py` OS process for one cluster node."""
    cmd = [
        sys.executable,
        str(_SERVER_SCRIPT),
        "--id",
        node_id,
        "--cluster",
        str(cluster_file),
        "--data-dir",
        str(data_dir),
        "--no-fsync",
        "--quiet",
    ]
    if join:
        cmd.append("--join")
    if raft_addr is not None:
        cmd.extend(["--raft-addr", raft_addr])
    if client_addr is not None:
        cmd.extend(["--client-addr", client_addr])
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    """Gracefully terminate a child server process, falling back to SIGKILL on timeout."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


async def _wait_for_leader(
    client: RemoteKVClient,
    *,
    exclude: str | None = None,
    require_all_up: bool = False,
    timeout: float = 8.0,
) -> str:
    """Poll HTTP `/status` across processes until a leader is elected (optionally agreed by all)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        statuses = await client.cluster_status()
        if require_all_up and any(st is None for st in statuses.values()):
            await asyncio.sleep(0.05)
            continue
        leader_id: str | None = None
        for nid, st in statuses.items():
            if st is not None and st.get("role") == "leader" and nid != exclude:
                leader_id = nid
                break
        if leader_id is not None and (
            not require_all_up
            or all(st is not None and st.get("leader_id") == leader_id for st in statuses.values())
        ):
            return leader_id
        await asyncio.sleep(0.05)
    raise AssertionError("Cluster failed to elect a leader across OS processes")


async def test_multiprocess_cluster_failover_restart_and_dynamic_join(tmp_path: Path) -> None:
    """Spawn 3 real OS processes, test KV + redirect + kill -9 failover + restart + join n4.

    End-to-end verification across separate OS processes:
    1. Start 3 processes (`n1`, `n2`, `n3`) sharing a generated `cluster.json`.
    2. Confirm direct PUT to a follower returns HTTP 421 with `leader_client_addr`.
    3. Run `put`/`get`/`cas`/`snapshot` via `RemoteShell` (transparent redirects).
    4. Hard-kill (`SIGKILL`) the leader process and confirm the remaining 2 elect
       a new leader and preserve committed data.
    5. Restart the killed process from its persisted `data_dir` and verify it
       catches up on writes committed while it was dead.
    6. Start a 4th process (`n4 --join`), dynamically `add-node n4`, verify it
       catches up, confirm other followers learned `n4`'s address via peer
       propagation, and finally `remove-node n4`.
    """
    p = _free_ports(8)
    ports = {
        "n1": (p[0], p[1]),
        "n2": (p[2], p[3]),
        "n3": (p[4], p[5]),
    }
    n4_raft_port, n4_client_port = p[6], p[7]
    cluster_cfg = {
        "transport": "tcp",
        "storage": "segmented",
        "heartbeat_ms": 40,
        "election_min_ms": 150,
        "election_max_ms": 300,
        "nodes": {
            nid: {
                "raft_addr": f"127.0.0.1:{r_port}",
                "client_addr": f"127.0.0.1:{c_port}",
            }
            for nid, (r_port, c_port) in ports.items()
        },
    }
    cluster_file = tmp_path / "cluster.json"
    cluster_file.write_text(json.dumps(cluster_cfg), encoding="utf-8")

    procs: dict[str, subprocess.Popen[bytes]] = {}
    try:
        for nid in ("n1", "n2", "n3"):
            procs[nid] = _spawn_server(nid, cluster_file, tmp_path / f"data-{nid}")

        client = RemoteKVClient(
            {nid: ("127.0.0.1", c_port) for nid, (_, c_port) in ports.items()},
            max_retries=20,
            retry_delay=0.05,
        )
        shell = RemoteShell(client)

        leader1 = await _wait_for_leader(client, require_all_up=True)
        follower1 = next(nid for nid in ("n1", "n2", "n3") if nid != leader1)

        # Direct write to a follower returns HTTP 421 redirect with leader_client_addr.
        f_code, f_body = await http_json_request(
            ("127.0.0.1", ports[follower1][1]),
            "PUT",
            "/kv/probe",
            {"value": "redirect-me"},
        )
        assert f_code == 421
        assert f_body["leader_id"] == leader1
        assert f_body["leader_client_addr"] == f"127.0.0.1:{ports[leader1][1]}"

        # RemoteShell automatically follows redirects and executes put/get/cas/snapshot.
        assert "OK: greeting = 'hello processes' (version 1)" in await shell.execute_line(
            'put greeting "hello processes"'
        )
        assert "greeting = 'hello processes' (version 1)" in await shell.execute_line(
            "get greeting"
        )
        assert "SWAPPED: greeting = 'updated' (version 2)" in await shell.execute_line(
            'cas greeting 1 "updated"'
        )
        snap_out = await shell.execute_line(f"snapshot {leader1}")
        assert "compacted up to index=" in snap_out

        # Hard-kill the leader OS process -> remaining 2 processes elect a new leader!
        procs[leader1].kill()
        procs[leader1].wait(timeout=3.0)

        leader2 = await _wait_for_leader(client, exclude=leader1)
        assert leader2 != leader1
        assert "greeting = 'updated' (version 2)" in await shell.execute_line("get greeting")
        assert "OK: after_kill = 'survived' (version 3)" in await shell.execute_line(
            "put after_kill survived"
        )

        # Restart the killed OS process from its saved data_dir -> catches up automatically.
        procs[leader1] = _spawn_server(leader1, cluster_file, tmp_path / f"data-{leader1}")
        for _ in range(60):
            keys_out = await shell.execute_line(f"keys {leader1}")
            if "after_kill = 'survived'" in keys_out:
                break
            await asyncio.sleep(0.05)
        assert "after_kill = 'survived'" in await shell.execute_line(f"keys {leader1}")

        # Spawn a brand-new 4th OS process (n4 --join) and dynamically add + propagate it!
        n4_raft_addr = f"127.0.0.1:{n4_raft_port}"
        n4_client_addr = f"127.0.0.1:{n4_client_port}"
        procs["n4"] = _spawn_server(
            "n4",
            cluster_file,
            tmp_path / "data-n4",
            join=True,
            raft_addr=n4_raft_addr,
            client_addr=n4_client_addr,
        )
        # Wait until n4's HTTP endpoint is listening.
        for _ in range(60):
            try:
                code, _ = await http_json_request(("127.0.0.1", n4_client_port), "GET", "/status")
                if code == 200:
                    break
            except OSError:
                await asyncio.sleep(0.05)

        add_out = await shell.execute_line(f"add-node n4 {n4_raft_addr} {n4_client_addr}")
        assert "Added n4" in add_out and "n4" in add_out

        # Wait until n4 receives the replicated state (via snapshot or AppendEntries).
        for _ in range(80):
            n4_keys = await shell.execute_line("keys n4")
            if "after_kill = 'survived'" in n4_keys:
                break
            await asyncio.sleep(0.05)
        assert "after_kill = 'survived'" in await shell.execute_line("keys n4")

        # Verify another follower also learned n4's address via peer propagation!
        other = next(nid for nid in ("n1", "n2", "n3") if nid != leader2)
        o_code, o_st = await http_json_request(("127.0.0.1", ports[other][1]), "GET", "/status")
        assert o_code == 200
        assert "n4" in o_st["peers"]

        # Remove n4 cleanly.
        rm_out = await shell.execute_line("remove-node n4")
        assert "Removed n4" in rm_out and "n4" not in rm_out.split("Active voters:")[-1]
    finally:
        for proc in procs.values():
            _stop_proc(proc)
