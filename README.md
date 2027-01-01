# pyraft-asyncio

[![CI](https://github.com/mirec-m/pyraft-asyncio/actions/workflows/ci.yml/badge.svg)](https://github.com/mirec-m/pyraft-asyncio/actions/workflows/ci.yml)

A standard-compliant, zero-runtime-dependency **Python 3.12+ `asyncio` Raft** consensus library built with a **sans-I/O core**, atomic CRC32 single-file and segmented WAL storage, TCP and UDP transports, a deterministic Discrete-Event Simulator (DES), and a linearizable replicated Key-Value Store sample application.

> **About & Project Status (Experimental / Educational)**
> This repository was created as a hands-on exploration of the **Raft consensus protocol** and **AI-assisted software engineering** in Python 3.12+ `asyncio`. While it includes a thorough automated test suite (321 tests, deterministic chaos fuzzing, linearizability checking, strict `mypy`, and CI), it has **not** undergone an independent security or protocol audit and is **not intended for mission-critical production workloads** (the built-in TCP/UDP transports are also unencrypted).

## Installation

Install from PyPI (Python 3.12+, zero runtime dependencies):

```bash
pip install pyraft-asyncio
# or with uv:
uv add pyraft-asyncio
```

Or install the latest development version directly from GitHub:

```bash
pip install git+https://github.com/mirec-m/pyraft-asyncio.git
```

## Protocol Features

Closely follows Ongaro & Ousterhout's [*In Search of an Understandable Consensus Algorithm (Extended Version)*](https://raft.github.io/raft.pdf) and Diego Ongaro's PhD Dissertation (*Consensus: Bridging Theory and Practice*):

- **Core Consensus (Figure 2, §5, §8):** Leader election with randomized timeouts, §5.4.1 log up-to-dateness, single-vote-per-term durability, `AppendEntries` replication with **optimistic pipelining** (`pipeline=True`, bounded `max_inflight_msgs` window, Probe vs. Replicate recovery), bounded per-RPC entry/byte caps (`max_entries_per_rpc`, `max_bytes_per_rpc`), **opportunistic group-commit batching** (`max_batch_size`), leader `NOOP` entry on election, non-truncating matching-prefix preservation on reordered RPCs, fast conflict backtracking (`XLen`/`XTerm`/`XIndex`), and strict Figure 8 commit rules (§5.4.2).
- **Pre-Vote & Check-Quorum (Dissertation §9.6):** Prevents isolated/asymmetrically partitioned followers from inflating terms, ignores disruptive non-voter `RequestVote` RPCs during active leader leases (§4.2.3), and steps down isolated leaders automatically.
- **Zero-Log Linearizable Reads — ReadIndex (Dissertation §6.4):** Confirms quorum leadership via tagged `heartbeat_ctx` rounds without appending or `fsync`ing log entries (with optional log-based fallback via `use_read_index=False`).
- **Log Compaction & Snapshotting (§7 / Figure 13):** Offset-indexed log with sentinel `log[0]`, atomic on-disk WAL compaction (`snapshot.dat` + WAL rewrite or prefix-segment deletion via `os.replace` + `fsync`), leader- and follower-side chunked `InstallSnapshot` RPC (`snapshot_chunk_bytes`), automatic threshold compaction (`snapshot_threshold_entries`), and on-demand `compact_log()`.
- **Dynamic Membership Changes (Dissertation §4.1 + July 2015 Erratum):** Single-server `add_server` / `remove_server`, immediate activation on append with revert on truncation, `no_current_term_commit` erratum guard, `join=True` non-voting joining nodes, leader self-removal (§4.2.2), and voter persistence inside snapshots.

## Quick Start (Standalone `pyraft_asyncio` Library)

A complete, self-contained 3-node local cluster using only `pyraft_asyncio` (no repo examples needed).

To use `pyraft_asyncio` in your own application, you plug three components into each `RaftNode`:
1. **Your `StateMachine`** — your in-memory application logic (here, a simple replicated counter). Every node runs its own copy; Raft guarantees every node receives the exact same committed commands in the exact same order.
2. **A `Storage` backend** — saves each node's Raft state to disk so it survives crashes and restarts (current term, who it voted for, log entries, and snapshots). The example uses **`FileWalStorage`**, which writes every change to a checksummed, crash-safe **Write-Ahead Log (WAL)** file (`raft.wal`) + `snapshot.dat` inside a dedicated folder per node. *(Alternatives: `SegmentedWalStorage` for rolling multi-file logs in larger clusters, or `InMemoryStorage` for fast ephemeral tests.)*
3. **A `Transport`** — sends Raft RPC messages between nodes over the network (`AsyncioTcpTransport` or `AsyncioUdpTransport`).

```python
import asyncio
import json
import tempfile
from pathlib import Path

from pyraft_asyncio import (
    AsyncioTcpTransport,
    FileWalStorage,
    LeadershipLostError,
    LogIndex,
    NotLeaderError,
    RaftConfig,
    RaftNode,
)


class CounterStateMachine:
    """Your application logic plugged into Raft (must implement apply, snapshot, restore).

    Rules every StateMachine must follow:
      - Synchronous & fast: Raft calls these methods directly on the asyncio event loop.
      - Deterministic: given the same sequence of commands, every node must compute the
        exact same state and return value (no random numbers, current wall-clock time,
        or external network calls inside apply()).
    """

    def __init__(self) -> None:
        self.value = 0

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        """Run one committed command and return result bytes to the waiting submit() caller.

        - `command`: the exact raw bytes originally passed to `RaftNode.submit(command)`.
        - `index`: Raft log position of this command. Always strictly increasing, though
          numbers may skip ahead because Raft-internal NOOP/CONFIG entries are not sent here.
        - Return value: raw bytes delivered back to the client in `ApplyResult.result`.
        """
        delta = int(command.decode())
        self.value += delta
        return str(self.value).encode()

    def snapshot(self) -> bytes:
        """Serialize the entire in-memory app state to bytes for log compaction.

        Raft calls this when compacting old log entries (either automatically via
        `snapshot_threshold_entries` or manually via `compact_log()`).
        """
        return json.dumps({"value": self.value}).encode()

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        """Replace in-memory app state from snapshot bytes (on restart or follower catch-up).

        `last_included_index` is the highest Raft log index already reflected in `data`;
        Raft will only call `apply()` for log entries strictly *after* that index.
        """
        del last_included_index  # A real app can save this if it tracks its own last_applied.
        self.value = int(json.loads(data.decode())["value"])


async def main() -> None:
    # Step 1: Define the 3 nodes and shared Raft protocol settings.
    # `snapshot_threshold_entries=50` tells each node to automatically snapshot and shrink
    # its on-disk WAL after every 50 applied log entries.
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(snapshot_threshold_entries=50)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # Step 2: Create one Transport, one Storage directory, and one StateMachine per node.
        # - AsyncioTcpTransport(..., port=0): asks the OS to pick a free localhost TCP port.
        # - FileWalStorage(root / nid): crash-safe disk folder holding `raft.wal` (append-only
        #   write-ahead log) and `snapshot.dat`. Every node MUST have its own folder so nodes
        #   never overwrite each other's log or vote history; if a node restarts later with the
        #   same folder, Raft automatically reloads its snapshot and replays its log.
        transports = {nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}) for nid in node_ids}
        storages = {nid: FileWalStorage(root / nid) for nid in node_ids}
        sms = {nid: CounterStateMachine() for nid in node_ids}
        nodes: dict[str, RaftNode] = {}

        # Start all transports first so each node receives its assigned `bound_port`.
        for t in transports.values():
            await t.start()
        try:
            # Tell every node's transport the (host, port) of its peers.
            # (Across separate machines, pass known host:port pairs directly in peer_addrs.)
            for nid, t in transports.items():
                for peer_id, peer_t in transports.items():
                    if peer_id != nid:
                        t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

            # Step 3: Create and start each RaftNode.
            # `peers` must list the *other* node IDs in the cluster (excluding `nid` itself).
            for nid in node_ids:
                peers = [p for p in node_ids if p != nid]
                rn = RaftNode(nid, peers, sms[nid], storages[nid], transports[nid], config=cfg)
                await rn.start()
                nodes[nid] = rn

            # Step 4: Wait until the cluster elects a leader (takes ~150-300 ms by default).
            while not any(n.is_leader for n in nodes.values()):
                await asyncio.sleep(0.02)
            leader_id = next(nid for nid, n in nodes.items() if n.is_leader)

            # Step 5: Replicate a write through the leader (timeouts are in seconds).
            # `submit()` writes to the leader's WAL, replicates to a majority, runs `apply()`,
            # and returns ApplyResult(index, term, result) once committed.
            try:
                res = await nodes[leader_id].submit(b"42", timeout=2.0)
                print(f"Committed at index={res.index}, term={res.term}, value={res.result.decode()}")
            except NotLeaderError as exc:
                # We contacted a follower; retry against `exc.leader_id` if known.
                print(f"Redirect to leader: {exc.leader_id}")
            except LeadershipLostError:
                # Leader stepped down mid-write: the entry *may* still commit on the new leader,
                # so production clients retry with a unique request ID for deduplication.
                print("Outcome ambiguous; retry with idempotent command")

            # Step 6: Perform a linearizable read via ReadIndex (zero disk writes).
            # `read_barrier()` confirms with a majority that this node is still the leader and
            # has applied every write committed before the read started, so reading the local
            # StateMachine directly right afterward can never return stale data.
            barrier_idx = await nodes[leader_id].read_barrier(timeout=2.0)
            print(f"Linearizable value at index {barrier_idx}: {sms[leader_id].value}")
        finally:
            # Step 7: Shut down cleanly in reverse order: RaftNodes -> Transports -> Storages.
            for rn in nodes.values():
                await rn.stop()
            for t in transports.values():
                await t.stop()
            for s in storages.values():
                await s.close()


asyncio.run(main())
```

## Architecture

```text
.github/
└── workflows/
    └── ci.yml               # GitHub Actions CI: ruff, mypy, pytest (3.12/3.13), wheel verify
src/
└── pyraft_asyncio/          # Installable Raft consensus library (PEP 561 typed)
    ├── py.typed             # Type-checking marker for downstream mypy/pyright users
    ├── types.py             # Frozen RPC, LogEntry, Snapshot, HardState, and RaftError types
    ├── interfaces.py        # Protocols: StateMachine, Storage, Transport, RaftNodeProtocol
    ├── events.py            # RaftConfig, RaftEvent, RaftEffect, and voter-list codecs
    ├── _serde.py            # Shared strict JSON/base64 LogEntry serialization helpers
    ├── _state.py            # Internal _RaftLog, _LeaderState, _SnapshotReceiver, _StepContext
    ├── core.py              # Pure sans-I/O deterministic RaftCore (RaftEvent -> [RaftEffect])
    ├── node.py              # Single-actor asyncio RaftNode (strict Persist-Before-Send)
    ├── storage/
    │   ├── _wal_common.py   # Shared WAL CRC32 framing, scanning, atomic write & executor base
    │   ├── wal.py           # Atomic CRC32 FileWalStorage & InMemoryStorage
    │   └── segmented_wal.py # Rolling SegmentedWalStorage (prefix-segment deletion on compaction)
    └── transport/
        ├── codec.py         # Stdlib JSON/base64 wire codec
        ├── tcp.py           # Length-prefixed AsyncioTcpTransport (bounded queues & timeouts)
        └── udp.py           # AsyncioUdpTransport with CRC32 framing & automatic fragmentation
examples/
├── benchmark.py             # Load & latency benchmark (memory / WAL / segmented, --compare)
├── cluster_local.json       # Ready-to-run 3-process localhost cluster configuration
├── demo_cli.py              # Single-process interactive Raft + KV cluster REPL
├── kv_cli.py                # Remote HTTP/JSON CLI & REPL for multi-process / multi-machine clusters
├── kv_http.py               # Zero-dependency stdlib asyncio HTTP/1.1 JSON server & client
├── kv_server.py             # Standalone Raft + KV server OS process (with peer propagation)
└── kv_app/                  # Sample linearizable replicated KV store (not bundled in wheel)
    ├── commands.py          # Strict command/result codecs & validation
    ├── state_machine.py     # In-memory KVStateMachine + client dedup sessions + snapshots
    ├── server.py            # KVNode adapter with read_barrier stale-read guard
    └── client.py            # KVClient with leader routing, single-in-flight lock, and retries
tests/
├── harness/
│   ├── fake_raft.py         # Contract fake with ambiguous commit-then-fail injection
│   ├── invariants.py        # Mutation-tested Figure 3 + Persist-Before-Send monitor
│   ├── des.py               # Pure synchronous heapq Discrete-Event Simulator
│   └── linearizability.py   # Per-key compositional Wing & Gong linearizability checker
├── app/                     # KV unit, negative, integration, Hypothesis & real-Raft E2E tests
└── raft/                    # Elections, Figure 7/8, partitions, WAL, TCP/UDP, snapshots, membership, fuzz
docs/
└── PLAN.md                  # Detailed design log and failure matrix
```

### Key Design Invariants
- **Sans-I/O Core + Single-Actor Shell:** `RaftCore.step(event)` is pure, synchronous, and 100% deterministic. `RaftNode` drains a single `asyncio.Queue` sequentially and always awaits `Storage.persist()` before dispatching any `SendRpcEffect` or `InstallSnapshotEffect`.
- **Non-Blocking Transports:** Both `AsyncioTcpTransport.send()` (bounded drop-on-full per-peer queues) and `AsyncioUdpTransport.send()` (non-blocking datagrams with automatic fragmentation/reassembly) never stall the leader actor on a dead or slow peer.
- **Zero Runtime Dependencies:** Uses only the Python 3.12+ standard library at runtime. Dev tools (`pytest`, `pytest-asyncio`, `pytest-cov`, `hypothesis`, `mypy`, `ruff`) are dev-only.
- **Network Security Note:** The built-in TCP and UDP transports send unencrypted JSON without cryptographic peer authentication; for untrusted networks, tunnel peer traffic over mTLS, WireGuard, Tailscale, or a private VPC/VPN.

### How to Read This Codebase
If you are new to Raft or exploring this repository to learn how a consensus engine fits together, this reading order builds up one layer at a time:

1. **Data types & contracts:** Start with [src/pyraft_asyncio/types.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/types.py) (RPCs, `LogEntry`, `HardState`, `Snapshot`, exceptions), [src/pyraft_asyncio/interfaces.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/interfaces.py) (`StateMachine`, `Storage`, `Transport`), and [src/pyraft_asyncio/events.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/events.py) (`RaftConfig`, `RaftEvent`, `RaftEffect`).
2. **In-memory state & pure protocol:** Read [src/pyraft_asyncio/_state.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/_state.py) (`_RaftLog` sentinel compaction, `_LeaderState`, `_SnapshotReceiver`, `_StepContext`) and then [src/pyraft_asyncio/core.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/core.py) starting from `RaftCore.step()`.
3. **Async runtime wiring:** Read [src/pyraft_asyncio/node.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/node.py) to see how `RaftNode._actor_loop()` feeds events into `RaftCore`, batches proposals, and runs `PersistEffect` before network/app effects.
4. **Durability & networking:** Explore [src/pyraft_asyncio/storage/_wal_common.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/storage/_wal_common.py), [src/pyraft_asyncio/storage/wal.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/storage/wal.py), and [src/pyraft_asyncio/storage/segmented_wal.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/storage/segmented_wal.py) for crash-safe two-step compaction, then [src/pyraft_asyncio/transport/tcp.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/transport/tcp.py) and [src/pyraft_asyncio/transport/udp.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/src/pyraft_asyncio/transport/udp.py) for framing and out-of-order datagram reassembly.
5. **Testing & real application:** Read [tests/harness/des.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/tests/harness/des.py), [tests/harness/invariants.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/tests/harness/invariants.py), and [tests/harness/linearizability.py](https://github.com/mirec-m/pyraft-asyncio/blob/main/tests/harness/linearizability.py) to see how distributed chaos is tested deterministically, and [examples/kv_app/](https://github.com/mirec-m/pyraft-asyncio/tree/main/examples/kv_app) to see client deduplication, CAS, and linearizable reads in practice.

## Development & Repo Examples

### Setup (with `uv`)
```bash
uv sync --python 3.12 --group dev
```

### Running Tests, Coverage, Type Checking & Linting
```bash
.venv/bin/pytest --cov=kv_app --cov=pyraft_asyncio --cov-branch --cov-report=term-missing -v
.venv/bin/mypy src examples tests
.venv/bin/ruff check src examples tests
.venv/bin/ruff format --check src examples tests
```

### Interactive CLI Demo
Launch a live local Raft + KV cluster with real TCP or UDP sockets and on-disk WAL files:

```bash
# Defaults (3 nodes, TCP transport, single-file WAL):
.venv/bin/python examples/demo_cli.py

# Custom flags (5 nodes, UDP transport, segmented WAL, auto-compaction):
.venv/bin/python examples/demo_cli.py --nodes 5 --transport udp --storage segmented --snapshot-threshold 20
```

### Multi-Process Cluster (3 Separate Terminals Locally)
Run 3 real OS processes using [cluster_local.json](https://github.com/mirec-m/pyraft-asyncio/blob/main/examples/cluster_local.json) (press `Ctrl-C` or `kill -9` in any terminal to trigger a real failover, then restart it with the same `--data-dir` to watch WAL/snapshot recovery):

```bash
# Terminal 1
.venv/bin/python examples/kv_server.py --id n1 --cluster examples/cluster_local.json --data-dir /tmp/raft-mp/n1
# Terminal 2
.venv/bin/python examples/kv_server.py --id n2 --cluster examples/cluster_local.json --data-dir /tmp/raft-mp/n2
# Terminal 3
.venv/bin/python examples/kv_server.py --id n3 --cluster examples/cluster_local.json --data-dir /tmp/raft-mp/n3

# Terminal 4 (interactive remote CLI or one-shot commands, or plain curl!)
.venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json
.venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json put greeting "hello across processes"
curl -s http://127.0.0.1:8001/status
```

To dynamically join a 4th process (`n4`) and propagate its address across the cluster:
```bash
# Terminal 5: boot n4 in passive --join mode
.venv/bin/python examples/kv_server.py --id n4 --join --cluster examples/cluster_local.json \
  --raft-addr 127.0.0.1:7004 --client-addr 127.0.0.1:8004 --data-dir /tmp/raft-mp/n4

# Terminal 4: register n4's addresses on all peers and add it to the Raft voter set
.venv/bin/python examples/kv_cli.py --cluster examples/cluster_local.json \
  add-node n4 127.0.0.1:7004 127.0.0.1:8004
```

### Multi-Machine Cluster (3 Separate Hosts on a LAN/VPN)
Copy a `cluster.json` containing each host's LAN IP (instead of `127.0.0.1`) to all 3 machines, ensure the Raft peer port (`7001`) and client HTTP port (`8001`) are reachable between hosts, and bind `--raft-listen` / `--client-listen` to `0.0.0.0`:

```bash
# On host 1 (192.168.1.11) — repeat on host 2 (--id n2) and host 3 (--id n3):
.venv/bin/python examples/kv_server.py --id n1 --cluster cluster.json \
  --raft-listen 0.0.0.0:7001 --client-listen 0.0.0.0:8001 --data-dir ./data/n1
```
*(See the Network Security Note under [Key Design Invariants](#key-design-invariants) before running across untrusted networks.)*

### Load & Latency Benchmark
Measure write and ReadIndex read throughput (ops/sec) and p50/p95/p99 latency, or compare baseline (`pipeline=False, max_batch=1`) vs pipelined+batched side-by-side:

```bash
.venv/bin/python examples/benchmark.py --compare
.venv/bin/python examples/benchmark.py --transport udp --ops 400 --concurrency 1,16,64
.venv/bin/python examples/benchmark.py --compare --storage wal-fsync --ops 200 --concurrency 1,16,64
.venv/bin/python examples/benchmark.py --storage segmented-fsync --ops 200 --concurrency 1,16,64
```

### KV Store Example (From Repo Root)
Run from the repo root with `PYTHONPATH=examples .venv/bin/python ...`:

```python
import asyncio
import tempfile
from pathlib import Path

from kv_app import KVClient, KVNode, KVStateMachine
from pyraft_asyncio import AsyncioTcpTransport, FileWalStorage, RaftConfig, RaftNode


async def main() -> None:
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(snapshot_threshold_entries=50)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        transports = {nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}) for nid in node_ids}
        storages = {nid: FileWalStorage(root / nid) for nid in node_ids}
        sms = {nid: KVStateMachine() for nid in node_ids}
        raft_nodes, kv_nodes = {}, {}

        for t in transports.values():
            await t.start()
        try:
            for nid, t in transports.items():
                for peer_id, peer_t in transports.items():
                    if peer_id != nid:
                        t.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

            for nid in node_ids:
                peers = [p for p in node_ids if p != nid]
                rn = RaftNode(nid, peers, sms[nid], storages[nid], transports[nid], config=cfg)
                await rn.start()
                raft_nodes[nid] = rn
                kv_nodes[nid] = KVNode(nid, rn, sms[nid])

            client = KVClient(kv_nodes, max_retries=15, retry_delay=0.05)
            put_res = await client.put("greeting", b"hello raft")
            print("Stored:", await client.get("greeting"))
            print("CAS:", await client.cas("greeting", put_res.version, b"hello consensus"))
        finally:
            for rn in raft_nodes.values():
                await rn.stop()
            for t in transports.values():
                await t.stop()
            for s in storages.values():
                await s.close()


asyncio.run(main())
```

## References
- Diego Ongaro & John Ousterhout, [*In Search of an Understandable Consensus Algorithm (Extended Version)*](https://raft.github.io/raft.pdf) (USENIX ATC 2014)
- Diego Ongaro, *Consensus: Bridging Theory and Practice* (Stanford PhD Dissertation, 2014) + July 2015 single-server membership erratum
- Architectural inspiration: [`etcd/raft`](https://github.com/etcd-io/raft) (sans-I/O core), [`MicroRaft`](https://github.com/MicroRaft/MicroRaft) (single-threaded actor model), [`LogCabin`](https://github.com/logcabin/logcabin), and Jon Gjengset's [*Students' Guide to Raft*](https://thesquareplanet.com/blog/students-guide-to-raft/)
- Detailed design log and failure matrix: [docs/PLAN.md](https://github.com/mirec-m/pyraft-asyncio/blob/main/docs/PLAN.md)
- Release history: [CHANGELOG.md](https://github.com/mirec-m/pyraft-asyncio/blob/main/CHANGELOG.md)
- License: [MIT](https://github.com/mirec-m/pyraft-asyncio/blob/main/LICENSE)
