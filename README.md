# pyraft-asyncio

A standard-compliant, zero-runtime-dependency **Python 3.12+ `asyncio` Raft** consensus library built with a **sans-I/O core**, atomic CRC32 single-file and segmented WAL storage, TCP and UDP transports, a deterministic Discrete-Event Simulator (DES), and a linearizable replicated Key-Value Store sample application.

## Installation

```bash
pip install pyraft-asyncio
# or with uv:
uv add pyraft-asyncio
```

Requires **Python 3.12+** with **zero runtime dependencies**.

## Protocol Features

Closely follows Ongaro & Ousterhout's [*In Search of an Understandable Consensus Algorithm (Extended Version)*](https://raft.github.io/raft.pdf) and Diego Ongaro's PhD Dissertation (*Consensus: Bridging Theory and Practice*):

- **Core Consensus (Figure 2, §5, §8):** Leader election with randomized timeouts, §5.4.1 log up-to-dateness, single-vote-per-term durability, `AppendEntries` replication with **optimistic pipelining** (`pipeline=True`, bounded `max_inflight_msgs` window, Probe vs. Replicate recovery), bounded per-RPC entry/byte caps (`max_entries_per_rpc`, `max_bytes_per_rpc`), **opportunistic group-commit batching** (`max_batch_size`), leader `NOOP` entry on election, non-truncating matching-prefix preservation on reordered RPCs, fast conflict backtracking (`XLen`/`XTerm`/`XIndex`), and strict Figure 8 commit rules (§5.4.2).
- **Pre-Vote & Check-Quorum (Dissertation §9.6):** Prevents isolated/asymmetrically partitioned followers from inflating terms, ignores disruptive non-voter `RequestVote` RPCs during active leader leases (§4.2.3), and steps down isolated leaders automatically.
- **Zero-Log Linearizable Reads — ReadIndex (Dissertation §6.4):** Confirms quorum leadership via tagged `heartbeat_ctx` rounds without appending or `fsync`ing log entries (with optional log-based fallback via `use_read_index=False`).
- **Log Compaction & Snapshotting (§7 / Figure 13):** Offset-indexed log with sentinel `log[0]`, atomic on-disk WAL compaction (`snapshot.dat` + WAL rewrite or prefix-segment deletion via `os.replace` + `fsync`), leader- and follower-side chunked `InstallSnapshot` RPC (`snapshot_chunk_bytes`), automatic threshold compaction (`snapshot_threshold_entries`), and on-demand `compact_log()`.
- **Dynamic Membership Changes (Dissertation §4.1 + July 2015 Erratum):** Single-server `add_server` / `remove_server`, immediate activation on append with revert on truncation, `no_current_term_commit` erratum guard, `join=True` non-voting joining nodes, leader self-removal (§4.2.2), and voter persistence inside snapshots.

## Quick Start (Standalone `raft` Library)

A complete, self-contained 3-node local cluster using only `raft` (no repo examples needed):

```python
import asyncio
import json
import tempfile
from pathlib import Path

from raft import (
    AsyncioTcpTransport,
    FileWalStorage,
    LeadershipLostError,
    LogIndex,
    NotLeaderError,
    RaftConfig,
    RaftNode,
)


class CounterStateMachine:
    """Minimal deterministic StateMachine (callbacks run synchronously on the event loop)."""

    def __init__(self) -> None:
        self.value = 0

    def apply(self, index: LogIndex, command: bytes) -> bytes:
        # Note: `index` is strictly increasing but non-contiguous (NOOP/CONFIG entries are skipped).
        delta = int(command.decode())
        self.value += delta
        return str(self.value).encode()

    def snapshot(self) -> bytes:
        return json.dumps({"value": self.value}).encode()

    def restore(self, last_included_index: LogIndex, data: bytes) -> None:
        del last_included_index
        self.value = int(json.loads(data.decode())["value"])


async def main() -> None:
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(snapshot_threshold_entries=50)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        transports = {nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}) for nid in node_ids}
        storages = {nid: FileWalStorage(root / nid) for nid in node_ids}
        sms = {nid: CounterStateMachine() for nid in node_ids}
        nodes: dict[str, RaftNode] = {}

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
                nodes[nid] = rn

            # Wait for a leader to be elected
            while not any(n.is_leader for n in nodes.values()):
                await asyncio.sleep(0.02)
            leader_id = next(nid for nid, n in nodes.items() if n.is_leader)

            # Submit a write (timeouts are in seconds) with standard redirect/retry handling
            try:
                res = await nodes[leader_id].submit(b"42", timeout=2.0)
                print(f"Committed at index={res.index}, term={res.term}, value={res.result.decode()}")
            except NotLeaderError as exc:
                print(f"Redirect to leader: {exc.leader_id}")
            except LeadershipLostError:
                print("Outcome ambiguous; retry with idempotent command")

            # Linearizable read via ReadIndex barrier
            barrier_idx = await nodes[leader_id].read_barrier(timeout=2.0)
            print(f"Linearizable value at index {barrier_idx}: {sms[leader_id].value}")
        finally:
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
src/
└── raft/                    # Installable Raft consensus library (PEP 561 typed)
    ├── py.typed             # Type-checking marker for downstream mypy/pyright users
    ├── types.py             # Frozen RPC, LogEntry, Snapshot, HardState, and RaftError types
    ├── interfaces.py        # Protocols: StateMachine, Storage, Transport, RaftNodeProtocol
    ├── events.py            # RaftConfig, RaftEvent, RaftEffect, and voter-list codecs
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
├── benchmark.py             # Load & latency benchmark (memory / WAL / fsync, --compare pipelining)
├── demo_cli.py              # Interactive local Raft + KV cluster REPL (failover, snapshots, membership)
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
└── raft/                    # Elections, Figure 7/8, partitions, WAL, TCP, snapshots, membership, fuzz
docs/
└── PLAN.md                  # Detailed design log and failure matrix
```

### Key Design Invariants
- **Sans-I/O Core + Single-Actor Shell:** `RaftCore.step(event)` is pure, synchronous, and 100% deterministic. `RaftNode` drains a single `asyncio.Queue` sequentially and always awaits `Storage.persist()` before dispatching any `SendRpcEffect` or `InstallSnapshotEffect`.
- **Non-Blocking Transport:** `AsyncioTcpTransport.send()` enqueues onto bounded per-peer queues and drops on overflow or oversize frames so a dead peer never stalls the leader actor.
- **Zero Runtime Dependencies:** Uses only the Python 3.12+ standard library at runtime. Dev tools (`pytest`, `pytest-asyncio`, `pytest-cov`, `hypothesis`, `mypy`, `ruff`) are dev-only.
- **Network Security Note:** The built-in TCP and UDP transports do not currently perform TLS encryption or cryptographic peer authentication; deployments across untrusted networks should tunnel peer traffic over mTLS, WireGuard, or a private VPC/VPN.

## Development & Repo Examples

### Setup (with `uv`)
```bash
uv sync --python 3.12 --group dev
```

### Running Tests, Coverage, Type Checking & Linting
```bash
.venv/bin/pytest --cov=kv_app --cov=raft --cov-branch --cov-report=term-missing -v
.venv/bin/mypy src examples tests
.venv/bin/ruff check src examples tests
.venv/bin/ruff format --check src examples tests
```

### Interactive CLI Demo
Launch a live local 3-node (or 5-node) Raft + KV cluster with real TCP sockets and on-disk WAL files:

```bash
.venv/bin/python examples/demo_cli.py
# Optional flags (5 nodes, UDP transport, auto-compaction):
.venv/bin/python examples/demo_cli.py --nodes 5 --transport udp --snapshot-threshold 20
```

### Load & Latency Benchmark
Measure write and ReadIndex read throughput (ops/sec) and p50/p95/p99 latency, or compare baseline (`pipeline=False, max_batch=1`) vs pipelined+batched side-by-side:

```bash
.venv/bin/python examples/benchmark.py --compare
.venv/bin/python examples/benchmark.py --transport udp --ops 400 --concurrency 1,16,64
.venv/bin/python examples/benchmark.py --compare --storage wal-fsync --ops 200 --concurrency 1,16,64
```

### KV Store Example (From Repo Root)
Run from the repo root with `PYTHONPATH=examples .venv/bin/python ...`:

```python
import asyncio
import tempfile
from pathlib import Path

from kv_app import KVClient, KVNode, KVStateMachine
from raft import AsyncioTcpTransport, FileWalStorage, RaftConfig, RaftNode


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
- Detailed design log and failure matrix: [docs/PLAN.md](docs/PLAN.md)
- License: [MIT](LICENSE)
