# pyraft-asyncio

A standard-compliant, zero-runtime-dependency **Python 3.12+ `asyncio` Raft** consensus module built with a **sans-I/O core**, an atomic CRC32 WAL, length-prefixed TCP transport, a deterministic Discrete-Event Simulator (DES), and a linearizable replicated Key-Value Store sample application.

## Protocol Features

Closely follows Ongaro & Ousterhout's [*In Search of an Understandable Consensus Algorithm (Extended Version)*](https://raft.github.io/raft.pdf) and Diego Ongaro's PhD Dissertation (*Consensus: Bridging Theory and Practice*):

- **Core Consensus (Figure 2, §5, §8):** Leader election with randomized timeouts, §5.4.1 log up-to-dateness, single-vote-per-term durability, `AppendEntries` replication with **optimistic pipelining** (`pipeline=True`, bounded `max_inflight_msgs` window, Probe vs. Replicate recovery) and **opportunistic group-commit batching** (`max_batch_size`), leader `NOOP` entry on election, non-truncating matching-prefix preservation on reordered RPCs, fast conflict backtracking (`XLen`/`XTerm`/`XIndex`), and strict Figure 8 commit rules (§5.4.2).
- **Pre-Vote & Check-Quorum (Dissertation §9.6):** Prevents isolated/asymmetrically partitioned followers from inflating terms and automatically steps down isolated leaders so clients fail fast without waiting for partition heal.
- **Zero-Log Linearizable Reads — ReadIndex (Dissertation §6.4):** Confirms quorum leadership via tagged `heartbeat_ctx` rounds without appending or `fsync`ing log entries (with optional log-based fallback via `use_read_index=False`).
- **Log Compaction & Snapshotting (§7 / Figure 13):** Offset-indexed log with sentinel `log[0]`, atomic on-disk WAL compaction (`snapshot.dat` + `raft.wal` rewrite via `os.replace` + `fsync`), chunked `InstallSnapshot` RPC, automatic threshold compaction (`snapshot_threshold_entries`), and on-demand `compact_log()`.
- **Dynamic Membership Changes (Dissertation §4.1 + July 2015 Erratum):** Single-server `add_server` / `remove_server`, immediate activation on append with revert on truncation, `no_current_term_commit` erratum guard, `join=True` non-voting joining nodes, leader self-removal (§4.2.2), and voter persistence inside snapshots.

## Architecture

```text
src/
└── raft/                    # Installable Raft consensus library (PEP 561 typed)
    ├── py.typed             # Type-checking marker for downstream mypy/pyright users
    ├── types.py             # Frozen RPC, LogEntry, Snapshot, HardState, and RaftError types
    ├── interfaces.py        # Protocols: StateMachine, Storage, Transport, RaftNodeProtocol
    ├── core.py              # Pure sans-I/O deterministic RaftCore (RaftEvent -> [RaftEffect])
    ├── node.py              # Single-actor asyncio RaftNode (strict Persist-Before-Send)
    ├── storage/
    │   ├── wal.py           # Atomic CRC32 FileWalStorage (1-worker thread executor) & InMemoryStorage
    │   └── segmented_wal.py # Rolling SegmentedWalStorage (O(1) old-segment deletion on compaction)
    └── transport/
        ├── codec.py         # Stdlib JSON/base64 wire codec
        ├── tcp.py           # Length-prefixed AsyncioTcpTransport (bounded drop-on-full queues)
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
- **Sans-I/O Core + Single-Actor Shell:** `RaftCore.step(event)` is pure, synchronous, and 100% deterministic. `RaftNode` drains a single `asyncio.Queue` sequentially and always awaits `Storage.persist()` before dispatching any `SendRpcEffect`.
- **Non-Blocking Transport:** `AsyncioTcpTransport.send()` enqueues onto bounded per-peer queues and drops on overflow so a dead peer never stalls the leader actor.
- **Zero Runtime Dependencies:** Uses only the Python 3.12+ standard library at runtime. Dev tools (`pytest`, `pytest-asyncio`, `pytest-cov`, `hypothesis`, `mypy`, `ruff`) are dev-only.

## Quick Start

### Setup (with `uv`)
```bash
uv sync --python 3.12 --group dev
```

### Running Tests, Coverage, Type Checking & Linting
```bash
# Full test suite (272 tests, including 55 seeded chaos runs & Hypothesis shrinking)
.venv/bin/pytest --cov=kv_app --cov=raft.core --cov-branch --cov-report=term-missing -v

# Strict static typing & linting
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

Example session:
```text
raft(n1)> status
raft(n1)> put greeting "hello raft"
raft(n1)> cas greeting 1 "hello consensus"
raft(n1)> kill-leader
raft(no-leader)> wait-leader
raft(n2)> get greeting
raft(n2)> restart n1
raft(n2)> snapshot
raft(n2)> add-node n4
raft(n2)> remove-node n4
raft(n2)> quit
```

### Load & Latency Benchmark
Measure write and ReadIndex read throughput (ops/sec) and p50/p95/p99 latency, or compare baseline (`pipeline=False, max_batch=1`) vs pipelined+batched side-by-side:

```bash
.venv/bin/python examples/benchmark.py --compare
.venv/bin/python examples/benchmark.py --transport udp --ops 400 --concurrency 1,16,64
.venv/bin/python examples/benchmark.py --compare --storage wal-fsync --ops 200 --concurrency 1,16,64
.venv/bin/python examples/benchmark.py --storage wal-nofsync --ops 400 --concurrency 1,16,64
```

### Minimal Usage Example (3-Node Local KV Cluster)
Save as a script and run from the repo root with `PYTHONPATH=examples .venv/bin/python demo.py`:

```python
import asyncio
from pathlib import Path

from kv_app import KVClient, KVNode, KVStateMachine
from raft import AsyncioTcpTransport, FileWalStorage, RaftConfig, RaftNode


async def main() -> None:
    node_ids = ("n1", "n2", "n3")
    cfg = RaftConfig(snapshot_threshold_entries=50)
    transports = {nid: AsyncioTcpTransport(nid, "127.0.0.1", 0, {}) for nid in node_ids}
    storages = {nid: FileWalStorage(Path(f"/tmp/raft-demo/{nid}")) for nid in node_ids}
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
