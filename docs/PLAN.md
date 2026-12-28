# Engineering Plan: Standard-Compliant Python `asyncio` Raft Module

> **Note:** Sections 1–4 preserve the original phased engineering plan created at project inception (when `kv_app` initially lived under `src/kv_app/`). For the current repository layout, see [README.md](../README.md); for everything delivered beyond Phase 4, see Section 5 below.

## 1. Confirmed Decisions & Scope

- **Runtime:** Python 3.12+ (managed locally via `uv`), **zero third-party runtime dependencies** (stdlib only for TCP transport, CRC32 WAL, JSON/base64 codecs). Dev-only dependencies: `pytest`, `pytest-asyncio`, `pytest-cov`, `hypothesis`, `mypy`, `ruff`.
- **Sample App (Phase 1):** Linearizable Replicated Key-Value Store (`kv_app`: `Put`, `Get`, `Delete`, `CAS` + client session idempotency & retries).
- **Development Cadence:** Backwards-first — Phase 0 (setup & contracts) → Phase 1 (full `kv_app` + contract fake + app test suite) → Phases 2 & 3 delivered in **test-first vertical slices** → Phase 4 (seeded chaos fuzzing & extensions).
- **MVP Protocol Scope:**
  - Ongaro & Ousterhout Raft Extended Paper **Figure 2, §5, and §8** (static cluster of $N$ nodes).
  - **Pre-Vote** (Ongaro PhD Dissertation §9.6) included in MVP so asymmetric/disruptive partitions do not inflate terms and break availability assertions.
  - Linearizable reads via **log-based read barrier** (`NOOP` entry waiting for `last_applied >= barrier_index`, §8).
  - Fast log conflict backtracking (`conflict_term` / `conflict_index` per *Students' Guide to Raft*).
- **Simulation Architecture:**
  - **100% synchronous Discrete-Event Simulator (DES)** (`heapq` of `(logical_time_ms, seq, node_id, Event)`) driving the pure sans-I/O `RaftCore` for all protocol, partition, crash/restart, and fuzz tests.
  - Separate real **`asyncio`** tests for the thin `raft/node.py` runtime shell, `AsyncioTcpTransport`, `FileWalStorage`, and end-to-end `kv_app` integration.

### Normative & Reference Implementations
1. **Ongaro & Ousterhout (2014)** — *In Search of an Understandable Consensus Algorithm (Extended Version)* (Figure 2, Figure 3, Figure 7, Figure 8).
2. **Ongaro PhD Dissertation (2014)** — §6.3 (Client interaction / linearizable sessions), §9.6 (Pre-Vote), and July 2015 membership erratum.
3. **`etcd/raft` (Go)** — Primary sans-I/O state-machine reference (`Tick`/`Step` → effects/persistence batch).
4. **`MicroRaft` (Java)** — Primary Java single-threaded actor reference (per-RPC handler organization, clean `Transport`/`Store`/`StateMachine` boundaries).
5. **`LogCabin` (C++)** + **Jon Gjengset's *Students' Guide to Raft*** + **`ongardie/raft.tla`** — Literal paper intent and subtle edge cases (reordered `AppendEntries` prefix truncation trap, `XLen`/`XTerm`/`XIndex` backtracking, persist-before-reply ordering).

---

## 2. Architecture & Clean Boundaries

```text
src/
├── raft/
│   ├── types.py          # NodeId, Term, LogIndex, Entry/RPC dataclasses, typed exceptions
│   ├── interfaces.py     # Protocols: StateMachine, Storage, Transport, RaftNodeProtocol
│   ├── core.py           # Pure sans-I/O Raft state machine [Phase 3 vertical slices]
│   ├── node.py           # Single-actor asyncio RaftNode runtime shell [Phase 3]
│   ├── storage/          # FileWalStorage (CRC32 framed WAL + fsync on 1-worker executor)
│   └── transport/        # AsyncioTcpTransport (length-prefixed, bounded drop-on-full queues)
└── kv_app/
    ├── errors.py         # Typed KV exceptions
    ├── commands.py       # Put/Delete/CAS commands, results, strict JSON/base64 codec
    ├── state_machine.py  # Synchronous in-memory KVStateMachine + client session dedup
    ├── server.py         # KVNode wrapping RaftNodeProtocol + KVStateMachine
    └── client.py         # KVClient with leader hint routing, retries, single-in-flight lock
tests/
├── harness/              # FakeRaftCluster (Phase 1); DES, InvariantMonitor, LinearizabilityChecker (Phase 2)
├── app/                  # Phase 1 KV unit, negative, integration, and Hypothesis tests
└── raft/                 # Phase 2/3 vertical-slice DES, mutation, fuzz, and asyncio I/O tests
```

### Key Architectural Invariants
- **Strict single-actor loop (`node.py`):** Dequeue one event → run `core.step()` → `await` all `Persist` effects **before** dispatching any `SendRpc` effects from that step. Eliminates `asyncio` re-entrancy races across `await` suspension points.
- **Single atomic persistence API (`Storage.persist`):** `persist(hard_state, truncate_from, entries)` commits term/vote updates, conflict truncation, and log appends atomically as a single WAL record + single `fsync`. Disk I/O runs on a dedicated `ThreadPoolExecutor(max_workers=1)` so `fsync` never stalls the event loop (and newly created/renamed files `fsync` their parent directory).
- **Non-blocking `Transport.send`:** Fire-and-forget with bounded per-peer outbound queues (drop-on-full / coalesce) so a stalled or partitioned peer never head-of-line blocks the leader actor.
- **1-indexed log sentinel:** Store a dummy `LogEntry(index=0, term=0, kind=EntryKind.NOOP)` at `log[0]` to eliminate off-by-one bugs and prepare cleanly for Phase 4 snapshots.
- **Opaque synchronous `StateMachine.apply`:** Accepts and returns raw `bytes`, executes synchronously in strictly monotonic `index` order, and keeps state derived purely from Raft log replay.
- **Read barrier contract:** `read_barrier()` returns a `LogIndex` only after `last_applied >= returned_index` (not merely `commit_index`), preventing stale reads.
- **Single in-flight mutation per `client_id`:** `KVClient` serializes mutations via an `asyncio.Lock` and reuses `(client_id, seq_num)` across all retries of ambiguous errors (`LeadershipLostError`, `ProposalTimeoutError`, `NodeStoppedError`).

---

## 3. Phased Plan

### Phase 0 — Environment, Tooling & Contracts *(Complete in initial batch)*
- Local `uv` + Python 3.12 toolchain inside gitignored workspace directories (`.tools/`, `.python/`, `.uv-cache/`, `.venv/`).
- `pyproject.toml` with strict `mypy`, `ruff`, `pytest-asyncio`, `pytest-cov` (branch coverage), and `hypothesis`.
- `src/raft/types.py`, `src/raft/interfaces.py`, and stub `src/raft/node.py`.

### Phase 1 — Sample App & Full Test Suite *(Complete in initial batch)*
- Implement `src/kv_app/` (`errors.py`, `commands.py`, `state_machine.py`, `server.py`, `client.py`).
- Build `tests/harness/fake_raft.py` (`FakeRaftCluster`) modeling leader redirects, stop/restart, duplicate log delivery, read-barrier lag, **and ambiguous commit-then-fail outcomes**.
- Parameterized `kv_cluster` fixture (`params=["fake"]`, ready to add `"real_raft"` in Phase 3).
- Full test suite: unit, negative, integration, `Hypothesis` codec round-trips + binary fuzzing + `RuleBasedStateMachine` model checking.
- Coverage gate: `>= 95%` line and `>= 90%` branch on `src/kv_app`.

### Phases 2 & 3 — Test-First Vertical Slices (DES + Real `asyncio` Runtime)
Each slice follows **write tests → confirm red → implement slice → confirm green**:
1. **Slice 1 — DES Harness, Mutation-Tested Figure 3 Monitor & Elections (+ Pre-Vote):**
   - Build synchronous `heapq`-based DES simulator, fault-injecting message bus, crashable in-memory storage, and `RaftInvariantMonitor` (with mutation tests proving broken rules are caught).
   - Write & pass election, randomized timeout, split vote, §5.4.1 log up-to-dateness, and §9.6 Pre-Vote tests.
2. **Slice 2 — Log Replication, Fast Backtracking, Figure 7 & Figure 8:**
   - Write & pass `AppendEntries` replication, Figure 7 (a)–(f) divergence, reordered stale `AppendEntries` prefix-preservation trap, `XLen`/`XTerm`/`XIndex` fast backtrack, leader `NOOP` entry, and Figure 8 commit rule tests.
3. **Slice 3 — Partitions, Crashes, Restarts & Client Semantics:**
   - Write & pass symmetric/asymmetric partitions (safety + liveness with Pre-Vote), stale leader step-down, rolling crashes/restarts preserving `HardState` + log without double-voting, and `read_barrier` (`last_applied >= barrier_index`).
4. **Slice 4 — `asyncio` Runtime Shell, Real TCP/WAL & E2E Linearizability:**
   - Implement `raft/node.py`, `FileWalStorage`, and `AsyncioTcpTransport`.
   - Build per-key compositional `LinearizabilityChecker` (with negative self-tests for stale reads, split-brain writes, and lost CAS).
   - Enable `"real_raft"` in `tests/app/conftest.py` and run full `kv_app` integration + linearizability checks.
   - Coverage gate: `>= 95%` line and `>= 90%` branch on `src/raft/core.py` (I/O adapters covered by targeted crash/loopback integration tests).

### Phase 4 — Hardening & Optional Raft Extensions
- Large-scale seeded DES simulation fuzzing (saving failing seeds as permanent regressions).
- Test-first extensions in priority order:
  1. **Log Compaction & Snapshotting** (§7 `InstallSnapshot` RPC + `StateMachine.snapshot()`/`restore()`).
  2. **ReadIndex / Check-Quorum** (Dissertation §6.4 / §9.6 quorum-heartbeat linearizable reads without logging).
  3. **Dynamic Membership Changes** (Dissertation §4 + 2015 Erratum: commit current-term entry before proposing config change).

---

## 4. Raft Failure Scenario Matrix

| Category | Scenarios | Expected Behavior / Invariant |
| :--- | :--- | :--- |
| **Leader Election & Pre-Vote** | Initial 3/5-node election; forced split vote & recovery; partitioned node attempts Pre-Vote without incrementing term. | **Election Safety** (≤ 1 leader per term); no term inflation from isolated followers. |
| **Log Up-to-Dateness (§5.4.1)** | Higher last log term + shorter log beats lower term + longer log; equal term requires ≥ last index; no double-vote per `(node, term)`. | **Leader Completeness**. |
| **Stale Leader & Term Discovery** | Deposed leader reconnects, receives higher term reply, steps down; rejects stale `AppendEntries`. | No split-brain commits; pending proposals fail with `LeadershipLostError`. |
| **Network Faults** | Drops (10–30%), random delays/reordering, stale RPC replies, duplicate `RequestVote`/`AppendEntries`. | Idempotent handling; stale responses ignored; progress with majority. |
| **Symmetric & Asymmetric Partitions** | 5-node 3 vs 2; 3-node 1/1/1; leader isolated; one-way drops `L → F1` with `F1 → L` blocked. | Minority never commits; **Pre-Vote** preserves majority availability under one-way disruptions; full convergence after heal. |
| **Log Conflicts & Figure 7** | Figure 7 (a)–(f); stale shorter `AppendEntries` prefix arriving after newer entries; `XLen`/`XTerm`/`XIndex` fast backtrack. | Never truncates already-matching newer suffix; **Log Matching**. |
| **Figure 8 Commit Rule (§5.4.2)** | Leader in term 4 replicates term-2 entry to majority without committing it until a term-4 entry reaches majority. | Old-term entries committed only indirectly. |
| **Crash & Restart** | Abrupt kill/restart of followers, leader, rolling restarts; verify atomic `persist()` before reply. | No double-voting after restart; committed entries survive and replay cleanly. |
| **Client & Linearizability (§8)** | Follower redirect; leader crash after commit before reply + retry (`CAS`/`PUT`/`DELETE`); stale read attempt before `last_applied`. | Exact at-most-once mutations; per-key **Linearizability**. |
| **Async Lifecycle & Backpressure** | Rapid concurrent submits; stalled/dead peer outbound queue saturation; `stop()` during active election/persist. | Zero leaked tasks; dead peer never blocks leader actor. |

---

## 5. Completion Status

All planned phases are implemented and verified:
- **Phase 0 & Phase 1:** Python 3.12 toolchain, Raft contracts, linearizable `kv_app`, `FakeRaftCluster`, unit/negative/integration/Hypothesis tests.
- **Phase 2/3 Slices 1–4:** Synchronous DES simulator, mutation-tested Figure 3 `RaftInvariantMonitor`, sans-I/O `RaftCore` (elections, Pre-Vote, replication, leader `NOOP`, fast conflict backtracking, Figure 7, Figure 8, partitions, crash/restart, read barriers), single-actor `asyncio` `RaftNode`, atomic CRC32 `FileWalStorage`, length-prefixed `AsyncioTcpTransport`, per-key `LinearizabilityChecker`, and real-Raft E2E `kv_app` integration.
- **Phase 4A:** Log Compaction & Snapshotting (§7 / Figure 13 `InstallSnapshot`, on-disk WAL shrink, `KVStateMachine` session-preserving snapshots, automatic threshold & on-demand compaction).
- **Phase 4B:** Single-server Dynamic Membership Changes (Dissertation §4.1 + July 2015 Erratum, `join=True` joining nodes, leader self-removal §4.2.2, snapshot voter persistence).
- **Phase 4C:** Zero-log-write ReadIndex (§6.4 with `heartbeat_ctx`) and Check-Quorum (§9.6 isolated leader self-step-down).
- **Phase 4D:** Large-scale seeded DES chaos fuzzing + dynamic membership/snapshot chaos + Hypothesis shrinking fault-schedule fuzzer (`tests/raft/test_simulation_fuzz.py`).
- **Post-Phase-4 Additions:**
  - **Packaging & Repository Polish:** moved sample KV app from `src/kv_app/` to `examples/kv_app/` so wheels ship only `raft/` (+ PEP 561 `py.typed` and MIT `LICENSE`), moved `PLAN.md` to `docs/PLAN.md`.
  - **Performance & Throughput:** AppendEntries pipelining (`pipeline=True`, `max_inflight_msgs`), opportunistic group-commit batching (`max_batch_size`, `ClientProposalBatchEvent`), per-RPC entry/byte caps, and load/latency benchmark (`examples/benchmark.py`).
  - **Additional Storage & Transport Backends:** rolling `SegmentedWalStorage` with prefix-segment deletion (`src/raft/storage/segmented_wal.py`) and `AsyncioUdpTransport` with CRC32 framing and automatic fragmentation/reassembly (`src/raft/transport/udp.py`).
  - **Hardening & Refactor:** decomposed `RaftCore` internals (`events.py`, `_state.py`, `_serde.py`, `_wal_common.py`), leader-side chunked `InstallSnapshot`, disruptive non-voter `RequestVote` lease guard (§4.2.3), `StorageClosedError`, `RaftNode` async context manager & `is_leader`, and edge-case tests (`tests/raft/test_hardening_and_edge_cases.py`).
  - **Interactive & Distributed Examples:** single-process interactive CLI (`examples/demo_cli.py` with `readline` history), multi-process/multi-machine HTTP/JSON server + remote CLI (`examples/kv_server.py`, `examples/kv_cli.py`, `examples/kv_http.py`, `examples/cluster_local.json`), and real multi-process integration tests (`tests/app/test_multiprocess_cluster.py`).
  - **CI:** GitHub Actions workflow (`.github/workflows/ci.yml`) running `ruff`, `mypy --strict`, Python 3.12 & 3.13 `pytest` + branch coverage, and wheel build/import verification.

