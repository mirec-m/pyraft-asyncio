"""Load and latency benchmark for pyraft-asyncio (writes, ReadIndex reads, and KV client).

Run directly from the repository root:

    .venv/bin/python examples/benchmark.py
    .venv/bin/python examples/benchmark.py --compare
    .venv/bin/python examples/benchmark.py --transport udp --ops 400 --concurrency 1,16,64
    .venv/bin/python examples/benchmark.py --storage wal-fsync --ops 200 --concurrency 1,16
    .venv/bin/python examples/benchmark.py --storage segmented-fsync --ops 200 --concurrency 1,16

Measures throughput (ops/sec) and p50 / p95 / p99 latencies (ms) across a live local TCP or
UDP Raft cluster. Use ``--compare`` to benchmark baseline (``pipeline=False, max_batch=1``)
against pipelined + batched (``pipeline=True, max_batch=64``) back-to-back.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Allow running directly via `python examples/benchmark.py` without setting PYTHONPATH.
_EXAMPLES_DIR = str(Path(__file__).resolve().parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from kv_app import KVClient, KVNode, KVStateMachine  # noqa: E402
from raft import (  # noqa: E402
    AsyncioTcpTransport,
    AsyncioUdpTransport,
    FileWalStorage,
    InMemoryStorage,
    NodeId,
    RaftConfig,
    RaftNode,
    Role,
    SegmentedWalStorage,
)
from raft.interfaces import Storage  # noqa: E402

StorageMode = Literal["memory", "wal-nofsync", "wal-fsync", "segmented-nofsync", "segmented-fsync"]
TransportMode = Literal["tcp", "udp"]
BenchTransport = AsyncioTcpTransport | AsyncioUdpTransport


@dataclass(frozen=True, slots=True)
class BenchResult:
    """Summary metrics for a single benchmark scenario."""

    name: str
    concurrency: int
    ops: int
    elapsed_s: float
    ops_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    dropped_rpcs: int


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = math.ceil((pct / 100.0) * len(sorted_values)) - 1
    idx = max(0, min(idx, len(sorted_values) - 1))
    return sorted_values[idx]


def _summarize(
    name: str,
    concurrency: int,
    latencies_ms: list[float],
    elapsed_s: float,
    dropped_rpcs: int,
) -> BenchResult:
    ordered = sorted(latencies_ms)
    ops = len(ordered)
    ops_per_sec = ops / elapsed_s if elapsed_s > 0 else 0.0
    return BenchResult(
        name=name,
        concurrency=concurrency,
        ops=ops,
        elapsed_s=elapsed_s,
        ops_per_sec=ops_per_sec,
        p50_ms=_percentile(ordered, 50.0),
        p95_ms=_percentile(ordered, 95.0),
        p99_ms=_percentile(ordered, 99.0),
        dropped_rpcs=dropped_rpcs,
    )


class _BenchCluster:
    """Self-contained local TCP Raft cluster for repeatable load tests."""

    def __init__(
        self,
        *,
        num_nodes: int,
        storage_mode: StorageMode,
        config: RaftConfig,
        transport_mode: TransportMode = "tcp",
        max_queue_size: int = 2048,
    ) -> None:
        self.node_ids: tuple[NodeId, ...] = tuple(f"n{i}" for i in range(1, num_nodes + 1))
        self.storage_mode = storage_mode
        self.transport_mode = transport_mode
        self.config = config
        self._max_queue_size = max_queue_size
        self._tmp_dir: Path | None = None
        self.transports: dict[NodeId, BenchTransport] = {}
        self.storages: dict[NodeId, Storage] = {}
        self.sms: dict[NodeId, KVStateMachine] = {}
        self.raft_nodes: dict[NodeId, RaftNode] = {}
        self.kv_nodes: dict[NodeId, KVNode] = {}

    async def start(self) -> NodeId:
        if self.storage_mode != "memory":
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="pyraft-bench-"))

        for nid in self.node_ids:
            transport: BenchTransport
            if self.transport_mode == "udp":
                transport = AsyncioUdpTransport(
                    nid,
                    "127.0.0.1",
                    0,
                    {},
                    max_recv_queue_size=self._max_queue_size,
                )
            else:
                transport = AsyncioTcpTransport(
                    nid,
                    "127.0.0.1",
                    0,
                    {},
                    max_queue_size=self._max_queue_size,
                )
            await transport.start()
            self.transports[nid] = transport

        for nid, transport in self.transports.items():
            for peer_id, peer_t in self.transports.items():
                if peer_id != nid:
                    transport.update_peer_addr(peer_id, ("127.0.0.1", peer_t.bound_port))

        for nid in self.node_ids:
            storage: Storage
            if self.storage_mode == "memory":
                storage = InMemoryStorage()
            elif self.storage_mode in ("segmented-nofsync", "segmented-fsync"):
                assert self._tmp_dir is not None
                storage = SegmentedWalStorage(
                    self._tmp_dir / nid,
                    fsync=(self.storage_mode == "segmented-fsync"),
                )
            else:
                assert self._tmp_dir is not None
                storage = FileWalStorage(
                    self._tmp_dir / nid,
                    fsync=(self.storage_mode == "wal-fsync"),
                )
            sm = KVStateMachine()
            peers = [p for p in self.node_ids if p != nid]
            rn = RaftNode(
                node_id=nid,
                peers=peers,
                state_machine=sm,
                storage=storage,
                transport=self.transports[nid],
                config=self.config,
            )
            await rn.start()
            self.storages[nid] = storage
            self.sms[nid] = sm
            self.raft_nodes[nid] = rn
            self.kv_nodes[nid] = KVNode(nid, rn, sm)

        # Wait for a leader to finish its election + initial NOOP commit.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            for nid, rn in self.raft_nodes.items():
                st = rn.status()
                if st.role is Role.LEADER and st.commit_index >= 1:
                    return nid
            await asyncio.sleep(0.01)
        raise RuntimeError("Benchmark cluster failed to elect a leader within 5s")

    def total_dropped_rpcs(self) -> int:
        return sum(t.dropped_count for t in self.transports.values())

    async def stop(self) -> None:
        for rn in self.raft_nodes.values():
            await rn.stop()
        for t in self.transports.values():
            await t.stop()
        for s in self.storages.values():
            await s.close()
        if self._tmp_dir is not None and self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir, ignore_errors=True)


async def run_kv_write_bench(
    cluster: _BenchCluster,
    *,
    ops: int,
    concurrency: int,
    payload_bytes: int,
) -> BenchResult:
    """Run ``ops`` replicated KV puts across ``concurrency`` independent client sessions."""
    payload = b"x" * payload_bytes
    clients = [
        KVClient(cluster.kv_nodes, max_retries=10, retry_delay=0.02, request_timeout=5.0)
        for _ in range(concurrency)
    ]
    # Warm up leader hint on each client so setup doesn't skew latency percentiles.
    await asyncio.gather(*(c.put(f"warmup-{i}", payload) for i, c in enumerate(clients)))

    latencies_ms: list[float] = []
    next_op = 0
    dropped_before = cluster.total_dropped_rpcs()

    async def worker(worker_idx: int) -> None:
        nonlocal next_op
        client = clients[worker_idx]
        while True:
            if next_op >= ops:
                return
            op_id = next_op
            next_op += 1
            t0 = time.perf_counter()
            await client.put(f"k-{op_id % 128}", payload)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(concurrency)))
    elapsed = time.perf_counter() - t_start
    dropped = cluster.total_dropped_rpcs() - dropped_before
    return _summarize("kv_put", concurrency, latencies_ms, elapsed, dropped)


async def run_read_index_bench(
    cluster: _BenchCluster,
    *,
    ops: int,
    concurrency: int,
) -> BenchResult:
    """Run ``ops`` linearizable KV gets (ReadIndex) across ``concurrency`` tasks."""
    client = KVClient(cluster.kv_nodes, max_retries=10, retry_delay=0.02, request_timeout=5.0)
    await client.put("bench-read-key", b"value")

    latencies_ms: list[float] = []
    next_op = 0
    dropped_before = cluster.total_dropped_rpcs()

    async def worker() -> None:
        nonlocal next_op
        while True:
            if next_op >= ops:
                return
            next_op += 1
            t0 = time.perf_counter()
            val = await client.get("bench-read-key")
            assert val is not None
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - t_start
    dropped = cluster.total_dropped_rpcs() - dropped_before
    return _summarize("kv_get(ReadIndex)", concurrency, latencies_ms, elapsed, dropped)


async def run_suite(
    *,
    num_nodes: int,
    storage_mode: StorageMode,
    ops: int,
    concurrencies: list[int],
    payload_bytes: int,
    config: RaftConfig,
    transport_mode: TransportMode = "tcp",
) -> list[BenchResult]:
    results: list[BenchResult] = []
    for conc in concurrencies:
        cluster = _BenchCluster(
            num_nodes=num_nodes,
            storage_mode=storage_mode,
            config=config,
            transport_mode=transport_mode,
        )
        await cluster.start()
        try:
            results.append(
                await run_kv_write_bench(
                    cluster,
                    ops=ops,
                    concurrency=conc,
                    payload_bytes=payload_bytes,
                )
            )
            results.append(
                await run_read_index_bench(
                    cluster,
                    ops=ops,
                    concurrency=conc,
                )
            )
        finally:
            await cluster.stop()
    return results


def format_results(title: str, results: list[BenchResult]) -> str:
    header = (
        f"{'WORKLOAD':<19} {'CONC':>4} {'OPS':>5} {'TIME(s)':>7} "
        f"{'OPS/SEC':>9} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} {'DROPS':>5}"
    )
    sep = "-" * len(header)
    lines = [title, header, sep]
    for r in results:
        lines.append(
            f"{r.name:<19} {r.concurrency:>4} {r.ops:>5} {r.elapsed_s:>7.2f} "
            f"{r.ops_per_sec:>9.1f} {r.p50_ms:>8.2f} {r.p95_ms:>8.2f} "
            f"{r.p99_ms:>8.2f} {r.dropped_rpcs:>5}"
        )
    return "\n".join(lines)


def format_comparison(
    baseline: list[BenchResult],
    optimized: list[BenchResult],
) -> str:
    """Format a side-by-side speedup table comparing baseline vs pipelined+batched."""
    header = (
        f"{'WORKLOAD':<19} {'CONC':>4} {'BASE ops/s':>11} {'OPT ops/s':>11} "
        f"{'SPEEDUP':>8} {'P50(ms) BASE->OPT':>19}"
    )
    sep = "-" * len(header)
    lines = ["Comparison (baseline vs pipelined+batched):", header, sep]
    for b, p in zip(baseline, optimized, strict=True):
        speedup = p.ops_per_sec / b.ops_per_sec if b.ops_per_sec > 0 else 0.0
        p50_pair = f"{b.p50_ms:.2f} -> {p.p50_ms:.2f}"
        lines.append(
            f"{b.name:<19} {b.concurrency:>4} {b.ops_per_sec:>11.1f} {p.ops_per_sec:>11.1f} "
            f"{speedup:>7.2f}x {p50_pair:>19}"
        )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load & latency benchmark for pyraft-asyncio.")
    parser.add_argument("--nodes", type=int, default=3, help="Cluster size (default: 3).")
    parser.add_argument(
        "--transport",
        choices=("tcp", "udp"),
        default="tcp",
        help="Network transport protocol (default: tcp).",
    )
    parser.add_argument(
        "--storage",
        choices=("memory", "wal-nofsync", "wal-fsync", "segmented-nofsync", "segmented-fsync"),
        default="memory",
        help="Storage backend mode (default: memory).",
    )
    parser.add_argument(
        "--ops",
        type=int,
        default=400,
        help="Operations per scenario (default: 400).",
    )
    parser.add_argument(
        "--concurrency",
        type=str,
        default="1,16,64",
        help="Comma-separated concurrency levels (default: 1,16,64).",
    )
    parser.add_argument(
        "--payload-bytes",
        type=int,
        default=64,
        help="Value payload size in bytes (default: 64).",
    )
    parser.add_argument(
        "--pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable AppendEntries pipelining (default: --pipeline).",
    )
    parser.add_argument(
        "--max-inflight",
        type=int,
        default=64,
        help="Max unacknowledged pipelined AppendEntries per peer (default: 64).",
    )
    parser.add_argument(
        "--max-batch",
        type=int,
        default=64,
        help="Max client proposals coalesced into one group-commit batch (1 = off, default: 64).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare baseline (no pipeline/batch) vs pipelined+batched side-by-side.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]

    if args.compare:
        base_cfg = RaftConfig(
            heartbeat_interval_ms=50,
            election_timeout_min_ms=200,
            election_timeout_max_ms=400,
            pipeline=False,
            max_batch_size=1,
        )
        opt_cfg = RaftConfig(
            heartbeat_interval_ms=50,
            election_timeout_min_ms=200,
            election_timeout_max_ms=400,
            pipeline=True,
            max_inflight_msgs=args.max_inflight,
            max_batch_size=args.max_batch,
        )
        base_res = asyncio.run(
            run_suite(
                num_nodes=args.nodes,
                storage_mode=args.storage,
                ops=args.ops,
                concurrencies=concurrencies,
                payload_bytes=args.payload_bytes,
                config=base_cfg,
                transport_mode=args.transport,
            )
        )
        opt_res = asyncio.run(
            run_suite(
                num_nodes=args.nodes,
                storage_mode=args.storage,
                ops=args.ops,
                concurrencies=concurrencies,
                payload_bytes=args.payload_bytes,
                config=opt_cfg,
                transport_mode=args.transport,
            )
        )
        print(
            format_results(
                f"Baseline (nodes={args.nodes}, transport={args.transport}, "
                f"storage={args.storage}, pipeline=False, max_batch=1)",
                base_res,
            )
        )
        print()
        print(
            format_results(
                f"Optimized (nodes={args.nodes}, transport={args.transport}, "
                f"storage={args.storage}, pipeline=True, "
                f"max_inflight={args.max_inflight}, max_batch={args.max_batch})",
                opt_res,
            )
        )
        print()
        print(format_comparison(base_res, opt_res))
        return

    config = RaftConfig(
        heartbeat_interval_ms=50,
        election_timeout_min_ms=200,
        election_timeout_max_ms=400,
        pipeline=args.pipeline,
        max_inflight_msgs=args.max_inflight,
        max_batch_size=args.max_batch,
    )
    results = asyncio.run(
        run_suite(
            num_nodes=args.nodes,
            storage_mode=args.storage,
            ops=args.ops,
            concurrencies=concurrencies,
            payload_bytes=args.payload_bytes,
            config=config,
            transport_mode=args.transport,
        )
    )
    print(
        format_results(
            f"pyraft-asyncio benchmark (nodes={args.nodes}, transport={args.transport}, "
            f"storage={args.storage}, payload={args.payload_bytes}B, "
            f"pipeline={args.pipeline}, max_batch={args.max_batch})",
            results,
        )
    )


if __name__ == "__main__":
    main()
