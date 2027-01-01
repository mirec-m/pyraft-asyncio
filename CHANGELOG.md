# Changelog

All notable changes to `pyraft-asyncio` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (while `0.x`, minor versions may include small public API renames).

## [0.3.0] - 2027-01-01

### Changed
- **Breaking (Import Package Rename):** Renamed the top-level Python import package from `raft` to `pyraft_asyncio` (`from pyraft_asyncio import RaftNode`) to match the PyPI distribution name (`pip install pyraft-asyncio`) and avoid top-level namespace collisions on PyPI.
- Updated `README.md` with `pip install pyraft-asyncio` instructions and absolute GitHub URLs so links render cleanly on PyPI.
- Added `Changelog` URL and explicit `[tool.hatch.build.targets.sdist]` includes to `pyproject.toml`.

### Added
- Targeted tests for out-of-order and duplicate `InstallSnapshot` chunks (late duplicate chunk 0, mismatched/corrupt duplicate rejection, ahead-of-order gap leader restart, and multi-chunk DES transfer under heavy drop/duplicate/jitter) and shuffled/duplicate UDP datagram fragment reassembly.
- Automated PyPI Trusted Publishing (OIDC) GitHub Actions workflow (`.github/workflows/release.yml`) supporting both live PyPI releases and manual TestPyPI dry runs.

## [0.2.0] - 2026-12-29

### Changed
- **Breaking (`RaftCore` sans-I/O API):** Renamed `timer_id` to `timer_generation` on `ElectionTimeoutEvent`, `HeartbeatTimeoutEvent`, `ResetElectionTimerEffect`, and `ResetHeartbeatTimerEffect` to make it explicit that the field is a monotonically increasing generation counter used to ignore stale timer callbacks rather than an immutable entity ID.

### Documentation
- Added thorough, plain-English docstrings and inline comments across all library modules (`src/raft/`), the test harness and full test suite (`tests/`), and all runnable examples (`examples/`), covering sans-I/O `step()` / `_StepContext`, snapshotting and crash-safe WAL compaction, stop-and-wait `InstallSnapshot` chunking vs. UDP fragment reassembly, ReadIndex read barriers, Check-Quorum, pipelining/batching, and Raft Figure 3 safety invariants.
- Added a **How to Read This Codebase** reading-order guide to `README.md`.

## [0.1.0] - 2026-12-28

### Added
- Pure sans-I/O deterministic `RaftCore` implementing leader election, Pre-Vote (§9.6), Check-Quorum (§9.6), log replication with optimistic pipelining and group-commit batching, Figure 8 commit safety (§5.4.2), zero-log linearizable ReadIndex reads (§6.4), chunked `InstallSnapshot` log compaction (§7 / Figure 13), and single-server dynamic membership changes (§4.1 + July 2015 erratum).
- Single-actor `asyncio` runtime (`RaftNode`) with strict Persist-Before-Send and Persist-Before-Restore ordering.
- Durable CRC32-checksummed storage backends (`FileWalStorage`, `SegmentedWalStorage`, and `InMemoryStorage`) and non-blocking transports (`AsyncioTcpTransport` and `AsyncioUdpTransport` with automatic fragmentation/reassembly).
- Deterministic Discrete-Event Simulator (DES), Figure 3 safety invariant monitor (mutation-tested), Wing & Gong linearizability checker, and 317 automated unit, integration, multi-process, and seeded chaos-fuzzing tests.
- Runnable sample replicated Key-Value store (`examples/kv_app/`), single-process interactive CLI (`examples/demo_cli.py`), multi-process/multi-machine HTTP cluster (`examples/kv_server.py`, `examples/kv_cli.py`), load benchmark (`examples/benchmark.py`), and GitHub Actions CI.
