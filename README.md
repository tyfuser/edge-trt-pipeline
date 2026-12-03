<div align="center">

# edge-trt-pipeline

**Deterministic, lock-free C++17 real-time edge inference & teleoperation control runtime for embodied AI robotics.**

[![C++17 CI](https://github.com/tyfuser/edge-trt-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/edge-trt-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://isocpp.org/)

[Overview](#overview) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart)

</div>

<p align="center">
  <img src="docs/latency_chart.png" width="96%" alt="Lock-Free SPSC vs std::mutex p99 handoff latency and 3-stage pipeline DropOldest vs DropNewest backpressure" />
</p>

---

## Overview

`edge-trt-pipeline` is a zero-dependency C++17 real-time concurrency & control runtime built to isolate two core failure modes in 60–120 FPS edge robotics pipelines:
1. **Queue & Lock Jitter:** Replaces `std::mutex` queues with cache-line-aligned (`alignas(128)` on ARM64 / `alignas(64)` on x86_64) lock-free SPSC rings (**318.3 M ops/s**, **79× lower p99**) and `DropOldest` backpressure (**9.5× lower p99** under simulated 12 ms inference overload).
2. **Multi-Operator Command Races:** `ControlLeaseMutex` enforces constant-time token auth, monotonic TTL leases, priority preemption (`SafetyEStop > LocalTeleop > CloudVLA`), and 64-bit fencing epochs at **33.8 M auth/sec**. *(Note: inference pacing uses a configurable `MockTensorRTBackend` so the runtime builds and benchmarks deterministically on any C++17 host without GPU drivers.)*

---

## Architecture

```mermaid
flowchart LR
    subgraph Pool["Zero-Copy Pre-Allocated FrameSlot Pool (Fixed N Slots, 0 Hot-Path Allocations)"]
        direction LR
        S1["Stage 1: Capture & Preproc<br/>(60 / 120 FPS Pacing)"]
        Q1[["Lock-Free SPSC Ring<br/>alignas(kCacheLineSize)<br/>128B ARM64 / 64B x86_64"]]
        S2["Stage 2: Async TRT / ONNX<br/>Backend (DropOldest / DropNewest)"]
        Q2[["Lock-Free SPSC Ring<br/>alignas(kCacheLineSize)<br/>128B ARM64 / 64B x86_64"]]
        S3["Stage 3: Control Loop<br/>(authorize_command · Safe-Zero on Deny<br/>+ Lock-Free Atomic Histograms)"]

        S1 --> Q1 --> S2 --> Q2 --> S3
        S2 -. "SPSC free-slot return (stale)" .-> S1
        S3 -. "SPSC free-slot return (done)" .-> S1
    end

    subgraph Auth["Multi-Client Control-Authority Gate"]
        OP1["SafetyEStop (P100 · Latching)<br/>Explicit clear_estop() Required"]
        OP2["LocalTeleop (P40)"]
        OP3["CloudVLA (P20)"]
        LM["ControlLeaseMutex<br/>Token Auth · Monotonic TTL<br/>Priority Preemption · 64-bit Fencing Epoch"]

        OP1 --> LM
        OP2 --> LM
        OP3 --> LM
    end

    LM -->|"Per-Frame authorize_command()<br/>Deny/E-Stop -> Zero Output + unauthorized_drops_"| S3
```

---

## Core Components

| Component | Files | Key Systems Engineering Properties |
|---|---|---|
| **Lock-Free SPSC Ring Buffer** | [`spsc_ring_buffer.hpp`](cpp/include/spsc_ring_buffer.hpp) | Cache-line-aligned (`alignas(kCacheLineSize)`: `128B` on ARM64 / Apple Silicon, `64B` on x86_64) producer/consumer states; zero mutexes; strict `memory_order_acquire`/`release`; cached remote indices to avoid cross-core cache-line bouncing; power-of-2 bitmask indexing. |
| **Control-Authority Lease Mutex** | [`control_lease_mutex.hpp`](cpp/include/control_lease_mutex.hpp), [`control_lease_mutex.cpp`](cpp/src/control_lease_mutex.cpp) | Eliminates concurrent multi-operator command races via constant-time token auth, monotonic `steady_clock` TTL leases, heartbeat renewal, strict priority preemption (`SafetyEStop > LocalTeleop > RemoteTeleop > CloudVLA > AutonomousPolicy`), strictly latching `SafetyEStop` (never auto-expires; requires explicit `clear_estop()`), and monotonic 64-bit fencing epochs incremented on every acquisition, preemption, expiry, and release. |
| **3-Stage Async Edge Pipeline** | [`async_pipeline.hpp`](cpp/include/async_pipeline.hpp), [`async_pipeline.cpp`](cpp/src/async_pipeline.cpp) | `Capture -> Async TRT/ONNX -> Control` connected exclusively by lock-free SPSC rings (including separate SPSC free-slot return channels); zero-copy pre-allocated `FrameSlot` pool; wired `ControlLeaseMutex` per-frame gate in `control_loop()` (zeroing actuator output and incrementing `unauthorized_drops_` on deny or E-Stop); `DropOldest` freshness-first backpressure; lock-free atomic latency histograms (`p50 / p95 / p99 / p99.9`); atomic `start()`/`stop()` lifecycle state machine. |

---

## Benchmarks

Measured on **Apple M4 (10-core ARM64)**, **Apple Clang 21.0.0**, compiled with `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -pthread` via `make bench`.

### 1. Queue Microbenchmark: Lock-Free SPSC vs `std::mutex + std::deque`
*5,000,000 sustained 2-thread transfers (throughput) + 200,000 cross-thread ping-pong handoffs (one-way latency = RTT / 2).*

| Queue Implementation | Throughput (M ops/s) | ns / op | p50 (ns) | p95 (ns) | p99 (ns) | p99.9 (ns) |
|---|---:|---:|---:|---:|---:|---:|
| **Lock-Free SPSC (`alignas(128)` ARM64 / `alignas(64)` x86_64)** | **318.25** | **3.1** | **41.5** | **62.5** | **62.5** | **229.0** |
| `std::mutex + std::deque` | 8.67 | 115.4 | 250.0 | 2,896.0 | 4,937.5 | 15,667.0 |

> **36.73× higher throughput** and **79.00× lower p99 transfer latency** (68.4× lower p99.9) with zero lock contention.

### 2. `ControlLeaseMutex` Hot-Path Command Authorization
*500,000 consecutive `authorize_command()` calls (constant-time token verification + monotonic TTL check + 64-bit fencing epoch validation).*

- **Throughput**: **33.76 M auth/sec** (**29.6 ns/op**)

### 3. 3-Stage Real-Time `AsyncPipeline` (Capture → Simulated 2 ms / 12 ms TRT Backend → Control)

| Scenario | Effective FPS | Drop Rate | Inference p50 (µs) | E2E p50 (µs) | E2E p95 (µs) | E2E p99 (µs) | E2E p99.9 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **60 FPS Nominal** (2 ms TRT) | 60.3 | 0.0% | 2,316.0 | 2,440.0 | 2,510.0 | 2,542.0 | 2,544.0 |
| **120 FPS Nominal** (2 ms TRT) | 120.4 | 0.0% | 2,315.0 | 2,425.0 | 2,481.0 | 2,502.0 | 2,906.0 |
| **120 FPS Overload — `DropOldest`** (12 ms TRT) | 74.4 | 37.8% | 13,230.0 | 17,270.0 | 22,540.0 | **23,350.0** | **23,380.0** |
| **120 FPS Overload — `DropNewest` (FIFO)** (12 ms TRT) | 73.1 | 30.6% | 14,130.0 | 222,289.5 | 222,289.5 | 222,289.5 | 222,289.5 |

> Under inference overload (12 ms > 8.33 ms frame budget), **`DropOldest` keeps end-to-end p99 latency bounded at ~23.4 ms** by shedding stale queued frames immediately, whereas naive FIFO (`DropNewest`) suffers nearly **10× latency inflation (>222 ms)** across the 16-slot buffer.

---

## Quickstart

Zero external dependencies — requires only a C++17 compiler (`g++` or `clang++`) and `make`.

```bash
git clone https://github.com/tyfuser/edge-trt-pipeline.git
cd edge-trt-pipeline

# Build all binaries with strict warnings
make all

# Run unit & concurrency stress tests (1M-item SPSC, lease preemption/TTL, zero-leak pipeline)
make test

# Run reproducible queue, lease, and 3-stage pipeline benchmarks
make bench
```

### Docker (Ubuntu 24.04 + GCC)

```bash
docker build -t edge-trt-pipeline .
docker run --rm edge-trt-pipeline
```

---

## Verification & Stress Tests

`make test` executes 8 deterministic & multi-threaded stress suites in [`cpp/tests/test_pipeline.cpp`](cpp/tests/test_pipeline.cpp):
1. `test_spsc_basic_and_move_only` — boundary conditions, multi-cycle wraparound, `alignof >= kCacheLineSize` (`128B` ARM64 / `64B` x86_64), move-only `std::unique_ptr` support.
2. `test_spsc_1m_lockfree_integrity` — 1,000,000 cross-thread sequential transfers verifying zero loss, duplication, or reordering.
3. `test_lease_auth_ttl_and_renewal` — token rejection, TTL bounds, heartbeat renewal, deterministic TTL expiry with epoch increment, explicit release with epoch increment, and stale fencing epoch rejection.
4. `test_lease_estop_latching_and_clear` — verifies `SafetyEStop` is strictly latching (survives past TTL, blocks `release()` and lower-priority clients, requires explicit `clear_estop()` by an authenticated `SafetyEStop` client).
5. `test_lease_preemption_and_concurrency` — strict priority preemption (`SafetyEStop` > `LocalTeleop` > `CloudVLA`) + 8-thread contention stress test.
6. `test_pipeline_e2e_zero_leak_and_latency` — 120 FPS end-to-end run asserting monotonic frame ordering, 100% `FrameSlot` conservation (`16/16` reclaimed, zero leaks), and histogram invariants.
7. `test_pipeline_drop_oldest_backpressure` — overload test confirming stale frame shedding, bounded E2E p99, and zero slot leaks.
8. `test_pipeline_lease_authorization_and_estop` — end-to-end wired `ControlLeaseMutex` authorization in `control_loop()`, safe-zeroing and `unauthorized_drops_` under latched `SafetyEStop`, concurrent live `metrics()`/`available_free_slots()`, and concurrent `stop()` lifecycle safety.

---

## License

MIT License — Copyright (c) 2026 Yifan Tang. See [LICENSE](LICENSE).
