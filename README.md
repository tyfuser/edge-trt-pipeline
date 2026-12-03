<div align="center">

# edge-trt-pipeline

**Deterministic, lock-free C++17 real-time edge inference & teleoperation control runtime for embodied AI robotics.**

[![C++17 CI](https://github.com/tyfuser/edge-trt-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/edge-trt-pipeline/actions/workflows/ci.yml)
[![Interactive Visualizer](https://img.shields.io/badge/Live%20Visualizer-GitHub%20Pages-38bdf8.svg)](https://tyfuser.github.io/edge-trt-pipeline/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Standard](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://isocpp.org/)

[**▶ Interactive Replay Visualizer**](https://tyfuser.github.io/edge-trt-pipeline/) · [Overview](#overview) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quickstart](#quickstart)

</div>

<p align="center">
  <img src="docs/latency_chart.png" width="96%" alt="Lock-Free SPSC vs std::mutex p99 handoff latency and 3-stage pipeline DropOldest vs DropNewest backpressure" />
</p>

---

## Overview

`edge-trt-pipeline` is a zero-dependency C++17 real-time concurrency & control runtime built to isolate three core failure modes in 60–120 FPS edge robotics pipelines:
1. **Queue & Lock Jitter:** Replaces mutex queues with cache-line-aligned (`alignas(128)` on ARM64 / `alignas(64)` on x86_64) lock-free SPSC rings (**199.5 M ops/s**, **69.4× lower p99** vs. a pre-allocated zero-alloc `std::mutex` ring) and `DropOldest` backpressure (**8.6× lower p99** under simulated 12 ms inference overload).
2. **Multi-Operator Command Races:** `ControlLeaseMutex` enforces constant-time token auth, monotonic TTL leases, priority preemption (`SafetyEStop > LocalTeleop > CloudVLA`), and 64-bit fencing epochs — publishing a wait-free seqlock `PublishedLeaseState` so `AsyncPipeline::control_loop()` authorizes every frame via `authorize_fast()` at **805.0 M auth/sec (1.2 ns/op)** with zero locks and zero heap allocations.
3. **Fail-Safe Actuator Dispatch & Watchdog:** On lease denial, latched `SafetyEStop`, or inference stall (`control_watchdog_ms`, default `50 ms`), `control_loop()` explicitly zeroes `action_output`, flags `estop_active` / `watchdog_triggered`, and **always** dispatches the zero-torque frame to `control_cb_` so physical actuators never hold stale nonzero torque.

> **Backend Note (`MockTensorRTBackend` vs. Production TRT / ONNX Runtime):**
> By default, benchmarks and CI run against [`MockTensorRTBackend`](cpp/include/inference_backend.hpp) — a **deterministic latency-profile simulator** for CI, macOS, and CPU-only hosts without GPU drivers (it performs real stride-1 reads across the zero-copy `FrameSlot::tensor_buffer` and paces to a configurable latency). For production GPU/NPU deployment, [`cpp/include/inference_backend.hpp`](cpp/include/inference_backend.hpp) provides optional zero-copy adapters behind `-DEDGE_TRT_ENABLE_ORT` (`OnnxRuntimeBackend` via `Ort::IoBinding`) and `-DEDGE_TRT_ENABLE_TRT` (`TensorRTBackend` via `setTensorAddress` + `enqueueV3`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Pool["Zero-Copy Pre-Allocated FrameSlot Pool (Fixed N Slots, 0 Hot-Path Allocations)"]
        direction LR
        S1["Stage 1: Capture & Preproc<br/>(60 / 120 FPS Pacing)"]
        Q1[["Lock-Free SPSC Ring<br/>alignas(kCacheLineSize)<br/>128B ARM64 / 64B x86_64"]]
        S2["Stage 2: Async TRT / ONNX<br/>or MockTensorRTBackend Simulator<br/>(DropOldest / DropNewest)"]
        Q2[["Lock-Free SPSC Ring<br/>alignas(kCacheLineSize)<br/>128B ARM64 / 64B x86_64"]]
        S3["Stage 3: Control Loop<br/>(Wait-Free Seqlock authorize_fast<br/>+ 50ms Watchdog -> Always Dispatch 0.0 N·m on Fault)"]

        S1 --> Q1 --> S2 --> Q2 --> S3
        S2 -. "SPSC free-slot return (stale)" .-> S1
        S3 -. "SPSC free-slot return (done)" .-> S1
    end

    subgraph Auth["Multi-Client Control-Authority Gate"]
        OP1["SafetyEStop (P100 · Latching)<br/>Explicit clear_estop() Required"]
        OP2["LocalTeleop (P40)"]
        OP3["CloudVLA (P20)"]
        LM["ControlLeaseMutex<br/>Cold-Path Mutex Auth + Wait-Free Seqlock<br/>PublishedLeaseState (epoch · holder_hash · deadline · estop)"]

        OP1 --> LM
        OP2 --> LM
        OP3 --> LM
    end

    LM -->|"Wait-Free authorize_fast() (1.2 ns/op)<br/>Deny / E-Stop / Watchdog -> Zero Output + Dispatch control_cb_"| S3
```

---

## Core Components

| Component | Files | Key Systems Engineering Properties |
|---|---|---|
| **Lock-Free SPSC Ring Buffer** | [`spsc_ring_buffer.hpp`](cpp/include/spsc_ring_buffer.hpp) | Cache-line-aligned (`alignas(kCacheLineSize)`: `128B` on ARM64 / Apple Silicon, `64B` on x86_64) producer/consumer states; zero mutexes; strict `memory_order_acquire`/`release`; cached remote indices to avoid cross-core cache-line bouncing; power-of-2 bitmask indexing; race-safe clamped `size_approx()`. |
| **Control-Authority Lease Mutex + Seqlock** | [`control_lease_mutex.hpp`](cpp/include/control_lease_mutex.hpp), [`control_lease_mutex.cpp`](cpp/src/control_lease_mutex.cpp) | Constant-time token auth, monotonic `steady_clock` TTL leases, heartbeat renewal, strict priority preemption (`SafetyEStop > LocalTeleop > RemoteTeleop > CloudVLA > AutonomousPolicy`), strictly latching `SafetyEStop` (requires explicit `clear_estop()`), 64-bit fencing epochs, and a C++17 / TSan-clean wait-free seqlock (`PublishedLeaseState` + `authorize_fast()`) for zero-lock, zero-alloc control-loop authorization. |
| **Pluggable Inference Backends** | [`inference_backend.hpp`](cpp/include/inference_backend.hpp) | `IInferenceBackend` interface with `MockTensorRTBackend` (deterministic latency-profile simulator for CI/Mac) plus `#ifdef EDGE_TRT_ENABLE_ORT` (`Ort::IoBinding`) and `#ifdef EDGE_TRT_ENABLE_TRT` (`enqueueV3`) zero-copy `FrameSlot` pointer-binding adapters. |
| **3-Stage Async Edge Pipeline** | [`async_pipeline.hpp`](cpp/include/async_pipeline.hpp), [`async_pipeline.cpp`](cpp/src/async_pipeline.cpp) | `Capture -> Async Infer -> Control` connected exclusively by lock-free SPSC rings; zero-copy pre-allocated `FrameSlot` pool; wait-free seqlock auth in `control_loop()`; **fail-safe zero-torque dispatch** on E-Stop/deny and configurable `control_watchdog_ms` stall detection; `DropOldest` freshness-first backpressure; consistent snapshotted atomic latency histograms (`p50 / p95 / p99 / p99.9`). |

---

## Benchmarks

Measured on **Apple M4 (10-core ARM64)**, **Apple Clang 21.0.0**, compiled with `-std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -pthread` via `make bench`.

### 1. Queue Microbenchmark: Lock-Free SPSC vs. Pre-Allocated `std::mutex` Ring Buffer
*Apples-to-apples 2-thread producer/consumer comparison with **zero heap allocations per push/pop**: 5,000,000 sustained transfers (throughput) + 200,000 cross-thread ping-pong handoffs (one-way latency = RTT / 2).*

| Queue Implementation | Throughput (M ops/s) | ns / op | p50 (ns) | p95 (ns) | p99 (ns) | p99.9 (ns) |
|---|---:|---:|---:|---:|---:|---:|
| **Lock-Free SPSC (`alignas(128)` ARM64 / `alignas(64)` x86_64)** | **199.48** | **5.0** | **42.0** | **62.5** | **83.5** | **167.0** |
| Pre-Allocated `std::mutex` Ring (`std::array`, 0-alloc) | 52.86 | 18.9 | 2,021.0 | 4,125.0 | 5,791.5 | 14,208.5 |

> **3.77× higher sustained throughput** and **69.36× lower p99 transfer latency** (85.1× lower p99.9) with zero lock contention.

### 2. `ControlLeaseMutex` Command Authorization
*500,000 full mutex `authorize_command()` calls vs. 2,000,000 wait-free seqlock `authorize_fast()` calls.*

| Authorization Path | Throughput (M auth/sec) | Latency (ns / op) | Hot-Path Properties |
|---|---:|---:|---|
| Cold / Full `authorize_command()` (mutex + constant-time token) | 34.46 | 29.0 | Full credential check & counters |
| **Hot-Path `authorize_fast()` (wait-free seqlock)** | **804.98** | **1.2** | **0 locks, 0 heap allocs, 0 string copies** |

### 3. 3-Stage Real-Time `AsyncPipeline` (Capture → Deterministic 2 ms / 12 ms `MockTensorRTBackend` → Control)

| Scenario | Effective FPS | Drop Rate | Inference p50 (µs) | E2E p50 (µs) | E2E p95 (µs) | E2E p99 (µs) | E2E p99.9 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **60 FPS Nominal** (2 ms simulated) | 60.3 | 0.0% | 2,000.0 | 2,170.0 | 2,966.0 | 2,975.0 | 2,979.0 |
| **120 FPS Nominal** (2 ms simulated) | 120.4 | 0.0% | 2,047.0 | 2,214.0 | 2,966.0 | 2,984.0 | 2,987.0 |
| **120 FPS Overload — `DropOldest`** (12 ms simulated) | 70.4 | 40.6% | 13,380.0 | 18,550.0 | 25,810.0 | **28,330.0** | **28,980.0** |
| **120 FPS Overload — `DropNewest` (FIFO)** (12 ms simulated) | 70.9 | 32.2% | 12,600.0 | 243,610.1 | 243,610.1 | 243,610.1 | 243,610.1 |

> Under inference overload (12 ms > 8.33 ms frame budget), **`DropOldest` keeps end-to-end p99 latency bounded at ~28.3 ms** by shedding stale queued frames immediately, whereas naive FIFO (`DropNewest`) suffers **8.6× latency inflation (>243 ms)** across the 16-slot buffer.

---

## Quickstart

Zero external dependencies — requires only a C++17 compiler (`g++` or `clang++`) and `make`.

```bash
git clone https://github.com/tyfuser/edge-trt-pipeline.git
cd edge-trt-pipeline

# Build all binaries with strict warnings
make all

# Run unit & concurrency stress tests (1M-item SPSC, seqlock, E-Stop/watchdog fail-safe)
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

`make test` executes **10 deterministic & multi-threaded stress suites** in [`cpp/tests/test_pipeline.cpp`](cpp/tests/test_pipeline.cpp), verified continuously under **ASan + UBSan** and **ThreadSanitizer (TSan)** in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):
1. `test_spsc_basic_and_move_only` — boundary conditions, multi-cycle wraparound, `alignof >= kCacheLineSize`, move-only `std::unique_ptr` support.
2. `test_spsc_1m_lockfree_integrity` — 1,000,000 cross-thread sequential transfers verifying zero loss, duplication, or reordering.
3. `test_lease_auth_ttl_and_renewal` — token rejection, TTL bounds, heartbeat renewal, deterministic TTL expiry with epoch increment, explicit release with epoch increment, and stale fencing epoch rejection.
4. `test_lease_estop_latching_and_clear` — verifies `SafetyEStop` is strictly latching (survives past TTL, blocks `release()` and lower-priority clients, requires explicit `clear_estop()`).
5. `test_lease_preemption_and_concurrency` — strict priority preemption (`SafetyEStop` > `LocalTeleop` > `CloudVLA`) + 8-thread contention stress test.
6. `test_seqlock_authorize_fast_and_concurrency` — validates wait-free seqlock `authorize_fast()` across acquire, expiry, wrong holder, stale epoch, E-Stop latch/clear, and concurrent writer/reader TSan stress.
7. `test_pipeline_e2e_zero_leak_and_latency` — 120 FPS end-to-end run asserting monotonic frame ordering, 100% `FrameSlot` conservation (`16/16` reclaimed), and histogram invariants.
8. `test_pipeline_drop_oldest_backpressure` — overload test confirming stale frame shedding, bounded E2E p99, and zero slot leaks.
9. `test_pipeline_lease_authorization_and_estop` — verifies wait-free seqlock auth in `control_loop()`, **fail-safe zero-torque dispatch to `control_cb_` with `estop_active=true`** under latched `SafetyEStop`, live `metrics()`/`available_free_slots()`, and concurrent `stop()` safety.
10. `test_pipeline_watchdog_fail_safe` — injects a 100 ms inference stall with a 20 ms `control_watchdog_ms` and verifies `watchdog_trips > 0` with every watchdog frame dispatched to `control_cb_` carrying `watchdog_triggered=true`, `authorized=false`, and zeroed `action_output`.

---

## License

MIT License — Copyright (c) 2026 Yifan Tang. See [LICENSE](LICENSE).
