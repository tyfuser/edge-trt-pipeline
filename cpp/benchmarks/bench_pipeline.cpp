#include "async_pipeline.hpp"
#include "control_lease_mutex.hpp"
#include "spsc_ring_buffer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace edge_trt;
using SteadyClock = std::chrono::steady_clock;

/// Pre-allocated fixed-capacity mutex ring buffer (zero heap allocations per push/pop)
/// for a strictly apples-to-apples 2-thread producer/consumer comparison against SPSC.
template <typename T, std::size_t Capacity>
class MutexRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of 2");

public:
    static constexpr std::size_t kMask = Capacity - 1;

    bool try_push(const T& item) {
        std::lock_guard<std::mutex> lock(mu_);
        if (count_ == Capacity) {
            return false;
        }
        buf_[tail_ & kMask] = item;
        ++tail_;
        ++count_;
        return true;
    }

    bool try_pop(T& out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (count_ == 0) {
            return false;
        }
        out = buf_[head_ & kMask];
        ++head_;
        --count_;
        return true;
    }

private:
    std::mutex mu_;
    std::size_t head_{0};
    std::size_t tail_{0};
    std::size_t count_{0};
    std::array<T, Capacity> buf_{};
};

struct QueueBenchResult {
    std::string name;
    double throughput_mops{0.0};
    double ns_per_op{0.0};
    double p50_ns{0.0};
    double p95_ns{0.0};
    double p99_ns{0.0};
    double p999_ns{0.0};
};

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    return sorted[static_cast<std::size_t>(idx)];
}

template <typename QueueType, typename Factory>
QueueBenchResult run_queue_bench(const std::string& name, Factory make_queue) {
    constexpr std::uint64_t kThroughputOps = 5000000;
    constexpr std::size_t kPingPongOps = 200000;
    constexpr std::size_t kWarmupOps = 5000;

    QueueBenchResult res{};
    res.name = name;

    // 1. Sustained 2-thread throughput benchmark.
    {
        auto q = make_queue();
        std::atomic<bool> ready{false};
        std::atomic<bool> go{false};

        std::thread consumer([&]() {
            ready.store(true, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }
            std::uint64_t val = 0;
            for (std::uint64_t i = 0; i < kThroughputOps; ++i) {
                while (!q->try_pop(val)) {
                }
            }
        });

        while (!ready.load(std::memory_order_acquire)) {
        }
        const auto t0 = SteadyClock::now();
        go.store(true, std::memory_order_release);
        for (std::uint64_t i = 0; i < kThroughputOps; ++i) {
            while (!q->try_push(i)) {
            }
        }
        consumer.join();
        const auto t1 = SteadyClock::now();

        const double sec = std::chrono::duration<double>(t1 - t0).count();
        res.throughput_mops = (static_cast<double>(kThroughputOps) / sec) / 1e6;
        res.ns_per_op = (sec * 1e9) / static_cast<double>(kThroughputOps);
    }

    // 2. Ping-pong one-way transfer latency (RTT / 2) for tail latency (p50..p99.9).
    {
        auto q_fwd = make_queue();
        auto q_rev = make_queue();
        std::vector<double> samples_ns;
        samples_ns.reserve(kPingPongOps);

        std::thread responder([&]() {
            std::uint64_t token = 0;
            for (std::size_t i = 0; i < kWarmupOps + kPingPongOps; ++i) {
                while (!q_fwd->try_pop(token)) {
                }
                while (!q_rev->try_push(token)) {
                }
            }
        });

        std::uint64_t reply = 0;
        for (std::size_t i = 0; i < kWarmupOps + kPingPongOps; ++i) {
            const auto t0 = SteadyClock::now();
            while (!q_fwd->try_push(static_cast<std::uint64_t>(i))) {
            }
            while (!q_rev->try_pop(reply)) {
            }
            const auto t1 = SteadyClock::now();
            if (i >= kWarmupOps) {
                const double one_way_ns =
                    0.5 * std::chrono::duration<double, std::nano>(t1 - t0).count();
                samples_ns.push_back(one_way_ns);
            }
        }
        responder.join();

        std::sort(samples_ns.begin(), samples_ns.end());
        res.p50_ns = percentile_sorted(samples_ns, 50.0);
        res.p95_ns = percentile_sorted(samples_ns, 95.0);
        res.p99_ns = percentile_sorted(samples_ns, 99.0);
        res.p999_ns = percentile_sorted(samples_ns, 99.9);
    }

    return res;
}

void run_lease_bench() {
    ControlLeaseMutex lease(std::chrono::milliseconds{100}, std::chrono::milliseconds{10000});
    lease.register_client("teleop_primary", "tok_0xdeadbeef", ControlPriority::LocalTeleop);
    auto acq = lease.acquire("teleop_primary", "tok_0xdeadbeef", std::chrono::milliseconds{10000});

    constexpr std::uint64_t kOps = 500000;
    const auto t0 = SteadyClock::now();
    std::uint64_t ok_count = 0;
    for (std::uint64_t i = 0; i < kOps; ++i) {
        if (lease.authorize_command("teleop_primary", "tok_0xdeadbeef", acq.fencing_epoch).ok()) {
            ++ok_count;
        }
    }
    const auto t1 = SteadyClock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double mops = (static_cast<double>(ok_count) / sec) / 1e6;
    const double ns_op = (sec * 1e9) / static_cast<double>(ok_count);

    // Wait-free seqlock authorize_fast() benchmark (used on AsyncPipeline::control_loop hot path)
    // with realistic background writer renew() contention and live steady_clock reads inside loop.
    constexpr std::uint64_t kFastOps = 2000000;
    const std::uint64_t client_hash = ControlLeaseMutex::hash_client_id("teleop_primary");
    std::atomic<bool> stop_renewer{false};
    std::atomic<std::uint64_t> bg_renewals{0};
    std::thread renewer([&]() {
        while (!stop_renewer.load(std::memory_order_acquire)) {
            lease.renew("teleop_primary", "tok_0xdeadbeef", acq.fencing_epoch,
                        std::chrono::milliseconds{10000});
            bg_renewals.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });

    const auto f0 = SteadyClock::now();
    std::uint64_t fast_ok = 0;
    for (std::uint64_t i = 0; i < kFastOps; ++i) {
        const std::uint64_t now_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                SteadyClock::now().time_since_epoch())
                .count());
        if (lease.authorize_fast(client_hash, acq.fencing_epoch, now_ns) == LeaseStatus::Acquired) {
            ++fast_ok;
        }
    }
    const auto f1 = SteadyClock::now();
    stop_renewer.store(true, std::memory_order_release);
    renewer.join();

    const double fsec = std::chrono::duration<double>(f1 - f0).count();
    const double fmops = (static_cast<double>(fast_ok) / fsec) / 1e6;
    const double fns_op = (fsec * 1e9) / static_cast<double>(fast_ok);

    std::cout << "\n[2] ControlLeaseMutex Command Authorization\n";
    std::cout << "  - Cold/Full authorize_command() (mutex + token)             : " << std::fixed
              << std::setprecision(2) << mops << " M auth/sec (" << std::setprecision(1)
              << ns_op << " ns/op)\n";
    std::cout << "  - Hot-Path authorize_fast()     (seqlock + live clock + "
              << bg_renewals.load() << " bg renews): " << std::fixed
              << std::setprecision(2) << fmops << " M auth/sec (" << std::setprecision(1)
              << fns_op << " ns/op)\n";
}

void run_pipeline_scenario(const std::string& label,
                           double fps,
                           std::uint64_t max_frames,
                           std::uint32_t infer_us,
                           BackpressurePolicy policy) {
    PipelineConfig cfg{};
    cfg.target_fps = fps;
    cfg.pool_size = 16;
    cfg.input_elements = 3 * 64 * 64;
    cfg.backpressure = policy;
    cfg.max_frames = max_frames;
    cfg.simulated_control_us = 50;

    auto backend = std::make_shared<MockTensorRTBackend>(infer_us, 8);
    AsyncPipeline pipeline(cfg, backend);
    pipeline.start();
    pipeline.wait_until_complete();
    const auto m = pipeline.metrics();

    std::cout << "| " << std::left << std::setw(28) << label
              << " | " << std::right << std::fixed << std::setprecision(1)
              << std::setw(6) << m.effective_fps
              << " | " << std::setw(5) << (m.frame_drop_rate * 100.0) << "%"
              << " | " << std::setw(7) << m.inference_us.p50_us
              << " | " << std::setw(7) << m.e2e_us.p50_us
              << " | " << std::setw(7) << m.e2e_us.p95_us
              << " | " << std::setw(7) << m.e2e_us.p99_us
              << " | " << std::setw(7) << m.e2e_us.p999_us
              << " |\n";
}

}  // namespace

int main() {
    std::cout << "=== edge-trt-pipeline C++17 Systems Benchmark Suite ===\n\n";

    std::cout << "[1] Queue Microbenchmark: Lock-Free SPSC vs Pre-Allocated std::mutex Ring\n"
              << "    (5M sustained 2-thread ops + 200K ping-pong one-way latency, 0 heap allocs)\n\n";

    const auto spsc_res = run_queue_bench<SpscRingBuffer<std::uint64_t, 1024>>(
        "Lock-Free SPSC (alignas " + std::to_string(kCacheLineSize) + ")",
        []() { return std::make_unique<SpscRingBuffer<std::uint64_t, 1024>>(); });

    const auto mutex_res = run_queue_bench<MutexRingBuffer<std::uint64_t, 1024>>(
        "std::mutex Ring (0-alloc)",
        []() { return std::make_unique<MutexRingBuffer<std::uint64_t, 1024>>(); });

    std::cout << "| Queue Implementation        | Throughput (M ops/s) | ns/op | p50 (ns) | p95 (ns) | p99 (ns) | p99.9 (ns) |\n"
              << "|-----------------------------|----------------------|-------|----------|----------|----------|------------|\n";
    for (const auto& r : {spsc_res, mutex_res}) {
        std::cout << "| " << std::left << std::setw(27) << r.name
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(20) << r.throughput_mops
                  << " | " << std::setprecision(1) << std::setw(5) << r.ns_per_op
                  << " | " << std::setw(8) << r.p50_ns
                  << " | " << std::setw(8) << r.p95_ns
                  << " | " << std::setw(8) << r.p99_ns
                  << " | " << std::setw(10) << r.p999_ns
                  << " |\n";
    }

    const double speedup = spsc_res.throughput_mops / std::max(mutex_res.throughput_mops, 1e-6);
    const double p99_reduction = mutex_res.p99_ns / std::max(spsc_res.p99_ns, 1e-6);
    std::cout << "\n  => SPSC Speedup: " << std::fixed << std::setprecision(2) << speedup
              << "x throughput | " << p99_reduction << "x lower p99 transfer latency\n";

    run_lease_bench();

    std::cout << "\n[3] 3-Stage Real-Time AsyncPipeline Benchmark (Capture -> TRT/ONNX -> Control)\n\n";
    std::cout << "| Scenario                     | Eff FPS| Drop  | Inf p50 | E2E p50 | E2E p95 | E2E p99 | E2E p999 |\n"
              << "|                              |        | Rate  |  (us)   |  (us)   |  (us)   |  (us)   |   (us)   |\n"
              << "|------------------------------|--------|-------|---------|---------|---------|---------|----------|\n";

    run_pipeline_scenario("60 FPS Nominal (2ms TRT)", 60.0, 120, 2000, BackpressurePolicy::DropOldest);
    run_pipeline_scenario("120 FPS Nominal (2ms TRT)", 120.0, 240, 2000, BackpressurePolicy::DropOldest);
    run_pipeline_scenario("120 FPS Overload DropOldest", 120.0, 180, 12000, BackpressurePolicy::DropOldest);
    run_pipeline_scenario("120 FPS Overload DropNewest", 120.0, 180, 12000, BackpressurePolicy::DropNewest);

    std::cout << "\n=== BENCHMARK COMPLETE ===\n";
    return 0;
}
