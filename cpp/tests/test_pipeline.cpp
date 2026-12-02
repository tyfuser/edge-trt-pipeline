#include "async_pipeline.hpp"
#include "control_lease_mutex.hpp"
#include "spsc_ring_buffer.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace edge_trt;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_TRUE(" #cond ") failed\n";                           \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

#define EXPECT_EQ(a, b)                                                                \
    do {                                                                               \
        const auto _va = (a);                                                          \
        const auto _vb = (b);                                                          \
        if (!(_va == _vb)) {                                                           \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                      \
                      << " EXPECT_EQ(" #a ", " #b ") failed\n";                        \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

void test_spsc_basic_and_move_only() {
    SpscRingBuffer<std::uint64_t, 8> rb;
    EXPECT_TRUE(alignof(SpscRingBuffer<std::uint64_t, 8>) >= kCacheLineSize);
    EXPECT_TRUE(rb.empty_approx());
    EXPECT_EQ(rb.capacity(), std::size_t{8});

    std::uint64_t val = 0;
    EXPECT_TRUE(!rb.try_pop(val));

    // Fill completely (full Capacity usable slots).
    for (std::uint64_t i = 0; i < 8; ++i) {
        EXPECT_TRUE(rb.try_push(i + 100));
    }
    EXPECT_EQ(rb.size_approx(), std::size_t{8});
    EXPECT_TRUE(!rb.try_push(999));

    // Drain and verify FIFO order across wraparound cycles.
    for (int cycle = 0; cycle < 5; ++cycle) {
        for (std::uint64_t i = 0; i < 4; ++i) {
            EXPECT_TRUE(rb.try_pop(val));
            EXPECT_EQ(val, static_cast<std::uint64_t>(cycle * 4 + i + 100));
        }
        for (std::uint64_t i = 0; i < 4; ++i) {
            EXPECT_TRUE(rb.try_push(static_cast<std::uint64_t>((cycle + 2) * 4 + i + 100)));
        }
    }

    // Move-only element type test.
    SpscRingBuffer<std::unique_ptr<int>, 4> ptr_rb;
    EXPECT_TRUE(ptr_rb.try_push(std::make_unique<int>(42)));
    std::unique_ptr<int> out;
    EXPECT_TRUE(ptr_rb.try_pop(out));
    EXPECT_TRUE(out != nullptr);
    EXPECT_EQ(*out, 42);
    std::cout << "[PASS] test_spsc_basic_and_move_only\n";
}

void test_spsc_1m_lockfree_integrity() {
    constexpr std::uint64_t kTotalItems = 1000000;
    SpscRingBuffer<std::uint64_t, 1024> rb;
    std::atomic<bool> producer_done{false};
    std::uint64_t mismatches = 0;
    std::uint64_t received = 0;

    std::thread consumer([&]() {
        std::uint64_t expected = 0;
        std::uint64_t item = 0;
        while (expected < kTotalItems) {
            if (rb.try_pop(item)) {
                if (item != expected) {
                    ++mismatches;
                }
                ++expected;
                ++received;
            } else if (producer_done.load(std::memory_order_acquire) && rb.empty_approx()) {
                break;
            }
        }
    });

    std::thread producer([&]() {
        for (std::uint64_t i = 0; i < kTotalItems; ++i) {
            while (!rb.try_push(i)) {
                // Spin in lock-free hot path.
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    producer.join();
    consumer.join();

    EXPECT_EQ(received, kTotalItems);
    EXPECT_EQ(mismatches, std::uint64_t{0});
    EXPECT_TRUE(rb.empty_approx());
    std::cout << "[PASS] test_spsc_1m_lockfree_integrity (1,000,000 items verified)\n";
}

void test_lease_auth_ttl_and_renewal() {
    using Clock = std::chrono::steady_clock;
    auto fake_now = Clock::now();
    ControlLeaseMutex lease(
        std::chrono::milliseconds{50},
        std::chrono::milliseconds{5000},
        [&fake_now]() { return fake_now; });

    EXPECT_TRUE(lease.register_client("cloud_vla", "tok_vla_secret", ControlPriority::CloudVLA));
    EXPECT_TRUE(lease.register_client("teleop_a", "tok_teleop_a", ControlPriority::RemoteTeleop));

    // Wrong token rejected.
    auto bad = lease.acquire("cloud_vla", "wrong_token", std::chrono::milliseconds{200});
    EXPECT_EQ(bad.status, LeaseStatus::DeniedUnauthorized);

    // Invalid TTL rejected.
    auto bad_ttl = lease.acquire("cloud_vla", "tok_vla_secret", std::chrono::milliseconds{5});
    EXPECT_EQ(bad_ttl.status, LeaseStatus::DeniedInvalidTtl);

    // Valid acquire succeeds with epoch 1.
    auto acq = lease.acquire("cloud_vla", "tok_vla_secret", std::chrono::milliseconds{200});
    EXPECT_EQ(acq.status, LeaseStatus::Acquired);
    EXPECT_EQ(acq.fencing_epoch, std::uint64_t{1});

    // Command authorization passes before expiry.
    fake_now += std::chrono::milliseconds{150};
    auto auth_ok = lease.authorize_command("cloud_vla", "tok_vla_secret", acq.fencing_epoch);
    EXPECT_TRUE(auth_ok.ok());

    // Heartbeat renewal extends TTL.
    auto ren = lease.renew("cloud_vla", "tok_vla_secret", acq.fencing_epoch,
                           std::chrono::milliseconds{200});
    EXPECT_EQ(ren.status, LeaseStatus::Renewed);
    EXPECT_EQ(ren.fencing_epoch, acq.fencing_epoch);

    // Advance 150ms (300ms total since initial acquire, still within renewed 200ms).
    fake_now += std::chrono::milliseconds{150};
    EXPECT_TRUE(lease.authorize_command("cloud_vla", "tok_vla_secret", acq.fencing_epoch).ok());

    // Advance past TTL -> lease expires.
    fake_now += std::chrono::milliseconds{100};
    auto expired_cmd = lease.authorize_command("cloud_vla", "tok_vla_secret", acq.fencing_epoch);
    EXPECT_EQ(expired_cmd.status, LeaseStatus::Expired);

    // Another client can now acquire with incremented fencing epoch.
    auto acq2 = lease.acquire("teleop_a", "tok_teleop_a", std::chrono::milliseconds{200});
    EXPECT_EQ(acq2.status, LeaseStatus::Acquired);
    EXPECT_EQ(acq2.fencing_epoch, std::uint64_t{2});

    // Old client with stale epoch is rejected.
    auto stale = lease.authorize_command("cloud_vla", "tok_vla_secret", acq.fencing_epoch);
    EXPECT_EQ(stale.status, LeaseStatus::DeniedNotHolder);

    auto snap = lease.snapshot();
    EXPECT_TRUE(snap.has_active_holder);
    EXPECT_EQ(snap.active_holder_id, std::string("teleop_a"));
    EXPECT_EQ(snap.total_expirations, std::uint64_t{1});
    EXPECT_EQ(snap.total_auth_rejections, std::uint64_t{1});
    std::cout << "[PASS] test_lease_auth_ttl_and_renewal\n";
}

void test_lease_preemption_and_concurrency() {
    ControlLeaseMutex lease(std::chrono::milliseconds{20}, std::chrono::milliseconds{5000});
    lease.register_client("vla", "t_vla", ControlPriority::CloudVLA);
    lease.register_client("local_op", "t_local", ControlPriority::LocalTeleop);
    lease.register_client("estop", "t_estop", ControlPriority::SafetyEStop);

    auto r1 = lease.acquire("vla", "t_vla", std::chrono::milliseconds{500});
    EXPECT_EQ(r1.status, LeaseStatus::Acquired);

    // LocalTeleop preempts CloudVLA immediately.
    auto r2 = lease.acquire("local_op", "t_local", std::chrono::milliseconds{500});
    EXPECT_EQ(r2.status, LeaseStatus::Preempted);
    EXPECT_TRUE(r2.fencing_epoch > r1.fencing_epoch);

    // CloudVLA cannot preempt LocalTeleop.
    auto r3 = lease.acquire("vla", "t_vla", std::chrono::milliseconds{500});
    EXPECT_EQ(r3.status, LeaseStatus::DeniedBusy);

    // SafetyEStop preempts LocalTeleop.
    auto r4 = lease.acquire("estop", "t_estop", std::chrono::milliseconds{500});
    EXPECT_EQ(r4.status, LeaseStatus::Preempted);
    EXPECT_TRUE(r4.fencing_epoch > r2.fencing_epoch);

    // Release by SafetyEStop.
    auto rel = lease.release("estop", "t_estop", r4.fencing_epoch);
    EXPECT_EQ(rel.status, LeaseStatus::Released);

    // 8-thread concurrent contention stress test.
    constexpr int kNumThreads = 8;
    constexpr int kItersPerThread = 2000;
    for (int i = 0; i < kNumThreads; ++i) {
        const auto prio = (i == 0) ? ControlPriority::LocalTeleop
                                   : ((i % 2 == 0) ? ControlPriority::RemoteTeleop
                                                   : ControlPriority::CloudVLA);
        lease.register_client("client_" + std::to_string(i),
                              "secret_" + std::to_string(i), prio);
    }

    std::atomic<std::uint64_t> total_ok_cmds{0};
    std::vector<std::thread> workers;
    workers.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
        workers.emplace_back([&, t]() {
            const std::string cid = "client_" + std::to_string(t);
            const std::string tok = "secret_" + std::to_string(t);
            for (int iter = 0; iter < kItersPerThread; ++iter) {
                auto res = lease.acquire(cid, tok, std::chrono::milliseconds{30});
                if (res.ok()) {
                    auto cmd = lease.authorize_command(cid, tok, res.fencing_epoch);
                    if (cmd.ok()) {
                        total_ok_cmds.fetch_add(1, std::memory_order_relaxed);
                    }
                    if ((iter % 3) == 0) {
                        lease.release(cid, tok, res.fencing_epoch);
                    }
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    auto snap = lease.snapshot();
    EXPECT_TRUE(total_ok_cmds.load() > 0);
    EXPECT_EQ(snap.total_commands_authorized, total_ok_cmds.load());
    EXPECT_TRUE(snap.total_preemptions > 0);
    std::cout << "[PASS] test_lease_preemption_and_concurrency (authorized="
              << total_ok_cmds.load() << ", preemptions=" << snap.total_preemptions << ")\n";
}

void test_pipeline_e2e_zero_leak_and_latency() {
    PipelineConfig cfg{};
    cfg.target_fps = 120.0;
    cfg.pool_size = 16;
    cfg.input_elements = 3 * 32 * 32;
    cfg.backpressure = BackpressurePolicy::DropOldest;
    cfg.max_frames = 120;
    cfg.simulated_control_us = 50;

    auto backend = std::make_shared<MockTensorRTBackend>(1000, 8);
    std::atomic<std::uint64_t> cb_count{0};
    std::atomic<std::uint64_t> last_seq{0};
    std::atomic<bool> monotonic_ok{true};

    AsyncPipeline pipeline(cfg, backend, [&](const FrameSlot& slot) {
        const auto prev = last_seq.exchange(slot.frame_seq + 1, std::memory_order_relaxed);
        if (slot.frame_seq + 1 <= prev) {
            monotonic_ok.store(false, std::memory_order_relaxed);
        }
        if (slot.action_dim != 8) {
            monotonic_ok.store(false, std::memory_order_relaxed);
        }
        cb_count.fetch_add(1, std::memory_order_relaxed);
    });

    EXPECT_TRUE(pipeline.start());
    pipeline.wait_until_complete();

    const auto m = pipeline.metrics();
    EXPECT_TRUE(monotonic_ok.load());
    EXPECT_EQ(cb_count.load(), m.controlled_frames);
    EXPECT_TRUE(m.controlled_frames >= 100);
    EXPECT_EQ(pipeline.available_free_slots(), cfg.pool_size);  // ZERO slot leaks!

    // Histogram ordering invariants.
    EXPECT_TRUE(m.e2e_us.count == m.controlled_frames);
    EXPECT_TRUE(m.e2e_us.min_us <= m.e2e_us.p50_us);
    EXPECT_TRUE(m.e2e_us.p50_us <= m.e2e_us.p95_us);
    EXPECT_TRUE(m.e2e_us.p95_us <= m.e2e_us.p99_us);
    EXPECT_TRUE(m.e2e_us.p99_us <= m.e2e_us.p999_us);
    EXPECT_TRUE(m.e2e_us.p999_us <= m.e2e_us.max_us);

    std::cout << "[PASS] test_pipeline_e2e_zero_leak_and_latency (frames="
              << m.controlled_frames << ", e2e_p99=" << m.e2e_us.p99_us
              << " us, free_slots=" << pipeline.available_free_slots() << "/" << cfg.pool_size
              << ")\n";
}

void test_pipeline_drop_oldest_backpressure() {
    PipelineConfig cfg{};
    cfg.target_fps = 120.0;  // 8.33 ms period
    cfg.pool_size = 8;
    cfg.input_elements = 1024;
    cfg.backpressure = BackpressurePolicy::DropOldest;
    cfg.max_frames = 60;
    cfg.simulated_control_us = 20;

    // 16 ms inference > 8.33 ms capture period -> forces DropOldest stale frame shedding.
    auto slow_backend = std::make_shared<MockTensorRTBackend>(16000, 8);
    AsyncPipeline pipeline(cfg, slow_backend);

    EXPECT_TRUE(pipeline.start());
    pipeline.wait_until_complete();

    const auto m = pipeline.metrics();
    EXPECT_TRUE(m.dropped_stale_frames > 0);
    EXPECT_TRUE(m.frame_drop_rate > 0.1);
    // Bounded E2E latency: under DropOldest, frames do not pile up behind 8x16ms=128ms queue.
    EXPECT_TRUE(m.e2e_us.p99_us < 45000.0);
    EXPECT_EQ(pipeline.available_free_slots(), cfg.pool_size);  // ZERO slot leaks!

    std::cout << "[PASS] test_pipeline_drop_oldest_backpressure (dropped_stale="
              << m.dropped_stale_frames << ", e2e_p99=" << m.e2e_us.p99_us << " us)\n";
}

}  // namespace

int main() {
    std::cout << "=== edge-trt-pipeline C++17 Unit & Concurrency Stress Suite ===\n";
    test_spsc_basic_and_move_only();
    test_spsc_1m_lockfree_integrity();
    test_lease_auth_ttl_and_renewal();
    test_lease_preemption_and_concurrency();
    test_pipeline_e2e_zero_leak_and_latency();
    test_pipeline_drop_oldest_backpressure();

    if (g_failures == 0) {
        std::cout << "=== ALL TESTS PASSED ===\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "=== FAILED WITH " << g_failures << " ERROR(S) ===\n";
    return EXIT_FAILURE;
}
