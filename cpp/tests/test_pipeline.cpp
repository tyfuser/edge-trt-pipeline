#include "async_pipeline.hpp"
#include "control_lease_mutex.hpp"
#include "spsc_ring_buffer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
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

    // Advance past TTL -> lease expires and increments fencing epoch.
    fake_now += std::chrono::milliseconds{100};
    auto expired_cmd = lease.authorize_command("cloud_vla", "tok_vla_secret", acq.fencing_epoch);
    EXPECT_EQ(expired_cmd.status, LeaseStatus::Expired);
    EXPECT_EQ(expired_cmd.fencing_epoch, std::uint64_t{2});

    // Another client can now acquire with further incremented fencing epoch.
    auto acq2 = lease.acquire("teleop_a", "tok_teleop_a", std::chrono::milliseconds{200});
    EXPECT_EQ(acq2.status, LeaseStatus::Acquired);
    EXPECT_EQ(acq2.fencing_epoch, std::uint64_t{3});

    // Old client with stale epoch is rejected.
    auto stale = lease.authorize_command("cloud_vla", "tok_vla_secret", acq.fencing_epoch);
    EXPECT_EQ(stale.status, LeaseStatus::DeniedNotHolder);

    // Explicit release also increments fencing epoch so stale epochs can never be reused.
    auto rel = lease.release("teleop_a", "tok_teleop_a", acq2.fencing_epoch);
    EXPECT_EQ(rel.status, LeaseStatus::Released);
    EXPECT_EQ(rel.fencing_epoch, std::uint64_t{4});

    // Re-acquiring yields epoch 5.
    auto acq3 = lease.acquire("teleop_a", "tok_teleop_a", std::chrono::milliseconds{200});
    EXPECT_EQ(acq3.status, LeaseStatus::Acquired);
    EXPECT_EQ(acq3.fencing_epoch, std::uint64_t{5});

    auto snap = lease.snapshot();
    EXPECT_TRUE(snap.has_active_holder);
    EXPECT_EQ(snap.active_holder_id, std::string("teleop_a"));
    EXPECT_EQ(snap.total_expirations, std::uint64_t{1});
    EXPECT_EQ(snap.total_auth_rejections, std::uint64_t{1});
    std::cout << "[PASS] test_lease_auth_ttl_and_renewal\n";
}

void test_lease_estop_latching_and_clear() {
    using Clock = std::chrono::steady_clock;
    auto fake_now = Clock::now();
    ControlLeaseMutex lease(
        std::chrono::milliseconds{50},
        std::chrono::milliseconds{5000},
        [&fake_now]() { return fake_now; });

    EXPECT_TRUE(lease.register_client("cloud_vla", "tok_vla", ControlPriority::CloudVLA));
    EXPECT_TRUE(lease.register_client("local_op", "tok_local", ControlPriority::LocalTeleop));
    EXPECT_TRUE(lease.register_client("estop", "tok_estop", ControlPriority::SafetyEStop));

    auto r_vla = lease.acquire("cloud_vla", "tok_vla", std::chrono::milliseconds{200});
    EXPECT_EQ(r_vla.status, LeaseStatus::Acquired);

    // SafetyEStop preempts CloudVLA and latches.
    auto r_estop = lease.acquire("estop", "tok_estop", std::chrono::milliseconds{200});
    EXPECT_EQ(r_estop.status, LeaseStatus::Preempted);
    EXPECT_TRUE(r_estop.fencing_epoch > r_vla.fencing_epoch);

    // Advance far past TTL (60 seconds >> 200 ms): SafetyEStop MUST NOT auto-expire.
    fake_now += std::chrono::milliseconds{60000};

    auto snap = lease.snapshot();
    EXPECT_TRUE(snap.has_active_holder);
    EXPECT_TRUE(snap.estop_latched);
    EXPECT_EQ(snap.active_holder_id, std::string("estop"));
    EXPECT_EQ(snap.active_priority, ControlPriority::SafetyEStop);
    EXPECT_EQ(snap.remaining_ttl_ms, std::int64_t{-1});
    EXPECT_EQ(snap.total_expirations, std::uint64_t{0});

    // Lower-priority clients remain blocked while E-Stop is latched.
    EXPECT_EQ(lease.acquire("local_op", "tok_local", std::chrono::milliseconds{200}).status,
              LeaseStatus::DeniedBusy);
    EXPECT_EQ(lease.authorize_command("cloud_vla", "tok_vla", r_vla.fencing_epoch).status,
              LeaseStatus::DeniedEStopLatched);

    // Normal release() cannot clear a latched SafetyEStop.
    EXPECT_EQ(lease.release("estop", "tok_estop", r_estop.fencing_epoch).status,
              LeaseStatus::DeniedEStopLatched);

    // Non-EStop client cannot call clear_estop().
    EXPECT_EQ(lease.clear_estop("local_op", "tok_local").status,
              LeaseStatus::DeniedUnauthorized);

    // Explicit clear_estop() by authenticated SafetyEStop client releases and increments epoch.
    auto cleared = lease.clear_estop("estop", "tok_estop");
    EXPECT_EQ(cleared.status, LeaseStatus::Released);
    EXPECT_EQ(cleared.fencing_epoch, r_estop.fencing_epoch + 1);

    auto snap_after = lease.snapshot();
    EXPECT_TRUE(!snap_after.has_active_holder);
    EXPECT_TRUE(!snap_after.estop_latched);

    // Normal operator can acquire again after E-Stop is explicitly cleared.
    auto r_recover = lease.acquire("local_op", "tok_local", std::chrono::milliseconds{200});
    EXPECT_EQ(r_recover.status, LeaseStatus::Acquired);
    EXPECT_EQ(r_recover.fencing_epoch, cleared.fencing_epoch + 1);

    std::cout << "[PASS] test_lease_estop_latching_and_clear\n";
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

    // SafetyEStop is strictly latching: release() is denied; clear_estop() releases it.
    auto rel_denied = lease.release("estop", "t_estop", r4.fencing_epoch);
    EXPECT_EQ(rel_denied.status, LeaseStatus::DeniedEStopLatched);
    auto rel = lease.clear_estop("estop", "t_estop");
    EXPECT_EQ(rel.status, LeaseStatus::Released);
    EXPECT_TRUE(rel.fencing_epoch > r4.fencing_epoch);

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

void test_pipeline_lease_authorization_and_estop() {
    ControlLeaseMutex lease(std::chrono::milliseconds{50}, std::chrono::milliseconds{10000});
    EXPECT_TRUE(lease.register_client("vla_policy", "tok_vla", ControlPriority::CloudVLA));
    EXPECT_TRUE(lease.register_client("estop_btn", "tok_estop", ControlPriority::SafetyEStop));

    auto acq = lease.acquire("vla_policy", "tok_vla", std::chrono::milliseconds{5000});
    EXPECT_EQ(acq.status, LeaseStatus::Acquired);

    PipelineConfig cfg{};
    cfg.target_fps = 120.0;
    cfg.pool_size = 8;
    cfg.input_elements = 512;
    cfg.backpressure = BackpressurePolicy::DropOldest;
    cfg.max_frames = 30;
    cfg.simulated_control_us = 20;

    auto backend = std::make_shared<MockTensorRTBackend>(300, 8);

    // 1. Authorized run: all frames pass control_loop() lease check.
    {
        std::atomic<std::uint64_t> cb_count{0};
        AsyncPipeline pipeline(
            cfg, backend,
            [&](const FrameSlot& slot) {
                if (slot.authorized) {
                    cb_count.fetch_add(1, std::memory_order_relaxed);
                }
            },
            &lease, LeaseToken{"vla_policy", "tok_vla", acq.fencing_epoch});

        EXPECT_TRUE(pipeline.start());
        // Exercise concurrent live metrics() + available_free_slots() reads while running.
        for (int i = 0; i < 10; ++i) {
            const auto live_m = pipeline.metrics();
            const auto live_slots = pipeline.available_free_slots();
            EXPECT_TRUE(live_slots <= cfg.pool_size);
            (void)live_m;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pipeline.wait_until_complete();

        const auto m = pipeline.metrics();
        EXPECT_TRUE(m.controlled_frames > 0);
        EXPECT_EQ(cb_count.load(), m.controlled_frames);
        EXPECT_EQ(m.unauthorized_drops, std::uint64_t{0});
        EXPECT_EQ(pipeline.available_free_slots(), cfg.pool_size);
    }

    // 2. E-Stop latched: control_loop() rejects every frame, zeroes actuator output,
    //    sets estop_active=true & authorized=false, ALWAYS dispatches zero-torque command
    //    to control_cb_, and increments unauthorized_drops_.
    auto estop_res = lease.acquire("estop_btn", "tok_estop", std::chrono::milliseconds{100});
    EXPECT_EQ(estop_res.status, LeaseStatus::Preempted);

    {
        std::atomic<std::uint64_t> estop_cb_count{0};
        std::atomic<bool> all_zero_and_flagged{true};
        AsyncPipeline pipeline(
            cfg, backend,
            [&](const FrameSlot& slot) {
                if (slot.authorized || !slot.estop_active) {
                    all_zero_and_flagged.store(false, std::memory_order_relaxed);
                }
                for (float v : slot.action_output) {
                    if (v != 0.0f) {
                        all_zero_and_flagged.store(false, std::memory_order_relaxed);
                    }
                }
                estop_cb_count.fetch_add(1, std::memory_order_relaxed);
            },
            &lease, LeaseToken{"vla_policy", "tok_vla", acq.fencing_epoch});

        EXPECT_TRUE(pipeline.start());
        pipeline.wait_until_complete();

        const auto m = pipeline.metrics();
        EXPECT_TRUE(estop_cb_count.load() > 0);
        EXPECT_TRUE(all_zero_and_flagged.load());
        EXPECT_EQ(m.controlled_frames, std::uint64_t{0});
        EXPECT_TRUE(m.unauthorized_drops > 0);
        EXPECT_EQ(estop_cb_count.load(), m.unauthorized_drops + m.watchdog_trips);
        EXPECT_EQ(pipeline.available_free_slots(), cfg.pool_size);
    }

    // 3. Concurrent start()/stop() lifecycle safety check (must never std::terminate).
    {
        PipelineConfig free_cfg = cfg;
        free_cfg.max_frames = 0;
        AsyncPipeline pipeline(free_cfg, backend);
        EXPECT_TRUE(pipeline.start());
        std::thread stopper1([&]() { pipeline.stop(); });
        std::thread stopper2([&]() { pipeline.stop(); });
        stopper1.join();
        stopper2.join();
        EXPECT_TRUE(!pipeline.is_running());
        EXPECT_EQ(pipeline.available_free_slots(), free_cfg.pool_size);
    }

    std::cout << "[PASS] test_pipeline_lease_authorization_and_estop\n";
}

void test_seqlock_authorize_fast_and_concurrency() {
    using Clock = std::chrono::steady_clock;
    auto fake_now = Clock::now();
    ControlLeaseMutex lease(
        std::chrono::milliseconds{50},
        std::chrono::milliseconds{5000},
        [&fake_now]() { return fake_now; });

    EXPECT_TRUE(lease.register_client("vla", "tok_vla", ControlPriority::CloudVLA));
    EXPECT_TRUE(lease.register_client("estop", "tok_estop", ControlPriority::SafetyEStop));

    const auto to_ns = [](Clock::time_point tp) -> std::uint64_t {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count());
    };
    const std::uint64_t vla_hash = ControlLeaseMutex::hash_client_id("vla");
    const std::uint64_t other_hash = ControlLeaseMutex::hash_client_id("other");

    // Before acquire -> Expired.
    EXPECT_EQ(lease.authorize_fast(vla_hash, 1, to_ns(fake_now)), LeaseStatus::Expired);

    auto acq = lease.acquire("vla", "tok_vla", std::chrono::milliseconds{200});
    EXPECT_EQ(acq.status, LeaseStatus::Acquired);

    // Valid holder + epoch + within TTL -> Acquired.
    EXPECT_EQ(lease.authorize_fast(vla_hash, acq.fencing_epoch, to_ns(fake_now)),
              LeaseStatus::Acquired);
    // Wrong holder hash -> DeniedNotHolder.
    EXPECT_EQ(lease.authorize_fast(other_hash, acq.fencing_epoch, to_ns(fake_now)),
              LeaseStatus::DeniedNotHolder);
    // Stale epoch -> DeniedStaleEpoch.
    EXPECT_EQ(lease.authorize_fast(vla_hash, acq.fencing_epoch + 1, to_ns(fake_now)),
              LeaseStatus::DeniedStaleEpoch);
    // Past deadline -> Expired (wait-free without calling cold path).
    EXPECT_EQ(lease.authorize_fast(vla_hash, acq.fencing_epoch,
                                   to_ns(fake_now + std::chrono::milliseconds{250})),
              LeaseStatus::Expired);

    // E-Stop latch immediately reflected via seqlock.
    auto es = lease.acquire("estop", "tok_estop", std::chrono::milliseconds{100});
    EXPECT_EQ(es.status, LeaseStatus::Preempted);
    EXPECT_TRUE(lease.is_estop_latched_fast());
    EXPECT_EQ(lease.authorize_fast(vla_hash, acq.fencing_epoch, to_ns(fake_now)),
              LeaseStatus::DeniedEStopLatched);

    EXPECT_EQ(lease.clear_estop("estop", "tok_estop").status, LeaseStatus::Released);
    EXPECT_TRUE(!lease.is_estop_latched_fast());
    EXPECT_EQ(lease.authorize_fast(vla_hash, acq.fencing_epoch, to_ns(fake_now)),
              LeaseStatus::Expired);

    // Multi-threaded seqlock writer/reader stress test (verifies TSan cleanliness).
    ControlLeaseMutex mt_lease(std::chrono::milliseconds{20}, std::chrono::milliseconds{5000});
    mt_lease.register_client("op", "tok_op", ControlPriority::LocalTeleop);
    mt_lease.register_client("es", "tok_es", ControlPriority::SafetyEStop);
    const std::uint64_t op_hash = ControlLeaseMutex::hash_client_id("op");

    std::atomic<bool> stop_reader{false};
    std::atomic<std::uint64_t> reads{0};
    std::thread reader([&]() {
        while (!stop_reader.load(std::memory_order_acquire)) {
            const std::uint64_t now_ns = to_ns(Clock::now());
            const auto st = mt_lease.authorize_fast(op_hash, 1, now_ns);
            (void)st;
            reads.fetch_add(1, std::memory_order_relaxed);
        }
    });

    for (int i = 0; i < 1000; ++i) {
        auto r = mt_lease.acquire("op", "tok_op", std::chrono::milliseconds{100});
        if (r.ok()) {
            mt_lease.renew("op", "tok_op", r.fencing_epoch, std::chrono::milliseconds{100});
            if ((i % 10) == 0) {
                mt_lease.acquire("es", "tok_es", std::chrono::milliseconds{100});
                mt_lease.clear_estop("es", "tok_es");
            } else {
                mt_lease.release("op", "tok_op", r.fencing_epoch);
            }
        }
    }
    stop_reader.store(true, std::memory_order_release);
    reader.join();

    EXPECT_TRUE(reads.load() > 0);
    std::cout << "[PASS] test_seqlock_authorize_fast_and_concurrency (reads="
              << reads.load() << ")\n";
}

void test_pipeline_watchdog_fail_safe() {
    PipelineConfig cfg{};
    cfg.target_fps = 60.0;
    cfg.pool_size = 8;
    cfg.input_elements = 256;
    cfg.backpressure = BackpressurePolicy::DropOldest;
    cfg.max_frames = 3;
    cfg.simulated_control_us = 10;
    cfg.control_watchdog_ms = 20;  // 20 ms watchdog

    // 100 ms simulated inference stall >> 20 ms watchdog timeout.
    auto stalled_backend = std::make_shared<MockTensorRTBackend>(100000, 8);

    std::atomic<std::uint64_t> watchdog_cb_count{0};
    std::atomic<bool> watchdog_frames_zeroed{true};

    AsyncPipeline pipeline(cfg, stalled_backend, [&](const FrameSlot& slot) {
        if (slot.watchdog_triggered) {
            watchdog_cb_count.fetch_add(1, std::memory_order_relaxed);
            if (slot.authorized) {
                watchdog_frames_zeroed.store(false, std::memory_order_relaxed);
            }
            for (float v : slot.action_output) {
                if (v != 0.0f) {
                    watchdog_frames_zeroed.store(false, std::memory_order_relaxed);
                }
            }
        }
    });

    EXPECT_TRUE(pipeline.start());
    pipeline.wait_until_complete();

    const auto m = pipeline.metrics();
    EXPECT_TRUE(m.watchdog_trips > 0);
    EXPECT_EQ(watchdog_cb_count.load(), m.watchdog_trips);
    EXPECT_TRUE(watchdog_frames_zeroed.load());
    EXPECT_EQ(pipeline.available_free_slots(), cfg.pool_size);

    std::cout << "[PASS] test_pipeline_watchdog_fail_safe (watchdog_trips="
              << m.watchdog_trips << ")\n";
}

void test_pipeline_action_space_failsafe_modes() {
    class ConstantActionBackend final : public IInferenceBackend {
    public:
        explicit ConstantActionBackend(float target_val) : target_val_(target_val) {}
        bool infer(const FrameSlot&,
                   std::array<float, 16>& action_out,
                   std::size_t& action_dim) override {
            action_out.fill(0.0f);
            for (std::size_t i = 0; i < 4; ++i) {
                action_out[i] = target_val_;
            }
            action_dim = 4;
            return true;
        }

    private:
        float target_val_;
    };

    auto backend = std::make_shared<ConstantActionBackend>(0.8f);

    auto run_mode = [&](ActionSpaceMode mode, std::vector<float>& fault_samples) {
        ControlLeaseMutex lease(std::chrono::milliseconds{50}, std::chrono::milliseconds{10000});
        EXPECT_TRUE(lease.register_client("op", "tok_op", ControlPriority::LocalTeleop));
        EXPECT_TRUE(lease.register_client("estop", "tok_estop", ControlPriority::SafetyEStop));
        auto acq = lease.acquire("op", "tok_op", std::chrono::milliseconds{5000});
        EXPECT_EQ(acq.status, LeaseStatus::Acquired);

        PipelineConfig cfg{};
        cfg.target_fps = 200.0;
        cfg.pool_size = 8;
        cfg.input_elements = 64;
        cfg.backpressure = BackpressurePolicy::DropOldest;
        cfg.max_frames = 40;
        cfg.simulated_control_us = 10;
        cfg.control_watchdog_ms = 0;
        cfg.action_space_mode = mode;
        cfg.position_damping_factor = 0.95f;

        std::atomic<std::uint64_t> auth_seen{0};
        std::atomic<bool> estop_triggered{false};
        std::mutex samples_mu;

        AsyncPipeline pipeline(
            cfg, backend,
            [&](const FrameSlot& slot) {
                if (slot.authorized) {
                    const auto n = auth_seen.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n == 5 && !estop_triggered.exchange(true, std::memory_order_acq_rel)) {
                        lease.acquire("estop", "tok_estop", std::chrono::milliseconds{200});
                    }
                } else {
                    std::lock_guard<std::mutex> lk(samples_mu);
                    fault_samples.push_back(slot.action_output[0]);
                }
            },
            &lease, LeaseToken{"op", "tok_op", acq.fencing_epoch});

        // Also exercise concurrent seqlock set_lease_token() updates while running.
        EXPECT_TRUE(pipeline.start());
        for (int i = 0; i < 4; ++i) {
            pipeline.set_lease_token(LeaseToken{"op", "tok_op", acq.fencing_epoch});
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        pipeline.wait_until_complete();
        EXPECT_EQ(pipeline.available_free_slots(), cfg.pool_size);
        EXPECT_TRUE(auth_seen.load() >= 5);
    };

    // 1. TorqueZero mode: every post-E-Stop frame must be strictly 0.0f.
    std::vector<float> torque_faults;
    run_mode(ActionSpaceMode::TorqueZero, torque_faults);
    EXPECT_TRUE(torque_faults.size() >= 3);
    for (float v : torque_faults) {
        EXPECT_EQ(v, 0.0f);
    }

    // 2. PositionDampedHold mode: post-E-Stop frames must damp smoothly (0.8 * 0.95^k)
    //    instead of slamming position targets to 0.0f.
    std::vector<float> pos_faults;
    run_mode(ActionSpaceMode::PositionDampedHold, pos_faults);
    EXPECT_TRUE(pos_faults.size() >= 3);
    EXPECT_TRUE(std::fabs(pos_faults[0] - (0.8f * 0.95f)) < 1e-4f);
    EXPECT_TRUE(std::fabs(pos_faults[1] - (0.8f * 0.95f * 0.95f)) < 1e-4f);
    for (std::size_t i = 1; i < pos_faults.size(); ++i) {
        EXPECT_TRUE(pos_faults[i] > 0.0f);
        EXPECT_TRUE(pos_faults[i] < pos_faults[i - 1]);
    }

    std::cout << "[PASS] test_pipeline_action_space_failsafe_modes (torque_samples="
              << torque_faults.size() << ", damped_samples=" << pos_faults.size()
              << ", first_damped=" << pos_faults[0] << ")\n";
}

}  // namespace

int main() {
    std::cout << "=== edge-trt-pipeline C++17 Unit & Concurrency Stress Suite ===\n";
    test_spsc_basic_and_move_only();
    test_spsc_1m_lockfree_integrity();
    test_lease_auth_ttl_and_renewal();
    test_lease_estop_latching_and_clear();
    test_lease_preemption_and_concurrency();
    test_seqlock_authorize_fast_and_concurrency();
    test_pipeline_e2e_zero_leak_and_latency();
    test_pipeline_drop_oldest_backpressure();
    test_pipeline_lease_authorization_and_estop();
    test_pipeline_watchdog_fail_safe();
    test_pipeline_action_space_failsafe_modes();

    if (g_failures == 0) {
        std::cout << "=== ALL TESTS PASSED ===\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "=== FAILED WITH " << g_failures << " ERROR(S) ===\n";
    return EXIT_FAILURE;
}
