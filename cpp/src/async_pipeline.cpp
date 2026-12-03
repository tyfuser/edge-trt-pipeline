#include "async_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace edge_trt {

namespace {

inline double duration_us(FrameSlot::TimePoint start, FrameSlot::TimePoint end) noexcept {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

}  // namespace

// ============================================================================
// LatencyHistogram
// ============================================================================

LatencyHistogram::LatencyHistogram()
    : buckets_(std::make_unique<std::atomic<std::uint64_t>[]>(kTotalBuckets)) {
    reset();
}

void LatencyHistogram::reset() noexcept {
    for (std::size_t i = 0; i < kTotalBuckets; ++i) {
        buckets_[i].store(0, std::memory_order_relaxed);
    }
    count_.store(0, std::memory_order_relaxed);
    sum_us_.store(0.0, std::memory_order_relaxed);
    min_us_.store(0.0, std::memory_order_relaxed);
    max_us_.store(0.0, std::memory_order_relaxed);
}

void LatencyHistogram::record_us(double us) noexcept {
    if (us < 0.0) {
        us = 0.0;
    }
    const std::uint64_t prev_count = count_.load(std::memory_order_relaxed);
    if (prev_count == 0) {
        min_us_.store(us, std::memory_order_relaxed);
        max_us_.store(us, std::memory_order_relaxed);
    } else {
        if (us < min_us_.load(std::memory_order_relaxed)) {
            min_us_.store(us, std::memory_order_relaxed);
        }
        if (us > max_us_.load(std::memory_order_relaxed)) {
            max_us_.store(us, std::memory_order_relaxed);
        }
    }
    sum_us_.store(sum_us_.load(std::memory_order_relaxed) + us, std::memory_order_relaxed);

    std::size_t idx = kTotalBuckets - 1;
    if (us < static_cast<double>(kFineBuckets)) {
        idx = static_cast<std::size_t>(us);
    } else if (us < 100000.0) {
        const std::size_t coarse = static_cast<std::size_t>((us - 10000.0) / 10.0);
        idx = kFineBuckets + std::min(coarse, kCoarseBuckets - 1);
    }
    buckets_[idx].fetch_add(1, std::memory_order_relaxed);
    count_.store(prev_count + 1, std::memory_order_release);
}

LatencySummary LatencyHistogram::summarize() const noexcept {
    LatencySummary s{};

    // Snapshot all buckets first so total_count is strictly consistent with
    // the bucket distribution (eliminates torn reads between count_ and buckets_).
    std::vector<std::uint64_t> snap(kTotalBuckets, 0);
    std::uint64_t total_count = 0;
    for (std::size_t i = 0; i < kTotalBuckets; ++i) {
        const std::uint64_t b = buckets_[i].load(std::memory_order_relaxed);
        snap[i] = b;
        total_count += b;
    }
    if (total_count == 0) {
        return s;
    }

    const std::uint64_t c_hint = count_.load(std::memory_order_acquire);
    const double min_v = min_us_.load(std::memory_order_relaxed);
    const double max_v = std::max(min_v, max_us_.load(std::memory_order_relaxed));
    const double sum_v = sum_us_.load(std::memory_order_relaxed);

    auto target_for = [total_count](double p) -> std::uint64_t {
        const double rank = std::ceil((p / 100.0) * static_cast<double>(total_count));
        return std::max<std::uint64_t>(1, static_cast<std::uint64_t>(rank));
    };

    const std::uint64_t t50 = target_for(50.0);
    const std::uint64_t t95 = target_for(95.0);
    const std::uint64_t t99 = target_for(99.0);
    const std::uint64_t t999 = target_for(99.9);

    auto bucket_val = [min_v, max_v](std::size_t i) -> double {
        double val = 0.0;
        if (i < kFineBuckets) {
            val = static_cast<double>(i);
        } else if (i < kFineBuckets + kCoarseBuckets) {
            val = 10000.0 + static_cast<double>(i - kFineBuckets) * 10.0;
        } else {
            val = max_v;
        }
        return std::clamp(val, min_v, max_v);
    };

    bool found50 = false;
    bool found95 = false;
    bool found99 = false;
    bool found999 = false;
    double p50 = max_v;
    double p95 = max_v;
    double p99 = max_v;
    double p999 = max_v;

    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < kTotalBuckets; ++i) {
        cumulative += snap[i];
        if (!found50 && cumulative >= t50) {
            p50 = bucket_val(i);
            found50 = true;
        }
        if (!found95 && cumulative >= t95) {
            p95 = bucket_val(i);
            found95 = true;
        }
        if (!found99 && cumulative >= t99) {
            p99 = bucket_val(i);
            found99 = true;
        }
        if (!found999 && cumulative >= t999) {
            p999 = bucket_val(i);
            found999 = true;
            break;
        }
    }

    s.count = total_count;
    s.min_us = min_v;
    s.mean_us = (c_hint > 0) ? (sum_v / static_cast<double>(c_hint)) : p50;
    s.p50_us = p50;
    s.p95_us = p95;
    s.p99_us = p99;
    s.p999_us = p999;
    s.max_us = max_v;
    return s;
}

// ============================================================================
// MockTensorRTBackend
// ============================================================================

MockTensorRTBackend::MockTensorRTBackend(std::uint32_t simulated_infer_us,
                                         std::size_t action_dim) noexcept
    : simulated_infer_us_(simulated_infer_us),
      action_dim_(std::min<std::size_t>(action_dim, 16)) {}

bool MockTensorRTBackend::infer(const FrameSlot& input,
                                std::array<float, 16>& action_out,
                                std::size_t& action_dim) {
    const auto start = FrameSlot::Clock::now();

    // Perform real stride-1 memory reads over the zero-copy tensor buffer.
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const std::size_t n = input.tensor_buffer.size();
    const float* data = input.tensor_buffer.data();
    for (std::size_t i = 0; i + 1 < n; i += 2) {
        acc0 += data[i];
        acc1 += data[i + 1];
    }

    const float scale = (n > 0) ? (1.0f / static_cast<float>(n)) : 0.0f;
    for (std::size_t d = 0; d < action_dim_; ++d) {
        const float base = ((d & 1U) == 0U) ? acc0 : acc1;
        action_out[d] = std::tanh(base * scale + 0.01f * static_cast<float>(d));
    }
    action_dim = action_dim_;

    if (simulated_infer_us_ > 0) {
        const auto target = start + std::chrono::microseconds(simulated_infer_us_);
        const auto now = FrameSlot::Clock::now();
        if (target > now) {
            constexpr auto kSpinGuard = std::chrono::microseconds(150);
            if (target - now > kSpinGuard) {
                std::this_thread::sleep_until(target - kSpinGuard);
            }
            while (FrameSlot::Clock::now() < target) {
                // Short spin for deterministic sub-millisecond timing.
            }
        }
    }
    return true;
}

// ============================================================================
// AsyncPipeline
// ============================================================================

std::int64_t AsyncPipeline::steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               FrameSlot::Clock::now().time_since_epoch())
        .count();
}

AsyncPipeline::AsyncPipeline(const PipelineConfig& config,
                             std::shared_ptr<IInferenceBackend> backend,
                             ControlCallback control_cb,
                             ControlLeaseMutex* lease_mutex,
                             LeaseToken lease_token)
    : config_(config),
      backend_(std::move(backend)),
      control_cb_(std::move(control_cb)),
      lease_mutex_(lease_mutex),
      lease_client_hash_(ControlLeaseMutex::hash_client_id(lease_token.client_id)),
      lease_epoch_(lease_token.fencing_epoch) {
    if (!backend_) {
        throw std::invalid_argument("AsyncPipeline requires a non-null IInferenceBackend");
    }
    if (config_.target_fps <= 0.0) {
        throw std::invalid_argument("AsyncPipeline target_fps must be > 0");
    }
    if (config_.pool_size < 2 || config_.pool_size > kQueueCapacity) {
        throw std::invalid_argument("AsyncPipeline pool_size must be in [2, kQueueCapacity]");
    }

    frame_pool_.resize(config_.pool_size);
    local_free_slots_.reserve(config_.pool_size);
    for (std::size_t i = 0; i < config_.pool_size; ++i) {
        frame_pool_[i].slot_id = static_cast<std::uint32_t>(i);
        frame_pool_[i].tensor_buffer.assign(config_.input_elements, 0.0f);
        local_free_slots_.push_back(static_cast<std::uint32_t>(i));
    }
    free_slot_count_.store(config_.pool_size, std::memory_order_release);
}

AsyncPipeline::~AsyncPipeline() {
    stop();
}

void AsyncPipeline::set_lease_token(LeaseToken token) {
    std::lock_guard<std::mutex> lock(lease_token_mu_);
    const std::uint64_t s = lease_token_seq_.load(std::memory_order_relaxed);
    lease_token_seq_.store(s + 1, std::memory_order_release);
    lease_client_hash_.store(
        ControlLeaseMutex::hash_client_id(token.client_id), std::memory_order_release);
    lease_epoch_.store(token.fencing_epoch, std::memory_order_release);
    lease_token_seq_.store(s + 2, std::memory_order_release);
}

std::pair<std::uint64_t, std::uint64_t> AsyncPipeline::read_lease_token_fast() const noexcept {
    for (;;) {
        const std::uint64_t s1 = lease_token_seq_.load(std::memory_order_acquire);
        if ((s1 & 1ULL) != 0ULL) {
            continue;
        }
        const std::uint64_t client_hash = lease_client_hash_.load(std::memory_order_acquire);
        const std::uint64_t epoch = lease_epoch_.load(std::memory_order_acquire);
        const std::uint64_t s2 = lease_token_seq_.load(std::memory_order_acquire);
        if (s1 == s2) {
            return {client_hash, epoch};
        }
    }
}

void AsyncPipeline::precise_wait_until(FrameSlot::TimePoint target) noexcept {
    const auto now = FrameSlot::Clock::now();
    if (target <= now) {
        return;
    }
    constexpr auto kSpinGuard = std::chrono::microseconds(150);
    if (target - now > kSpinGuard) {
        std::this_thread::sleep_until(target - kSpinGuard);
    }
    while (FrameSlot::Clock::now() < target) {
        // Low-jitter busy spin for final ~150 us.
    }
}

void AsyncPipeline::reclaim_returned_slots_capture_only() noexcept {
    std::uint32_t slot_id = 0;
    while (control_to_capture_free_.try_pop(slot_id)) {
        local_free_slots_.push_back(slot_id);
    }
    while (infer_to_capture_free_.try_pop(slot_id)) {
        local_free_slots_.push_back(slot_id);
    }
}

bool AsyncPipeline::start() {
    LifecycleState expected = LifecycleState::Stopped;
    if (!state_.compare_exchange_strong(
            expected, LifecycleState::Starting, std::memory_order_acq_rel)) {
        return false;
    }

    capture_done_.store(false, std::memory_order_release);
    infer_done_.store(false, std::memory_order_release);

    captured_frames_.store(0, std::memory_order_relaxed);
    inferred_frames_.store(0, std::memory_order_relaxed);
    controlled_frames_.store(0, std::memory_order_relaxed);
    dropped_backpressure_frames_.store(0, std::memory_order_relaxed);
    dropped_stale_frames_.store(0, std::memory_order_relaxed);
    unauthorized_drops_.store(0, std::memory_order_relaxed);
    watchdog_trips_.store(0, std::memory_order_relaxed);

    queue_delay_hist_.reset();
    inference_hist_.reset();
    control_hist_.reset();
    e2e_hist_.reset();

    const std::int64_t now_ns = steady_now_ns();
    start_time_ns_.store(now_ns, std::memory_order_release);
    end_time_ns_.store(now_ns, std::memory_order_release);

    running_.store(true, std::memory_order_release);

    try {
        // Start downstream stages first so they are ready before frame 0 arrives.
        control_thread_ = std::thread(&AsyncPipeline::control_loop, this);
        infer_thread_ = std::thread(&AsyncPipeline::infer_loop, this);
        capture_thread_ = std::thread(&AsyncPipeline::capture_loop, this);
    } catch (...) {
        running_.store(false, std::memory_order_release);
        if (capture_thread_.joinable()) {
            capture_thread_.join();
        }
        capture_done_.store(true, std::memory_order_release);
        if (infer_thread_.joinable()) {
            infer_thread_.join();
        }
        infer_done_.store(true, std::memory_order_release);
        if (control_thread_.joinable()) {
            control_thread_.join();
        }
        state_.store(LifecycleState::Stopped, std::memory_order_release);
        throw;
    }

    state_.store(LifecycleState::Running, std::memory_order_release);
    return true;
}

void AsyncPipeline::stop() {
    while (true) {
        LifecycleState cur = state_.load(std::memory_order_acquire);
        if (cur == LifecycleState::Stopped) {
            return;
        }
        if (cur == LifecycleState::Starting) {
            // Wait for concurrent start() to finish launching threads before joining.
            std::this_thread::yield();
            continue;
        }
        if (cur == LifecycleState::Stopping) {
            // Another thread is already stopping; wait until fully stopped.
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        if (state_.compare_exchange_strong(
                cur, LifecycleState::Stopping, std::memory_order_acq_rel)) {
            break;
        }
    }

    running_.store(false, std::memory_order_release);

    if (capture_thread_.joinable()) {
        capture_thread_.join();
    }
    capture_done_.store(true, std::memory_order_release);

    if (infer_thread_.joinable()) {
        infer_thread_.join();
    }
    infer_done_.store(true, std::memory_order_release);

    if (control_thread_.joinable()) {
        control_thread_.join();
    }

    end_time_ns_.store(steady_now_ns(), std::memory_order_release);
    reclaim_returned_slots_capture_only();
    state_.store(LifecycleState::Stopped, std::memory_order_release);
}

void AsyncPipeline::wait_until_complete() {
    while (true) {
        const LifecycleState cur = state_.load(std::memory_order_acquire);
        if (cur == LifecycleState::Stopped || cur == LifecycleState::Stopping) {
            break;
        }
        if (cur == LifecycleState::Running && capture_done_.load(std::memory_order_acquire)) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    stop();
}

std::size_t AsyncPipeline::available_free_slots() const noexcept {
    return free_slot_count_.load(std::memory_order_acquire);
}

void AsyncPipeline::capture_loop() {
    const auto period_ns = std::chrono::nanoseconds(
        static_cast<std::int64_t>(1e9 / config_.target_fps));

    auto next_tick = FrameSlot::Clock::now();
    std::uint64_t seq = 0;

    while (running_.load(std::memory_order_acquire)) {
        if (config_.max_frames > 0 && seq >= config_.max_frames) {
            break;
        }

        reclaim_returned_slots_capture_only();

        if (local_free_slots_.empty()) {
            // Pool exhausted under severe downstream backpressure: drop frame without blocking.
            dropped_backpressure_frames_.fetch_add(1, std::memory_order_relaxed);
        } else {
            const std::uint32_t slot_id = local_free_slots_.back();
            local_free_slots_.pop_back();

            FrameSlot& slot = frame_pool_[slot_id];
            slot.frame_seq = seq;
            slot.capture_ts = FrameSlot::Clock::now();

            // Write lightweight synthetic sensor signal into pre-allocated tensor (zero-copy).
            const float val = 0.001f * static_cast<float>((seq % 256) + 1);
            if (!slot.tensor_buffer.empty()) {
                slot.tensor_buffer[0] = val;
                slot.tensor_buffer[slot.tensor_buffer.size() - 1] = -val;
            }

            if (capture_to_infer_.try_push(slot_id)) {
                free_slot_count_.fetch_sub(1, std::memory_order_release);
                captured_frames_.fetch_add(1, std::memory_order_relaxed);
            } else {
                local_free_slots_.push_back(slot_id);
                dropped_backpressure_frames_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        ++seq;
        next_tick += period_ns;
        const auto now = FrameSlot::Clock::now();
        if (next_tick < now) {
            next_tick = now;
        }
        if (config_.max_frames == 0 || seq < config_.max_frames) {
            precise_wait_until(next_tick);
        }
    }

    capture_done_.store(true, std::memory_order_release);
}

void AsyncPipeline::infer_loop() {
    std::uint32_t idle_spins = 0;

    while (true) {
        std::uint32_t slot_id = 0;
        if (!capture_to_infer_.try_pop(slot_id)) {
            if (capture_done_.load(std::memory_order_acquire)) {
                break;
            }
            if (++idle_spins < 64) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        idle_spins = 0;

        // Freshness-first DropOldest policy: drain any newer frames already queued,
        // recycling stale frames immediately so inference always runs on the latest sensor data.
        if (config_.backpressure == BackpressurePolicy::DropOldest) {
            std::uint32_t newer_slot = 0;
            while (capture_to_infer_.try_pop(newer_slot)) {
                while (!infer_to_capture_free_.try_push(slot_id)) {
                    std::this_thread::yield();
                }
                free_slot_count_.fetch_add(1, std::memory_order_release);
                dropped_stale_frames_.fetch_add(1, std::memory_order_relaxed);
                slot_id = newer_slot;
            }
        }

        FrameSlot& slot = frame_pool_[slot_id];
        slot.infer_start_ts = FrameSlot::Clock::now();
        queue_delay_hist_.record_us(duration_us(slot.capture_ts, slot.infer_start_ts));

        const bool ok = backend_->infer(slot, slot.action_output, slot.action_dim);
        slot.infer_end_ts = FrameSlot::Clock::now();
        inference_hist_.record_us(duration_us(slot.infer_start_ts, slot.infer_end_ts));

        if (!ok) {
            while (!infer_to_capture_free_.try_push(slot_id)) {
                std::this_thread::yield();
            }
            free_slot_count_.fetch_add(1, std::memory_order_release);
            continue;
        }

        inferred_frames_.fetch_add(1, std::memory_order_relaxed);

        if (!infer_to_control_.try_push(slot_id)) {
            while (!infer_to_capture_free_.try_push(slot_id)) {
                std::this_thread::yield();
            }
            free_slot_count_.fetch_add(1, std::memory_order_release);
            dropped_backpressure_frames_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    infer_done_.store(true, std::memory_order_release);
}

void AsyncPipeline::control_loop() {
    std::uint32_t idle_spins = 0;

    // Pre-allocated fail-safe frame used by the control watchdog (zero hot-path allocations).
    FrameSlot watchdog_slot{};
    watchdog_slot.slot_id = 0xFFFFFFFFu;
    watchdog_slot.action_output.fill(0.0f);
    watchdog_slot.action_dim = 8;
    watchdog_slot.authorized = false;
    watchdog_slot.watchdog_triggered = true;

    const auto watchdog_period = std::chrono::milliseconds(config_.control_watchdog_ms);
    auto last_frame_ts = FrameSlot::Clock::now();
    std::uint64_t last_seq = 0;
    std::size_t last_action_dim = 8;
    std::array<float, 16> last_safe_action{};
    bool has_safe_action = false;
    const float damping = std::clamp(config_.position_damping_factor, 0.0f, 1.0f);

    auto apply_failsafe_action = [&](std::array<float, 16>& out, std::size_t dim) noexcept {
        out.fill(0.0f);
        if (config_.action_space_mode == ActionSpaceMode::PositionDampedHold && has_safe_action) {
            const std::size_t n = std::min(dim, out.size());
            for (std::size_t i = 0; i < n; ++i) {
                last_safe_action[i] *= damping;
                out[i] = last_safe_action[i];
            }
        }
    };

    while (true) {
        std::uint32_t slot_id = 0;
        if (!infer_to_control_.try_pop(slot_id)) {
            if (infer_done_.load(std::memory_order_acquire)) {
                break;
            }
            if (config_.control_watchdog_ms > 0) {
                const auto now = FrameSlot::Clock::now();
                if (now - last_frame_ts >= watchdog_period) {
                    watchdog_slot.frame_seq = last_seq;
                    apply_failsafe_action(watchdog_slot.action_output, last_action_dim);
                    watchdog_slot.action_dim = last_action_dim;
                    watchdog_slot.authorized = false;
                    watchdog_slot.estop_active =
                        (lease_mutex_ != nullptr && lease_mutex_->is_estop_latched_fast());
                    watchdog_slot.watchdog_triggered = true;
                    watchdog_slot.control_end_ts = now;

                    watchdog_trips_.fetch_add(1, std::memory_order_relaxed);
                    if (control_cb_) {
                        control_cb_(watchdog_slot);
                    }
                    last_frame_ts = now;
                }
            }
            if (++idle_spins < 64) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        idle_spins = 0;

        FrameSlot& slot = frame_pool_[slot_id];
        const auto ctrl_start = FrameSlot::Clock::now();
        last_frame_ts = ctrl_start;
        last_seq = slot.frame_seq;
        if (slot.action_dim > 0) {
            last_action_dim = slot.action_dim;
        }

        bool authorized = true;
        bool estop_active = false;
        if (lease_mutex_ != nullptr) {
            const auto [client_hash, expected_epoch] = read_lease_token_fast();
            const std::uint64_t now_ns = static_cast<std::uint64_t>(std::max<std::int64_t>(
                0, std::chrono::duration_cast<std::chrono::nanoseconds>(
                       ctrl_start.time_since_epoch())
                       .count()));
            const LeaseStatus status =
                lease_mutex_->authorize_fast(client_hash, expected_epoch, now_ns);
            if (status != LeaseStatus::Acquired) {
                authorized = false;
                estop_active = (status == LeaseStatus::DeniedEStopLatched);
            }
        }

        slot.authorized = authorized;
        slot.estop_active = estop_active;
        slot.watchdog_triggered = false;

        if (!authorized) {
            // Command-space-aware fail-safe: in TorqueZero mode explicitly zero actuator output;
            // in PositionDampedHold mode smoothly damp/hold last authorized joint target instead
            // of slamming position-controlled actuators to 0.0 rad. Always dispatch to control_cb_.
            apply_failsafe_action(slot.action_output, last_action_dim);
            unauthorized_drops_.fetch_add(1, std::memory_order_relaxed);
            if (control_cb_) {
                control_cb_(slot);
            }
            slot.control_end_ts = FrameSlot::Clock::now();
        } else {
            last_safe_action = slot.action_output;
            has_safe_action = true;
            if (control_cb_) {
                control_cb_(slot);
            }

            if (config_.simulated_control_us > 0) {
                precise_wait_until(ctrl_start +
                                   std::chrono::microseconds(config_.simulated_control_us));
            }

            slot.control_end_ts = FrameSlot::Clock::now();
            control_hist_.record_us(duration_us(ctrl_start, slot.control_end_ts));
            e2e_hist_.record_us(duration_us(slot.capture_ts, slot.control_end_ts));

            controlled_frames_.fetch_add(1, std::memory_order_relaxed);
        }

        while (!control_to_capture_free_.try_push(slot_id)) {
            std::this_thread::yield();
        }
        free_slot_count_.fetch_add(1, std::memory_order_release);
    }
}

PipelineMetrics AsyncPipeline::metrics() const {
    PipelineMetrics m{};
    m.captured_frames = captured_frames_.load(std::memory_order_acquire);
    m.inferred_frames = inferred_frames_.load(std::memory_order_acquire);
    m.controlled_frames = controlled_frames_.load(std::memory_order_acquire);
    m.dropped_backpressure_frames =
        dropped_backpressure_frames_.load(std::memory_order_acquire);
    m.dropped_stale_frames = dropped_stale_frames_.load(std::memory_order_acquire);
    m.unauthorized_drops = unauthorized_drops_.load(std::memory_order_acquire);
    m.watchdog_trips = watchdog_trips_.load(std::memory_order_acquire);

    const std::int64_t start_ns = start_time_ns_.load(std::memory_order_acquire);
    const std::int64_t finish_ns =
        (state_.load(std::memory_order_acquire) == LifecycleState::Running)
            ? steady_now_ns()
            : end_time_ns_.load(std::memory_order_acquire);
    m.elapsed_sec =
        (finish_ns > start_ns) ? (static_cast<double>(finish_ns - start_ns) * 1e-9) : 0.0;
    if (m.elapsed_sec > 0.0) {
        m.effective_fps = static_cast<double>(m.controlled_frames) / m.elapsed_sec;
    }

    const std::uint64_t total_attempted =
        m.captured_frames + m.dropped_backpressure_frames;
    const std::uint64_t total_dropped =
        m.dropped_backpressure_frames + m.dropped_stale_frames;
    if (total_attempted > 0) {
        m.frame_drop_rate =
            static_cast<double>(total_dropped) / static_cast<double>(total_attempted);
    }

    m.queue_delay_us = queue_delay_hist_.summarize();
    m.inference_us = inference_hist_.summarize();
    m.control_us = control_hist_.summarize();
    m.e2e_us = e2e_hist_.summarize();
    return m;
}

}  // namespace edge_trt
