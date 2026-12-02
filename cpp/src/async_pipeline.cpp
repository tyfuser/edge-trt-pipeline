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

LatencyHistogram::LatencyHistogram() : buckets_(kTotalBuckets, 0) {}

void LatencyHistogram::reset() noexcept {
    std::fill(buckets_.begin(), buckets_.end(), 0);
    count_ = 0;
    sum_us_ = 0.0;
    min_us_ = 0.0;
    max_us_ = 0.0;
}

void LatencyHistogram::record_us(double us) noexcept {
    if (us < 0.0) {
        us = 0.0;
    }
    if (count_ == 0) {
        min_us_ = us;
        max_us_ = us;
    } else {
        if (us < min_us_) {
            min_us_ = us;
        }
        if (us > max_us_) {
            max_us_ = us;
        }
    }
    ++count_;
    sum_us_ += us;

    std::size_t idx = kTotalBuckets - 1;
    if (us < static_cast<double>(kFineBuckets)) {
        idx = static_cast<std::size_t>(us);
    } else if (us < 100000.0) {
        const std::size_t coarse = static_cast<std::size_t>((us - 10000.0) / 10.0);
        idx = kFineBuckets + std::min(coarse, kCoarseBuckets - 1);
    }
    ++buckets_[idx];
}

double LatencyHistogram::percentile_us(double p) const noexcept {
    if (count_ == 0) {
        return 0.0;
    }
    const double rank = std::ceil((p / 100.0) * static_cast<double>(count_));
    const std::uint64_t target = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(rank));

    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < kTotalBuckets; ++i) {
        cumulative += buckets_[i];
        if (cumulative >= target) {
            double val = 0.0;
            if (i < kFineBuckets) {
                val = static_cast<double>(i);
            } else if (i < kFineBuckets + kCoarseBuckets) {
                val = 10000.0 + static_cast<double>(i - kFineBuckets) * 10.0;
            } else {
                val = max_us_;
            }
            return std::clamp(val, min_us_, max_us_);
        }
    }
    return max_us_;
}

LatencySummary LatencyHistogram::summarize() const noexcept {
    LatencySummary s{};
    s.count = count_;
    if (count_ == 0) {
        return s;
    }
    s.min_us = min_us_;
    s.mean_us = sum_us_ / static_cast<double>(count_);
    s.p50_us = percentile_us(50.0);
    s.p95_us = percentile_us(95.0);
    s.p99_us = percentile_us(99.0);
    s.p999_us = percentile_us(99.9);
    s.max_us = max_us_;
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

AsyncPipeline::AsyncPipeline(const PipelineConfig& config,
                             std::shared_ptr<IInferenceBackend> backend,
                             ControlCallback control_cb)
    : config_(config),
      backend_(std::move(backend)),
      control_cb_(std::move(control_cb)) {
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
}

AsyncPipeline::~AsyncPipeline() {
    stop();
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
    bool expected = false;
    if (!running_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return false;
    }

    capture_done_.store(false, std::memory_order_release);
    infer_done_.store(false, std::memory_order_release);

    captured_frames_.store(0, std::memory_order_relaxed);
    inferred_frames_.store(0, std::memory_order_relaxed);
    controlled_frames_.store(0, std::memory_order_relaxed);
    dropped_backpressure_frames_.store(0, std::memory_order_relaxed);
    dropped_stale_frames_.store(0, std::memory_order_relaxed);

    queue_delay_hist_.reset();
    inference_hist_.reset();
    control_hist_.reset();
    e2e_hist_.reset();

    start_time_ = FrameSlot::Clock::now();
    end_time_ = start_time_;

    // Start downstream stages first so they are ready before frame 0 arrives.
    control_thread_ = std::thread(&AsyncPipeline::control_loop, this);
    infer_thread_ = std::thread(&AsyncPipeline::infer_loop, this);
    capture_thread_ = std::thread(&AsyncPipeline::capture_loop, this);
    return true;
}

void AsyncPipeline::stop() {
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

    end_time_ = FrameSlot::Clock::now();
    reclaim_returned_slots_capture_only();
}

void AsyncPipeline::wait_until_complete() {
    if (capture_thread_.joinable()) {
        capture_thread_.join();
    }
    stop();
}

std::size_t AsyncPipeline::available_free_slots() const noexcept {
    return local_free_slots_.size() +
           infer_to_capture_free_.size_approx() +
           control_to_capture_free_.size_approx();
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
            continue;
        }

        inferred_frames_.fetch_add(1, std::memory_order_relaxed);

        if (!infer_to_control_.try_push(slot_id)) {
            while (!infer_to_capture_free_.try_push(slot_id)) {
                std::this_thread::yield();
            }
            dropped_backpressure_frames_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    infer_done_.store(true, std::memory_order_release);
}

void AsyncPipeline::control_loop() {
    std::uint32_t idle_spins = 0;

    while (true) {
        std::uint32_t slot_id = 0;
        if (!infer_to_control_.try_pop(slot_id)) {
            if (infer_done_.load(std::memory_order_acquire)) {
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

        FrameSlot& slot = frame_pool_[slot_id];
        const auto ctrl_start = FrameSlot::Clock::now();

        if (control_cb_) {
            control_cb_(slot);
        }

        if (config_.simulated_control_us > 0) {
            precise_wait_until(ctrl_start + std::chrono::microseconds(config_.simulated_control_us));
        }

        slot.control_end_ts = FrameSlot::Clock::now();
        control_hist_.record_us(duration_us(ctrl_start, slot.control_end_ts));
        e2e_hist_.record_us(duration_us(slot.capture_ts, slot.control_end_ts));

        controlled_frames_.fetch_add(1, std::memory_order_relaxed);

        while (!control_to_capture_free_.try_push(slot_id)) {
            std::this_thread::yield();
        }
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

    const auto finish = running_.load(std::memory_order_acquire)
                            ? FrameSlot::Clock::now()
                            : end_time_;
    m.elapsed_sec = std::chrono::duration<double>(finish - start_time_).count();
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
