#pragma once

#include "control_lease_mutex.hpp"
#include "inference_backend.hpp"
#include "spsc_ring_buffer.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace edge_trt {

enum class BackpressurePolicy : std::uint8_t {
    /// Inference stage drains stale queued frames and always runs on the freshest frame.
    DropOldest = 0,
    /// FIFO execution; Capture drops incoming frames only when the SPSC ring is full.
    DropNewest = 1
};

enum class ActionSpaceMode : std::uint8_t {
    /// Torque / velocity command space: zero all actuator outputs (0.0 N*m / 0.0 rad/s) on fault.
    TorqueZero = 0,
    /// Joint-position command space: damp/hold last authorized target instead of slamming to 0.0 rad.
    PositionDampedHold = 1
};

struct LatencySummary {
    std::uint64_t count{0};
    double min_us{0.0};
    double mean_us{0.0};
    double p50_us{0.0};
    double p95_us{0.0};
    double p99_us{0.0};
    double p999_us{0.0};
    double max_us{0.0};
};

/**
 * @brief O(1) zero-allocation two-tier microsecond latency histogram.
 *
 * Lock-free for single-writer (`record_us`) and concurrent readers (`summarize`).
 *
 * Resolution:
 *  - [0, 10,000) us    : 1 us exact buckets  (10,000 buckets)
 *  - [10,000, 100,000) : 10 us exact buckets (9,000 buckets)
 *  - >= 100,000 us     : overflow bucket     (1 bucket)
 */
class LatencyHistogram {
public:
    static constexpr std::size_t kFineBuckets = 10000;
    static constexpr std::size_t kCoarseBuckets = 9000;
    static constexpr std::size_t kTotalBuckets = kFineBuckets + kCoarseBuckets + 1;

    LatencyHistogram();
    LatencyHistogram(const LatencyHistogram&) = delete;
    LatencyHistogram& operator=(const LatencyHistogram&) = delete;

    void reset() noexcept;
    void record_us(double us) noexcept;
    LatencySummary summarize() const noexcept;

private:
    std::unique_ptr<std::atomic<std::uint64_t>[]> buckets_;
    std::atomic<std::uint64_t> count_{0};
    std::atomic<double> sum_us_{0.0};
    std::atomic<double> min_us_{0.0};
    std::atomic<double> max_us_{0.0};
};

struct PipelineConfig {
    double target_fps{60.0};
    std::size_t pool_size{16};
    std::size_t input_elements{3 * 64 * 64};  // 12,288 floats (~48 KB per slot)
    BackpressurePolicy backpressure{BackpressurePolicy::DropOldest};
    std::uint64_t max_frames{0};  // 0 = run until stop()
    std::uint32_t simulated_control_us{50};
    /// Control-loop watchdog timeout in ms (0 = disabled). Emits fail-safe command on stall.
    std::uint32_t control_watchdog_ms{50};
    /// Actuator command space fail-safe policy on E-Stop, lease denial, or watchdog trip.
    ActionSpaceMode action_space_mode{ActionSpaceMode::TorqueZero};
    /// Per-tick damping factor in (0, 1] used when action_space_mode == PositionDampedHold.
    float position_damping_factor{0.95f};
};

struct PipelineMetrics {
    std::uint64_t captured_frames{0};
    std::uint64_t inferred_frames{0};
    std::uint64_t controlled_frames{0};
    std::uint64_t dropped_backpressure_frames{0};
    std::uint64_t dropped_stale_frames{0};
    std::uint64_t unauthorized_drops{0};
    std::uint64_t watchdog_trips{0};
    double elapsed_sec{0.0};
    double effective_fps{0.0};
    double frame_drop_rate{0.0};  // in [0.0, 1.0]

    LatencySummary queue_delay_us{};
    LatencySummary inference_us{};
    LatencySummary control_us{};
    LatencySummary e2e_us{};
};

/**
 * @brief 3-stage real-time asynchronous edge inference pipeline.
 *
 * Architecture:
 *   [Capture & Preproc] --(SPSC)--> [Async TRT/ONNX Backend] --(SPSC)--> [Control Loop]
 *           ^                                  |                              ^  |
 *           +------(SPSC free-slot return)-----+-----(SPSC free-slot return)--|--+
 *                                                                             |
 *                                             [ControlLeaseMutex (Optional Auth Gate)]
 *
 * Properties:
 *  - Every inter-stage and recycle channel is a strictly lock-free SPSC ring buffer.
 *  - Zero heap allocations in the hot path after start().
 *  - Optional per-frame ControlLeaseMutex authorization in control_loop(): unauthorized
 *    or E-Stop-latched frames zero actuator output and increment unauthorized_drops_.
 *  - Pre-allocated zero-copy FrameSlot pool with strict slot conservation.
 *  - Supports DropOldest (freshness-first robotics) and DropNewest backpressure.
 */
class AsyncPipeline {
public:
    static constexpr std::size_t kQueueCapacity = 64;
    using ControlCallback = std::function<void(const FrameSlot&)>;

    AsyncPipeline(const PipelineConfig& config,
                  std::shared_ptr<IInferenceBackend> backend,
                  ControlCallback control_cb = nullptr,
                  ControlLeaseMutex* lease_mutex = nullptr,
                  LeaseToken lease_token = {});
    ~AsyncPipeline();

    AsyncPipeline(const AsyncPipeline&) = delete;
    AsyncPipeline& operator=(const AsyncPipeline&) = delete;

    /// Update the active lease token used by control_loop() (thread-safe).
    void set_lease_token(LeaseToken token);

    /// Start all 3 pipeline threads (guarded by atomic lifecycle state machine).
    bool start();

    /// Stop capture, drain in-flight slots, join all threads, and reclaim pool.
    void stop();

    /// Block until max_frames are captured (if max_frames > 0), then stop().
    void wait_until_complete();

    bool is_running() const noexcept {
        return state_.load(std::memory_order_acquire) == LifecycleState::Running;
    }

    /// Number of free slots currently accounted for (thread-safe; equals pool_size after stop()).
    std::size_t available_free_slots() const noexcept;

    /// Full latency histograms & throughput telemetry (safe to call while running or after stop()).
    PipelineMetrics metrics() const;

private:
    enum class LifecycleState : std::uint8_t {
        Stopped = 0,
        Starting = 1,
        Running = 2,
        Stopping = 3
    };

    void capture_loop();
    void infer_loop();
    void control_loop();
    void reclaim_returned_slots_capture_only() noexcept;
    std::pair<std::uint64_t, std::uint64_t> read_lease_token_fast() const noexcept;
    static void precise_wait_until(FrameSlot::TimePoint target) noexcept;
    static std::int64_t steady_now_ns() noexcept;

    PipelineConfig config_;
    std::shared_ptr<IInferenceBackend> backend_;
    ControlCallback control_cb_;

    ControlLeaseMutex* lease_mutex_{nullptr};
    // Small C++17 / TSan-clean seqlock guaranteeing consistent (client_hash, epoch) pairs
    // on control_loop() with zero locks and zero torn reads.
    mutable std::mutex lease_token_mu_;
    alignas(64) std::atomic<std::uint64_t> lease_token_seq_{0};
    std::atomic<std::uint64_t> lease_client_hash_{0};
    std::atomic<std::uint64_t> lease_epoch_{0};

    std::vector<FrameSlot> frame_pool_;
    std::vector<std::uint32_t> local_free_slots_;
    std::atomic<std::size_t> free_slot_count_{0};

    SpscRingBuffer<std::uint32_t, kQueueCapacity> capture_to_infer_;
    SpscRingBuffer<std::uint32_t, kQueueCapacity> infer_to_control_;
    SpscRingBuffer<std::uint32_t, kQueueCapacity> infer_to_capture_free_;
    SpscRingBuffer<std::uint32_t, kQueueCapacity> control_to_capture_free_;

    std::atomic<LifecycleState> state_{LifecycleState::Stopped};
    std::atomic<bool> running_{false};
    std::atomic<bool> capture_done_{false};
    std::atomic<bool> infer_done_{false};

    std::thread capture_thread_;
    std::thread infer_thread_;
    std::thread control_thread_;

    std::atomic<std::int64_t> start_time_ns_{0};
    std::atomic<std::int64_t> end_time_ns_{0};

    std::atomic<std::uint64_t> captured_frames_{0};
    std::atomic<std::uint64_t> inferred_frames_{0};
    std::atomic<std::uint64_t> controlled_frames_{0};
    std::atomic<std::uint64_t> dropped_backpressure_frames_{0};
    std::atomic<std::uint64_t> dropped_stale_frames_{0};
    std::atomic<std::uint64_t> unauthorized_drops_{0};
    std::atomic<std::uint64_t> watchdog_trips_{0};

    // Each histogram is written exclusively by a single pipeline thread and read atomically.
    LatencyHistogram queue_delay_hist_;
    LatencyHistogram inference_hist_;
    LatencyHistogram control_hist_;
    LatencyHistogram e2e_hist_;
};

}  // namespace edge_trt
