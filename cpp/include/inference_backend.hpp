#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef EDGE_TRT_ENABLE_ORT
#include <onnxruntime_cxx_api.h>
#endif

#ifdef EDGE_TRT_ENABLE_TRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

namespace edge_trt {

struct FrameSlot {
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    std::uint32_t slot_id{0};
    std::uint64_t frame_seq{0};

    TimePoint capture_ts{};
    TimePoint infer_start_ts{};
    TimePoint infer_end_ts{};
    TimePoint control_end_ts{};

    /// Pre-allocated CHW tensor buffer (zero heap allocation in hot path).
    std::vector<float> tensor_buffer;

    /// Inferred robot action vector (e.g., 7-DoF arm + gripper + base twist).
    std::array<float, 16> action_output{};
    std::size_t action_dim{0};

    /// Safety & authority flags evaluated in control_loop() before dispatching to actuators.
    bool authorized{true};
    bool estop_active{false};
    bool watchdog_triggered{false};
};

/// Pluggable edge inference backend interface (TensorRT / ONNX Runtime / Deterministic Simulator).
class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;
    virtual bool infer(const FrameSlot& input,
                       std::array<float, 16>& action_out,
                       std::size_t& action_dim) = 0;
};

/**
 * @brief Deterministic latency-profile simulator for CI and CPU-only hosts (macOS / x86_64).
 *
 * NOTE: This is a deterministic simulator — not a GPU TensorRT runtime. It performs
 * real stride-1 memory reads across the pre-allocated zero-copy `FrameSlot::tensor_buffer`
 * and paces to `simulated_infer_us` so pipeline backpressure, E-Stop, watchdog, and
 * tail-latency behavior can be benchmarked reproducibly without CUDA/TensorRT drivers.
 *
 * For production GPU/NPU deployment, enable `-DEDGE_TRT_ENABLE_ORT` or
 * `-DEDGE_TRT_ENABLE_TRT` to bind `FrameSlot::tensor_buffer.data()` directly via
 * `OnnxRuntimeBackend` (`Ort::IoBinding`) or `TensorRTBackend` (`enqueueV3`).
 */
class MockTensorRTBackend final : public IInferenceBackend {
public:
    explicit MockTensorRTBackend(std::uint32_t simulated_infer_us = 1500,
                                 std::size_t action_dim = 8) noexcept;

    bool infer(const FrameSlot& input,
               std::array<float, 16>& action_out,
               std::size_t& action_dim) override;

private:
    std::uint32_t simulated_infer_us_;
    std::size_t action_dim_;
};

#ifdef EDGE_TRT_ENABLE_ORT
/**
 * @brief Zero-copy ONNX Runtime backend adapter (`-DEDGE_TRT_ENABLE_ORT`).
 *
 * Binds `FrameSlot::tensor_buffer.data()` and `action_out.data()` directly into
 * `Ort::IoBinding` without intermediate host copies.
 */
class OnnxRuntimeBackend final : public IInferenceBackend {
public:
    OnnxRuntimeBackend(Ort::Session& session,
                       std::string input_name,
                       std::string output_name,
                       std::vector<std::int64_t> input_shape,
                       std::size_t action_dim)
        : session_(session),
          io_binding_(session_),
          mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          input_name_(std::move(input_name)),
          output_name_(std::move(output_name)),
          input_shape_(std::move(input_shape)),
          action_dim_(action_dim) {}

    bool infer(const FrameSlot& input,
               std::array<float, 16>& action_out,
               std::size_t& action_dim) override {
        auto* raw_in = const_cast<float*>(input.tensor_buffer.data());
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info_, raw_in, input.tensor_buffer.size(),
            input_shape_.data(), input_shape_.size());

        const std::array<std::int64_t, 2> out_shape = {
            1, static_cast<std::int64_t>(action_dim_)};
        Ort::Value out_tensor = Ort::Value::CreateTensor<float>(
            mem_info_, action_out.data(), action_dim_, out_shape.data(), out_shape.size());

        io_binding_.BindInput(input_name_.c_str(), in_tensor);
        io_binding_.BindOutput(output_name_.c_str(), out_tensor);
        session_.Run(Ort::RunOptions{nullptr}, io_binding_);
        action_dim = action_dim_;
        return true;
    }

private:
    Ort::Session& session_;
    Ort::IoBinding io_binding_;
    Ort::MemoryInfo mem_info_;
    std::string input_name_;
    std::string output_name_;
    std::vector<std::int64_t> input_shape_;
    std::size_t action_dim_;
};
#endif  // EDGE_TRT_ENABLE_ORT

#ifdef EDGE_TRT_ENABLE_TRT
/**
 * @brief Zero-copy TensorRT `enqueueV3` backend adapter (`-DEDGE_TRT_ENABLE_TRT`).
 *
 * Expects pinned/unified memory (e.g., Jetson Orin `cudaHostAllocMapped` or managed
 * buffers) or pre-bound device staging pointers; binds tensor addresses via
 * `setTensorAddress` and dispatches asynchronously via `enqueueV3(stream_)`.
 */
class TensorRTBackend final : public IInferenceBackend {
public:
    TensorRTBackend(nvinfer1::IExecutionContext& context,
                    cudaStream_t stream,
                    std::string input_tensor_name,
                    std::string output_tensor_name,
                    std::size_t action_dim)
        : context_(context),
          stream_(stream),
          input_tensor_name_(std::move(input_tensor_name)),
          output_tensor_name_(std::move(output_tensor_name)),
          action_dim_(action_dim) {}

    bool infer(const FrameSlot& input,
               std::array<float, 16>& action_out,
               std::size_t& action_dim) override {
        void* in_ptr = const_cast<float*>(input.tensor_buffer.data());
        void* out_ptr = action_out.data();
        if (!context_.setTensorAddress(input_tensor_name_.c_str(), in_ptr) ||
            !context_.setTensorAddress(output_tensor_name_.c_str(), out_ptr)) {
            return false;
        }
        if (!context_.enqueueV3(stream_)) {
            return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return false;
        }
        action_dim = action_dim_;
        return true;
    }

private:
    nvinfer1::IExecutionContext& context_;
    cudaStream_t stream_;
    std::string input_tensor_name_;
    std::string output_tensor_name_;
    std::size_t action_dim_;
};
#endif  // EDGE_TRT_ENABLE_TRT

}  // namespace edge_trt
