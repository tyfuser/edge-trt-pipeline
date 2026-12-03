#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

        io_binding_.ClearBoundInputs();
        io_binding_.ClearBoundOutputs();
        io_binding_.BindInput(input_name_.c_str(), in_tensor);
        io_binding_.BindOutput(output_name_.c_str(), out_tensor);
        session_.Run(Ort::RunOptions{nullptr}, io_binding_);
        io_binding_.ClearBoundInputs();
        io_binding_.ClearBoundOutputs();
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
 * @brief RAII CUDA device + pinned host staging buffer pair for TensorRT inference.
 *
 * Ensures TensorRT `setTensorAddress()` / `enqueueV3()` NEVER receives pageable
 * host memory (`std::vector<float>::data()` or `std::array<float, 16>::data()`).
 * Allocates `cudaMalloc` device buffers and `cudaHostAllocMapped` pinned host staging
 * buffers once (lazily or pre-allocated), releasing all allocations deterministically
 * on destruction.
 */
class DeviceBufferPair {
public:
    DeviceBufferPair() = default;
    ~DeviceBufferPair() { release(); }

    DeviceBufferPair(const DeviceBufferPair&) = delete;
    DeviceBufferPair& operator=(const DeviceBufferPair&) = delete;

    bool ensure_capacity(std::size_t in_bytes, std::size_t out_bytes) noexcept {
        if (in_bytes > in_capacity_bytes_) {
            if (d_input_ != nullptr) {
                cudaFree(d_input_);
                d_input_ = nullptr;
            }
            if (h_input_ != nullptr) {
                cudaFreeHost(h_input_);
                h_input_ = nullptr;
            }
            in_capacity_bytes_ = 0;
            if (cudaMalloc(&d_input_, in_bytes) != cudaSuccess ||
                cudaHostAlloc(&h_input_, in_bytes, cudaHostAllocMapped) != cudaSuccess) {
                release_input();
                return false;
            }
            in_capacity_bytes_ = in_bytes;
        }
        if (out_bytes > out_capacity_bytes_) {
            if (d_output_ != nullptr) {
                cudaFree(d_output_);
                d_output_ = nullptr;
            }
            if (h_output_ != nullptr) {
                cudaFreeHost(h_output_);
                h_output_ = nullptr;
            }
            out_capacity_bytes_ = 0;
            if (cudaMalloc(&d_output_, out_bytes) != cudaSuccess ||
                cudaHostAlloc(&h_output_, out_bytes, cudaHostAllocMapped) != cudaSuccess) {
                release_output();
                return false;
            }
            out_capacity_bytes_ = out_bytes;
        }
        return true;
    }

    void* device_input() const noexcept { return d_input_; }
    void* device_output() const noexcept { return d_output_; }
    void* host_input() const noexcept { return h_input_; }
    void* host_output() const noexcept { return h_output_; }

private:
    void release_input() noexcept {
        if (d_input_ != nullptr) {
            cudaFree(d_input_);
            d_input_ = nullptr;
        }
        if (h_input_ != nullptr) {
            cudaFreeHost(h_input_);
            h_input_ = nullptr;
        }
        in_capacity_bytes_ = 0;
    }

    void release_output() noexcept {
        if (d_output_ != nullptr) {
            cudaFree(d_output_);
            d_output_ = nullptr;
        }
        if (h_output_ != nullptr) {
            cudaFreeHost(h_output_);
            h_output_ = nullptr;
        }
        out_capacity_bytes_ = 0;
    }

    void release() noexcept {
        release_input();
        release_output();
    }

    void* d_input_{nullptr};
    void* d_output_{nullptr};
    void* h_input_{nullptr};
    void* h_output_{nullptr};
    std::size_t in_capacity_bytes_{0};
    std::size_t out_capacity_bytes_{0};
};

/**
 * @brief TensorRT `enqueueV3` backend adapter (`-DEDGE_TRT_ENABLE_TRT`).
 *
 * Stages `FrameSlot::tensor_buffer` through pinned host memory into `cudaMalloc`
 * device buffers (`DeviceBufferPair`), binds ONLY device pointers via
 * `setTensorAddress()`, dispatches asynchronously via `enqueueV3(stream_)`,
 * and copies results D2H via `cudaMemcpyAsync` + `cudaStreamSynchronize(stream_)`.
 */
class TensorRTBackend final : public IInferenceBackend {
public:
    TensorRTBackend(nvinfer1::IExecutionContext& context,
                    cudaStream_t stream,
                    std::string input_tensor_name,
                    std::string output_tensor_name,
                    std::size_t action_dim,
                    std::size_t prealloc_input_elements = 0)
        : context_(context),
          stream_(stream),
          input_tensor_name_(std::move(input_tensor_name)),
          output_tensor_name_(std::move(output_tensor_name)),
          action_dim_(action_dim) {
        if (prealloc_input_elements > 0 && action_dim_ > 0) {
            buffers_.ensure_capacity(prealloc_input_elements * sizeof(float),
                                     action_dim_ * sizeof(float));
        }
    }

    bool infer(const FrameSlot& input,
               std::array<float, 16>& action_out,
               std::size_t& action_dim) override {
        if (action_dim_ == 0 || action_dim_ > action_out.size() || input.tensor_buffer.empty()) {
            return false;
        }
        const std::size_t in_bytes = input.tensor_buffer.size() * sizeof(float);
        const std::size_t out_bytes = action_dim_ * sizeof(float);
        if (!buffers_.ensure_capacity(in_bytes, out_bytes)) {
            return false;
        }

        // Stage into pinned host buffer and DMA H2D asynchronously.
        std::memcpy(buffers_.host_input(), input.tensor_buffer.data(), in_bytes);
        if (cudaMemcpyAsync(buffers_.device_input(), buffers_.host_input(), in_bytes,
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return false;
        }

        // Bind ONLY device pointers to TensorRT execution context.
        if (!context_.setTensorAddress(input_tensor_name_.c_str(), buffers_.device_input()) ||
            !context_.setTensorAddress(output_tensor_name_.c_str(), buffers_.device_output())) {
            return false;
        }
        if (!context_.enqueueV3(stream_)) {
            return false;
        }

        // DMA D2H into pinned host buffer and synchronize stream.
        if (cudaMemcpyAsync(buffers_.host_output(), buffers_.device_output(), out_bytes,
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return false;
        }

        std::memcpy(action_out.data(), buffers_.host_output(), out_bytes);
        action_dim = action_dim_;
        return true;
    }

private:
    nvinfer1::IExecutionContext& context_;
    cudaStream_t stream_;
    std::string input_tensor_name_;
    std::string output_tensor_name_;
    std::size_t action_dim_;
    DeviceBufferPair buffers_{};
};
#endif  // EDGE_TRT_ENABLE_TRT

}  // namespace edge_trt
