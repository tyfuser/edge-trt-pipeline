#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace edge_trt {

/// Hardware destructive interference size (128B on Apple Silicon / ARM64, 64B on x86_64).
#if defined(__APPLE__) || defined(__aarch64__)
inline constexpr std::size_t kCacheLineSize = 128;
#else
inline constexpr std::size_t kCacheLineSize = 64;
#endif

/**
 * @brief Cache-line-aligned, wait-free / lock-free Single-Producer Single-Consumer
 *        (SPSC) bounded ring buffer.
 *
 * Design highlights:
 *  - Zero mutexes, zero syscalls, zero dynamic allocations in the hot path.
 *  - Strict acquire/release memory ordering (no sequential-consistency fences).
 *  - Producer and consumer indices reside on separate cache lines
 *    (`kCacheLineSize`: 128B on ARM64 / Apple Silicon, 64B on x86_64) to
 *    eliminate false sharing across CPU cores.
 *  - Local cached remote indices avoid cross-core cache-line bouncing on the
 *    common non-full / non-empty path (Disruptor / Rigtorp optimization).
 *  - Power-of-two capacity enables single-cycle bitmask indexing.
 *
 * @tparam T        Element type (default-constructible, movable or copyable).
 * @tparam Capacity Ring buffer capacity; must be a power of 2 and >= 2.
 */
template <typename T, std::size_t Capacity>
class SpscRingBuffer {
    static_assert(Capacity >= 2, "SpscRingBuffer Capacity must be >= 2");
    static_assert((Capacity & (Capacity - 1)) == 0,
                  "SpscRingBuffer Capacity must be a power of 2");
    static_assert(std::is_default_constructible<T>::value,
                  "SpscRingBuffer element type T must be default-constructible");

public:
    static constexpr std::size_t kCapacity = Capacity;
    static constexpr std::size_t kMask = Capacity - 1;

    SpscRingBuffer() noexcept = default;
    ~SpscRingBuffer() = default;

    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;
    SpscRingBuffer(SpscRingBuffer&&) = delete;
    SpscRingBuffer& operator=(SpscRingBuffer&&) = delete;

    /**
     * @brief Attempt to enqueue an item by copy (Producer thread only).
     * @return true if enqueued, false if the buffer is full.
     */
    bool try_push(const T& item) noexcept(std::is_nothrow_copy_assignable<T>::value) {
        const std::size_t w = producer_.write_idx.load(std::memory_order_relaxed);
        if (w - producer_.cached_read_idx == Capacity) {
            producer_.cached_read_idx = consumer_.read_idx.load(std::memory_order_acquire);
            if (w - producer_.cached_read_idx == Capacity) {
                return false;
            }
        }
        buffer_[w & kMask] = item;
        producer_.write_idx.store(w + 1, std::memory_order_release);
        return true;
    }

    /**
     * @brief Attempt to enqueue an item by move (Producer thread only).
     * @return true if enqueued, false if the buffer is full.
     */
    bool try_push(T&& item) noexcept(std::is_nothrow_move_assignable<T>::value) {
        const std::size_t w = producer_.write_idx.load(std::memory_order_relaxed);
        if (w - producer_.cached_read_idx == Capacity) {
            producer_.cached_read_idx = consumer_.read_idx.load(std::memory_order_acquire);
            if (w - producer_.cached_read_idx == Capacity) {
                return false;
            }
        }
        buffer_[w & kMask] = std::move(item);
        producer_.write_idx.store(w + 1, std::memory_order_release);
        return true;
    }

    /**
     * @brief Attempt to dequeue an item (Consumer thread only).
     * @param out Destination object receiving the dequeued item.
     * @return true if an item was dequeued, false if the buffer is empty.
     */
    bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable<T>::value) {
        const std::size_t r = consumer_.read_idx.load(std::memory_order_relaxed);
        if (consumer_.cached_write_idx == r) {
            consumer_.cached_write_idx = producer_.write_idx.load(std::memory_order_acquire);
            if (consumer_.cached_write_idx == r) {
                return false;
            }
        }
        out = std::move(buffer_[r & kMask]);
        consumer_.read_idx.store(r + 1, std::memory_order_release);
        return true;
    }

    /**
     * @brief Approximate number of elements currently in the buffer.
     *        Safe to call from either thread for telemetry/monitoring.
     */
    std::size_t size_approx() const noexcept {
        const std::size_t r = consumer_.read_idx.load(std::memory_order_acquire);
        const std::size_t w = producer_.write_idx.load(std::memory_order_acquire);
        return (w >= r) ? std::min(Capacity, w - r) : 0;
    }

    bool empty_approx() const noexcept {
        return size_approx() == 0;
    }

    static constexpr std::size_t capacity() noexcept {
        return Capacity;
    }

private:
    struct alignas(kCacheLineSize) ProducerState {
        std::atomic<std::size_t> write_idx{0};
        std::size_t cached_read_idx{0};
    };

    struct alignas(kCacheLineSize) ConsumerState {
        std::atomic<std::size_t> read_idx{0};
        std::size_t cached_write_idx{0};
    };

    ProducerState producer_{};
    ConsumerState consumer_{};
    alignas(kCacheLineSize) std::array<T, Capacity> buffer_{};
};

}  // namespace edge_trt
