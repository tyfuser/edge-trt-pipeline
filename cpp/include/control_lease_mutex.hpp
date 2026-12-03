#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>

namespace edge_trt {

/// Control-authority priority levels for embodied AI teleoperation & autonomy.
enum class ControlPriority : std::uint8_t {
    AutonomousPolicy = 10,
    CloudVLA         = 20,
    RemoteTeleop     = 30,
    LocalTeleop      = 40,
    SafetyEStop      = 100
};

enum class LeaseStatus : std::uint8_t {
    Acquired = 0,
    Renewed,
    Preempted,
    Released,
    DeniedBusy,
    DeniedUnauthorized,
    DeniedInvalidTtl,
    DeniedNotHolder,
    DeniedStaleEpoch,
    DeniedEStopLatched,
    Expired
};

struct LeaseToken {
    std::string client_id{};
    std::string auth_token{};
    std::uint64_t fencing_epoch{0};
};

/// POD snapshot published via wait-free seqlock for zero-lock control-loop authorization.
struct PublishedLeaseState {
    std::uint64_t epoch{0};
    std::uint64_t holder_hash{0};
    std::uint64_t deadline_ns{0};
    std::uint8_t priority{0};
    bool estop_latched{false};
    bool active{false};
};

struct LeaseResult {
    LeaseStatus status{LeaseStatus::DeniedUnauthorized};
    std::uint64_t fencing_epoch{0};
    std::string holder_id{};
    ControlPriority holder_priority{ControlPriority::AutonomousPolicy};
    std::chrono::steady_clock::time_point expires_at{};

    bool ok() const noexcept {
        return status == LeaseStatus::Acquired ||
               status == LeaseStatus::Renewed ||
               status == LeaseStatus::Preempted ||
               status == LeaseStatus::Released;
    }
};

struct LeaseMetricsSnapshot {
    bool has_active_holder{false};
    bool estop_latched{false};
    std::string active_holder_id{};
    ControlPriority active_priority{ControlPriority::AutonomousPolicy};
    std::uint64_t current_epoch{0};
    std::int64_t remaining_ttl_ms{0};  // -1 when SafetyEStop is latched

    std::uint64_t total_acquisitions{0};
    std::uint64_t total_renewals{0};
    std::uint64_t total_preemptions{0};
    std::uint64_t total_expirations{0};
    std::uint64_t total_auth_rejections{0};
    std::uint64_t total_stale_epoch_rejections{0};
    std::uint64_t total_commands_authorized{0};
};

/**
 * @brief Multi-client robot teleoperation control-authority lease mutex.
 *
 * Prevents concurrent multi-operator command races in cloud-edge embodied AI
 * deployments by enforcing:
 *  - Per-client authentication tokens (constant-time comparison).
 *  - Monotonic TTL leases immune to NTP wall-clock jumps (`steady_clock`).
 *  - Heartbeat renewal by the active holder before TTL expiration.
 *  - Strict priority preemption (e.g., LocalTeleop or SafetyEStop immediately
 *    preempts CloudVLA / AutonomousPolicy).
 *  - Monotonic 64-bit fencing epochs so downstream actuator loops drop stale
 *    in-flight packets from preempted or expired operators.
 */
class ControlLeaseMutex {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;
    using Duration = std::chrono::milliseconds;
    using ClockFn = std::function<TimePoint()>;

    explicit ControlLeaseMutex(
        Duration min_ttl = Duration{20},
        Duration max_ttl = Duration{10000},
        ClockFn clock_fn = []() { return Clock::now(); });

    ControlLeaseMutex(const ControlLeaseMutex&) = delete;
    ControlLeaseMutex& operator=(const ControlLeaseMutex&) = delete;

    /// Register or update an authorized operator/policy client.
    bool register_client(const std::string& client_id,
                         const std::string& auth_token,
                         ControlPriority priority);

    /// Revoke a client; if it currently holds the lease, immediately release it.
    bool revoke_client(const std::string& client_id);

    /// Acquire control authority, renew if already holder, or preempt lower priority.
    LeaseResult acquire(const std::string& client_id,
                        const std::string& auth_token,
                        Duration ttl);

    /// Heartbeat renewal for the active holder, verified against expected fencing epoch.
    LeaseResult renew(const std::string& client_id,
                      const std::string& auth_token,
                      std::uint64_t expected_epoch,
                      Duration ttl);

    /// Hot-path gate for every incoming actuator/teleop command packet (full mutex + token check).
    LeaseResult authorize_command(const std::string& client_id,
                                  const std::string& auth_token,
                                  std::uint64_t fencing_epoch);

    /// Deterministic 64-bit FNV-1a hash of a client_id (0 reserved for empty/none).
    static std::uint64_t hash_client_id(const std::string& client_id) noexcept;

    /// Wait-free seqlock snapshot of the currently published lease state (zero locks, zero allocs).
    PublishedLeaseState published_state() const noexcept;

    /// Wait-free seqlock hot-path authorization for real-time control loops (zero locks, zero allocs).
    LeaseStatus authorize_fast(std::uint64_t client_hash,
                               std::uint64_t expected_epoch,
                               std::uint64_t now_ns) const noexcept;

    /// Wait-free check whether SafetyEStop is currently latched.
    bool is_estop_latched_fast() const noexcept {
        return published_state().estop_latched;
    }

    /// Explicitly relinquish control authority (cannot release a latched SafetyEStop).
    LeaseResult release(const std::string& client_id,
                        const std::string& auth_token,
                        std::uint64_t expected_epoch);

    /// Explicitly clear a latched SafetyEStop (requires an authenticated SafetyEStop client).
    LeaseResult clear_estop(const std::string& client_id,
                            const std::string& auth_token);

    /// Thread-safe telemetry snapshot of current lease state and counters.
    LeaseMetricsSnapshot snapshot() const;

private:
    struct ClientCredential {
        std::string auth_token;
        ControlPriority priority{ControlPriority::AutonomousPolicy};
    };

    static bool constant_time_equals(const std::string& a, const std::string& b) noexcept;
    void expire_if_needed_locked(TimePoint now) noexcept;
    void publish_state_locked() noexcept;
    const ClientCredential* authenticate_locked(const std::string& client_id,
                                                const std::string& auth_token) noexcept;

    Duration min_ttl_;
    Duration max_ttl_;
    ClockFn clock_fn_;

    mutable std::mutex mu_;
    std::unordered_map<std::string, ClientCredential> clients_;

    bool has_holder_{false};
    std::string holder_id_{};
    ControlPriority holder_priority_{ControlPriority::AutonomousPolicy};
    std::uint64_t current_epoch_{0};
    TimePoint expires_at_{};

    // Standard C++17 / TSan-clean seqlock for lock-free hot-path readers.
    // Writers serialize under mu_; readers retry only if seq is odd or changed.
    alignas(64) std::atomic<std::uint64_t> pub_seq_{0};
    std::atomic<std::uint64_t> pub_epoch_{0};
    std::atomic<std::uint64_t> pub_holder_hash_{0};
    std::atomic<std::uint64_t> pub_deadline_ns_{0};
    std::atomic<std::uint8_t> pub_priority_{0};
    std::atomic<bool> pub_estop_latched_{false};
    std::atomic<bool> pub_active_{false};

    std::uint64_t total_acquisitions_{0};
    std::uint64_t total_renewals_{0};
    std::uint64_t total_preemptions_{0};
    std::uint64_t total_expirations_{0};
    std::uint64_t total_auth_rejections_{0};
    std::uint64_t total_stale_epoch_rejections_{0};
    std::uint64_t total_commands_authorized_{0};
};

}  // namespace edge_trt
