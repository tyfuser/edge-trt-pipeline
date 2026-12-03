#include "control_lease_mutex.hpp"

#include <algorithm>
#include <utility>

namespace edge_trt {

ControlLeaseMutex::ControlLeaseMutex(Duration min_ttl, Duration max_ttl, ClockFn clock_fn)
    : min_ttl_(min_ttl),
      max_ttl_(max_ttl),
      clock_fn_(clock_fn ? std::move(clock_fn) : ClockFn([]() { return Clock::now(); })) {}

bool ControlLeaseMutex::constant_time_equals(const std::string& a,
                                             const std::string& b) noexcept {
    const std::size_t max_len = std::max(a.size(), b.size());
    volatile unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
    for (std::size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0U;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0U;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0U;
}

std::uint64_t ControlLeaseMutex::hash_client_id(const std::string& client_id) noexcept {
    if (client_id.empty()) {
        return 0;
    }
    // 64-bit FNV-1a hash (deterministic, zero allocation).
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : client_id) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return (h == 0) ? 1ULL : h;
}

void ControlLeaseMutex::publish_state_locked() noexcept {
    const bool estop = has_holder_ && (holder_priority_ == ControlPriority::SafetyEStop);
    const std::uint64_t deadline_ns =
        has_holder_
            ? static_cast<std::uint64_t>(std::max<std::int64_t>(
                  0, std::chrono::duration_cast<std::chrono::nanoseconds>(
                         expires_at_.time_since_epoch())
                         .count()))
            : 0ULL;
    const std::uint64_t holder_hash = has_holder_ ? hash_client_id(holder_id_) : 0ULL;
    const std::uint8_t priority = static_cast<std::uint8_t>(holder_priority_);

    const std::uint64_t s = pub_seq_.load(std::memory_order_relaxed);
    pub_seq_.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    pub_epoch_.store(current_epoch_, std::memory_order_relaxed);
    pub_holder_hash_.store(holder_hash, std::memory_order_relaxed);
    pub_deadline_ns_.store(deadline_ns, std::memory_order_relaxed);
    pub_priority_.store(priority, std::memory_order_relaxed);
    pub_estop_latched_.store(estop, std::memory_order_relaxed);
    pub_active_.store(has_holder_, std::memory_order_relaxed);

    pub_seq_.store(s + 2, std::memory_order_release);
}

PublishedLeaseState ControlLeaseMutex::published_state() const noexcept {
    PublishedLeaseState out{};
    for (;;) {
        const std::uint64_t s1 = pub_seq_.load(std::memory_order_acquire);
        if ((s1 & 1ULL) != 0ULL) {
            continue;
        }
        out.epoch = pub_epoch_.load(std::memory_order_relaxed);
        out.holder_hash = pub_holder_hash_.load(std::memory_order_relaxed);
        out.deadline_ns = pub_deadline_ns_.load(std::memory_order_relaxed);
        out.priority = pub_priority_.load(std::memory_order_relaxed);
        out.estop_latched = pub_estop_latched_.load(std::memory_order_relaxed);
        out.active = pub_active_.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const std::uint64_t s2 = pub_seq_.load(std::memory_order_relaxed);
        if (s1 == s2) {
            return out;
        }
    }
}

LeaseStatus ControlLeaseMutex::authorize_fast(std::uint64_t client_hash,
                                              std::uint64_t expected_epoch,
                                              std::uint64_t now_ns) const noexcept {
    const PublishedLeaseState st = published_state();
    if (st.estop_latched) {
        return LeaseStatus::DeniedEStopLatched;
    }
    if (!st.active) {
        return LeaseStatus::Expired;
    }
    if (now_ns >= st.deadline_ns) {
        return LeaseStatus::Expired;
    }
    if (client_hash == 0 || st.holder_hash != client_hash) {
        return LeaseStatus::DeniedNotHolder;
    }
    if (st.epoch != expected_epoch) {
        return LeaseStatus::DeniedStaleEpoch;
    }
    return LeaseStatus::Acquired;
}

void ControlLeaseMutex::expire_if_needed_locked(TimePoint now) noexcept {
    if (!has_holder_) {
        return;
    }
    // SafetyEStop is strictly latching: it never auto-expires on TTL and
    // requires an explicit clear_estop(client_id, auth_token) call to release.
    if (holder_priority_ == ControlPriority::SafetyEStop) {
        return;
    }
    if (now >= expires_at_) {
        has_holder_ = false;
        holder_id_.clear();
        holder_priority_ = ControlPriority::AutonomousPolicy;
        expires_at_ = TimePoint{};
        ++current_epoch_;
        ++total_expirations_;
        publish_state_locked();
    }
}

const ControlLeaseMutex::ClientCredential* ControlLeaseMutex::authenticate_locked(
    const std::string& client_id, const std::string& auth_token) noexcept {
    const auto it = clients_.find(client_id);
    if (it == clients_.end() || !constant_time_equals(it->second.auth_token, auth_token)) {
        ++total_auth_rejections_;
        return nullptr;
    }
    return &it->second;
}

bool ControlLeaseMutex::register_client(const std::string& client_id,
                                        const std::string& auth_token,
                                        ControlPriority priority) {
    if (client_id.empty() || auth_token.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    clients_[client_id] = ClientCredential{auth_token, priority};
    return true;
}

bool ControlLeaseMutex::revoke_client(const std::string& client_id) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto erased = clients_.erase(client_id);
    if (erased == 0) {
        return false;
    }
    if (has_holder_ && holder_id_ == client_id) {
        has_holder_ = false;
        holder_id_.clear();
        holder_priority_ = ControlPriority::AutonomousPolicy;
        expires_at_ = TimePoint{};
        ++current_epoch_;
        publish_state_locked();
    }
    return true;
}

LeaseResult ControlLeaseMutex::acquire(const std::string& client_id,
                                       const std::string& auth_token,
                                       Duration ttl) {
    std::lock_guard<std::mutex> lock(mu_);
    const TimePoint now = clock_fn_();
    expire_if_needed_locked(now);

    const ClientCredential* cred = authenticate_locked(client_id, auth_token);
    if (cred == nullptr) {
        return LeaseResult{
            LeaseStatus::DeniedUnauthorized,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (ttl < min_ttl_ || ttl > max_ttl_) {
        return LeaseResult{
            LeaseStatus::DeniedInvalidTtl,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    // Case 1: No active holder -> grant fresh lease with new fencing epoch.
    if (!has_holder_) {
        has_holder_ = true;
        holder_id_ = client_id;
        holder_priority_ = cred->priority;
        expires_at_ = now + ttl;
        ++current_epoch_;
        ++total_acquisitions_;
        publish_state_locked();
        return LeaseResult{
            LeaseStatus::Acquired,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    // Case 2: Caller already holds the active lease -> renew in-place.
    if (holder_id_ == client_id) {
        holder_priority_ = cred->priority;
        expires_at_ = now + ttl;
        ++total_renewals_;
        publish_state_locked();
        return LeaseResult{
            LeaseStatus::Renewed,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    // Case 3: Another client holds the lease -> allow strict priority preemption.
    if (static_cast<std::uint8_t>(cred->priority) >
        static_cast<std::uint8_t>(holder_priority_)) {
        holder_id_ = client_id;
        holder_priority_ = cred->priority;
        expires_at_ = now + ttl;
        ++current_epoch_;
        ++total_preemptions_;
        ++total_acquisitions_;
        publish_state_locked();
        return LeaseResult{
            LeaseStatus::Preempted,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    // Case 4: Held by equal or higher priority client -> deny.
    return LeaseResult{
        LeaseStatus::DeniedBusy,
        current_epoch_,
        holder_id_,
        holder_priority_,
        expires_at_,
    };
}

LeaseResult ControlLeaseMutex::renew(const std::string& client_id,
                                     const std::string& auth_token,
                                     std::uint64_t expected_epoch,
                                     Duration ttl) {
    std::lock_guard<std::mutex> lock(mu_);
    const TimePoint now = clock_fn_();
    expire_if_needed_locked(now);

    const ClientCredential* cred = authenticate_locked(client_id, auth_token);
    if (cred == nullptr) {
        return LeaseResult{
            LeaseStatus::DeniedUnauthorized,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (ttl < min_ttl_ || ttl > max_ttl_) {
        return LeaseResult{
            LeaseStatus::DeniedInvalidTtl,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (!has_holder_) {
        return LeaseResult{
            LeaseStatus::Expired,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (holder_id_ != client_id) {
        return LeaseResult{
            LeaseStatus::DeniedNotHolder,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (expected_epoch != current_epoch_) {
        ++total_stale_epoch_rejections_;
        return LeaseResult{
            LeaseStatus::DeniedStaleEpoch,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    expires_at_ = now + ttl;
    ++total_renewals_;
    publish_state_locked();
    return LeaseResult{
        LeaseStatus::Renewed,
        current_epoch_,
        holder_id_,
        holder_priority_,
        expires_at_,
    };
}

LeaseResult ControlLeaseMutex::authorize_command(const std::string& client_id,
                                                 const std::string& auth_token,
                                                 std::uint64_t fencing_epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    const TimePoint now = clock_fn_();
    expire_if_needed_locked(now);

    const ClientCredential* cred = authenticate_locked(client_id, auth_token);
    if (cred == nullptr) {
        return LeaseResult{
            LeaseStatus::DeniedUnauthorized,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (!has_holder_) {
        return LeaseResult{
            LeaseStatus::Expired,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (holder_id_ != client_id) {
        const LeaseStatus denied_status =
            (holder_priority_ == ControlPriority::SafetyEStop)
                ? LeaseStatus::DeniedEStopLatched
                : LeaseStatus::DeniedNotHolder;
        return LeaseResult{
            denied_status,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (fencing_epoch != current_epoch_) {
        ++total_stale_epoch_rejections_;
        return LeaseResult{
            LeaseStatus::DeniedStaleEpoch,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    ++total_commands_authorized_;
    return LeaseResult{
        LeaseStatus::Acquired,
        current_epoch_,
        holder_id_,
        holder_priority_,
        expires_at_,
    };
}

LeaseResult ControlLeaseMutex::release(const std::string& client_id,
                                       const std::string& auth_token,
                                       std::uint64_t expected_epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    const TimePoint now = clock_fn_();
    expire_if_needed_locked(now);

    const ClientCredential* cred = authenticate_locked(client_id, auth_token);
    if (cred == nullptr) {
        return LeaseResult{
            LeaseStatus::DeniedUnauthorized,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (!has_holder_) {
        return LeaseResult{
            LeaseStatus::Expired,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (holder_priority_ == ControlPriority::SafetyEStop) {
        return LeaseResult{
            LeaseStatus::DeniedEStopLatched,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (holder_id_ != client_id) {
        return LeaseResult{
            LeaseStatus::DeniedNotHolder,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (expected_epoch != current_epoch_) {
        ++total_stale_epoch_rejections_;
        return LeaseResult{
            LeaseStatus::DeniedStaleEpoch,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    has_holder_ = false;
    holder_id_.clear();
    holder_priority_ = ControlPriority::AutonomousPolicy;
    expires_at_ = TimePoint{};
    ++current_epoch_;
    publish_state_locked();
    return LeaseResult{
        LeaseStatus::Released,
        current_epoch_,
        holder_id_,
        holder_priority_,
        expires_at_,
    };
}

LeaseResult ControlLeaseMutex::clear_estop(const std::string& client_id,
                                           const std::string& auth_token) {
    std::lock_guard<std::mutex> lock(mu_);
    const TimePoint now = clock_fn_();
    expire_if_needed_locked(now);

    const ClientCredential* cred = authenticate_locked(client_id, auth_token);
    if (cred == nullptr) {
        return LeaseResult{
            LeaseStatus::DeniedUnauthorized,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (cred->priority != ControlPriority::SafetyEStop) {
        ++total_auth_rejections_;
        return LeaseResult{
            LeaseStatus::DeniedUnauthorized,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    if (!has_holder_ || holder_priority_ != ControlPriority::SafetyEStop) {
        return LeaseResult{
            LeaseStatus::DeniedNotHolder,
            current_epoch_,
            holder_id_,
            holder_priority_,
            expires_at_,
        };
    }

    has_holder_ = false;
    holder_id_.clear();
    holder_priority_ = ControlPriority::AutonomousPolicy;
    expires_at_ = TimePoint{};
    ++current_epoch_;
    publish_state_locked();
    return LeaseResult{
        LeaseStatus::Released,
        current_epoch_,
        holder_id_,
        holder_priority_,
        expires_at_,
    };
}

LeaseMetricsSnapshot ControlLeaseMutex::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    const TimePoint now = clock_fn_();

    LeaseMetricsSnapshot snap{};
    const bool estop_latched = has_holder_ && (holder_priority_ == ControlPriority::SafetyEStop);
    const bool active = estop_latched || (has_holder_ && (now < expires_at_));
    snap.has_active_holder = active;
    snap.estop_latched = estop_latched;
    if (active) {
        snap.active_holder_id = holder_id_;
        snap.active_priority = holder_priority_;
        snap.remaining_ttl_ms =
            estop_latched
                ? -1
                : std::chrono::duration_cast<std::chrono::milliseconds>(expires_at_ - now).count();
    }
    snap.current_epoch = current_epoch_;
    snap.total_acquisitions = total_acquisitions_;
    snap.total_renewals = total_renewals_;
    snap.total_preemptions = total_preemptions_;
    snap.total_expirations = total_expirations_;
    snap.total_auth_rejections = total_auth_rejections_;
    snap.total_stale_epoch_rejections = total_stale_epoch_rejections_;
    snap.total_commands_authorized = total_commands_authorized_;
    return snap;
}

}  // namespace edge_trt
