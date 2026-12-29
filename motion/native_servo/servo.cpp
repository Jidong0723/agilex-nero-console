#include "servo.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace nero {
namespace {
bool finite(const Vec& values) {
    return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}
bool fresh(Stamp stamp, Stamp now, Stamp ttl) {
    return stamp > 0 && stamp <= now && now - stamp <= ttl;
}
Stamp period(unsigned hz) {
    if (hz != 100 && hz != 250) throw std::invalid_argument("servo supports 100 or 250 Hz");
    return 1'000'000'000 / hz;
}
#ifdef _WIN32
class DeadlineTimer {
public:
    DeadlineTimer() : handle_(CreateWaitableTimerExW(nullptr, nullptr,
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_MODIFY_STATE | SYNCHRONIZE)) {}
    ~DeadlineTimer() { if (handle_) CloseHandle(handle_); }
    bool wait(Clock::time_point deadline) const {
        if (!handle_) return false;
        const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - Clock::now()).count();
        if (remaining <= 0) return true;
        LARGE_INTEGER due{};
        due.QuadPart = -(remaining + 99) / 100;
        return SetWaitableTimerEx(handle_, &due, 0, nullptr, nullptr, nullptr, 0)
            && WaitForSingleObject(handle_, 50) == WAIT_OBJECT_0;
    }
private:
    HANDLE handle_;
};
#endif
}

Stamp now_ns() {
#ifdef _WIN32
    static const auto frequency = [] { LARGE_INTEGER value; QueryPerformanceFrequency(&value); return value.QuadPart; }();
    LARGE_INTEGER ticks;
    QueryPerformanceCounter(&ticks);
    return ticks.QuadPart / frequency * 1'000'000'000
         + ticks.QuadPart % frequency * 1'000'000'000 / frequency;
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
#endif
}

Servo::Servo(unsigned hz, Limits limits) : period_ns_(period(hz)), limits_(limits) {
    for (const auto* value : {&limits.lower, &limits.upper, &limits.speed, &limits.acceleration,
                             &limits.margin, &limits.torque, &limits.slew}) {
        if (!finite(*value)) throw std::invalid_argument("nonfinite joint limits");
    }
    for (unsigned i = 0; i < 7; ++i) {
        if (limits.lower[i] >= limits.upper[i] || limits.speed[i] <= 0 || limits.acceleration[i] <= 0
            || limits.margin[i] < 0 || limits.torque[i] <= 0 || limits.slew[i] <= 0)
            throw std::invalid_argument("invalid joint limits");
    }
    if (!(limits.feedback_tolerance >= 0 && limits.stationary_speed > 0 && limits.model_error >= 0)
        || limits.feedback_ttl_ns <= 0 || limits.target_ttl_ns <= 0 || limits.command_ttl_ns <= 0
        || limits.transport_watchdog_ns <= limits.command_ttl_ns || limits.gravity_ttl_ns <= 0
        || limits.phase_lag_soft_ns <= 0 || limits.phase_lag_soft_ns >= limits.transport_watchdog_ns
        || !(limits.phase_tracking_error_rad > 0 && limits.phase_rate_per_s > 0)
        || !std::isfinite(limits.phase_tracking_error_rad) || !std::isfinite(limits.phase_rate_per_s))
        throw std::invalid_argument("invalid servo freshness limits");
}

Servo::~Servo() { close(); }
void Servo::start() {
    std::lock_guard lock(mutex_);
    if (thread_.joinable() || quit_) throw std::logic_error("servo is single-use");
    thread_ = std::thread(&Servo::run, this);
}
void Servo::close() {
    std::thread worker;
    {
        std::lock_guard lock(mutex_);
        quit_ = true;
        latest_.reset();
        worker = std::move(thread_);
    }
    stopping_.notify_all();
    command_changed_.notify_all();
    if (worker.joinable()) worker.join();
}
bool Servo::arm(std::uint64_t epoch, Mode mode) {
    std::lock_guard lock(mutex_);
    if (quit_ || !thread_.joinable() || epoch <= status_.epoch ||
        (status_.state != State::Disabled && status_.state != State::HoldReady && status_.state != State::Fault))
        return false;
    status_.epoch = epoch;
    status_.state = State::Tracking;
    status_.reason = Reason::None;
    status_.phase_scale = 1.0;
    mode_ = mode;
    arm_ns_ = ack_ns_ = now_ns();
    target_.reset(); feedback_.reset(); gravity_.reset();
    latest_.reset(); in_flight_.reset(); last_sent_.reset(); reference_.reset();
    return true;
}
bool Servo::target(Target data) {
    std::lock_guard lock(mutex_);
    if (quit_ || status_.state != State::Tracking || data.epoch != status_.epoch
        || !fresh(data.stamp_ns, now_ns(), limits_.target_ttl_ns) || !finite(data.q) || !finite(data.dq)
        || (target_ && (data.generation < target_->generation || data.stamp_ns <= target_->stamp_ns))) return false;
    target_ = data;
    return true;
}
bool Servo::feedback(Feedback data) {
    std::lock_guard lock(mutex_);
    if (quit_ || data.epoch != status_.epoch || !fresh(data.stamp_ns, now_ns(), limits_.feedback_ttl_ns)
        || !finite(data.q) || !finite(data.dq) || !finite(data.tau)
        || (feedback_ && data.stamp_ns <= feedback_->stamp_ns)) return false;
    feedback_ = data;
    return true;
}
bool Servo::gravity(Gravity data) {
    std::lock_guard lock(mutex_);
    if (quit_ || data.epoch != status_.epoch || !fresh(data.stamp_ns, now_ns(), limits_.gravity_ttl_ns)
        || !finite(data.model_q) || !finite(data.tau)
        || (gravity_ && data.stamp_ns <= gravity_->stamp_ns)) return false;
    gravity_ = data;
    return true;
}
bool Servo::brake(std::uint64_t epoch) {
    std::lock_guard lock(mutex_);
    if (quit_ || epoch != status_.epoch || status_.state != State::Tracking) return false;
    status_.state = State::Braking;
    status_.reason = Reason::StopRequested;
    latest_.reset();
    return true;
}
bool Servo::revoke(std::uint64_t epoch) {
    std::lock_guard lock(mutex_);
    if (quit_ || epoch != status_.epoch) return false;
    fault(Reason::AuthorityRevoked);
    return true;
}
bool Servo::available(std::uint64_t epoch, std::uint64_t after, Stamp now) const {
    return !quit_ && epoch == status_.epoch && !in_flight_ && latest_ && latest_->sequence > after
        && latest_->expires_ns >= now && fresh(latest_->feedback_stamp_ns, now, limits_.feedback_ttl_ns)
        && (status_.state == State::Tracking || (status_.state == State::Braking && latest_->braking));
}
std::optional<Command> Servo::take(std::uint64_t epoch, std::uint64_t after) {
    std::lock_guard lock(mutex_);
    if (!available(epoch, after, now_ns())) return std::nullopt;
    in_flight_ = latest_;
    return in_flight_;
}
std::optional<Command> Servo::wait_for_command(std::uint64_t epoch, std::uint64_t after, unsigned timeout_ms) {
    std::unique_lock lock(mutex_);
    command_changed_.wait_for(lock, std::chrono::milliseconds(std::min(timeout_ms, 100u)), [&] {
        return quit_ || epoch != status_.epoch || status_.state == State::Fault
            || available(epoch, after, now_ns());
    });
    if (!available(epoch, after, now_ns())) return std::nullopt;
    in_flight_ = latest_;
    return in_flight_;
}
bool Servo::acknowledge(std::uint64_t epoch, std::uint64_t sequence, bool sent) {
    std::lock_guard lock(mutex_);
    if (quit_ || epoch != status_.epoch || !in_flight_ || in_flight_->sequence != sequence) return false;
    if (!sent) {
        fault(Reason::TransportFailed);
        return true;
    }
    last_sent_ = in_flight_;
    in_flight_.reset();
    ack_ns_ = now_ns();
    ++status_.acknowledged;
    if (status_.state == State::Braking && last_sent_->braking &&
        settled(last_sent_->dq, limits_.stationary_speed) && feedback_ &&
        fresh(feedback_->stamp_ns, ack_ns_, limits_.feedback_ttl_ns) &&
        settled(feedback_->dq, limits_.stationary_speed)) {
        status_.state = State::AwaitHold;
        latest_.reset();
    }
    return true;
}
bool Servo::hold_confirmed(std::uint64_t epoch) {
    std::lock_guard lock(mutex_);
    if (quit_ || epoch != status_.epoch || status_.state != State::AwaitHold) return false;
    status_.state = State::HoldReady;
    return true;
}
Status Servo::status() const {
    std::lock_guard lock(mutex_);
    return status_;
}
std::vector<Timing> Servo::timings_since(std::uint64_t revision) const {
    std::vector<Timing> rows;
    rows.reserve(128);
    std::lock_guard lock(mutex_);
    if (revision >= timing_revision_) return rows;
    const auto oldest = timing_revision_ > timings_.size() ? timing_revision_ - timings_.size() : 0;
    auto next = std::max(oldest, revision) + 1;
    const auto end = std::min(timing_revision_, next + 127);
    for (; next <= end; ++next) rows.push_back(timings_[next % timings_.size()]);
    return rows;
}
void Servo::record_timing(Timing row) {
    row.revision = ++timing_revision_;
    timings_[row.revision % timings_.size()] = row;
}
bool Servo::settled(const Vec& qd, double eps) {
    return std::all_of(qd.begin(), qd.end(), [eps](double value) { return std::abs(value) <= eps; });
}
void Servo::fault(Reason reason) {
    status_.state = State::Fault;
    status_.reason = reason;
    latest_.reset(); in_flight_.reset(); target_.reset(); reference_.reset();
    command_changed_.notify_all();
}

void Servo::run() {
    using namespace std::chrono;
    const nanoseconds period(period_ns_);
    auto deadline = Clock::now() + period;
#ifdef _WIN32
    DeadlineTimer timer;
#endif
    std::unique_lock lock(mutex_);
    while (!quit_) {
#ifdef _WIN32
        lock.unlock();
        const bool ready = timer.wait(deadline);
        lock.lock();
        if (!ready) {
            fault(Reason::ClockFailure);
            quit_ = true;
            return;
        }
        if (quit_) return;
#else
        if (stopping_.wait_until(lock, deadline, [this] { return quit_; })) return;
#endif
        const auto arrival = Clock::now();
        if (arrival < deadline) continue;
        const auto late = std::max(nanoseconds::zero(), duration_cast<nanoseconds>(arrival - deadline));
        status_.max_lateness_ns = std::max(status_.max_lateness_ns, static_cast<Stamp>(late.count()));
        const auto stamp = now_ns();
        Timing timing{};
        timing.deadline_ns = stamp - late.count();
        timing.tick_ns = stamp;
        if (late >= period) {
            const auto missed = late / period + 1;
            status_.skipped += missed;
            timing.skipped = missed;
            timing.finished_ns = stamp;
            record_timing(timing);
            deadline += missed * period;
            continue;
        }
        ++status_.ticks;
        status_.last_tick_ns = stamp;
        const auto previous_sequence = sequence_;
        step(stamp);
        timing.executed = true;
        timing.finished_ns = now_ns();
        timing.command_sequence = sequence_ != previous_sequence ? sequence_ : 0;
        timing.feedback_stamp_ns = feedback_ ? feedback_->stamp_ns : 0;
        timing.target_stamp_ns = target_ ? target_->stamp_ns : 0;
        status_.max_work_ns = std::max(status_.max_work_ns, timing.finished_ns - stamp);
        deadline += period;
        const auto finished = Clock::now();
        if (deadline < finished) {
            const auto missed = (finished - deadline) / period + 1;
            status_.skipped += missed;
            timing.skipped = missed;
            deadline += missed * period;
        }
        record_timing(timing);
    }
}
void Servo::step(Stamp now) {
    if (status_.state == State::AwaitHold) {
        if (now - ack_ns_ > limits_.transport_watchdog_ns) fault(Reason::TransportExpired);
        return;
    }
    if (status_.state != State::Tracking && status_.state != State::Braking) return;
    if (!feedback_ || !fresh(feedback_->stamp_ns, now, limits_.feedback_ttl_ns)) {
        if (feedback_ || now - arm_ns_ > limits_.feedback_ttl_ns) fault(Reason::FeedbackExpired);
        return;
    }
    if (now - ack_ns_ > limits_.transport_watchdog_ns) {
        fault(Reason::TransportExpired);
        return;
    }
    if (!target_ || !fresh(target_->stamp_ns, now, limits_.target_ttl_ns)) {
        if (status_.state == State::Tracking && !target_ && now - arm_ns_ <= limits_.target_ttl_ns) return;
        if (status_.state == State::Tracking) {
            status_.state = State::Braking;
            status_.reason = Reason::TargetExpired;
        }
    }
    const bool braking = status_.state == State::Braking;
    if (mode_ == Mode::Mit && (!gravity_ || !fresh(gravity_->stamp_ns, now, limits_.gravity_ttl_ns))) {
        if (gravity_ || now - arm_ns_ > limits_.gravity_ttl_ns) fault(Reason::GravityInvalid);
        return;
    }

    // Advance exactly one native trajectory step. A delayed CAN submission
    // can change phase, but cannot reset this reference or enlarge dt.
    const double dt = static_cast<double>(period_ns_) / 1e9;
    double error = 0.0;
    if (reference_) {
        for (unsigned i = 0; i < 7; ++i)
            error = std::max(error, std::abs(reference_->q[i] - feedback_->q[i]));
    }
    const auto sent_age = last_sent_ ? now - last_sent_->stamp_ns : now - arm_ns_;
    const auto lag_budget = limits_.transport_watchdog_ns - limits_.phase_lag_soft_ns;
    const auto lag_scale = std::clamp(1.0 - static_cast<double>(sent_age - limits_.phase_lag_soft_ns)
                                               / static_cast<double>(lag_budget), 0.0, 1.0);
    const auto error_scale = std::clamp(2.0 - error / limits_.phase_tracking_error_rad, 0.0, 1.0);
    const auto phase_goal = braking ? 0.0 : std::min(lag_scale, error_scale);
    const auto step = limits_.phase_rate_per_s * dt;
    status_.phase_scale += std::clamp(phase_goal - status_.phase_scale, -step, step);
    Command out;
    out.epoch = status_.epoch;
    out.generation = target_ ? target_->generation : 0;
    out.mode = mode_;
    out.braking = braking;
    out.stamp_ns = now;
    out.expires_ns = now + limits_.command_ttl_ns;
    out.feedback_stamp_ns = feedback_->stamp_ns;
    const bool starting = !last_sent_.has_value();
    for (unsigned i = 0; i < 7; ++i) {
        const auto q = feedback_->q[i];
        const auto lo = limits_.lower[i];
        const auto hi = limits_.upper[i];
        if (q < lo - limits_.feedback_tolerance || q > hi + limits_.feedback_tolerance) {
            fault(Reason::JointLimit);
            return;
        }
        const auto old = reference_ ? reference_->dq[i] : 0.0;
        const auto anchor = reference_ ? reference_->q[i] : q;
        const auto target = braking ? 0.0 : std::clamp(target_->dq[i] * status_.phase_scale,
                                                     -limits_.speed[i], limits_.speed[i]);
        const auto a = limits_.acceleration[i];
        const auto v = std::clamp(target, old - a * dt, old + a * dt);
        const auto distance = v >= 0 ? hi - q : q - lo;
        const auto reserve = limits_.margin[i] + std::abs(feedback_->dq[i])
                           * static_cast<double>(now - feedback_->stamp_ns + period_ns_) / 1e9;
        const auto bound = std::sqrt(2 * a * std::max(0.0, distance - reserve));
        out.dq[i] = starting ? 0.0 : std::clamp(v, -bound, bound);
        if (std::abs(out.dq[i] - old) > a * dt + 1e-12) {
            fault(Reason::JointLimit);
            return;
        }
        if (braking && std::abs(out.dq[i]) <= limits_.stationary_speed && std::abs(old) <= a * dt)
            out.dq[i] = 0.0;
        out.q[i] = anchor + (old + out.dq[i]) * (dt * .5);
        if (out.q[i] < lo || out.q[i] > hi) {
            fault(Reason::JointLimit);
            return;
        }
        if (mode_ == Mode::Mit) {
            if (std::abs(gravity_->model_q[i] - q) > limits_.model_error) {
                fault(Reason::GravityInvalid);
                return;
            }
            const auto previous = reference_ ? reference_->tau[i] : 0.0;
            const auto desired = std::clamp(gravity_->tau[i], -limits_.torque[i], limits_.torque[i]);
            const auto change = limits_.slew[i] * dt;
            // Preserve torque already shaped by the SDK-space feedforward manager.
            out.tau[i] = gravity_->already_shaped ? desired
                : (starting ? 0.0 : std::clamp(desired, previous - change, previous + change));
        }
    }
    out.sequence = ++sequence_;
    reference_ = out;
    latest_ = out;
    ++status_.published;
    command_changed_.notify_one();
}
}
