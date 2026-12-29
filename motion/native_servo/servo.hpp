#pragma once
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace nero {
using Vec = std::array<double, 7>;
using Stamp = std::int64_t;
using Clock = std::chrono::steady_clock;
Stamp now_ns();

enum class Mode { Mit, Cpv };
enum class State { Disabled, Tracking, Braking, AwaitHold, HoldReady, Fault };
enum class Reason { None, TargetExpired, FeedbackExpired, GravityInvalid, TransportFailed,
                    TransportExpired, JointLimit, StopRequested, AuthorityRevoked, ClockFailure };

struct Limits {
    Vec lower{}, upper{}, speed{}, acceleration{}, margin{}, torque{}, slew{};
    double feedback_tolerance{0.03}, stationary_speed{0.005}, model_error{0.02};
    Stamp feedback_ttl_ns{150'000'000}, target_ttl_ns{100'000'000};
    Stamp command_ttl_ns{25'000'000}, transport_watchdog_ns{150'000'000};
    Stamp gravity_ttl_ns{100'000'000};
    Stamp phase_lag_soft_ns{30'000'000};
    double phase_tracking_error_rad{0.10}, phase_rate_per_s{5.0};
};
struct Target {
    Vec q{}, dq{};
    Stamp stamp_ns{};
    std::uint64_t epoch{}, generation{};
};
struct Feedback {
    Vec q{}, dq{}, tau{};
    Stamp stamp_ns{};
    std::uint64_t epoch{};
};
struct Gravity {
    Vec model_q{}, tau{};
    Stamp stamp_ns{};
    std::uint64_t epoch{};
    bool already_shaped{false};
};
struct Command {
    Vec q{}, dq{}, tau{};
    Stamp stamp_ns{}, expires_ns{}, feedback_stamp_ns{};
    std::uint64_t epoch{}, generation{}, sequence{};
    Mode mode{Mode::Mit};
    bool braking{false};
};
struct Status {
    State state{State::Disabled};
    Reason reason{Reason::None};
    std::uint64_t epoch{}, ticks{}, skipped{}, published{}, acknowledged{};
    Stamp last_tick_ns{}, max_lateness_ns{}, max_work_ns{};
    double phase_scale{1.0};
};
struct Timing {
    std::uint64_t revision{}, skipped{}, command_sequence{};
    Stamp deadline_ns{}, tick_ns{}, finished_ns{}, feedback_stamp_ns{}, target_stamp_ns{};
    bool executed{};
};

class Servo {
public:
    Servo(unsigned hz, Limits limits);
    ~Servo();
    void start();
    void close();
    bool arm(std::uint64_t epoch, Mode mode);
    bool target(Target data);
    bool feedback(Feedback data);
    bool gravity(Gravity data);
    bool brake(std::uint64_t epoch);
    bool revoke(std::uint64_t epoch);
    std::optional<Command> take(std::uint64_t epoch, std::uint64_t after);
    std::optional<Command> wait_for_command(std::uint64_t epoch, std::uint64_t after, unsigned timeout_ms);
    bool acknowledge(std::uint64_t epoch, std::uint64_t sequence, bool sent);
    bool hold_confirmed(std::uint64_t epoch);
    Status status() const;
    std::vector<Timing> timings_since(std::uint64_t revision) const;
private:
    void run();
    void step(Stamp now);
    void fault(Reason reason);
    void record_timing(Timing row);
    bool available(std::uint64_t epoch, std::uint64_t after, Stamp now) const;
    static bool settled(const Vec& qd, double eps);

    const Stamp period_ns_;
    const Limits limits_;
    mutable std::mutex mutex_;
    std::condition_variable stopping_;
    std::condition_variable command_changed_;
    std::thread thread_;
    bool quit_{false};
    Status status_{};
    Mode mode_{Mode::Mit};
    Stamp arm_ns_{}, ack_ns_{};
    std::uint64_t sequence_{};
    std::optional<Target> target_;
    std::optional<Feedback> feedback_;
    std::optional<Gravity> gravity_;
    std::optional<Command> latest_, in_flight_, last_sent_;
    std::optional<Command> reference_;
    std::array<Timing, 1024> timings_{};
    std::uint64_t timing_revision_{};
};
}
