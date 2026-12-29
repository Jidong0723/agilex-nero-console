#include "servo.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace nero;
#define FIELD(T, name) .def_readwrite(#name, &T::name)
#define VALUE(T, name) .value(#name, T::name)
PYBIND11_MODULE(_nero_native_servo, m) {
    m.def("now_ns", &now_ns);
    py::enum_<Mode>(m, "Mode") VALUE(Mode, Mit) VALUE(Mode, Cpv);
    py::enum_<State>(m, "State") VALUE(State, Disabled) VALUE(State, Tracking) VALUE(State, Braking)
        VALUE(State, AwaitHold) VALUE(State, HoldReady) VALUE(State, Fault);
    py::enum_<Reason>(m, "Reason") VALUE(Reason, None) VALUE(Reason, TargetExpired)
        VALUE(Reason, FeedbackExpired) VALUE(Reason, GravityInvalid) VALUE(Reason, TransportFailed)
        VALUE(Reason, TransportExpired) VALUE(Reason, JointLimit) VALUE(Reason, StopRequested)
        VALUE(Reason, AuthorityRevoked) VALUE(Reason, ClockFailure);
    py::class_<Limits>(m, "Limits").def(py::init<>())
        FIELD(Limits, lower) FIELD(Limits, upper) FIELD(Limits, speed) FIELD(Limits, acceleration)
        FIELD(Limits, margin) FIELD(Limits, torque) FIELD(Limits, slew) FIELD(Limits, feedback_tolerance)
        FIELD(Limits, stationary_speed) FIELD(Limits, model_error) FIELD(Limits, feedback_ttl_ns)
        FIELD(Limits, target_ttl_ns) FIELD(Limits, command_ttl_ns) FIELD(Limits, transport_watchdog_ns)
        FIELD(Limits, gravity_ttl_ns) FIELD(Limits, phase_lag_soft_ns)
        FIELD(Limits, phase_tracking_error_rad) FIELD(Limits, phase_rate_per_s);
    py::class_<Target>(m, "Target").def(py::init<>())
        FIELD(Target, q) FIELD(Target, dq) FIELD(Target, stamp_ns) FIELD(Target, epoch) FIELD(Target, generation);
    py::class_<Feedback>(m, "Feedback").def(py::init<>())
        FIELD(Feedback, q) FIELD(Feedback, dq) FIELD(Feedback, tau) FIELD(Feedback, stamp_ns) FIELD(Feedback, epoch);
    py::class_<Gravity>(m, "Gravity").def(py::init<>())
        FIELD(Gravity, model_q) FIELD(Gravity, tau) FIELD(Gravity, stamp_ns) FIELD(Gravity, epoch)
        FIELD(Gravity, already_shaped);
    py::class_<Command>(m, "Command")
        FIELD(Command, q) FIELD(Command, dq) FIELD(Command, tau) FIELD(Command, stamp_ns)
        FIELD(Command, expires_ns) FIELD(Command, feedback_stamp_ns) FIELD(Command, epoch)
        FIELD(Command, generation) FIELD(Command, sequence) FIELD(Command, mode) FIELD(Command, braking);
    py::class_<Status>(m, "Status")
        FIELD(Status, state) FIELD(Status, reason) FIELD(Status, epoch) FIELD(Status, ticks)
        FIELD(Status, skipped) FIELD(Status, published) FIELD(Status, acknowledged)
        FIELD(Status, last_tick_ns) FIELD(Status, max_lateness_ns) FIELD(Status, max_work_ns)
        FIELD(Status, phase_scale);
    py::class_<Timing>(m, "Timing")
        FIELD(Timing, revision) FIELD(Timing, skipped) FIELD(Timing, command_sequence)
        FIELD(Timing, deadline_ns) FIELD(Timing, tick_ns) FIELD(Timing, finished_ns)
        FIELD(Timing, feedback_stamp_ns) FIELD(Timing, target_stamp_ns) FIELD(Timing, executed);
    py::class_<Servo>(m, "Servo").def(py::init<unsigned, Limits>())
        .def("start", &Servo::start).def("close", &Servo::close, py::call_guard<py::gil_scoped_release>())
        .def("arm", &Servo::arm).def("target", &Servo::target).def("feedback", &Servo::feedback)
        .def("gravity", &Servo::gravity).def("brake", &Servo::brake).def("revoke", &Servo::revoke)
        .def("take", &Servo::take).def("acknowledge", &Servo::acknowledge)
        .def("wait_for_command", &Servo::wait_for_command, py::call_guard<py::gil_scoped_release>())
        .def("hold_confirmed", &Servo::hold_confirmed).def("status", &Servo::status)
        .def("timings_since", &Servo::timings_since);
}
