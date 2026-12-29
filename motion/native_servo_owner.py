"""Relay the native latest-value mailbox through the existing Python CAN owner."""
from __future__ import annotations

import math
import threading
import time


def perf_stamp_from_monotonic(stamp_ns):
    """Map an SDK-cache freshness stamp to the native host clock without restamping it."""
    if type(stamp_ns) is not int or stamp_ns <= 0:
        raise ValueError("native feedback requires an original monotonic timestamp")
    age = time.monotonic_ns() - stamp_ns
    if age < 0:
        raise ValueError("native feedback timestamp is in the future")
    return time.perf_counter_ns() - age


class NativeServoOwner:
    """One relay per epoch. HardwareTxOwner remains the only SDK writer."""

    def __init__(self, native, servo, owner, limits, epoch, mode, authorized):
        self.native = native
        self.servo = servo
        self.owner = owner
        self.limits = limits
        self.epoch = epoch
        self.mode = mode
        self.authorized = authorized
        self.sequence = 0

    def feedback(self, *, q, dq, torque, received_monotonic_ns):
        sample = self.native.Feedback()
        sample.q, sample.dq, sample.tau = q, dq, torque
        sample.stamp_ns = perf_stamp_from_monotonic(received_monotonic_ns)
        sample.epoch = self.epoch
        return self.servo.feedback(sample)

    def target(self, *, q, dq, generation, created_perf_ns):
        intent = self.native.Target()
        intent.q, intent.dq = q, dq
        intent.epoch, intent.generation, intent.stamp_ns = self.epoch, generation, created_perf_ns
        return self.servo.target(intent)

    def gravity(self, *, model_q, torque_sdk, computed_monotonic_ns, already_shaped=True):
        gravity = self.native.Gravity()
        gravity.model_q, gravity.tau = model_q, torque_sdk
        gravity.epoch, gravity.stamp_ns = self.epoch, perf_stamp_from_monotonic(computed_monotonic_ns)
        gravity.already_shaped = already_shaped
        return self.servo.gravity(gravity)

    def relay_once(self, context_for, timeout_ms=20):
        # Waiting here releases the GIL. The Servo itself never waits for us.
        frame = self.servo.wait_for_command(self.epoch, self.sequence, timeout_ms)
        if frame is None:
            return None
        self.sequence = frame.sequence
        sent = False
        try:
            context = context_for(frame.generation)
            if (not context or frame.mode != self.mode or frame.epoch != self.epoch
                    or int(context.get("target_generation", -1)) != frame.generation
                    or context.get("gate_ok") is not True or not self.authorized()):
                return {"status": "revoked", "error": "native reference no longer authorized"}
            if not all(
                math.isfinite(q) and lo <= q <= hi and math.isfinite(dq) and abs(dq) <= speed
                and math.isfinite(tau) and abs(tau) <= cap
                for q, lo, hi, dq, speed, tau, cap in zip(
                    frame.q, self.limits.lower, self.limits.upper, frame.dq,
                    self.limits.speed, frame.tau, self.limits.torque, strict=True)
            ):
                raise ValueError("native reference breached configured limits")
            mode = "impedance" if frame.mode == self.native.Mode.Mit else "cpv"
            command = {**context, "epoch": self.epoch, "output_mode": mode,
                       "joint_target_rad": list(frame.q), "joint_velocity_rad_s": list(frame.dq),
                       "native_braking": frame.braking,
                       "published_perf_ns": frame.stamp_ns}
            if mode == "impedance":
                command["impedance_command"] = {
                    **context["impedance_command"], "tau_ff_nm": list(frame.tau),
                    "reference_action": "hold" if frame.braking else "track",
                }
            else:
                limits = {"lower_rad": list(self.limits.lower), "upper_rad": list(self.limits.upper)}
                command["cpv_reference"] = {**context.get("cpv_reference", {}), **limits}
            receipt = self.owner.publish_native_reference(
                command, expires_perf_ns=frame.expires_ns, feedback_perf_ns=frame.feedback_stamp_ns,
                feedback_ttl_ns=self.limits.feedback_ttl_ns, execute_guard=self.authorized)
            result = self.owner.wait_cpv_result(receipt["mailbox_revision"], .25)
            sent = result.get("status") == "sent"
            return {**result, "native_sequence": frame.sequence, "native_stamp_ns": frame.stamp_ns,
                    "native_expires_ns": frame.expires_ns, "native_feedback_stamp_ns": frame.feedback_stamp_ns}
        finally:
            self.servo.acknowledge(self.epoch, frame.sequence, sent)


class NativeTrackingSession:
    """One tracking segment within a hardware authority epoch."""

    def __init__(self, native, owner, *, hz, limits, epoch, mode, authorized, on_fault=None):
        self.stop = threading.Event()
        self.error = None
        self.context = None
        self.previous_context = None
        self.feedback_stamp = 0
        self.gravity_stamp = 0
        self.authorized = authorized
        self.on_fault = on_fault
        self.servo = native.Servo(hz, limits)
        self.link = NativeServoOwner(native, self.servo, owner, limits, epoch, mode,
                                     lambda: not self.stop.is_set() and authorized())
        self.servo.start()
        if not self.servo.arm(epoch, mode):
            self.servo.close()
            raise RuntimeError("could not arm native tracking for the hardware epoch")
        self.thread = threading.Thread(target=self._relay, name="nero-native-hardware-relay", daemon=True)
        self.thread.start()

    def _context(self, generation):
        for command in (self.context, self.previous_context):
            if command is not None and command.get("target_generation") == generation:
                return command
        return None

    def _relay(self):
        try:
            while not self.stop.is_set():
                result = self.link.relay_once(self._context)
                status = self.servo.status()
                if not self.stop.is_set() and (status.state == self.link.native.State.Fault
                                                or (result and result["status"] != "sent")):
                    raise RuntimeError(f"native hardware relay stopped: {result or status.reason}")
        except Exception as exc:
            notify = not self.stop.is_set() and self.authorized()
            if notify:
                self.error = exc
            self.stop.set()
            self.servo.revoke(self.link.epoch)
            if notify and self.on_fault is not None:
                self.on_fault(str(exc))

    def publish(self, command):
        if self.stop.is_set() or self.error is not None:
            raise RuntimeError(f"native tracking unavailable: {self.error}")
        sample = command["native_sample"]
        if sample["received_ns"] > self.feedback_stamp:
            if not self.link.feedback(q=sample["q"], dq=sample["dq"], torque=sample["tau"],
                                      received_monotonic_ns=sample["received_ns"]):
                raise RuntimeError("native tracking rejected measured feedback")
            self.feedback_stamp = sample["received_ns"]
        if self.link.mode == self.link.native.Mode.Mit:
            gravity = command["impedance_command"]
            stamp = gravity["gravity_computed_monotonic_ns"]
            if stamp > self.gravity_stamp:
                if not self.link.gravity(model_q=sample["gravity_model_q"], torque_sdk=gravity["tau_ff_nm"],
                                         computed_monotonic_ns=stamp):
                    raise RuntimeError("native tracking rejected MIT gravity")
                self.gravity_stamp = stamp
        if self.context is None or self.context["target_generation"] != command["target_generation"]:
            self.previous_context = self.context
        self.context = command
        if not self.link.target(q=command["joint_target_rad"], dq=command["joint_velocity_rad_s"],
                                generation=command["target_generation"], created_perf_ns=command["published_perf_ns"]):
            raise RuntimeError(f"native tracking rejected planner target: {self.servo.status().reason}")
        return {"status": "native_pending", "motion_epoch": self.link.epoch}

    def close(self):
        self.stop.set()
        self.servo.revoke(self.link.epoch)
        self.servo.close()
