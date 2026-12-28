"""Turn the latest leased web joystick intent into periodic OSC targets."""
from __future__ import annotations

import math
import threading
import time
import uuid
from typing import Any

from motion.osc import _quat_multiply, _unit_quaternion


PERIOD_NS = round(1e9 / 60)
MAX_GAP_NS = 40_000_000
INTENT_TTL_NS = 200_000_000
ZERO = (0.0,) * 6


def advance_pose(pose: dict, axes: tuple[float, ...], scale: float, dt: float) -> dict:
    roll, pitch, yaw = (axis * 2.25 * scale * dt / 2 for axis in axes[3:])
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    increment = [
        sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy,
    ]
    return {
        "position_m": [value + axis * 0.30 * scale * dt
                       for value, axis in zip(pose["position_m"], axes[:3])],
        "orientation_xyzw": _unit_quaternion(_quat_multiply(pose["orientation_xyzw"], increment)),
    }


class WebInputAdapter:
    def __init__(self, osc: Any, trace: Any) -> None:
        self.osc, self.trace = osc, trace
        self.lock = threading.RLock()
        self.owner: tuple[str, str] | None = None
        self.binding: str | None = None
        self.input_sequence = 0
        self.output_sequence = 0
        self.gesture = 0
        self.blocked_gesture = 0
        self.blocked_reason: str | None = None
        self.axes = ZERO
        self.streaming = False
        self.scale = 1.0
        self.received_ns = 0
        self.started_ns = 0
        self.accepted_ns = 0
        self.generated_ns = 0
        self.pose: dict | None = None
        self.pending_hold: str | None = None
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._run, name="web-osc-input", daemon=True)
        self.thread.start()

    def bind(self, session: dict, output_mode: str) -> str:
        with self.lock:
            owner = (session["id"], session["client_id"])
            if owner == self.owner:
                self._halt("web joystick reconnected")
            self.owner = owner
            self.binding = uuid.uuid4().hex
            self.context = {"execution_mode": session["execution_mode"], "output_mode": output_mode}
            self.pending_hold = None
            self.input_sequence = self.gesture = self.blocked_gesture = 0
            self.blocked_reason = None
            self.output_sequence = int(session.get("sequence", 0))
            self.axes, self.pose, self.accepted_ns = ZERO, None, 0
            self.streaming = False
            return self.binding

    def _check_owner(self, body: dict) -> None:
        if self.owner is None or self.owner != (body.get("session_id"), body.get("client_id")):
            raise PermissionError("web intent requires the bound OSC session")

    def intent(self, body: dict) -> dict:
        received = time.perf_counter_ns()
        raw = body.get("axes")
        sequence, gesture = body.get("sequence"), body.get("gesture")
        if not isinstance(raw, list) or len(raw) != 6:
            raise ValueError("axes must contain six values")
        if type(sequence) is not int or type(gesture) is not int or min(sequence, gesture) <= 0:
            raise ValueError("positive integer sequence and gesture required")
        axes = tuple(float(axis) for axis in raw)
        scale = float(body.get("scale", 1.0))
        if not all(-1 <= axis <= 1 for axis in axes) or not 0.1 <= scale <= 1:
            raise ValueError("web joystick axes or scale out of range")
        if max(map(abs, axes)) <= 1e-6:
            axes = ZERO
        with self.lock:
            self._check_owner(body)
            if self.binding is None or body.get("binding") != self.binding:
                return {"ok": False, "reason": "web joystick connection changed"}
            if sequence <= self.input_sequence or gesture < self.gesture:
                return {"ok": True, "superseded": True}
            self.input_sequence = sequence
            if axes != ZERO and gesture <= self.blocked_gesture:
                return {"ok": False, "reason": self.blocked_reason or "intent expired; release the joystick and move it again"}
            if axes != ZERO and time.perf_counter_ns() - received >= INTENT_TTL_NS:
                return {"ok": False, "reason": "intent expired; release the joystick and move it again"}
            if self.streaming and (received - self.received_ns >= INTENT_TTL_NS
                                   or (self.axes != ZERO and gesture > self.gesture)):
                self._halt("web joystick gesture changed or expired")
                if axes != ZERO and gesture <= self.blocked_gesture:
                    return {"ok": False, "reason": "intent expired; release the joystick and move it again"}
            if axes == ZERO:
                self.blocked_gesture = max(self.blocked_gesture, gesture)
            elif self.axes == ZERO:
                self.started_ns = received
                self.streaming = True
            self.gesture, self.axes, self.scale, self.received_ns = gesture, axes, scale, received
            self.wake.set()
            return {"ok": True}

    def _halt(self, reason: str) -> None:
        was_streaming = self.streaming
        self.streaming = False
        self.blocked_gesture = max(self.blocked_gesture, self.gesture)
        self.axes, self.pose, self.accepted_ns = ZERO, None, 0
        if was_streaming:
            self.blocked_reason = reason
            self.pending_hold = reason
        self._flush_hold()

    def _flush_hold(self) -> None:
        if self.pending_hold is None or self.owner is None:
            return
        reason = self.pending_hold
        result = self.osc.web_hold(*self.owner, reason)
        self.pending_hold = None
        self.trace.append({"event": "hold", "session_id": self.owner[0],
                           "perf_ns": time.perf_counter_ns(), "reason": reason,
                           "accepted": bool(result.get("ok"))})

    def command(self, body: dict, dispatch: Any) -> dict | None:
        with self.lock:
            if self.owner != (body.get("session_id"), body.get("client_id")):
                return None
            self.output_sequence += 1
            command = {**body, "sequence": self.output_sequence}
            if body["type"] != "gripper":
                self.pending_hold = None
                self.binding = None
                self.axes, self.pose, self.accepted_ns = ZERO, None, 0
                self.streaming = False
                self.blocked_gesture = max(self.blocked_gesture, self.gesture)
                return dispatch(command)
        # Gripper RPC can run independently of the fast target pipe.
        return dispatch(command)

    def _tick(self, now: int) -> None:
        self._flush_hold()
        if not self.streaming or self.owner is None:
            return
        if now - self.received_ns >= INTENT_TTL_NS:
            self._halt("web joystick intent timed out")
            return
        if self.accepted_ns and now - self.accepted_ns > MAX_GAP_NS:
            self._halt("web OSC target period exceeded 40 ms")
            return
        if self.pose is None:
            state = self.osc.fast_state()
            session = state.get("session") or {}
            if session.get("state") != "ACTIVE" or self.owner != (session.get("id"), session.get("client_id")):
                self._halt("web OSC session changed")
                return
            if state["diagnostics"].get("trajectory_state") == "BRAKING":
                return
            self.pose = state.get("command") or self.osc.web_anchor(*self.owner)
            if not self.pose:
                return
            self.output_sequence = max(self.output_sequence, int(session.get("sequence", 0)),
                                       int(state["diagnostics"].get("target_mailbox", {}).get("sequence", 0)))
        now = time.perf_counter_ns()
        if now - self.received_ns >= INTENT_TTL_NS or (self.accepted_ns and now - self.accepted_ns > MAX_GAP_NS):
            self._halt("web joystick target generation timed out")
            return
        # Integrate generator-to-generator elapsed time. Admission timestamps
        # measure cadence; IPC time is still part of the requested motion.
        elapsed_ns = (now - max(self.generated_ns, self.started_ns) if self.accepted_ns
                      else min(PERIOD_NS, now - self.started_ns))
        pose = self.pose if self.axes == ZERO else advance_pose(self.pose, self.axes, self.scale, elapsed_ns / 1e9)
        self.output_sequence += 1
        expiry = self.received_ns + INTENT_TTL_NS
        if self.accepted_ns:
            expiry = min(expiry, self.accepted_ns + MAX_GAP_NS)
        result = self.osc.track_web_tcp(
            *self.owner, self.output_sequence, pose, {**self.context, "deadline_perf_ns": expiry})
        timing = result.get("track_tcp_timing") or {}
        accepted = bool(result.get("ok"))
        returned = time.perf_counter_ns()
        admitted = timing.get("mailbox_returned_perf_ns", returned)
        self.trace.append({
            "event": "target", "session_id": self.owner[0], "gesture": self.gesture,
            "input_sequence": self.input_sequence, "intent_perf_ns": self.received_ns,
            "sequence": self.output_sequence, "submit_perf_ns": now,
            "accepted_perf_ns": admitted if accepted else None, "accepted": accepted,
            "target_pose": pose, "reason": result.get("reason"),
            "neutral": self.axes == ZERO,
        })
        if not accepted:
            self._halt(str(result.get("reason") or "OSC rejected web target"))
        elif self.accepted_ns and (admitted - self.accepted_ns > MAX_GAP_NS or returned - now > MAX_GAP_NS):
            self._halt("web OSC target admission exceeded 40 ms")
        else:
            self.pose, self.accepted_ns, self.generated_ns = pose, admitted, now

    def _run(self) -> None:
        deadline = time.perf_counter_ns()
        while not self.closed.is_set():
            with self.lock:
                try:
                    self._tick(time.perf_counter_ns())
                except Exception as exc:
                    self.trace.append({"event": "error", "reason": str(exc), "perf_ns": time.perf_counter_ns()})
                    try:
                        self._halt("web OSC submission failed")
                    except Exception as hold_error:
                        self.trace.append({"event": "error", "reason": str(hold_error), "perf_ns": time.perf_counter_ns()})
                idle = not self.streaming and self.pending_hold is None
                self.wake.clear()
            if idle:
                self.wake.wait(0.1)
                deadline = time.perf_counter_ns()
            else:
                now = time.perf_counter_ns()
                deadline += PERIOD_NS
                if deadline <= now:
                    deadline = now + PERIOD_NS
                # Python's short sleep uses the high-resolution Windows timer.
                time.sleep(max(0, (deadline - now) / 1e9))

    def detach(self) -> None:
        with self.lock:
            self.owner = None
            self.pending_hold = None
            self.binding = None
            self.axes, self.pose, self.accepted_ns = ZERO, None, 0
            self.streaming = False

    def close(self) -> None:
        try:
            with self.lock:
                self._halt("web adapter closed")
        except Exception as exc:
            self.trace.append({"event": "error", "reason": str(exc), "perf_ns": time.perf_counter_ns()})
        finally:
            self.closed.set()
            self.wake.set()
            self.thread.join(timeout=1)
