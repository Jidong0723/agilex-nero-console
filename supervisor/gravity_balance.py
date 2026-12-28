"""Stationary gravity-balance and supervised hand-guide observations."""
from __future__ import annotations

import math
import time
import uuid


def _drift(anchor, sample, gravity_direction):
    delta = [x - y for x, y in zip(sample["measured_tcp_pose"]["position_m"],
                                     anchor["measured_tcp_pose"]["position_m"])]
    return {
        "tcp_displacement_m": delta,
        "tcp_drift_m": math.hypot(*delta),
        "upward_displacement_m": -sum(x * g for x, g in zip(delta, gravity_direction)),
        "max_joint_drift_rad": max(abs(x - y) for x, y in
                                   zip(sample["joint_position_rad"], anchor["joint_position_rad"])),
        "max_joint_speed_rad_s": max(abs(x) for x in sample["joint_velocity_rad_s"]),
    }


def observe_gravity_balance(controller, body):
    if body.get("confirm_supervised") is not True:
        raise PermissionError("Gravity balance requires a supervised, clear test area")
    mode = body.get("mode", "stationary")
    if mode not in {"stationary", "hand_guide"}:
        raise ValueError("Unknown gravity balance mode")
    guide = mode == "hand_guide"
    maximum = 60.0 if guide else 3.0
    duration = float(body.get("duration_s", 20 if guide else 2))
    if not .5 <= duration <= maximum:
        raise ValueError(f"duration_s must be between 0.5 and {maximum:g} seconds")
    controller._guard_impedance_settings()
    state = controller.osc_state()
    if state["session"]["state"] != "IDLE" or state["output_mode"] != "impedance":
        raise PermissionError("End OSC input sessions and select impedance first")
    settings = state["impedance"]["gravity_settings"]
    gravity = settings["base_gravity_direction"]
    tool_profile = settings["tool_profile"]
    anchor = controller.osc_sensor_sample(time.perf_counter_ns(), .05)
    if not anchor or not anchor.get("measured_tcp_pose") or not 0 <= (
            time.perf_counter_ns() - anchor["feedback_monotonic_ns"]) <= 60_000_000:
        raise RuntimeError("Gravity balance requires fresh measured TCP feedback")
    if max(abs(x) for x in anchor["joint_velocity_rad_s"]) > .005:
        raise RuntimeError("Gravity balance requires settled joints before MIT entry")
    bounds = state["workspace"]
    lower = list(bounds["min_xyz_m"])
    lower[2] = max(lower[2], bounds["min_tcp_z_m"])
    upper = bounds["max_xyz_m"]

    def within_workspace(sample):
        return all(lo <= x <= hi for lo, x, hi in
                   zip(lower, sample["measured_tcp_pose"]["position_m"], upper))

    if not guide and not within_workspace(anchor):
        raise RuntimeError("Gravity balance start TCP is outside the configured workspace")

    client = f"gravity-balance-{uuid.uuid4().hex}"
    rows = []
    reason = "observation_complete"
    hold = None
    entry = None
    try:
        opened = controller._osc.start_session(client_id=client, execution_mode="hardware",
                                               gravity_balance="hand_guide" if guide else True)
        entry = getattr(controller, "_last_impedance_mode_entry", None)
        session_id = opened["session"]["id"]
        active_output = opened.get("impedance") or {}
        gravity = active_output.get("base_gravity_direction", gravity)
        tool_profile = active_output.get("tool_profile", tool_profile)
        revision = anchor["feedback_revision"]
        deadline = time.perf_counter() + duration
        while time.perf_counter() < deadline:
            live = controller._osc.fast_status()
            session = live.get("session") or {}
            if session.get("id") != session_id or session.get("state") != "ACTIVE":
                reason = "session_ended"
                break
            batch = controller.osc_sensor_samples_after(revision, .04, 32)
            for sample in batch:
                revision = sample["feedback_revision"]
                if not sample.get("measured_tcp_pose"):
                    reason = "measured_tcp_unavailable"
                    break
                age = sample.get("latest_feedback_age_s")
                if age is not None and age > .06:
                    reason = "feedback_timeout"
                    break
                drift = _drift(anchor, sample, gravity)
                rows.append({**sample, **drift})
                if not guide and not within_workspace(sample):
                    reason = "workspace_boundary_crossed"
                    break
                if not guide and (drift["tcp_drift_m"] >= .02 or drift["max_joint_drift_rad"] >= .04
                                  or drift["max_joint_speed_rad_s"] >= .15):
                    reason = "motion_limit_reached"
                    break
            if reason != "observation_complete":
                break
            if not batch and (not rows or time.perf_counter_ns() - rows[-1]["feedback_monotonic_ns"] > 60_000_000):
                reason = "feedback_timeout"
                break
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    finally:
        session = controller._osc.fast_status().get("session") or {}
        if session.get("client_id") == client and session.get("state") == "ACTIVE":
            try:
                hold = controller.hold("gravity balance observation finished").get("ok") is True
            except Exception as exc:
                hold = False
                reason += f"; HOLD: {type(exc).__name__}: {exc}"

    active_rows = [row for row in rows if row.get("mit_command")]
    if reason == "observation_complete" and not active_rows:
        reason = "no_aligned_mit_samples"
    drift_rate = None
    if not guide and len(active_rows) > 1:
        first, last = active_rows[len(active_rows) // 2 - 1], active_rows[-1]
        elapsed = (last["feedback_monotonic_ns"] - first["feedback_monotonic_ns"]) / 1e9
        if elapsed > 0:
            drift_rate = 1000 * (last["upward_displacement_m"] - first["upward_displacement_m"]) / elapsed
    return {
        "ok": reason == "observation_complete" and hold is True,
        "reason": reason, "hold_confirmed": hold, "pose_label": str(body.get("pose_label") or "")[:120],
        "mode": mode,
        "kp_nm_per_rad": (entry or {}).get("first_frame", {}).get("kp", settings.get("kp")) if guide else .3,
        "kd_nm_s_per_rad": (entry or {}).get("first_frame", {}).get("kd", settings.get("kd")) if guide else .4,
        "gravity_scale": 1.0,
        "base_gravity_direction": gravity, "tool_profile": tool_profile,
        "anchor": anchor, "mit_entry": entry, "samples": rows,
        "summary": {
            "max_tcp_drift_mm": 1000 * max((row["tcp_drift_m"] for row in rows), default=0.0),
            "final_upward_displacement_mm": 1000 * rows[-1]["upward_displacement_m"] if rows else None,
            "late_upward_drift_mm_s": drift_rate,
            "aligned_mit_samples": len(active_rows),
            "upward_range_mm": [1000 * f(row["upward_displacement_m"] for row in rows)
                               for f in (min, max)] if rows else None,
        },
    }
