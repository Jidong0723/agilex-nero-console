"""Exercise the native 100 Hz servo against real Pink and gravity in Shadow."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motion.native_servo_owner import NativeServoOwner
from motion.native_servo_shadow import load_native
from motion.osc import JointLimitAuthority, KinematicsClient, pose_from_tcp
from motion.osc_impedance_dynamics import GravityReadonlyProcess
from supervisor.authority import HardwareTxOwner


def summarise(samples):
    ordered = sorted(samples)
    return {"p50": statistics.median(ordered), "p95": ordered[int(.95*(len(ordered)-1))],
            "max": ordered[-1]}


def _feedback_intervals(rows, all_intervals=None):
    series = {}
    for row in rows:
        f = row["feedback"]
        sources = {
            "http_snapshot": (row["http_end_perf_ns"], 1e-6),
            "aligned_joint_state_tcp": (f.get("feedback_monotonic_ns"), 1e-6),
            "joint_sdk_timestamp": (f.get("sdk_joint_timestamp"), 1e3),
            "joint_sdk_fresh": (f.get("sdk_fresh_monotonic_ns"), 1e-6),
            "gripper_cache_observation": (f.get("gripper_observed_monotonic_ns"), 1e-6),
        }
        arm = f.get("arm_status_feedback") or {}
        sources["arm_status_sdk"] = (arm.get("sdk_timestamp"), 1e3)
        sources["arm_status_cache"] = (arm.get("received_monotonic_ns"), 1e-6)
        for i, motor in enumerate(f.get("motor_feedback") or [], 1):
            sources[f"motor_J{i}_sdk"] = (motor.get("sdk_timestamp"), 1e3)
            sources[f"motor_J{i}_cache"] = (motor.get("fresh_received_monotonic_ns"), 1e-6)
        for name, (stamp, scale) in sources.items():
            if isinstance(stamp, (int, float)) and stamp > 0:
                series.setdefault(name, (scale, []))[1].append((row["sample_id"], stamp))
    result = {}
    for name, (scale, samples) in series.items():
        intervals = []
        duplicates = regressions = 0
        for (before_id, before), (after_id, after) in zip(samples, samples[1:]):
            interval = {"from_snapshot": before_id, "to_snapshot": after_id,
                        "interval_ms": (after - before) * scale}
            if all_intervals is not None:
                all_intervals.append({"signal": name, "from_source_timestamp": before,
                                      "to_source_timestamp": after, **interval})
            if after == before:
                duplicates += 1
            elif after < before:
                regressions += 1
            else:
                intervals.append(interval)
        values = [row["interval_ms"] for row in intervals]
        result[name] = {
            "observations": len(samples), "positive_intervals": len(values),
            "duplicate_observations": duplicates, "regressions": regressions,
            "ms": summarise(values) if values else None,
            "over_20_ms": sum(value > 20 for value in values),
            "over_40_ms": sum(value > 40 for value in values),
            "largest_gaps": sorted(intervals, key=lambda row: row["interval_ms"], reverse=True)[:10],
        }
    return result


def _feedback_sdk_skew(rows):
    result = []
    for row in rows:
        feedback = row["feedback"]
        joint_stamp = feedback.get("sdk_joint_timestamp")
        if not joint_stamp:
            continue
        motor_stamps = [motor.get("sdk_timestamp") for motor in feedback.get("motor_feedback", [])]
        arm_stamp = (feedback.get("arm_status_feedback") or {}).get("sdk_timestamp")
        def relative_ms(stamp):
            return (stamp - joint_stamp) * 1000 if stamp else None
        result.append({"sample_id": row["sample_id"], "joint_sdk_timestamp": joint_stamp,
                       "motor_minus_joint_ms": [relative_ms(stamp) for stamp in motor_stamps],
                       "arm_status_minus_joint_ms": relative_ms(arm_stamp)})
    return result


def _save_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _stage_intervals(marks, durations):
    result = {}
    for name, (start, end) in durations.items():
        entries = [{"sample_id": row.get("sample_id"), "duration_ms": (row[end] - row[start]) / 1e6}
                   for row in marks if isinstance(row.get(start), int) and isinstance(row.get(end), int)]
        if entries:
            result[name] = {"count": len(entries), **summarise([row["duration_ms"] for row in entries]),
                            "largest": sorted(entries, key=lambda row: row["duration_ms"], reverse=True)[:10]}
    return result


def _stage_summary(stages, servo_ticks, feedback, pink_ipc):
    summary = _stage_intervals(stages, {
        f"{name}": (f"{name}_begin_perf_ns", f"{name}_end_perf_ns")
        for name in ("initial_fk", "gravity", "pink", "feedback_publish", "target_publish", "shadow_consume")
    })
    summary.update(_stage_intervals(feedback, {"http": ("http_begin_perf_ns", "http_end_perf_ns")}))
    summary.update(_stage_intervals(servo_ticks, {
        "native_wake": ("deadline_ns", "tick_ns"), "native_work": ("tick_ns", "finished_ns"),
    }))
    summary.update(_stage_intervals(pink_ipc, {
        "pink_enqueue": ("enqueue_begin_perf_ns", "enqueue_end_perf_ns"),
        "pink_pipe_write": ("write_begin_perf_ns", "write_end_perf_ns"),
    }))
    replies = [{"sample_id": row["control_sample_id"], **row["solver_ns"]}
               for row in pink_ipc if row.get("solver_ns")]
    edges = {"pink_reply_publish": ("osc_pink_received_perf_ns", "osc_pink_response_ready_perf_ns")}
    summary.update(_stage_intervals(replies, edges))
    solver_phases = {}
    for row in pink_ipc:
        for name, value in (row.get("solver_stages_ms") or {}).items():
            if isinstance(value, (int, float)):
                solver_phases.setdefault(name, []).append(value)
    summary["pink_worker_stages_ms"] = {name: {"count": len(values), **summarise(values)}
                                         for name, values in solver_phases.items()}
    return summary


def _read_feedback(backend_url):
    with urlopen(backend_url.rstrip("/") + "/api/dataset/feedback", timeout=.25) as response:
        return json.load(response)["data"]


def _verify_hardware_hold(backend_url):
    with urlopen(backend_url.rstrip("/") + "/api/osc/state", timeout=.5) as response:
        state = json.load(response)["data"]
    auth = state["authority"]
    if (state["session"]["state"] != "IDLE" or auth["hardware_mode"] != "HOLD"
            or auth["safety_state"] != "NORMAL" or not auth["feedback_fresh"]):
        raise RuntimeError("hardware feedback mirror requires idle HOLD and fresh feedback")
    return {"session": state["session"], "authority": auth}


def run(duration, feedback_url=None, servo_hz=100, capture_dir=None):
    native = load_native(ROOT)
    feedback_rows, stage_rows, commands, pink_trace, safety_rows = [], [], [], [], []
    def check_hold():
        begin = time.perf_counter_ns()
        state = _verify_hardware_hold(feedback_url)
        if capture_dir:
            safety_rows.append({"begin_perf_ns": begin, "end_perf_ns": time.perf_counter_ns(), **state})

    def clock_pair():
        before = time.perf_counter_ns()
        stamp = native.now_ns()
        return {"utc": datetime.now(timezone.utc).isoformat(), "python_perf_before_ns": before,
                "native_ns": stamp, "python_perf_after_ns": time.perf_counter_ns()}

    clock_start = clock_pair()
    config = json.loads((ROOT / "config/osc.json").read_text(encoding="utf-8-sig"))
    mit = json.loads((ROOT / "config/osc_impedance.json").read_text(encoding="utf-8-sig"))
    mount = mit["gravity_compensation"]
    if feedback_url:
        check_hold()
        q = _read_feedback(feedback_url)["joint_position_rad"]
    else:
        q = config["shadow_initial_joints_rad"]
    pink = KinematicsClient(ROOT, config)
    if capture_dir:
        pink.timing_trace = pink_trace.append
    limits = JointLimitAuthority(pink.urdf, config)
    gravity = GravityReadonlyProcess(
        pink.python, ROOT / "motion/osc_impedance_gravity_server.py", pink.urdf,
        config.get("joint_conventions"), mit.get("tool_profiles"),
        gravity_direction=mount["base_gravity_direction"],
    )
    l = native.Limits()
    l.lower, l.upper = limits.hard_lower, limits.hard_upper
    l.speed = [config["limits"]["joint_speed_rad_s"]]*7
    l.acceleration = [config["solver"]["joint_acceleration_limit_rad_s2"]]*7
    l.margin = config["safety_supervisor"]["fixed_model_margin_rad"]
    l.torque, l.slew = mount["torque_limit_nm"], mount["torque_slew_nm_s"]
    l.model_error = mount["max_q_feedback_model_error_rad"]
    servo = native.Servo(servo_hz, l)
    command_age, feedback_age, pink_wait = [], [], []
    feedback_read, sdk_age, gravity_wait, pink_worker = [], [], [], []
    measured_speed = []
    timing_rows = []
    last_feedback_stamp = 0
    class FakeSdk:
        def send_impedance_command(self, command, execute_guard):
            if not execute_guard():
                raise PermissionError("Shadow MIT dispatch revoked")
            return {"ok": True}

    transport = HardwareTxOwner(FakeSdk())
    transport.advance_epoch(1)
    owner = NativeServoOwner(native, servo, transport, l, 1, native.Mode.Mit, lambda: True)
    sdk_dispatch = []
    relay_stop = threading.Event()
    relay_errors = []
    relay = None
    def context(target_generation):
        return {"gate_ok": True, "target_generation": target_generation,
                "max_joint_speed_rad_s": max(l.speed), "max_joint_acceleration_rad_s2": max(l.acceleration),
                "impedance_command": {"kp": mit["kp"], "kd": mit["kd"], "feedback_q_rad": q,
                                      "reference_limits": {"lower_rad": l.lower, "upper_rad": l.upper}}}

    def relay_loop():
        try:
            while not relay_stop.is_set():
                consumed = owner.relay_once(context)
                if consumed is None:
                    if servo.status().state == native.State.Fault and not relay_stop.is_set():
                        raise RuntimeError(f"native relay fault: {servo.status().reason}")
                    continue
                if consumed["status"] != "sent":
                    raise RuntimeError(f"Shadow CAN owner rejected reference: {consumed}")
                start_ns = consumed["dispatch_started_perf_ns"]
                command_age.append((start_ns - consumed["native_stamp_ns"]) / 1e6)
                feedback_age.append((start_ns - consumed["native_feedback_stamp_ns"]) / 1e6)
                sdk_dispatch.append((consumed["dispatch_finished_perf_ns"] - start_ns) / 1e6)
                if capture_dir:
                    commands.append(consumed)
        except Exception as exc:
            relay_errors.append(exc)
    def drain_timing():
        revision = timing_rows[-1]["revision"] if timing_rows else 0
        for row in servo.timings_since(revision):
            timing_rows.append({name: getattr(row, name) for name in
                                ("revision", "skipped", "executed", "command_sequence", "deadline_ns",
                                 "tick_ns", "finished_ns", "feedback_stamp_ns", "target_stamp_ns")})

    try:
        warmup = {"sample_id": 0, "warmup_begin_perf_ns": time.perf_counter_ns()}
        if capture_dir:
            stage_rows.append(warmup)
        pink.start()
        warmup["initial_fk_begin_perf_ns"] = time.perf_counter_ns()
        pose = pose_from_tcp(pink.fk(q))
        warmup["initial_fk_end_perf_ns"] = time.perf_counter_ns()
        target = list(pose["position_m"])
        if not feedback_url:
            target[1] += .003
        request = {**config["solver"], "joint_angles_rad": q, "measured_joint_angles_rad": q,
                   "target_position_m": target, "target_orientation_xyzw": pose["orientation_xyzw"],
                   "joint_speed_limit_rad_s": l.speed, "joint_acceleration_limit_rad_s2": l.acceleration,
                   "soft_lower_rad": [x+.035 for x in l.lower], "soft_upper_rad": [x-.035 for x in l.upper],
                   "motion_epoch": 1, "target_generation": 1, "report_measured_error": True}
        warmup["pink_begin_perf_ns"] = time.perf_counter_ns()
        result = pink.solve_current({**request, "control_sample_id": 0}, 1.0)
        warmup["pink_end_perf_ns"] = time.perf_counter_ns()
        if not result or not result["ok"]:
            raise RuntimeError(f"Pink warmup failed: {result}")

        def gravity_snapshot(i, stages):
            begin = time.perf_counter_ns()
            stages["gravity_begin_perf_ns"] = begin
            result = gravity.compute(q, tool_profile=mount["tool_profile"], sample_id=i)
            stages["gravity_end_perf_ns"] = time.perf_counter_ns()
            gravity_wait.append((stages["gravity_end_perf_ns"] - begin) / 1e6)
            if not result.get("ok"):
                raise RuntimeError(result.get("error"))
            data = native.Gravity()
            age = max(0, time.monotonic_ns() - result["computed_monotonic_ns"])
            data.stamp_ns, data.epoch = native.now_ns() - age, 1
            data.model_q = result["q_actual_rad"]
            gain = min(mount["gravity_scale"], mount["alpha_target_max"])
            data.tau = [gain*v for v in result["tau_gravity_sdk_nm"]]
            if not servo.gravity(data):
                raise RuntimeError("gravity sample rejected")
            stages["gravity_mailbox_perf_ns"] = time.perf_counter_ns()
            if capture_dir:
                stages["gravity"] = result

        warmup["gravity_begin_perf_ns"] = time.perf_counter_ns()
        gravity.compute(q, tool_profile=mount["tool_profile"], sample_id=0)
        warmup["gravity_end_perf_ns"] = time.perf_counter_ns()
        servo.start()
        assert servo.arm(1, native.Mode.Mit)
        relay = threading.Thread(target=relay_loop, name="nero-native-shadow-relay")
        relay.start()
        start = time.perf_counter()
        next_sample = start
        next_hold_check = start + 1
        last_gravity_publish = 0
        generation = 0

        while time.perf_counter() - start < duration:
            if relay_errors:
                raise relay_errors[0]
            stages = {"sample_id": generation + 1, "cycle_begin_perf_ns": time.perf_counter_ns()}
            if capture_dir:
                stage_rows.append(stages)
            f = native.Feedback()
            if feedback_url:
                begin = time.perf_counter_ns()
                snapshot = _read_feedback(feedback_url)
                end = time.perf_counter_ns()
                feedback_read.append((end - begin) / 1e6)
                if capture_dir:
                    feedback_rows.append({"sample_id": generation + 1, "http_begin_perf_ns": begin,
                                          "http_end_perf_ns": end, "client_observed_monotonic_ns": time.monotonic_ns(),
                                          "feedback": snapshot})
                q = snapshot["joint_position_rad"]
                f.q, f.dq = q, snapshot["joint_velocity_rad_s"]
                f.tau = [row["torque_nm"] for row in snapshot["motor_feedback"]]
                measured_speed.append(max(map(abs, f.dq)))
                f.stamp_ns = snapshot["feedback_monotonic_ns"]
                # SDK freshness is reported by the service in its separate
                # monotonic clock domain. Keep it separate from QPC cache age.
                sdk_age.append(max(0, time.monotonic_ns() - snapshot["sdk_fresh_monotonic_ns"]) / 1e6)
                if time.perf_counter() >= next_hold_check:
                    check_hold()
                    next_hold_check = time.perf_counter() + 1
            else:
                f.q, f.dq, f.tau = q, [0.]*7, [0.]*7
                f.stamp_ns = native.now_ns()
            f.epoch = 1
            stages["feedback_publish_begin_perf_ns"] = time.perf_counter_ns()
            if f.stamp_ns > last_feedback_stamp and not servo.feedback(f):
                raise RuntimeError("shadow feedback rejected")
            stages["feedback_publish_end_perf_ns"] = time.perf_counter_ns()
            last_feedback_stamp = max(last_feedback_stamp, f.stamp_ns)
            # A cached HTTP read can take multiple nominal cycles. Schedule
            # gravity by elapsed time, so three slow reads cannot age it out.
            if time.perf_counter_ns() - last_gravity_publish >= 20_000_000:
                gravity_snapshot(generation, stages)
                last_gravity_publish = stages["gravity_mailbox_perf_ns"]
            generation += 1
            begin = time.perf_counter_ns()
            result = pink.solve_current({**request, "control_sample_id":generation,
                                         "joint_angles_rad":q, "measured_joint_angles_rad":q}, .02)
            stages["pink_begin_perf_ns"] = begin
            stages["pink_end_perf_ns"] = time.perf_counter_ns()
            pink_wait.append((stages["pink_end_perf_ns"]-begin)/1e6)
            if capture_dir:
                stages["pink"] = result
            if result and result["ok"]:
                timing = result.get("timing_ms") or {}
                if "pink" in timing:
                    pink_worker.append(timing["pink"])
                t = native.Target()
                t.q, t.dq = q, result["pink_joint_velocity_rad_s"]
                t.stamp_ns, t.epoch, t.generation = native.now_ns(), 1, generation
                stages["target_publish_begin_perf_ns"] = time.perf_counter_ns()
                if not servo.target(t):
                    raise RuntimeError(f"native target rejected: {servo.status().reason}")
                stages["target_publish_end_perf_ns"] = time.perf_counter_ns()
            if generation % 20 == 0:
                drain_timing()
            next_sample += .01
            remaining = next_sample - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                next_sample = time.perf_counter()
        elapsed = time.perf_counter() - start
        relay_stop.set()
        relay.join()
        if relay_errors:
            raise relay_errors[0]
        drain_timing()
        status = servo.status()
        if status.state != native.State.Tracking or not command_age:
            raise RuntimeError(f"Shadow servo paused: {status.reason}")
        if feedback_url:
            check_hold()
        skips = [r for r in timing_rows if r["skipped"]]
        executed = [r for r in timing_rows if r["executed"]]
        data = {"execution_mode":"hardware-feedback-only" if feedback_url else "shadow",
                "hardware_commands_sent":False, "requested_servo_hz":servo_hz,
                "native_ticks":status.ticks, "skipped":status.skipped,
                "cycle_hz":status.ticks/elapsed, "native_max_wake_lateness_ms":status.max_lateness_ns/1e6,
                "native_max_work_ms":status.max_work_ns/1e6, "commands_consumed_by_shadow":status.acknowledged,
                "feedback_age_at_shadow_send_ms":summarise(feedback_age),
                "command_age_at_shadow_send_ms":summarise(command_age), "python_pink_wait_ms":summarise(pink_wait),
                "gravity_rpc_ms":summarise(gravity_wait),
                "native_interval_ms":summarise([(b["tick_ns"]-a["tick_ns"])/1e6 for a,b in zip(executed,executed[1:])]),
                "python_owner_fake_sdk_dispatch_ms": summarise(sdk_dispatch),
                "native_skip_events":skips}
        if pink_worker:
            data["pink_worker_ms"] = summarise(pink_worker)
        if feedback_url:
            data["live_feedback_http_ms"] = summarise(feedback_read)
            data["live_sdk_feedback_age_ms"] = summarise(sdk_age)
            data["max_measured_joint_speed_rad_s"] = max(measured_speed)
        return data
    finally:
        failure = sys.exc_info()[1]
        relay_stop.set()
        if relay is not None:
            relay.join()
        servo.close()
        transport.close()
        drain_timing()
        pink.close()
        gravity.close()
        if capture_dir:
            for name, rows in (("feedback", feedback_rows), ("servo", timing_rows),
                               ("stages", stage_rows), ("shadow-commands", commands),
                               ("pink-ipc", pink_trace), ("hold-checks", safety_rows)):
                _save_rows(capture_dir / f"{name}.jsonl", rows)
            all_intervals = []
            (capture_dir / "feedback-intervals.json").write_text(
                json.dumps(_feedback_intervals(feedback_rows, all_intervals), indent=2), encoding="utf-8")
            _save_rows(capture_dir / "feedback-gaps.jsonl", all_intervals)
            _save_rows(capture_dir / "feedback-sdk-skew.jsonl", _feedback_sdk_skew(feedback_rows))
            (capture_dir / "stage-summary.json").write_text(json.dumps(
                _stage_summary(stage_rows, timing_rows, feedback_rows, pink_trace), indent=2), encoding="utf-8")
            (capture_dir / "capture-metadata.json").write_text(json.dumps({
                "clock_start": clock_start, "clock_end": clock_pair(), "requested_seconds": duration,
                "native_servo_hz": servo_hz, "hardware_commands_sent": False,
                "outcome": "interrupted" if failure else "completed",
                "failure": f"{type(failure).__name__}: {failure}" if failure else None,
                "feedback_scope": "HTTP snapshots of production SDK cache" if feedback_url else "synthetic",
                "raw_can_frames_captured": False,
                "counts": {"feedback": len(feedback_rows), "servo": len(timing_rows),
                           "stages": len(stage_rows), "shadow_commands": len(commands),
                           "pink_ipc": len(pink_trace), "hold_checks": len(safety_rows)},
            }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--live-feedback", action="store_true", help="read the local HOLD arm; Shadow sends only")
    parser.add_argument("--servo-hz", type=int, choices=(100, 250), default=100)
    parser.add_argument("--capture-dir", type=Path, help="save full per-sample and per-stage traces")
    args = parser.parse_args()
    if args.capture_dir:
        if not 0 < args.duration <= 60:
            parser.error("trace capture supports durations from 0 to 60 seconds")
        args.capture_dir.mkdir(parents=True, exist_ok=False)
    report = run(args.duration, "http://127.0.0.1:8765" if args.live_feedback else None,
                 args.servo_hz, args.capture_dir)
    name = "live-feedback-timing.json" if args.live_feedback else "shadow-timing.json"
    if args.servo_hz != 100:
        name = f"{args.servo_hz}hz-{name}"
    path = (args.capture_dir or ROOT / "runtime" / "native_servo") / name
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
