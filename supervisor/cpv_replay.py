"""One-shot local CPV diagnostic through the existing transport owner."""
import hmac
import json
import math
from pathlib import Path
import threading
import time

from supervisor.authority import ArmWriter, CommandStream, ServoMode

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
PLAN = RUNTIME / "cpv-replay-armed.json"
RESULT = RUNTIME / "cpv-replay-result.json"


def _vector(values):
    if len(values) != 7 or not all(math.isfinite(v) for v in values):
        raise ValueError("Seven finite joint values required")
    return list(values)


def _difference(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def start_replay(controller, token):
    if not PLAN.is_file():
        raise PermissionError("No locally armed replay")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if not token or not hmac.compare_digest(token, plan["token"]):
        raise PermissionError("Invalid replay token")
    config = json.loads((RUNTIME.parent / "config/osc.json").read_text(encoding="utf-8"))
    limits = config["hardware_limits"]
    margins = config["safety_supervisor"]["fixed_model_margin_rad"]
    start = _vector(plan["start_q"])
    frames = [(int(row["offset_ns"]), _vector(row["q"])) for row in plan["frames"]]
    mode = plan.get("mode", "position")
    if mode not in {"position", "velocity"}:
        raise ValueError("Unsupported CPV replay mode")
    if not 2 <= len(frames) <= 320 or frames[0][0] != 0 or frames[-1][0] > 6_000_000_000:
        raise ValueError("Invalid replay duration or frame count")
    previous_q = start
    previous_v = [0.] * 7
    previous_t = -20_000_000
    for offset, q in frames:
        dt = (offset - previous_t) / 1e9
        if not .012 <= dt <= .045:
            raise ValueError("Recorded interval outside replay envelope")
        if not all(lo + m < x < hi - m for lo, hi, m, x in zip(limits["lower_rad"], limits["upper_rad"], margins, q)):
            raise ValueError("Replay position outside joint envelope")
        v = [(x - old) / dt for x, old in zip(q, previous_q)]
        if max(map(abs, v)) > .35 or _difference(v, previous_v) > 10. * dt + .002:
            raise ValueError("Replay exceeds velocity or acceleration envelope")
        previous_q, previous_v, previous_t = q, v, offset
    if max(map(abs, previous_v)) > .01:
        raise ValueError("Replay must end at a settled target")
    commands = [q for _, q in frames]
    if mode == "velocity":
        # Each velocity is held until the next scheduled frame. Use the
        # slope of that outgoing interval so its integral matches the trace.
        commands = [[(b - a) * 1e9 / (t_next - t) for a, b in zip(q, q_next)]
                    for (t, q), (t_next, q_next) in zip(frames, frames[1:])]
        commands.append([0.0] * 7)
        if _difference(commands[0], [0.0] * 7) > .01:
            raise ValueError("Velocity replay must start near zero")
    with controller._handoff_lock:
        state = controller.osc_state()
        auth = state["authority"]
        if (state["session"]["state"] != "IDLE" or state["output_mode"] != "cpv"
                or auth["hardware_mode"] != "HOLD" or auth["command_stream"] != "NONE"
                or not auth["feedback_fresh"] or auth["safety_state"] != "NORMAL"
                or getattr(controller, "_cpv_replay_running", False)):
            raise RuntimeError("Replay requires fresh feedback and idle CPV HOLD")
        sample = controller._osc_cached_feedback()
        if (_difference(_vector(sample["joint_angles_rad"]), start) > .002
                or max(map(abs, _vector(sample["joint_velocity_rad_s"]))) > .02):
            raise RuntimeError("Arm is not settled at the recorded start")
        PLAN.unlink()
        controller._cpv_replay_running = True
        threading.Thread(target=_run, args=(controller, frames, commands, mode, start, auth["control_epoch"]),
                         name="cpv-replay-scheduler", daemon=True).start()
    return {"ok": True, "frames": len(frames)}


def _run(controller, frames, commands, mode, start, initial_epoch):
    result = {"mode": mode, "sends": [], "feedback": [], "ok": False}
    epoch = None
    try:
        with controller._handoff_lock:
            if controller.supervisor.snapshot().epoch != initial_epoch:
                raise RuntimeError("Replay canceled before CPV preparation")
            prepared = controller.prepare_osc_hardware()
            epoch = prepared["control_epoch"]
            stream = CommandStream.CPV_VELOCITY if mode == "velocity" else CommandStream.CPV_POSITION
            controller._set_authority(ArmWriter.SERVO, ServoMode.TRACKING, "CPV diagnostic replay",
                                      command_stream=stream)

        def guard():
            return controller.supervisor.allows_servo(None, epoch)

        def feedback(expected):
            sample = controller._osc.rx_snapshot()
            if not sample or not 0 <= float(sample.get("age_s", 1)) < .10:
                raise RuntimeError("Replay feedback stale")
            q = _vector(sample["joints"])
            position_tolerance = .025 if mode == "velocity" else .05
            if _difference(q, expected) > position_tolerance or max(map(abs, _vector(sample["velocities"]))) > .45:
                raise RuntimeError("Measured position or velocity left replay envelope")
            if not result["feedback"] or result["feedback"][-1]["feedback_revision"] != sample["revision"]:
                result["feedback"].append(dict(
                    feedback_revision=sample["revision"],
                    feedback_monotonic_ns=sample["alignment_monotonic_ns"],
                    joint_position_rad=q, joint_velocity_rad_s=sample["velocities"]))

        feedback(start)
        origin = time.perf_counter_ns() + 40_000_000
        previous = start
        method = "send_diagnostic_cpv_velocity" if mode == "velocity" else "send_cpv_position"
        for (offset, q), command in zip(frames, commands):
            deadline = origin + offset
            while (remaining := deadline - time.perf_counter_ns()) > 0:
                if not guard():
                    raise RuntimeError("Replay authority revoked")
                if remaining > 400_000:
                    time.sleep(min(.001, (remaining - 300_000) / 1e9))
            feedback(previous)
            batch = controller.robot.call(
                "p1", method, command, command_epoch=epoch, category="servo_position",
                execute_guard=lambda: guard() and time.perf_counter_ns() <= deadline + 8_000_000,
                dispatch_timeout_s=.12,
            )
            result["sends"].append({"planned_perf_ns": deadline, **batch})
            if not batch.get("ok"):
                raise RuntimeError("CPV SDK rejected replay frame")
            previous = q
        for _ in range(15):
            if not guard():
                raise RuntimeError("Replay authority revoked")
            time.sleep(.02)
            feedback(previous)
        result["ok"] = True
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        try:
            with controller._handoff_lock:
                if epoch is not None and controller.supervisor.allows_servo(None, epoch):
                    hold = controller.hold("CPV diagnostic replay ended")
                    if not hold.get("ok"):
                        result["initial_hold_failure"] = hold.get("cpv_stop") or hold.get("reason")
                        if controller.supervisor.allows_servo(None, epoch):
                            hold = controller.hold("CPV diagnostic replay HOLD retry")
                    result["hold_ok"] = bool(hold.get("ok"))
        except Exception as exc:
            result["hold_error"] = str(exc)
        finally:
            result["ok"] = result["ok"] and result.get("hold_ok", False)
            controller._cpv_replay_running = False
            RESULT.write_text(json.dumps(result), encoding="utf-8")
