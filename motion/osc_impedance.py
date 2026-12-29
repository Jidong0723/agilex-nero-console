"""Optional OSC output adapter. Pink and all trajectory gates remain upstream.

The LX tracking gains, tool-aware gravity and torque
shaping are retained; final reference position and velocity are paired.
There is no separate control thread:
commands go through the existing epoch-guarded, latest-only CAN mailbox.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from motion.osc_impedance_dynamics import (
    GravityFeedforwardManager, GravityProcessWorkerClient, GravityReadonlyProcess, _vector,
)
from motion.osc_output import normalize_gravity_direction, validate_impedance_gains


def validate_impedance_position(q, lower, upper, *, label="MIT target"):
    violations = [
        f"J{i} {math.degrees(position):.3f}°，允许 [{math.degrees(lo):.3f}°, {math.degrees(hi):.3f}°]"
        for i, (position, lo, hi) in enumerate(zip(q, lower, upper), 1) if not lo <= position <= hi
    ]
    if violations:
        raise ValueError(f"{label} outside OSC joint limits: " + "；".join(violations))


class ImpedanceOutput:
    def __init__(self, root: Path, osc_config: dict, lower: list, upper: list, *, worker=None,
                 gravity_balance: bool | str = False) -> None:
        self.config = json.loads((root / "config" / "osc_impedance.json").read_text(encoding="utf-8-sig"))
        self.gravity_balance = gravity_balance
        if gravity_balance is True:
            self.config.update(kp=[0.3] * 7, kd=[0.4] * 7)
        self.gravity_config = self.config["gravity_compensation"]
        if gravity_balance:
            self.gravity_config.update(gravity_scale=1.0, alpha_target_max=1.0)
        self.tool_profile = self.gravity_config.get("tool_profile", "bare_flange")
        self.gravity_direction = normalize_gravity_direction(self.gravity_config.get("base_gravity_direction", [0, 0, -1]))
        self.lower, self.upper = list(lower), list(upper)
        self.config["joint_limits"] = {"lower_rad": self.lower, "upper_rad": self.upper}
        gains = validate_impedance_gains(self.config["kp"], self.config["kd"])
        self.kp, self.kd = gains["kp"], gains["kd"]
        solver = osc_config["solver"]
        self.worker = worker or GravityProcessWorkerClient(GravityReadonlyProcess(
            root / solver["python"], root / "motion" / "osc_impedance_gravity_server.py",
            root / solver["urdf"], osc_config.get("joint_conventions"),
            self.config.get("tool_profiles"),
            gravity_direction=self.gravity_direction,
        ))
        self.manager = GravityFeedforwardManager(self.gravity_config)
        self.last_command = None
        self.last_error = None
        # LX first_frame_gravity=fresh initializes alpha at its target, not zero.
        self.scale = min(float(self.gravity_config["gravity_scale"]), float(self.gravity_config["alpha_target_max"]))

    def start(self, q: list) -> dict:
        self.worker.start()
        return self.entry(q)

    def entry(self, q: list) -> dict:
        self.worker.request_gravity(q, 0, self.tool_profile)
        deadline = time.monotonic() + float(self.config["preheat_timeout_s"])
        try:
            while time.monotonic() < deadline:
                result = self.worker.latest_result()
                if (result and result.get("ok")
                        and (time.monotonic_ns() - result["computed_monotonic_ns"]) / 1e9 < 0.06
                        and max(abs(a - b) for a, b in zip(q, result["q_actual_rad"])) < 0.02):
                    return self.build(q, q, 0.0, 0, 0, balance_entry=self.gravity_balance)
                time.sleep(0.005)
            raise RuntimeError(f"gravity preheat timed out: {self.worker.latest_result()}")
        except Exception:
            self.close()
            raise

    def build(self, q_des: list, q_actual: list, dt: float, sample_id: int, epoch: int, *,
              feedback_monotonic_ns=None, balance_entry: bool = False) -> dict:
        q_des, q_actual = _vector(q_des, "q_des"), _vector(q_actual, "q_actual")
        validate_impedance_position(q_des, self.lower, self.upper)
        self.worker.request_gravity(q_actual, sample_id, self.tool_profile)
        result = self.worker.latest_result()
        ff = self.manager.compute(q_actual, gravity_result=result, dt_s=dt,
            enabled=True, arm_token=True, scale_override=self.scale,
            allow_hold_last_valid=not balance_entry and bool(self.gravity_config["allow_hold_last_valid"]),
            initialize_at_target=balance_entry)
        if balance_entry and (ff.state != "FRESH" or ff.limit_reason):
            raise RuntimeError(f"Gravity balance first frame requires fresh, unclipped support: {ff.limit_reason}")
        if ff.state == "INVALID":
            self.last_error = f"invalid impedance gravity: {ff.limit_reason}"
            raise RuntimeError(self.last_error)
        command = {"q_des_rad": q_des, "dq_des_rad_s": [0.0] * 7,
            "kp": self.kp, "kd": self.kd, "tau_ff_nm": list(ff.tau_ff_sent_nm),
            "tau_ff_source": "pinocchio_gravity", "gravity": ff.as_dict(),
            "gravity_computed_monotonic_ns": result["computed_monotonic_ns"],
            "gravity_max_age_s": float(self.gravity_config["hold_last_valid_max_age_s"]),
            "gravity_model_tau_nm": list(ff.tau_ff_target_nm),
            "gravity_model_q_rad": list(result["q_actual_rad"]),
            "reference_limits": {"lower_rad": self.lower, "upper_rad": self.upper},
            "feedback_q_rad": q_actual, "sample_id": sample_id, "motion_epoch": epoch,
            "feedback_monotonic_ns": feedback_monotonic_ns or time.monotonic_ns(),
            "created_monotonic_ns": time.monotonic_ns()}
        self.last_command = command
        self.last_error = None
        return command

    def diagnostics(self) -> dict:
        return {"loaded": True, "gravity_worker": self.worker.health(),
            "command": self.last_command, "error": self.last_error,
            "tool_profile": self.tool_profile, "base_gravity_direction": list(self.gravity_direction),
            "gravity_balance": self.gravity_balance, "kp": self.kp, "kd": self.kd}

    def close(self) -> None:
        self.worker.close()


class ShadowImpedancePlant:
    """MIT PD surrogate, not a hardware model or a CPV position follower.

    Physical gravity uses the unscaled model result, independently of the
    clipped/slewed feedforward. This is not real-arm dynamics validation.
    """
    def __init__(self, q, output, config):
        self.q, self.qd = list(q), [0.0] * 7
        self.output, self.config = output, config
        self.command = None
        self.count = 0
        from motion.osc_impedance_reference import ImpedanceReference
        self.reference = ImpedanceReference()
        self.pending = None
        self.latest = None

    def dispatch(self, q, now):
        c = dict(self.output.last_command)
        entry = (c, now + float(self.config.get("impedance_send_delay_s", 0.0)))
        if self.pending and (c["motion_epoch"] != self.pending[0]["motion_epoch"]
                or c.get("target_generation", 0) > self.pending[0].get("target_generation", 0)):
            self.pending = self.latest = None
        if self.pending is None:
            self.pending = entry
        else:
            self.latest = entry

    def advance(self, dt, now):
        if self.pending and now >= self.pending[1]:
            c = self.pending[0]
            for key, maximum in (("created_monotonic_ns", .15),
                    ("feedback_monotonic_ns", .15), ("gravity_computed_monotonic_ns", .1)):
                age = (time.monotonic_ns() - c[key]) / 1e9
                if not 0 <= age <= maximum:
                    raise RuntimeError(f"shadow MIT {key} expired before dispatch")
            candidate = self.reference.prepare(c, c.get("reference_velocity_rad_s", [0.0] * 7),
                started_perf_ns=time.perf_counter_ns(), epoch=c["motion_epoch"],
                generation=c.get("target_generation", 0),
                max_speed=self.config["max_joint_speed_rad_s"],
                max_acceleration=self.config["max_joint_acceleration_rad_s2"])
            c["q_des_rad"] = candidate["position_rad"]
            c["dq_des_rad_s"] = candidate["velocity_rad_s"]
            self.command = c
            self.reference.commit(candidate)
            self.count += 1
            self.pending, self.latest = self.latest, None
        if self.command:
            import math
            c = self.command
            model = self.output.worker.latest_result()
            if not model or not model.get("ok"):
                raise RuntimeError("shadow physical gravity model unavailable")
            load = model["tau_gravity_sdk_nm"]
            physical_scale = float(self.config.get("impedance_physical_gravity_scale", 1.0))
            viscous = float(self.config.get("impedance_viscous_friction_nm_s", .5))
            coulomb = float(self.config.get("impedance_coulomb_friction_nm", 0.0))
            steps = max(1, math.ceil(dt / 0.002))
            h = dt / steps
            for _ in range(steps):
                for i in range(7):
                    torque = (c["kp"][i] * (c["q_des_rad"][i] - self.q[i])
                        + c["kd"][i] * (c["dq_des_rad_s"][i] - self.qd[i])
                        - viscous * self.qd[i]
                        + c["tau_ff_nm"][i] - physical_scale * load[i])
                    if abs(self.qd[i]) > 1e-5:
                        torque -= math.copysign(coulomb, self.qd[i])
                    else:
                        torque = math.copysign(max(0.0, abs(torque) - coulomb), torque)
                    acceleration = max(-self.config["max_joint_acceleration_rad_s2"],
                        min(self.config["max_joint_acceleration_rad_s2"], torque / 0.25))
                    speed = self.config["max_joint_speed_rad_s"]
                    self.qd[i] = max(-speed, min(speed, self.qd[i] + acceleration * h))
                    self.q[i] = max(self.output.lower[i], min(self.output.upper[i], self.q[i] + self.qd[i] * h))
        return list(self.q), list(self.qd), 0.0

    def diagnostics(self):
        return {"enabled": True, "output_mode": "impedance", "dispatch_count": self.count,
            "reference": self.reference.snapshot(),
            "model": "MIT PD surrogate; independent model gravity, simple friction/delay"}
