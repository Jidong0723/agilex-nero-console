"""Offline cross-check of MIT gravity compensation by COM virtual work."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from motion.osc_impedance_dynamics import GravityModel


def gravity_from_com_jacobians(pin, model, data, q):
    """Sum the resisting joint effort for each body's weight in world axes."""
    pin.computeJointJacobians(model, data, q)
    effort = np.zeros(model.nv)
    for joint in range(1, model.njoints):
        inertia = model.inertias[joint]
        if not inertia.mass:
            continue
        offset_world = data.oMi[joint].rotation @ inertia.lever
        jac = pin.getJointJacobian(model, data, joint, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        jac_com = jac[:3] + np.cross(jac[3:].T, offset_world).T
        effort -= jac_com.T @ (inertia.mass * model.gravity.linear)
    return effort


def verify(model: GravityModel, profile: str, q_samples=None, sample_count=64):
    model._load(profile)
    pin, robot = model._pin, model._model
    data = robot.createData()
    if q_samples is None:
        random = np.random.default_rng(20261228)
        q_samples = [model.mapping.to_sdk_q(q.tolist()) for q in
                     random.uniform(robot.lowerPositionLimit, robot.upperPositionLimit, (sample_count, robot.nq))]
    error = np.zeros(7)
    count = 0
    for q_sdk in q_samples:
        q = np.asarray(model.mapping.to_urdf_q(q_sdk))
        runtime = model.compute_gravity(q_sdk, tool_profile=profile)
        if not runtime["ok"]:
            raise RuntimeError(runtime["error"])
        independent = model.mapping.to_sdk_tau(gravity_from_com_jacobians(pin, robot, data, q).tolist())
        error = np.maximum(error, np.abs(np.asarray(independent) - runtime["tau_gravity_sdk_nm"]))
        count += 1
    maximum = float(error.max())
    return {"tool_profile": profile, "gravity_direction": model.gravity_direction, "samples": count,
            "max_error_per_joint_nm": error.tolist(), "max_error_nm": maximum,
            "pass": count > 0 and maximum <= 1e-6}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, help="Use the episode's pinned model, profile and measured joint poses")
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.episode:
        interface = args.episode / "raw" / "interface"
        osc = read_json(interface / "osc.json")
        config = read_json(interface / "osc_impedance.json")
        urdf = interface / "nero_description.urdf"
        with (args.episode / "raw" / "robot_states.jsonl").open(encoding="utf-8") as stream:
            poses = [json.loads(line)["joint_position_rad"] for line in stream if line.strip()]
        indices = np.linspace(0, len(poses) - 1, min(args.samples, len(poses)), dtype=int)
        q_samples = [poses[i] for i in indices]
        gravity = config["gravity_compensation"]
        cases = [(gravity.get("base_gravity_direction", [0, 0, -1]), gravity.get("tool_profile", "bare_flange"))]
    else:
        osc = read_json(ROOT / "config" / "osc.json")
        config = read_json(ROOT / "config" / "osc_impedance.json")
        urdf = ROOT / osc["solver"]["urdf"]
        q_samples = None
        cases = [(direction, profile) for direction in ([0, 0, -1], [-1, 0, 0])
                 for profile in ("bare_flange", config["gravity_compensation"].get("tool_profile", "bare_flange"))]
    results = [verify(GravityModel(urdf, osc.get("joint_conventions"), config.get("tool_profiles"),
                                   gravity_direction=direction), profile, q_samples, args.samples)
               for direction, profile in cases]
    print(json.dumps({"method": "sum(-J_com.T @ m*g), compared with computeGeneralizedGravity",
                      "tolerance_nm": 1e-6, "results": results}, indent=2))
    return 0 if all(row["pass"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
