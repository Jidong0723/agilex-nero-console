"""CAN-owner primitives shared by CPV and MIT output."""
from __future__ import annotations

import math
import time


def send_joint_batch(send_joint, *, guard=None):
    sent_ns = []
    for joint in range(1, 8):
        if guard is not None and not guard():
            error = PermissionError("joint batch authority revoked")
            error.partial_batch = bool(sent_ns)
            raise error
        send_joint(joint)
        sent_ns.append(time.monotonic_ns())
    return sent_ns


def send_cpv_positions(robot, positions, *, before_joint=None):
    move = getattr(robot, "move_cpv_pos", None)
    if not callable(move):
        raise RuntimeError("NERO SDK does not expose move_cpv_pos")

    def send(joint):
        position = positions[joint - 1]
        if before_joint is not None:
            before_joint(joint, position)
        move(joint_index=joint, pos=position)

    return send_joint_batch(send)


def wait_for_arm_mode_revision(read_status, baseline, expected, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sample = read_status()
        if (int(sample.get("revision") or 0) > baseline
                and sample.get("ctrl_mode") == 0x01 and sample.get("mode_feedback") == expected):
            return sample
        time.sleep(0.005)
    return None


def wait_for_joint_velocity_settled(read_velocities, *, timeout, threshold, required_samples, poll_interval):
    deadline = time.monotonic() + timeout
    stable_samples = 0
    while time.monotonic() < deadline:
        velocities = read_velocities()
        settled = len(velocities) == 7 and all(
            isinstance(value, (int, float)) and math.isfinite(value) and abs(value) <= threshold
            for value in velocities)
        stable_samples = stable_samples + 1 if settled else 0
        if settled and stable_samples >= required_samples:
            return True
        time.sleep(poll_interval)
    return False
