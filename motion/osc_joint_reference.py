"""Shared sender-owned joint reference state and motion limits."""
from __future__ import annotations

import math
import threading


class JointReference:
    def __init__(self):
        self._lock = threading.Lock()
        self._state = None

    def snapshot(self):
        with self._lock:
            return None if self._state is None else self._copy(self._state)

    def commit(self, candidate):
        with self._lock:
            self._state = self._copy(candidate)

    @staticmethod
    def _copy(state):
        return {key: list(value) if isinstance(value, list) else value for key, value in state.items()}


def shape_joint_velocity(requested, prior, mask, *, dt, max_speed, max_acceleration, mode):
    speed, acceleration = float(max_speed), float(max_acceleration)
    if not math.isfinite(speed) or not math.isfinite(acceleration) or speed <= 0 or acceleration <= 0:
        raise ValueError(f"{mode} reference needs finite positive motion limits")
    if len(mask) != 7:
        raise ValueError(f"invalid {mode} reference safety mask")
    delta = acceleration * dt
    # The measured-state safety gate has priority over acceleration shaping.
    velocity = [want if gated else max(old - delta, min(old + delta, max(-speed, min(speed, want))))
                for old, want, gated in zip(prior, requested, mask)]
    if any(abs(value) > speed + 1e-9 for value in velocity):
        raise RuntimeError(f"{mode} gated reference exceeds speed limit")
    return velocity
