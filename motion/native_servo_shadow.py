"""Bounded Shadow adapter for the native servo. It owns no hardware transport."""
from __future__ import annotations

import importlib.util
import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_native(root: Path):
    path = root / "runtime" / "native_servo" / "_nero_native_servo.pyd"
    spec = importlib.util.spec_from_file_location("_nero_native_servo", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"build the native servo extension first: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ShadowCanOwner:
    """Exercise the consumer contract with an injected simulated sender."""

    def __init__(self, native, servo, limits, send_shadow):
        self.native, self.servo, self.limits = native, servo, limits
        self.send_shadow = send_shadow
        self.last_sequence = 0

    def consume(self, epoch: int):
        command = self.servo.take(epoch, self.last_sequence)
        if command is None:
            return None
        self.last_sequence = command.sequence
        now = self.native.now_ns()
        status = self.servo.status()
        allowed = (command.epoch == epoch and command.stamp_ns <= now <= command.expires_ns
                   and 0 <= now - command.feedback_stamp_ns <= self.limits.feedback_ttl_ns
                   and status.epoch == epoch
                   and status.state in {self.native.State.Tracking, self.native.State.Braking}
                   and all(math.isfinite(q) and lo <= q <= hi and
                           math.isfinite(v) and abs(v) <= vmax and
                           math.isfinite(tau) and abs(tau) <= tmax
                           for q, lo, hi, v, vmax, tau, tmax in zip(
                               command.q, self.limits.lower, self.limits.upper,
                               command.dq, self.limits.speed, command.tau, self.limits.torque)))
        success = False
        try:
            if allowed:
                success = bool(self.send_shadow(command))
        finally:
            self.servo.acknowledge(epoch, command.sequence, success)
        return command if success else None
