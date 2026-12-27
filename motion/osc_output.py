"""Lightweight output selection; importing this module never loads dynamics."""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path


IMPEDANCE_GAIN_LIMITS = {"kp": 500, "kd": 5}


def validate_impedance_gains(kp, kd) -> dict[str, list[float]]:
    gains = {}
    for name, values in (("kp", kp), ("kd", kd)):
        if (not isinstance(values, (list, tuple)) or len(values) != 7
                or any(type(value) not in (int, float) for value in values)):
            raise ValueError(f"{name} must contain seven numeric gains")
        maximum = IMPEDANCE_GAIN_LIMITS[name]
        if any(not 0 <= value <= maximum for value in values):
            raise ValueError(f"{name} gains must be between 0 and {maximum}")
        gains[name] = [float(value) for value in values]
    return gains


def normalize_gravity_direction(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 3
            or any(type(component) not in (int, float) for component in value)):
        raise ValueError("base_gravity_direction must contain three numeric values")
    try:
        norm = math.hypot(*value)
    except OverflowError as exc:
        raise ValueError("base_gravity_direction must be nonzero and finite") from exc
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("base_gravity_direction must be nonzero and finite")
    return [component / norm for component in value]


class OutputSelection:
    def __init__(self, root: Path) -> None:
        self.path = root / "runtime" / "osc_output_mode.json"
        self.mode = "cpv"
        self.error = None
        if self.path.exists():
            try:
                self.mode = self.validate(json.loads(self.path.read_text(encoding="utf-8-sig"))["mode"])
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.error = f"output selection invalid; restored CPV: {exc}"

    @staticmethod
    def validate(mode: str) -> str:
        if mode not in {"cpv", "impedance"}:
            raise ValueError("mode must be cpv or impedance")
        return mode

    def save(self, mode: str) -> None:
        mode = self.validate(mode)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix="osc-output-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"schema_version": 1, "mode": mode}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.mode, self.error = mode, None
