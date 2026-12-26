"""NERO CPV maintenance values, in SDK units and register precision."""
import math

# CV uses a 0.001 rad/s register. Use the largest representable values
# at or below the rated 180°/s and 225°/s limits.
CV_MAX = tuple(math.floor(math.radians(degrees) * 1000) / 1000 for degrees in (180, 225))


def profile_value(value, *, step, caps=None):
    """Validate a broadcast scalar or a pair for J1–J3 and J4–J7."""
    grouped = isinstance(value, (list, tuple))
    pair = value if grouped else (value, value)
    if len(pair) != 2:
        raise ValueError("CPV 参数须为单个数值或按 J1–J3、J4–J7 分组的两个数值")
    result = []
    for index, item in enumerate(pair):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError("CPV 参数必须是有限数值")
        cap = caps[index] if caps is not None else math.inf
        if not step <= item <= cap:
            raise ValueError(f"CPV 第 {index + 1} 组参数必须在 [{step}, {cap}] 内")
        result.append(round(item / step) * step)
    return result if grouped else result[0]


def joint_values(value):
    first, second = value if isinstance(value, (list, tuple)) else (value, value)
    return [first] * 3 + [second] * 4
