"""Explicit checks for screen-depth mistakes and per-block movement through time."""

import numpy as np


def angular_steps(r):
    q = r[1:] @ r[:-1].transpose(0, 2, 1)
    axis = np.column_stack(
        [q[:, 2, 1] - q[:, 1, 2], q[:, 0, 2] - q[:, 2, 0], q[:, 1, 0] - q[:, 0, 1]]
    )
    mag = np.linalg.norm(axis, axis=1)
    angle = np.degrees(np.arctan2(mag, np.trace(q, axis1=1, axis2=2) - 1))
    return angle, axis / np.maximum(mag, 1.0e-12)[:, None]


def pace(rule, m, divisions, check, record, number):
    """Intervals are inclusive. A displacement is reported at the later tick."""
    step = 1 / divisions
    origin = record["first"]
    if rule["to"] == rule["from"] or not {"travel", "turn", "min"} & set(rule):
        raise ValueError("Pace needs an interval and a motion bound")
    if ("min" in rule) != ("window" in rule):
        raise ValueError("Use min and window together")
    distance = np.linalg.norm(np.diff(m[:, :3, 3], axis=0), axis=1)
    angle = angular_steps(m[:, :3, :3])[0]
    for k, values, unit in [("travel", distance, "studs"), ("turn", angle, "degrees")]:
        if k in rule:
            limit = number(rule[k], k, low=0)
            if len(values):
                check(
                    k + "_rate", values * divisions, limit, unit + " per frame", True, origin + step
                )
    if "min" in rule:
        # Sum path length rather than end-to-end displacement. A natural apex
        # crosses zero vertical velocity, but the block is still travelling.
        w = rule["window"]
        if type(w) is not int or not 1 <= w <= rule["to"] - rule["from"]:
            raise ValueError("Choose a movement window in whole frames inside the interval")
        minimum = number(rule["min"], "minimum path", low=0)
        path = np.r_[0, np.cumsum(distance)]
        if len(path) <= w * divisions:
            record["deferred"] = ["minimum_path"]
        else:
            check(
                "minimum_path",
                path[w * divisions :] - path[: -w * divisions],
                minimum,
                f"studs in {w} frames",
                False,
                origin + w,
            )


def spin(rule, r, divisions, check, record, number):
    if rule["to"] == rule["from"]:
        raise ValueError("Spin needs at least two frames")
    axis = rule.get("axis")
    if not isinstance(axis, list) or len(axis) != 3:
        raise ValueError("Spin needs a world axis [x,y,z]")
    axis = np.array([number(v, "axis") for v in axis])
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1.0e-6:
        raise ValueError("Spin needs a finite, nonzero axis")
    axis /= length
    lower = number(rule.get("min", 0), "spin min", low=0)
    limit = number(rule.get("max", 179), "spin max", low=lower)
    tolerance = number(rule.get("tolerance", 0.001), "tolerance", low=0)
    if len(r) < 2:
        record["deferred"] = ["rotation"]
        return
    angle, direction = angular_steps(r)
    if angle.max() >= 179.99:
        raise ValueError("Ambiguous half-turn between samples. Use a denser recording.")
    signed = angle * (direction @ axis) * divisions
    at = record["first"] + 1 / divisions
    check("least_spin", signed, lower - tolerance, "degrees per frame", False, at)
    check("peak_spin", signed, limit + tolerance, "degrees per frame", True, at)
    record["accumulated_degrees"] = round(float(signed.sum() / divisions), 5)
    if "wobble" in rule:
        transverse = angle * np.linalg.norm(np.cross(direction, axis), axis=1) * divisions
        check(
            "off_axis",
            transverse,
            number(rule["wobble"], "wobble", low=0),
            "degrees per frame",
            True,
            at,
        )
