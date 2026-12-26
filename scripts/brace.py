"""Estimate a long loaded foot while the other leg steps away and returns."""

import math
import numpy as np

from grounding import LEGS
from refine import axes, spacing
from retarget import bar
from sole_roll import pitch


def quiet(values, min_ticks):
    """Find substantial rests between the fast changes of stance width."""
    stable = np.abs(np.diff(values)) <= 0.185
    jumps = np.flatnonzero(~stable)
    spans = []
    for a, b in zip([0, *(jumps + 1)], [*jumps, len(values) - 1]):
        if b - a + 1 < min_ticks:
            continue
        centre = float(np.median(values[a : b + 1]))
        while a < b and abs(values[a] - centre) > 0.17:
            a += 1
        while b > a and abs(values[b] - centre) > 0.17:
            b -= 1
        points = values[a : b + 1]
        if b - a + 1 < min_ticks or max(abs(points - centre)) > 0.215 or np.ptp(points) > 0.36:
            continue
        spans.append((int(a), int(b), float(np.median(points))))
    return spans


def anchor(observed, samples, ticks, cuts, plan):
    """A pose with one long floor print has a moving hip but a quiet heel.

    Check for a static ankle separately inside every shot. Across a cut,
    compare the positions relative to the hip, never the raw screen pixels.
    """
    from walk_fit import readings

    if ticks != list(range(1, plan["frames"] + 1)) or len(ticks) < 12:
        return None
    if any(observed[f]["method"] != "r6" or abs(samples[f]["lean"]) > 48 for f in ticks):
        return None
    d, _ = readings(observed, samples, ticks)
    if not np.isfinite(d).all() or abs(d).max() > 1.90:
        return None
    aspect = plan["input_aspect"]
    possible = {0, 1}
    for a, b in zip(cuts, [*cuts[1:], plan["frames"] + 1]):
        group = [observed[f] for f in range(a, b)]
        view = axes(group)
        if abs(view[0, 1]) < 0.64 or abs(view[2, 2]) > 0.43:
            return None
        scale = 2 / np.median([bar(q, aspect) for q in group])
        for j, leg in enumerate(LEGS):
            name = leg.replace("_leg", "_ankle")
            seen = [q for q in group if name in q["uv"]]
            if len(seen) < 0.77 * len(group):
                possible.discard(j)
                continue
            path = np.array([q["uv"][name] for q in seen]) * [aspect, -1] * scale
            if np.ptp(path @ view[:2, 1]) > 0.38 or np.ptp(path @ view[:2, 2]) > 0.88:
                possible.discard(j)
    if len(possible) != 1:
        return None
    j = possible.pop()
    reach = d[j]
    if np.ptp(reach) < 0.62 or np.max(abs(np.diff(reach))) > 0.46:
        return None
    # Recover the position of the advancing foot relative to the rear
    # print. A kick lacks a second supporting interval and is rejected.
    width = d[1 - j] - reach
    spans = quiet(width, max(3, round(0.14 * plan["fps"])))
    if len(spans) < 3 or spans[0][0] != 0 or spans[-1][1] != len(ticks) - 1:
        return None
    if abs(spans[0][2] - spans[-1][2]) > 0.27 or np.ptp([q[2] for q in spans]) < 0.62:
        return None
    if any(
        a - prev < 2 or a - prev > max(4, 0.55 * plan["fps"])
        for (_, prev, _), (a, _, _) in zip(spans, spans[1:])
    ):
        return None
    # The hips must follow the stepping foot. A leg extension away from
    # a stationary body cannot drag the body or its planted leg.
    correlation = np.corrcoef(width, -reach)[0, 1]
    if not np.isfinite(correlation) or correlation < 0.65:
        return None
    return j, reach, spans


def release(spans, travel, width, fps):
    """Use the transfer of weight to release the original quiet stance.

    The trailing edge of a takeoff can still be vertically close to the
    old print. Look for acceleration into the step and use the arrival
    position to close the return. Keep at least three samples per rest.
    """
    result = []
    radius = max(2, round(fps * 0.15))
    for i, (a, b, at) in enumerate(spans):
        if i == 0:
            hi = min(b + radius, spans[1][0])
            sign = np.sign(spans[1][2] - at)
            change = np.diff(travel) * sign
            speed = max(change[max(0, b - radius) : hi], default=0.0)
            start = max(a + 2, b - radius)
            while b > start and change[b - 1] > max(0.02, speed * 0.125):
                b -= 1
        elif i == len(spans) - 1:
            target = np.median(travel[a : b + 1])
            edge = min(a + radius, b - 2)
            while a < edge and abs(travel[a] - target) > 0.10:
                a += 1
        elif (
            b - a >= 3
            and abs(width[b] - width[b - 1]) > 0.125
            and abs(travel[b] - travel[b - 1]) > 0.08
        ):
            b -= 1
        result.append((a, b, at))
    return result


def solve(observed, samples, cuts, plan, pins, classic):
    from walk_fit import relocate

    ticks = sorted(observed)
    result = anchor(observed, samples, ticks, cuts, plan)
    if result is None:
        return []
    j, reach, spans = result
    base = float(np.median(reach[: min(5, spans[0][1] + 1)]))
    travel = spacing(
        np.array(ticks),
        base - reach,
        np.ones(len(ticks)),
        0.50 * np.clip((plan["fps"] / 24) ** 4, 0.15, 64),
    )
    from walk_fit import readings

    d, _ = readings(observed, samples, ticks)
    spans = release(spans, travel, d[1 - j] - reach, plan["fps"])
    loaded = [(j, 0, len(ticks) - 1, base)] + [(1 - j, a, b, base + width) for a, b, width in spans]
    # Reject an implausible transfer before touching either the editable
    # keys or the load windows. An overreach must never abort a block pass.
    for _, a, b, y in loaded:
        if np.max(abs(travel[a : b + 1] - y)) >= 1.95:
            return []
    key = "move" if classic else "travel"
    for side, a, b, y in loaded:
        pins.update([ticks[a], ticks[b]])
        plan["plants"].append(
            {
                "part": LEGS[side],
                "from": ticks[a],
                "to": ticks[b],
                "at": [0.54 if side == 0 else -0.54, round(y, 5)],
                "yaw": 0.0,
                "roll": True,
                "blend": 1,
            }
        )
    for i, f in enumerate(ticks):
        row = samples[f]
        hip = min(row["hip"], 1.94)
        for _, a, b, y in loaded:
            if a <= i <= b:
                theta = math.radians(pitch(y - travel[i]))
                hip = min(hip, 2 * math.cos(theta) + 0.5 * abs(math.sin(theta)) - 0.055)
        relocate(observed[f], row, key, np.array([0.0, travel[i], 0.0]), hip)
        if classic:
            row.pop("up", None)
    leg = LEGS[1 - j]
    for (_, a, _), (b, _, _) in zip(spans, spans[1:]):
        # Keep the forward block free during the transfer and let it
        # settle into the next support rather than dragging its heel.
        for i in range(a + 1, b):
            row = samples[ticks[i]]
            lift = 0.14 * math.sin(math.pi * (i - a) / (b - a))
            if classic:
                from seating import classic_pose, sole

                bottom = sole(classic_pose(row, {})[leg])
                row.setdefault(leg + "_shift", np.zeros(3))[2] += max(0.0, lift - bottom)
            else:
                row[leg.split("_")[0] + "_clearance"] = lift
    if classic:
        for row in samples.values():
            row.setdefault(leg + "_shift", np.zeros(3))
    return [
        f"Estimated a continuous {LEGS[j]} print with {len(spans) - 1} foot transfers. Check the load and release on both sides of each cut."
    ]
