"""Protect a planted ankle through a temporary two-leg detection collapse."""

import numpy as np
from step_floor import measure
from capture_support import norm, intervals


def bracket(observed, plan):
    """Use a disposable guide for foot fitting. Leave the raw detections unchanged."""
    ticks = np.array(sorted(observed))
    if len(ticks) < 10 or np.max(np.diff(ticks)) > 1:
        return observed
    rows = [observed[f] for f in ticks]
    fps = plan["fps"]
    data = measure(rows, ticks, plan["aspect"], fps)
    if data is None:
        return observed
    _, q, seen, _ = data
    tip = q[:, 2:]
    separation = norm(tip[:, 0] - tip[:, 1])
    pad = max(2, round(0.095 * fps))
    result = dict(observed)
    for a, e in intervals(separation < 0.205):
        if e - a < max(3, round(0.09 * fps)) or e - a > 0.52 * fps:
            continue
        lo, hi = a - pad, e + pad - 1
        if lo < 0 or hi >= len(q) or min(separation[lo], separation[hi]) < 0.236:
            continue
        if not np.all(seen[lo : hi + 1, 2:]):
            continue
        start, stop = int(ticks[lo]), int(ticks[hi])
        if any(start < f < stop for f in plan.get("pins", ())):
            continue
        if any(low <= stop and high >= start for low, high in plan.get("holds", ())):
            continue
        if any(arc["from"] <= stop and arc["to"] >= start for arc in plan.get("flights", ())):
            continue
        # A real crossing or a travelling step doesn't return both feet
        # to the original locations. Require a nearly motionless partner.
        if np.max(norm(tip[hi] - tip[lo])) > 0.165:
            continue
        peak = norm(tip[a:e] - tip[lo]).max(0)
        j = int(np.argmax(peak))
        if (
            not 0.251 < peak[j] < 0.57
            or peak[1 - j] > 0.21
            or norm(tip[hi, j] - tip[lo, j]) > 0.104
        ):
            continue
        if np.ptp(tip[lo : hi + 1, j, 1]) > 0.245:
            continue
        name = ("right_ankle", "left_ankle")[j]
        if any(name in r.get("rechecked", {}) or r.get("corrected") for r in rows[lo : hi + 1]):
            continue
        first = np.asarray(rows[lo]["uv"][name])
        last = np.asarray(rows[hi]["uv"][name])
        for i in range(lo + 1, hi):
            t = (i - lo) / (hi - lo)
            d = rows[i]
            result[int(ticks[i])] = {**d, "uv": {**d["uv"], name: first + t * (last - first)}}
        plan.setdefault("bridged_feet", []).append((name, start + 1, stop - 1))
    return result


def overlaps(plan, side, start, stop):
    name = ("right_ankle", "left_ankle")[side]
    return any(
        mark == name and a <= stop and b >= start for mark, a, b in plan.get("bridged_feet", ())
    )


def brace_support(raw, level, seconds, bridge):
    """Reject a quiet projection of a travelling foot. Only brace a long, low stance."""
    spread = norm(raw - np.median(raw, axis=0))
    if seconds < 0.68 or spread.max() > 2.12:
        return False
    if np.median(level) > (0.55 if bridge else 0.48):
        return False
    return np.percentile(spread, 85) < (1.6 if bridge else 1.38)


def snaps(blocks, target, mid, fps):
    """Find conflicting depth changes across a supported-to-free transition.

    A turn can have fast feet. A single bad separation step makes opposing
    jumps in *both* legs, absent from the initial trajectory. Preserve a
    real crossing that has the corresponding movement in the input.
    """
    tips = np.stack([c - r[:, :, 2] for c, r in blocks[:2]], axis=1)
    base = target[:, :2] - mid[:, None, :]
    velocity = np.diff(tips - mid[:, None, :], axis=0)
    before = norm(np.diff(base, axis=0))
    after = norm(velocity)
    reverse = (velocity[:, 0] * velocity[:, 1]).sum(1) < 0
    pop = after > np.maximum(before + 0.29, max(0.42, 15 / fps))
    return np.flatnonzero(pop.all(1) & reverse)
