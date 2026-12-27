"""Fit an upright scale and a changing distance to a stationary camera."""

import numpy as np
from capture_support import smooth, norm


def estimate(ticks, fps, source, low, face, new, z, mid, minimum=0.0):
    n = len(ticks)
    valid = np.isfinite(low + face)
    foot = np.interp(ticks, ticks[valid], low[valid]) - 0.5
    stature = foot + 0.5 - np.interp(ticks, ticks[valid], face[valid])
    pelvis = foot + 0.5 - source[:, 1]
    # Most performers are taller at the hips than the six-block character.
    # Set the lens from the upper part of their stance, avoiding the reach
    # of a single airborne hand or a deeply compressed silhouette.
    b = np.percentile(pelvis, 88)
    scale = np.clip(3.13 / max(0.1, b), 0.815 * new, new)
    change = np.zeros(n)
    portion = max(4, round(0.17 * n))
    start, end = slice(0, portion), slice(n - portion, n)
    diff = np.median(foot[end]) - np.median(foot[start])
    shift = np.percentile(stature[end], 77) - np.percentile(stature[start], 77)
    if (
        n >= fps * 1.7
        and abs(diff) > 0.089
        and abs(shift) > 0.14
        and diff * shift > 0
        and np.min(foot[[0, -1]]) > 0.09
    ):
        # Diffuse only a persistent change in apparent ground height.
        # Leave room for a jump or a running stride above it.
        span = smooth(foot, 0.41, fps)
        center = np.median(span)
        ratio = (np.maximum(center, 0.075) / np.maximum(span, 0.075)) ** 0.72
        ratio = np.clip(ratio, 0.69, 1.51)
        upright = pelvis * ratio
        scale = np.clip(3.13 / max(0.1, np.percentile(upright, 86)), 0.78 * new, new * 1.18)
        change = scale * (ratio - 1.0)
    # Preserve the shot's lower scale bound. One block is two studs high
    # even when a human neck-to-hip segment is much shorter than their legs.
    if not change.any():
        scale = max(scale, minimum)
    size = scale + change
    ground = np.median(size * foot) + 0.105
    preferred = mid[:, 2] + size * (source[:, 1] - 0.5)
    upper = np.percentile(preferred, 6)
    ideal = max(ground - 0.33, min(ground, upper + 0.285))
    revised = ideal if change.any() else min(z + 0.12, max(z - 0.53, ideal))
    if not change.any():
        e = mid[:, 2] + new * (source[:, 1] - 0.5) - z
        if new >= minimum and np.percentile(np.abs(e), 98) < 0.064 * new:
            scale = new
            size = scale + change
            revised = z
    # A planted ankle is typically a little above the contact plane.
    # Re-centre the stance. Preserve the scale and measured travel.
    ground = np.median(size * foot) + 0.145
    revised += np.clip(ground - revised, 0.0, 0.085 if change.any() else 0.155)
    return scale, revised, change


def compress(mid, crown, blocks, observed, plan, folds=()):
    fps = plan["fps"]
    flights = plan.get("flights", [])
    if flights and "deep_offset" not in plan:
        return
    ticks = np.array(sorted(observed)) - 1
    rows = [observed[i + 1] for i in ticks]
    eye = rows[0]["projection"]
    view = eye[:3] - eye[3:6]
    view = view / norm(view)
    if abs(view[2]) > 0.018:
        return
    h = (eye[:3] - mid) @ view * (2 * np.tan(0.5 * np.radians(eye[6])))
    y = np.array([0.5 - 0.5 * (r["uv"]["neck"][1] + r["uv"]["hip"][1]) for r in rows])
    desired = eye[2] + h * np.interp(np.arange(len(mid)), ticks, y)
    error = smooth(desired - mid[:, 2], 0.044, fps)
    lower = np.maximum(-0.79, np.minimum(0.0, error + 0.135))
    upper = np.clip(error - 0.20, 0.0, 0.195)
    shift = lower + upper
    floor = 2.015
    if folds:
        from low_stance import strength

        floor -= 0.365 * strength(len(mid), fps, folds)
    shift = np.where(shift < 0, np.maximum(shift, np.minimum(0.0, floor - mid[:, 2])), shift)
    if flights:
        # A take-off already has an arc. Wait for a sustained crouch after
        # a landing, then follow the grounded compression and recovery.
        idx = np.arange(len(mid))
        weight = np.zeros(len(mid))
        for j, event in enumerate(flights):
            stop = flights[j + 1]["from"] - 1 if j + 1 < len(flights) else len(mid)
            start = event["to"]
            locked = (idx >= start) & (idx < stop)
            if (locked & (error < -0.064 * h)).sum() < 0.12 * fps:
                continue
            limit = np.minimum(idx - start, stop - idx if stop < len(mid) else np.inf)
            p = np.clip(limit / max(1, fps * 0.12), 0.0, 1.0)
            weight += p * p * (3.0 - 2.0 * p)
        shift = weight * np.minimum(
            0.0, np.maximum.reduce([error + 0.21, 1.92 - mid[:, 2], np.full(len(mid), -0.99)])
        )
    mid[:, 2] += shift
    crown[:, 2] += shift
    for c, r in blocks[2:]:
        c[:, 2] += 0.67 * shift
