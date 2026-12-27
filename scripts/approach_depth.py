"""Estimate a smooth change in range during a crossing and a short hop."""

import numpy as np
from capture_support import smooth


def approach(ticks, fps, source, low, face, scale, gain):
    """Fit only sustained changes of size AND ground height on a locked lens.

    A fixed crop with both cues drifting the same way is consistent with
    travel in depth. A pan, jump in place or a bow alone is insufficient.
    """
    n = len(ticks)
    good = np.isfinite(low + face)
    if n < max(12, 2.2 * fps) or np.mean(good) < 0.90 or np.max(np.diff(ticks)) > 3:
        return
    feet = np.interp(ticks, ticks[good], low[good])
    stature = feet - np.interp(ticks, ticks[good], face[good])
    first = n // 4
    shift = np.median(feet[-first:]) - np.median(feet[:first])
    growth = np.percentile(stature[-first:], 76) - np.percentile(stature[:first], 76)
    if (
        abs(shift) < 0.09
        or abs(growth) < 0.10
        or shift * growth <= 0
        or min(np.median(stature[:first]), np.median(stature[-first:])) < 0.30
    ):
        return
    radius = round(0.40 * fps)
    profile = np.array(
        [np.percentile(stature[max(0, i - radius) : i + radius + 1], 79) for i in range(n)]
    )
    level = smooth(profile, 0.24, fps)
    base = 0.5 * (np.median(level[:first]) + np.median(level[-first:]))
    ratio = np.clip((base / np.maximum(0.22, level)) ** 0.86, 0.84, 1.16)
    desired = scale * ratio
    if np.ptp(desired) < 0.06 * scale:
        return
    pitch, height = elevation(source, low, desired, gain)
    return float(desired[0]), desired - desired[0], pitch, height


def swing(mid, chest, crown, blocks, hold, observed, plan):
    """Share a visible knee lift between depth of swing and a weight shift."""
    from refine import axes
    from capture_support import norm
    from path_bridge import ramp

    _, _, axis = axes([observed[k] for k in sorted(observed)])
    fps = plan["fps"]
    lift = np.zeros(len(mid))
    for j, (p, r) in enumerate(blocks[:2]):
        upper = mid - chest[:, :, 2] + (0.5 - j) * chest[:, :, 0]
        tip = p - r[:, :, 2]
        gap = upper - tip
        length = norm(gap)
        residual = gap - 2 * r[:, :, 2]
        # A high lifted shoe must follow the rotation about the hip even
        # in an end-on view. Move parallel to the optical axis.
        hidden = np.clip(residual @ axis, -1.65, 1.65)
        w = np.clip((1.99 - length) / 0.50, 0.0, 1.0) * np.clip((tip[:, 2] - 0.25) / 0.43, 0.0, 1.0)
        allowance = 1.0 - hold[:, j]
        ramp(allowance, max(2, round(0.125 * fps)))
        dist = smooth(w * hidden, 0.055, fps) * allowance
        p += axis * dist[:, None]
        # A leg compressed on the ground needs a higher supporting hip.
        lift = np.maximum(
            lift,
            np.clip((1.86 - length) * 0.92, 0.0, 0.255)
            * np.clip((0.55 - tip[:, 2]) / 0.27, 0.0, 1.0),
        )
    height = smooth(lift, 0.067, fps)
    for c in (mid, crown, blocks[2][0], blocks[3][0]):
        c[:, 2] += height


def elevation(source, low, scale, gain):
    # For a ground point, vertical displacement from the optical
    # centre times the local scale varies linearly with that scale.
    # Estimate the slope from the ends, keeping one pitch for the shot.
    valid = np.isfinite(low)
    x = scale[valid]
    y = (low[valid] - 0.5) * x
    near = x <= np.percentile(x, 31)
    far = x >= np.percentile(x, 69)
    slope = (np.median(y[near]) - np.median(y[far])) / max(
        0.5, np.median(x[far]) - np.median(x[near])
    )
    pitch = np.arctan(gain * np.clip(slope, 0, 0.284))

    def level(start):
        return (np.sin(pitch) / gain + np.cos(pitch) * (start - 0.5)) * x

    target = 3.0 + level(source[valid, 1])
    floor = 0.14 + level(low[valid])
    height = 0.65 * np.percentile(target, 53) + 0.35 * np.percentile(floor, 52)
    return pitch, height


def roll(a, b, pts, seen, rate):
    """End a one-foot roll when the last stable ankle starts travelling."""
    feet = pts[:, 2:]
    if (b - a) / rate <= 0.18 or a < 3:
        return a, b
    j = np.argmax(feet[a, :, 1])
    if feet[a, j, 1] - feet[a, 1 - j, 1] < 0.37 or not seen[a - 2 : b, 2 + j].all():
        return a, b
    speed = np.linalg.norm(np.diff(feet[:, j], axis=0), axis=1) * (rate / 24)
    if np.max(speed[a - 2 : a]) > 0.065:
        return a, b
    first = a
    while (
        first < min((a + b) // 2, b - round(0.145 * rate))
        and speed[first] < 0.086
        and feet[first, j, 1] - feet[first, 1 - j, 1] > 0.27
    ):
        first += 1
    if first > a and feet[a, j, 1] - feet[a:b, j, 1].min() > 0.165:
        return first, b
    return a, b


def lift_limit(points, size, scale):
    """Bound a short step by heel travel relative to the sloping floor."""
    t = np.linspace(0.0, 1.0, len(points))
    low = np.max(points[:, 2:, 1], axis=1)
    floor = (1.0 - t) * low[0] + t * low[-1]
    rise = np.maximum(0.0, floor - low)
    gravity = 4 * t * (1.0 - t)
    return float(max(0.18, 0.81 * size * scale * (gravity @ rise) / max(1.0e-9, gravity @ gravity)))
