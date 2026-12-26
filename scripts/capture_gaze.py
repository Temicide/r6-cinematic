"""Preserve real head leads while identifying unusable local tracker bases."""

import numpy as np

from capture_support import intervals
from capture_rig import proper


def angle(x):
    return np.degrees(np.arccos(np.clip((np.trace(x, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)))


def neck_basis(stage, chest):
    """Estimate gaze only across an orientation failure, keeping the raw track for inspection."""
    head = proper(stage.head)
    rel = chest.swapaxes(1, 2) @ head
    # A rotated rest bone can point in a different direction for the
    # entire recording. Rebase a consistent offset once, never each frame.
    if np.median(np.trace(rel, axis1=1, axis2=2)) < 0.25:
        neutral = proper(np.median(rel, axis=0, keepdims=True))[0]
        rel = rel @ neutral.T
        stage.adjustments.append(dict(part="head", start=1, end=len(rel), reason="head rest axis"))
    turn = angle(rel)
    speed = angle(rel[1:] @ rel[:-1].swapaxes(1, 2))
    for a, e in intervals(turn > 120):
        if not np.any(turn[a:e] > 145) and speed[max(0, a - 1) : e].max(initial=0) < 35:
            continue
        # A flipped tracker is often accurate again across the next
        # several poses, up to a constant frame error. Remove that bias
        # locally. Blend back to the measured poses at both boundaries.
        centered = rel[a:e].copy()
        med = np.median(centered, axis=0)
        base = centered[((centered - med) ** 2).sum((1, 2)).argmin()]
        local = centered @ base.T
        length = e - a
        u = np.arange(length)
        radius = max(3, round(stage.fps * 0.27))
        left = np.eye(3) if a == 0 else rel[a - 1]
        right = np.eye(3) if e == len(rel) else rel[e]
        lo = np.maximum(0.0, 1 - (u + 1) / (radius + 1)) if a else np.zeros(length)
        hi = np.maximum(0.0, 1 - (length - u) / (radius + 1)) if e < len(rel) else np.zeros(length)
        blend = lo[:, None, None] * left + hi[:, None, None] * right
        mix = np.maximum(0.0, 1 - lo - hi)[:, None, None]
        # Trust the chest instead when the damaged channel itself is erratic.
        limit = np.clip((83.0 - angle(local)) / 44.0, 0.0, 1.0)[:, None, None]
        rel[a:e] = proper(blend + mix * (limit * local + (1 - limit) * np.eye(3)))
        stage.adjustments.append(
            dict(part="head", start=a + 1, end=e, reason="reversed neck orientation")
        )
    return chest @ rel
