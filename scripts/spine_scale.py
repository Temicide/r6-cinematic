"""Protect the projected torso scale as a drawn actor recedes into a shot."""

import math
import numpy as np
from capture_support import norm


def fit(group, plan, ticks, basis, eyes, fov):
    if (
        not plan.get("actor_clock")
        or plan.get("tripod")
        or plan.get("plants")
        or plan.get("motion_reader")
        or len(plan.get("holds", ())) < 3
        or len(group) < 7
        or any(
            d.get("corrected")
            or d.get("method") != "2d"
            or d.get("lower_cropped")
            or d.get("hint") not in (None, "auto")
            or set(d) & {"fov", "camera", "follow", "stage_offset"}
            for d in group.values()
        )
    ):
        return
    from refine import spacing

    fixed = eyes.ndim == 1
    eye = np.broadcast_to(eyes, (len(ticks), 3)).copy()
    scale = np.array([plan["aspect"], -1.0])
    stalls = {f: a for a, b in plan["holds"] for f in range(a + 1, b + 1)}
    measured = np.array([[group[f]["uv"][key] for key in ("hip", "neck")] for f in ticks])
    if measured.min() < 0.015 or measured.max() > 0.985:
        return
    visible = (measured - 0.5) * scale
    target = visible.mean(1)
    size = norm(visible[:, 1] - visible[:, 0])
    if size.min() < 0.088:
        return
    shape = [group.get(stalls.get(f), group[f])["body"]["torso"] for f in ticks]
    block = np.array([[c - r[:, 2], c + r[:, 2]] for c, r in shape]) @ basis.T
    mid = block.mean(1)
    gain = 2 * math.tan(math.radians(fov * 0.5))

    def measure(cam):
        depth = (cam[:, None, 2:] - block[:, :, 2:]) * gain
        image = (block[:, :, :2] - cam[:, None, :2]) / depth
        return norm(image[:, 0] - image[:, 1]) / size, image.mean(1)

    original, center = measure(eye)
    if np.mean(original > 1.31) < 0.18 or max(original) > 2.25 or min(original) < 0.78:
        return
    adjusted = eye.copy()
    for _ in range(3):
        ratio, _ = measure(adjusted)
        shift = np.maximum(0.0, ratio / 1.285 - 1.0)
        adjusted += shift[:, None] * (adjusted - mid)
    if fixed:
        # Find a single distance and optical centre, even through a long hold.
        next_eye = eye.copy()
        next_eye[:, 2] = np.max(adjusted[:, 2])
        next_eye[:, :2] += np.median(adjusted[:, :2] - eye[:, :2], axis=0)
        factor = (next_eye[:, 2] - mid[:, 2]) * gain
        residual = measure(next_eye)[1] - target
        offset = np.median(residual * factor[:, None], axis=0)
        next_eye[:, :2] += np.clip(offset, -0.025 * min(factor), 0.025 * min(factor))
    else:
        # Extend the correction on either side of a drawing to suppress
        # a one-frame zoom when the shoulders cross or change pitch.
        times = np.asarray(ticks, float)
        need = adjusted[:, 2] - eye[:, 2]
        smooth = need.copy()
        for i in np.flatnonzero(need):
            dt = abs(times - times[i]) / plan["fps"]
            smooth = np.maximum(smooth, need[i] * np.exp(-np.square(dt / 0.23)))
        repair = spacing(times, smooth, np.ones(len(times)), 5.0 * (plan["fps"] / 24.0) ** 4)
        next_eye = eye + (eye - mid) * np.maximum(need, repair)[:, None] / (eye[:, 2:] - mid[:, 2:])
    after, centers = measure(next_eye)
    if (
        min(after) < 0.765
        or max(after) > 1.32
        or max(norm(centers - target)) > max(0.077, max(norm(center - target)) + 0.003)
        or np.max((next_eye[:, 2] - mid[:, 2]) / (eye[:, 2] - mid[:, 2])) > 1.57
    ):
        return
    eyes[:] = next_eye[0] if fixed else next_eye
    plan["fit_scale"] = True
