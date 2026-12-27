"""Recover a deep two-foot crouch without a sideways split in projection."""

import numpy as np
from capture_rig import frame, unit, smooth, norm


def load(mid, chest, crown, head, blocks, observed, plan):
    fps = plan["fps"]
    # Only bend during the supported recovery, never during the jump.
    if "deep_offset" not in plan:
        return
    valid = np.zeros(len(mid), bool)
    for j, event in enumerate(plan["flights"]):
        stop = plan["flights"][j + 1]["from"] - 1 if j + 1 < len(plan["flights"]) else len(mid)
        valid[event["to"] : stop] = True
    raw = np.clip((2.96 - mid[:, 2]) / 1.05, 0, 1) * valid
    if (raw > 0.68).sum() < 0.12 * fps:
        return
    front = chest[:, :, 1].copy()
    front[:, 2] = 0.0
    if np.any(norm(front) < 0.68):
        return
    front = unit(front)
    side = np.cross(front, [0, 0, 1])
    depth = smooth(raw, 0.045, fps) * valid
    blend = np.clip(depth * 3, 0, 1)
    bend = depth * 0.59
    if "fold_scale" in plan:
        bend = from_spine(observed, plan, bend, valid)
    lean = chest[:, :, 2] * np.cos(bend[:, None]) + front * np.sin(bend[:, None])
    right = chest[:, :, 0] * (1 - 0.48 * depth[:, None]) + side * (0.48 * depth[:, None])
    # Share lateral lean between chest deflection and turning into the reach.
    turn = np.clip(np.sum(chest[:, :, 2] * side, axis=1) * 1.41, -0.78, 0.78) * depth
    across = side * np.cos(turn[:, None]) - front * np.sin(turn[:, None])
    right = right * (1 - depth[:, None]) + across * depth[:, None]
    drift = -front * (0.52 * depth)[:, None]
    mid += drift
    original = chest.copy()
    chest[valid] = frame(right[valid], lean[valid])
    crown[valid] = (mid + chest[:, :, 2] + 0.5 * head[:, :, 2])[valid]
    for j, (c, r) in enumerate(blocks):
        if j > 1:
            c += drift + 0.59 * (chest[:, :, 2] - original[:, :, 2])
            # A hidden wrist should continue down with a clearly visible
            # falling elbow. Leave the raw observations unaltered.
            side_key = ("right", "left")[j - 2]
            trailing = np.zeros(len(mid))
            for f, d in observed.items():
                mark = d["uv"]
                if side_key + "_wrist" in mark:
                    continue
                a = mark.get(side_key + "_shoulder")
                b = mark.get(side_key + "_elbow")
                if a is None or b is None:
                    continue
                down = b[1] - a[1]
                if down > 0.26 * norm((mark["hip"] - mark["neck"]) * [plan["aspect"], 1]):
                    trailing[f - 1] = 1
            hidden = (depth**0.56 * smooth(trailing, 0.075, fps))[:, None]
            seat = c + r[:, :, 2]
            pivot = (
                mid
                + chest[:, :, 0] * (1.18 if j == 2 else -1.18)
                + chest[:, :, 2] * 0.69
                + front * 0.41
            )
            seat += (pivot - seat) * hidden
            desired = unit(-0.59 * front + np.array([0, 0, 1]) * 0.82)
            up = r[:, :, 2] + (desired - r[:, :, 2]) * hidden
            try:
                r[valid] = frame(r[valid, :, 0], up[valid])
            except ValueError:
                continue
            c[valid] = seat[valid] - r[valid, :, 2]
            continue
        # Bend the two legs in depth about the toe. Keep the measured
        # prints for the support solve instead of splaying both blocks.
        tip = c - r[:, :, 2]
        angle = 0.81 * depth**0.72
        angle += (-1 if j else 1) * 0.07 * turn
        axis = unit(front + side * 0.165 * turn[:, None])
        up = np.cos(angle[:, None]) * np.array([0.0, 0.0, 1.0]) - axis * np.sin(angle[:, None])
        try:
            r[valid] = frame(
                (1 - blend[valid, None]) * r[valid, :, 0] + blend[valid, None] * side[valid],
                (1 - blend[valid, None]) * r[valid, :, 2] + blend[valid, None] * up[valid],
            )
        except ValueError:
            continue
        c[valid] = tip[valid] + r[valid, :, 2]


def from_spine(observed, plan, bend, valid):
    """Shortening across a sustained fold suggests leaning in depth."""
    idx = np.asarray(sorted(observed)) - 1
    aspect = plan["aspect"]
    fps = plan["fps"]
    uv = [observed[i + 1]["uv"] for i in idx]
    span = norm(np.stack([d["hip"] - d["neck"] for d in uv]) * [aspect, 1.0])
    target = np.interp(np.arange(len(bend)), idx, span) * plan["fold_scale"]
    compact = np.clip(0.575 * target, 0.0, 1.0)
    lean = smooth(np.arccos(compact), 0.049, fps)
    # Do not pitch the torso at the landing or in flight.
    weight = np.zeros(len(bend))
    for j, event in enumerate(plan["flights"]):
        start = event["to"] - 1
        end = plan["flights"][j + 1]["from"] - 1 if j + 1 < len(plan["flights"]) else len(bend)
        t = np.arange(start, end)
        ramp = np.clip((t - start) / (0.14 * fps), 0.0, 1.0)
        if end < len(bend):
            ramp = np.minimum(ramp, np.clip((end - t) / (0.14 * fps), 0.0, 1.0))
        weight[t] = ramp * ramp * (3.0 - 2.0 * ramp)
    # Restrict the correction to the supported compression. The
    # reference's upright shoulders still own the end of the recovery.
    transfer = smooth(np.clip(bend / 0.067, 0.0, 1.0), 0.027, fps)
    return np.maximum(
        bend,
        np.minimum(
            0.81, lean * weight * transfer * valid * np.clip((1.79 - target) / 0.28, 0.0, 1.0)
        ),
    )
