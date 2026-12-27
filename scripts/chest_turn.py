"""Recover a forward bend when the hip-to-neck line shortens in a front view."""

import numpy as np
from capture_support import norm, unit, smooth
from capture_rig import frame
from refine import axes


def bend(mid, chest, crown, head, blocks, observed, plan):
    n = len(mid)
    ticks = np.array(sorted(observed)) - 1
    rows = [observed[t + 1] for t in ticks]
    right, up, back = axes(rows)
    optic = back.copy()
    if plan.get("advancing"):
        back = unit(back * [1, 1, 0])
    if abs(back[2]) > 0.035 or abs(right[0]) < 0.96:
        return
    if any(abs(d["angle"][0] - rows[0]["angle"][0]) > 0.5 for d in rows):
        return
    order = np.arange(n)
    aspect = plan["aspect"]
    fps = plan["fps"]
    cam = rows[0]["projection"]

    def read(name):
        v = np.array([d["uv"].get(name, [np.nan, np.nan]) for d in rows])
        good = np.isfinite(v[:, 0])
        if good.sum() < 0.65 * len(rows):
            return
        return np.stack([np.interp(order, ticks[good], col[good]) for col in v.T], 1) * [
            aspect,
            1.0,
        ]

    hip = read("hip")
    neck = read("neck")
    if hip is None or neck is None:
        return
    length = norm(neck - hip)
    shoulders = read("left_shoulder"), read("right_shoulder")
    a, b = read("left_ankle"), read("right_ankle")
    face = read("head")
    if any(q is None for q in (*shoulders, a, b, face)):
        return
    span = norm(shoulders[0] - shoulders[1])
    height = np.maximum(a[:, 1], b[:, 1]) - face[:, 1]
    full = np.percentile(height, 90)
    extent = np.percentile(length, 94)
    if (
        extent < 0.08
        or np.percentile((hip - neck)[:, 1], 12) < 0.43 * extent
        or full < 0.26
        or np.ptp(np.percentile(length, [8, 92])) < 0.13 * extent
    ):
        return
    if np.mean((span > length * 0.83) & (length < 0.89 * extent)) < 0.09:
        return
    # A forward bend shortens a visible spine while the shoulders keep their width.
    neutral = np.clip(full * 0.36, extent, extent * 1.12)
    relative = smooth(length / neutral, 0.052, fps)
    if plan.get("advancing"):
        gain = 2 * np.tan(np.radians(cam[6] / 2))
        projection = (cam[:3] - mid) @ optic * gain
        relative = smooth(length * projection / 1.82, 0.051, fps)
    shorten = np.clip(np.arccos(np.clip(relative, 0.0, 1.0)), 0.0, np.radians(53))
    weight = smooth(np.clip((span / neutral - 0.34) / 0.28, 0.0, 1.0), 0.07, fps)
    amount = 0.91 * shorten * weight * np.sign(back[1])
    if plan.get("advancing"):
        amount = np.sign(amount) * np.clip(abs(amount) - 0.38 * optic[2], 0, 0.78)
    vertical = unit(chest[:, :, 2] - (chest[:, :, 2] @ back)[:, None] * back)
    rot = frame(chest[:, :, 0], vertical * np.cos(amount[:, None]) + back * np.sin(amount[:, None]))
    # Keep the pelvis close to the supports. A leaning chest moves toward
    # the camera as the hip moves back and drops.
    drift = rot[:, :, 2] - chest[:, :, 2]
    move = 0.20 * drift
    scale = 2 * np.tan(np.radians(cam[6] / 2)) * ((cam[:3] - mid - move) @ back)
    level = cam[2] + (0.5 - (hip[:, 1] + neck[:, 1]) * 0.5) * scale
    if plan.get("advancing"):
        projection = (cam[:3] - mid - move) @ optic * gain
        level = (
            cam[2]
            + (
                np.sqrt(1 - optic[2] ** 2) * (0.5 - (hip[:, 1] + neck[:, 1]) * 0.5)
                - optic[2] / gain
            )
            * projection
        )
    move[:, 2] = np.clip(smooth(level - mid[:, 2], 0.035, fps) - 0.04, -0.25, 0.19)
    mid += move
    chest[:] = rot
    # Tip the gaze up during a bow. Both rig readers recover the head
    # centre from the two up axes. An extra offset would disappear on play.
    look = np.clip(np.abs(amount) - 0.16, 0.0, 0.68)
    facing = (face[:, 0] - neck[:, 0]) / neutral
    turning = -np.clip(facing * 2.8, -0.66, 0.66)
    gaze = chest[:, :, 0] * np.cos(turning[:, None]) + back * np.sin(turning[:, None])
    head[:] = frame(gaze, unit(head[:, :, 2] + look[:, None] * [0, 0, 0.49]))
    crown[:] = mid + chest[:, :, 2] + 0.5 * head[:, :, 2]
    for j, (c, r) in enumerate(blocks):
        if j >= 2:
            c += 0.85 * move + 0.36 * drift
