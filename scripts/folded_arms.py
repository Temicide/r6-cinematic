"""Keep a close pair of hands on the chest side through a turn."""

import numpy as np
from capture_support import unit, norm, smooth, intervals
from capture_rig import frame, dot
from refine import axes
from turning_arms import signals


def read_hold(obs, plan):
    fps = plan["fps"]
    n = plan["frames"]
    scale = [plan["aspect"], 1]
    ticks = sorted(obs)
    out = np.full((n, 6), np.nan)
    for f in ticks:
        row = obs[f]
        uv = row["uv"]
        if not all(k in uv for k in ("neck", "hip")):
            continue
        mid = (uv["neck"] + uv["hip"]) * scale / 2
        height = norm((uv["neck"] - uv["hip"]) * scale)
        if height < 0.05:
            continue
        for s, j in enumerate(("right", "left")):
            key = j + "_wrist"
            if key not in uv or key in row.get("discounted", {}):
                continue
            p = (uv[key] * scale - mid) / height
            out[f - 1, 2 * s : 2 * s + 2] = p
            elbow = j + "_elbow"
            if elbow in uv:
                out[f - 1, 4 + s] = (uv[elbow][1] - mid[1]) / height
    # A brief gathering of the hands before a throw is not a carry.
    close = (
        (norm(out[:, :2] - out[:, 2:4]) < 0.70)
        & (np.max(np.abs(out[:, :4:2]), 1) < 0.52)
        & (np.max(np.abs(out[:, 1:4:2]), 1) < 0.27)
        & (np.max(np.abs(out[:, 4:]), 1) < 0.26)
    )
    both = np.isfinite(out[:, 0]) & np.isfinite(out[:, 2])
    if close.mean() < 0.61 or both.mean() < 0.73:
        return
    away = both & ((norm(out[:, :2] - out[:, 2:4]) > 1.0) | (np.max(abs(out[:, :4]), 1) > 0.70))
    if any(b - a >= max(2, round(0.07 * fps)) for a, b in intervals(away)):
        return
    return out


def pair(mid, chest, crown, head, observed, plan, a):
    # The shoulders are observed from the local line of sight. At the
    # edges of a wide shot, include part of that change of viewpoint.
    eye = np.asarray(observed[min(observed)]["projection"][:3])
    rest = chest.copy()
    ray = unit((eye - mid) * [1.0, 1.0, 0.0])
    base = axes(list(observed.values()))[2]
    old = np.arctan2(base[1], base[0])
    pan = np.unwrap(np.arctan2(ray[:, 1], ray[:, 0])) - old
    pan -= 2 * np.pi * round(pan[0] / (2 * np.pi))
    pan *= 0.63
    c = np.cos(pan)
    s = np.sin(pan)
    change = np.array([[c, -s, 0 * c], [s, c, 0 * c], [0 * c, 0 * c, 0 * c + 1]]).transpose(2, 0, 1)
    chest[:] = change @ rest
    head[:] = change @ head
    crown[:] = mid + chest[:, :, 2] + 0.5 * head[:, :, 2]
    arms = []
    for j in range(2):
        side = 1 - 2 * j
        track = a[:, 2 * j : 2 * j + 2]
        seen = np.isfinite(track[:, 1])

        def read(i):
            return smooth(
                np.interp(np.arange(len(mid)), np.where(seen)[0], track[seen, i]),
                0.052,
                plan["fps"],
            )

        h = np.clip(-1.73 * read(1) + 0.21, -0.13, 0.42)
        # pivot of a raised, bent arm turns with the chest
        x = 0.475
        depth = 1.08
        delta = np.clip((h - 0.04) * 0.10, -0.04, 0.10)
        z = unit(
            np.array(
                [np.full(len(mid), side * 0.805), np.full(len(mid), -0.445), 0.36 - 0.48 * h]
            ).T
        )
        r = chest @ frame(
            np.array([1.0, 0.0, 0.0]) - (z[:, :1] / (1 + z[:, 2:])) * (z + [0, 0, 1]), z
        )
        point = np.stack([side * (x + delta), np.full(len(mid), depth), h], axis=1)
        c = mid + np.einsum("nij,nj->ni", chest, point) + r[:, :, 2]
        arms.append((c, r))
    # Project the centre of both cuffs as well as the sternum. Share a
    # foreshortened arm reach with the chest. Feet stay on their own marks.
    right, _, _ = axes(list(observed.values()))
    offsets = []
    for j, block in enumerate(arms):
        eye, ray = signals(block, observed, plan, 1 - 2 * j)
        v = block[0] - block[1][:, :, 2] - eye
        cross = right - ray * dot(ray, right)[:, None]
        offsets.append(-dot(v, cross) / dot(cross, cross))
    amount = np.mean(offsets, axis=0)
    drift = np.clip(0.80 * smooth(amount, 0.063, plan["fps"]), -0.41, 0.41)
    move = right * drift[:, None]
    for pos in (mid, crown, arms[0][0], arms[1][0]):
        pos += move
    return arms
