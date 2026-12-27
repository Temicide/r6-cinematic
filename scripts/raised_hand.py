"""Recognise a sustained hand on the visible side of the head in a rear close-up."""

import numpy as np

from camera_reach import sightline
from capture_support import norm, unit
from paired_fit import shoulder, solve, gap, HALF, CHEST, HEAD, change, dot, Drawings
from played_arc import SIGNS


def cues(group, wrists, aspect):
    """Record corroboration only. A finger centroid cannot replace a wrist."""
    scale = np.array([aspect, 1.0])
    for frame, row in group.items():
        uv = row["uv"]
        if not {"neck", "head", "hip"} <= uv.keys():
            continue
        h = norm((uv["neck"] - uv["hip"]) * scale)
        if h < 0.26:
            continue
        for side, sign in (("right", 1.0), ("left", -1.0)):
            k = side + "_wrist"
            key = side + "_shoulder"
            if k not in uv or key not in uv or k not in wrists.get(frame, {}):
                continue
            w, q, tips, score = wrists[frame][k]
            if not min(q, score) >= 6.0 or norm((w - uv[k]) * scale) > 0.016:
                continue
            if np.min(np.minimum(tips, 1 - tips)) < 0.015:
                continue
            line = (uv["head"] - w) * scale / h
            reach = (tips - w) * scale / h
            outside = uv.get(side + "_elbow")
            if (
                uv[key][1] - w[1] < 0.14 * h
                or not 0.23 <= -sign * line[0] <= 0.69
                or abs(line[1]) > 0.28
                or norm(line) > 0.68
                or not 0.075 < norm(reach) < 0.48
                or norm(line - reach) > min(0.42, norm(line) - 0.028)
                or reach @ line < 0.43 * norm(reach) * norm(line)
            ):
                continue
            if outside is not None and (
                sign * (outside[0] - w[0]) * aspect < 0.09 * h or outside[1] - w[1] < 0.038 * h
            ):
                continue
            row.setdefault("palm_evidence", {})[side] = (
                float(norm(line - reach)),
                outside is not None,
            )


def read(group, holds):
    """Do not make a passing hand, an explicit mark or one suspect peak a contact."""
    if len(group) < 8 or len(holds) < 3 or sorted(group) != list(range(1, len(group) + 1)):
        return None
    skip = {t for a, b in holds for t in range(a + 1, b + 1)}
    ticks = [f for f in sorted(group) if f not in skip]
    if not 5 <= len(ticks) <= 42:
        return None
    sides = []
    for d in group.values():
        if (
            not d.get("lower_cropped")
            or d.get("method") != "2d"
            or d.get("detector") != "rtmw"
            or d.get("corrected")
            or "arm" in d.get("reassigned", ())
            or "arm" in d.get("identity_review", ())
            or d.get("hint") not in (None, "auto")
            or set(d)
            & {"camera", "fov", "follow", "stage_offset", "disputed_track", "reassigned_wrist"}
            or abs(abs(d["angle"][0]) - 180.0) > 0.01
            or abs(d["angle"][1]) > 0.01
        ):
            return None
        if len(d.get("palm_evidence", {})) != 1:
            return None
        sides.append(next(iter(d["palm_evidence"])))
    if len(set(sides)) != 1:
        return None
    side = sides[0]
    other = "left" if side == "right" else "right"
    dist, elbows = np.array([group[f]["palm_evidence"][side] for f in ticks]).T
    if np.median(dist) > 0.31 or np.mean(elbows) < 0.70:
        return None
    wrists = []
    for f in ticks:
        uv = group[f]["uv"]
        if side + "_wrist" not in uv:
            return None
        if other + "_wrist" in uv and uv[other + "_wrist"][1] < uv["neck"][1] + 0.10:
            return None
        wrists.append(uv[side + "_wrist"])
    if max(norm(np.diff(wrists, axis=0))) > 0.16:
        return None
    return side


def fit(body, j, origin, rays, fps, fov, aspect, lens):
    mid, chest = body[0]
    head, look = body[1]
    side = 1.0 if j == 2 else -1.0
    gain = np.tan(np.radians(fov) * 0.5)[:, None]
    # Start at a common near-facing plane so that the cube never
    # acquires a 90-degree roll just to expose the other flat side.
    upper = mid + chest @ [side * 1.45, -0.80, 0.16]
    end = head + look @ [side * 0.74, -1.03, 0.01]
    axis = unit(upper - end)
    front = unit(mid - origin)
    sideways = unit(np.cross(front, axis))
    vertical = np.cross(axis, sideways)
    base = np.stack((sideways, vertical, axis), -1)
    center = upper - axis
    pads = head + look @ [side * 0.51, -0.60, 0.02]

    def overflow(c, r):
        corners = (c - origin)[..., None, :] + (SIGNS * HALF) @ np.swapaxes(r, -2, -1)
        view = corners @ lens
        depth = -view[..., 2] * gain
        horizontal = np.maximum(0.0, abs(view[..., 0]) - 0.966 * depth * aspect)
        vertical = np.maximum(0.0, abs(view[..., 1]) - 1.08 * depth)
        return np.concatenate([horizontal, vertical], -1)

    def edit(x):
        return center + x[..., :3], change(x[..., 3:]) @ base

    def fun(x, s):
        c, r = edit(x)
        z = r[..., 2]
        tip = c - z
        near = c + z
        corrected = tip - origin
        ray_error = corrected - dot(corrected, rays)[..., None] * rays
        joint = np.einsum("...ni,nij->...nj", near - mid, chest)
        up = np.einsum("...ni,nij->...nj", tip - head, look)
        end = np.einsum("...ni,...nij->...nj", pads - tip, r)
        slip = end - np.clip(end, [-0.48, -0.46, -0.02], [0.48, 0.46, 0.068])
        miss, height = shoulder(body[0], (c, r), side)
        join = gap(body[0], (c, r), CHEST)
        upper = gap(body[0], (c + 0.5 * z, r), CHEST, [0.5, 0.5, 0.5])
        dist = gap(body[1], (c, r), HEAD)
        cap = gap(body[1], (c - 0.9 * z, r), HEAD, [0.50, 0.50, 0.10])
        terms = [
            1.6 * x,
            35.0 * ray_error,
            19.0 * overflow(c, r),
            1.35 * (r[..., 1] - base[..., 1]),
            0.96 * (r[..., 0] - base[..., 0]),
            3.65 * (joint - [side * 1.59, -0.73, 0.36]),
            0.92 * (up - [side * 0.64, -0.91, 0.0]),
            3.7 * miss,
            14.0 * np.maximum(0.0, height[..., None] - 0.90),
            30.0 * np.maximum(0.0, norm(miss)[..., None] - 0.18),
            s * (np.maximum(0.0, join + 0.055) + np.minimum(0.0, join + 0.34)),
            s * 0.8 * np.maximum(0.0, upper + 0.05),
            s * 1.05 * np.minimum(0.0, dist + 0.022),
            s * np.maximum(0.0, cap - 0.007),
            8.0 * np.maximum(up[..., 1:2] + 0.73, 0.0),
            3.5 * np.minimum(side * up[..., :1] - 0.42, 0.0),
            2.0 * slip,
        ]
        for k in range(2, 6):
            if k != j:
                terms.append(s * np.minimum(0.0, gap((c, r), body[k]) + 0.11))
        path = np.concatenate([8.0 * x, 2.0 * up, 1.25 * joint, 0.95 * z, 0.47 * end], axis=-1)
        return np.concatenate(terms, -1), path

    return edit(solve(fun, len(mid), 6, fps))


def adapt(samples, observed, plan, feet, classic):
    if (
        plan.get("tripod")
        or plan.get("plants")
        or plan.get("flights")
        or set(observed) != set(range(1, plan["frames"] + 1))
        or not 0.97 <= plan["aspect"] <= 2.2
    ):
        return []
    side = read(observed, plan.get("holds", ()))
    if side is None:
        return []
    j = 2 if side == "right" else 3
    wrist = side + "_wrist"
    before = plan.get("fitted", {}).get(1, {})
    if len(before) != 1 or "1" not in before:
        return []
    cam = np.array(before["1"], float)
    if (
        abs(cam[7]) > 0.01
        or abs(cam[6] - 36) > 0.01
        or not np.allclose(unit(cam[:3] - cam[3:6]), [0.0, -1.0, 0.0], atol=0.001)
    ):
        return []
    fallback = [
        f"Check {side} hand and head in profile. A possible overlap lacks a safe depth solution."
    ]
    clip = Drawings(sorted(observed), samples, observed, plan, feet, classic)
    if not clip.body or any(clip.keys[j] not in samples[f] for f in clip.ticks):
        return fallback
    mid = clip.body[0][0]
    head = clip.body[1][0]
    c, r = clip.body[j]
    if np.mean((c - r[..., 2])[:, 1] > head[:, 1] + 0.2) < 0.72:
        return []
    # For a guessed static lens only, avoid a giant foreground sleeve.
    # Keep one composition for the entire shot. Do not animate the lens.
    depth = np.median(mid[:, 1]) - cam[1]
    height = 2.0 * depth * np.tan(np.radians(0.5 * cam[6]))
    size = min(1.20 * height, max(height, 4.06 / clip.aspect))
    if not 2.62 <= height <= 4.9:
        return fallback
    cam[6] = 11.0
    cam[1] = np.median(mid[:, 1]) - 0.5 * size / np.tan(np.radians(0.5 * cam[6]))
    # Refit the optical centre once, across distinct drawings. Do not
    # compromise the first pose to place a projected hand on the crown.
    target = np.array([0.5 * (d["uv"]["neck"] + d["uv"]["hip"]) for d in clip.data])
    target = (target - 0.5) * [clip.aspect, -1.0]
    scale = 2.0 * (mid[:, 1] - cam[1]) * np.tan(np.radians(0.5 * cam[6]))
    offset = np.zeros(2)
    for _ in range(15):
        delta = (mid[:, [0, 2]] - cam[[0, 2]] - offset) / scale[:, None] - target
        worst = np.argmax(norm(delta))
        distance = norm(delta[worst])
        if distance <= 0.056:
            break
        offset += scale[worst] * (1.0 - 0.055 / distance) * delta[worst]
    if norm(offset) > 0.045 * size:
        return fallback
    cam[[0, 2, 3, 5]] += np.tile(offset, 2)
    lens = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    origin = np.tile(cam[:3], (len(mid), 1))
    views = np.broadcast_to(lens, (len(mid), 3, 3))
    fov = np.full(len(mid), cam[6])
    rays = np.array([sightline(cam, clip.aspect, d["uv"][wrist])[0] for d in clip.data])
    try:
        pos, rot = fit(clip.body, j, origin, rays, plan["fps"], fov, clip.aspect, views)
    except np.linalg.LinAlgError:
        return fallback
    # Check attachment, contact on the distal fifth and motion in both spaces.
    axis = rot[..., 2]
    tip = pos - axis
    cap = gap(clip.body[1], (pos - 0.90 * axis, rot), HEAD, [0.5, 0.5, 0.1])
    turn = (rot[1:] * rot[:-1]).sum((1, 2))

    def error(pts, key):
        projected = (pts - origin) @ lens
        seen = projected[:, :2] / (-2.0 * projected[:, 2:] * np.tan(np.radians(0.5 * cam[6])))
        if key:
            target = np.array([d["uv"][key] for d in clip.data])
        else:
            target = np.array([0.5 * (d["uv"]["neck"] + d["uv"]["hip"]) for d in clip.data])
        return norm(seen - (target - 0.5) * [clip.aspect, -1.0])

    err = error(tip, wrist)
    residual = error(mid, None)
    corners = (pos - origin)[:, None, :] + (SIGNS * HALF) @ rot.transpose(0, 2, 1)
    edges = corners @ lens
    span = -2.0 * edges[..., 2:] * np.tan(np.radians(cam[6] * 0.5))
    bounds = np.max(abs(edges[..., :2] / span) / [clip.aspect, 1.0], (0, 1))
    if (
        max(err) > 0.05
        or np.mean(err) > 0.03
        or max(residual) > 0.058
        or np.mean(residual) > 0.047
        or np.any(head[:, 1] - tip[:, 1] < 0.42)
        or min(turn) < 2.44
        or bounds[0] > 0.535
        or bounds[1] > 0.604
        or np.max(abs(cap)) > 0.072
        or gap(clip.body[1], (pos, rot), HEAD).min() < -0.097
        or not clip.update(samples, {j: (pos, rot)}, max_shift=2.46)
    ):
        return fallback
    before["1"] = cam.round(6).tolist()
    part = clip.keys[j]
    for d in observed.values():
        d["projection"] = cam.copy()
        d["held_reach"] = [part, part + "_shift", side + "_elbow"]
    return [
        f"Inferred a sustained {side} hand near the back of the head. Kept the block on the visible side with one longer lens. Confirm the gesture in profile, particularly if holding an object."
    ]
