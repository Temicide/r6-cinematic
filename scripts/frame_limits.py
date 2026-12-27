"""Keep the stock head and shirt inside an otherwise uncropped reference shot."""

import numpy as np
import math
from itertools import product
from seating import HEAD, CHEST

SIGNS = np.array(list(product((-1, 1), repeat=3)))


def silhouette(group, plan, ticks, basis, smooth, fov):
    """Use the visible feet to size a moving human full shot. Use one scale for the whole shot."""
    if not plan.get("automatic_travel") or plan.get("holds") or not plan.get("plants"):
        return
    gain = 2 * math.tan(math.radians(fov / 2))
    samples = []
    for f, eye in zip(ticks, smooth):
        d = group[f]
        uv = d["uv"]
        if not all(k in uv for k in ("left_ankle", "right_ankle")):
            continue
        if not 0.3 <= max(uv[k][1] for k in ("left_ankle", "right_ankle")) <= 0.985:
            continue
        if not {"left_leg", "right_leg"} <= d["body"].keys():
            continue

        def y(q):
            p = basis @ q
            return 0.5 - (p[1] - eye[1]) / (gain * (eye[2] - p[2]))

        neck = uv["neck"][1]
        hip = uv["hip"][1]
        if hip - neck < 0.055:
            continue
        pos, m = d["body"]["torso"]
        foot = max(
            y(pos - rot[:, 2]) for pos, rot in (d["body"][k] for k in ("left_leg", "right_leg"))
        )
        height = max(uv[k][1] for k in ("left_ankle", "right_ankle")) - neck
        if height <= 0.15:
            continue
        samples.append(
            [
                (foot - y(pos + m[:, 2])) / height,
                (y(pos - m[:, 2]) - y(pos + m[:, 2])) / (hip - neck),
            ]
        )
    if len(samples) < max(8, len(ticks) * 0.55):
        return
    ankle, spine = np.array(samples).T
    size = min(1, max(0.91, np.percentile(ankle, 20) + 0.05, np.median(spine) / 1.39))
    if size >= 0.99:
        return
    plan["fit_silhouette"] = True
    for f, eye in zip(ticks, smooth):
        p = group[f]["torso"]
        direction = basis[:2] @ p - eye[:2]
        depth = eye[2] - basis[2] @ p
        eye[:2] -= (size - 1) * direction
        eye[2] -= depth * (1 - size)
        eye[1] += min(0.004, (1 - size) * 0.07) * depth * gain


def cover(ticks, group, smooth, basis, plan, fov):
    """Preserve the player's changing size without tracking each detector fluctuation."""
    gain = 2 * math.tan(math.radians(fov / 2))
    need = np.zeros(len(ticks))
    for i, (f, eye) in enumerate(zip(ticks, smooth)):
        d = group[f]
        p, m = d["body"]["torso"]
        q = np.array([p - m[:, 2], p + m[:, 2]]) @ basis.T
        predicted = (q[:, :2] - eye[:2]) / (gain * (eye[2] - q[:, 2:]))
        length = np.linalg.norm(predicted[0] - predicted[1])
        observed = np.linalg.norm((d["uv"]["neck"] - d["uv"]["hip"]) * [plan["aspect"], 1])
        if observed >= 0.055:
            need[i] = min(0.22, max(0.0, length / (1.295 * observed) - 1))
    if not need.any():
        return
    from refine import spacing

    t = np.asarray(ticks)
    spread = need.copy()
    half = 0.5 * plan["fps"]
    for i in np.flatnonzero(need):
        region = slice(t.searchsorted(t[i] - half), t.searchsorted(t[i] + half, side="right"))
        shape = np.cos(np.pi * (t[region] - t[i]) / plan["fps"]) ** 2
        spread[region] = np.maximum(spread[region], need[i] * shape)
    curve = spacing(t, spread, np.ones(len(t)), 10.0 * np.clip((plan["fps"] / 24) ** 4, 0.12, 60))
    for f, eye, offset in zip(ticks, smooth, np.maximum(0, curve)):
        target = basis @ group[f]["torso"]
        eye[:] += offset * (eye - target)


def guard(group, plan, ticks, basis, smooth, distance, fov, damp):
    from refine import spacing

    if (
        not plan["clip"]
        or len(ticks) < 3
        or plan.get("tripod")
        or any(
            d.get("method") not in ("2d", "3d") or d.get("corrected") or "fov" in d
            for d in group.values()
        )
    ):
        return
    # Solve the intersection of the visible head and chest bounds, in
    # camera coordinates. Do not "fix" an intentional close crop.
    silhouette(group, plan, ticks, basis, smooth, fov)
    fit_body = plan.get("fit_silhouette", False)
    if fit_body:
        cover(ticks, group, smooth, basis, plan, fov)
    stalled = {f: a for a, b in plan.get("holds", ()) for f in range(a + 1, b + 1)}
    span = 2 * math.tan(math.radians(fov / 2)) * np.array([plan["aspect"], 1.0]) * 0.486
    bounds = []
    chest_scale = []
    for f, eye in zip(ticks, smooth):
        d = group[f]
        blocks = group.get(stalled.get(f), d).get("body", {})
        uv = d["uv"]
        if "torso" in blocks and any(k in uv for k in ("left_ankle", "right_ankle")):
            center, r = blocks["torso"]
            q = np.array([center - r[:, 2], center + r[:, 2]]) @ basis.T
            gain = 2 * math.tan(math.radians(fov / 2))
            plane = (q[:, :2] - eye[:2]) / (gain * (eye[2] - q[:, 2:]))
            scale = np.linalg.norm((uv["hip"] - uv["neck"]) * [plan["aspect"], 1.0])
            if scale > 0.055:
                chest_scale.append(np.linalg.norm(plane[0] - plane[1]) / scale)
        cells = []
        for k, half in [("head", HEAD), ("torso", CHEST)]:
            if k not in blocks:
                continue
            if k == "head":
                center = uv.get("head", uv.get("nose"))
                if center is None or np.min(np.minimum(center, 1 - center)) < 0.073:
                    continue
            else:
                if any(np.min(np.minimum(uv[q], 1 - uv[q])) < 0.05 for q in ("hip", "neck")):
                    continue
            p, r = blocks[k]
            cells.append((p + (SIGNS * half) @ r.T) @ basis.T)
        if not cells:
            bounds.append(np.array([[-np.inf] * 2, [np.inf] * 2]))
            continue
        if fit_body:
            for part in ("right_arm", "left_arm"):
                side = part.split("_")[0]
                if part not in blocks or side + "_wrist" not in uv:
                    continue
                p, r = blocks[part]
                cells.append((p + (SIGNS * [0.5, 0.5, 1.0]) @ r.T) @ basis.T)
        xyz = np.concatenate(cells)
        dxy = xyz[:, :2] - eye[:2]
        rad = (eye[2] - xyz[:, 2:]) * span
        bounds.append([(dxy - rad).max(0), (dxy + rad).min(0)])
    low, high = np.array(bounds).transpose(1, 0, 2)
    excess = np.maximum(low, -high)
    # Protect the visible torso in a wide shot without pumping the
    # lens every time a shoulder rotates or an ankle is hidden.
    pull = 0.0
    if len(chest_scale) >= max(0.75 * len(ticks), 8) and not plan.get("holds"):
        oversized = np.percentile(chest_scale, 88) / (1.51 if fit_body else 1.25) - 1
        pull = np.clip(oversized, 0.0, 0.11) * distance
    if not np.any(excess > 0) and not pull:
        return
    # One change in distance for the entire shot. Move sideways only
    # where it is still necessary. Ease in and out around the correction.
    need = np.maximum(0, np.max(excess / span, axis=1))
    back = min((0.012 if fit_body else 0.062) * distance, 0.64 * np.percentile(need, 93))
    back = max(pull, back)
    if pull:
        # Keep the centre of action at its old screen position.
        for f, eye in zip(ticks, smooth):
            p = group[f]["torso"]
            direction = basis[:2] @ p - eye[:2]
            depth = eye[2] - basis[2] @ p
            eye[:2] -= back * direction / max(depth, 1.0)
        # Re-solve the minimum side movement in the new camera.
        correction = np.array(
            [
                (basis[:2] @ group[f]["torso"] - eye[:2])
                * back
                / max(1.0, eye[2] + back - basis[2] @ group[f]["torso"])
                for f, eye in zip(ticks, smooth)
            ]
        )
        low += correction
        high += correction
    smooth[:, 2] += back
    low -= span * back
    high += span * back
    bounded = np.clip(np.zeros_like(low), low, high)
    z = spacing(np.array(ticks), bounded, np.ones(len(ticks)), 2.2 * damp)
    limit = 0.15 * distance * span
    if fit_body:
        depths = np.array([eye[2] - basis[2] @ group[f]["torso"] for f, eye in zip(ticks, smooth)])
        limit = np.array([0.038, 0.034]) * 2 * math.tan(math.radians(fov / 2)) * depths[:, None]
    smooth[:, :2] += np.clip(np.clip(z, low, high), -limit, limit)


def place(group, plan, ticks, basis, eye, fov):
    """Fit the torso within a held composition without changing lens angle or zoom.

    A cropped actor can have no reliable ankle, and a face can lie very close
    to the edge. The full-body safety margin may pull a chest into the middle
    of the frame. Prefer one small shift across a quiet shot. On a pan,
    preserve the path and apply only a low-frequency correction to that drift.
    """
    from refine import spacing

    if (
        not plan.get("clip")
        or plan.get("tripod")
        or len(ticks) < 4
        or any(
            d["method"] not in ("2d", "3d") or d.get("corrected") or "fov" in d or "camera" in d
            for d in group.values()
        )
    ):
        return
    spans = [(a, b) for a, b in plan.get("holds", []) if a >= ticks[0] and b <= ticks[-1]]
    crop = all(d.get("lower_cropped") for d in group.values())
    if not crop and len(spans) < 2:
        return
    still = eye.ndim == 1
    if not still and not crop and len(spans) < 3:
        return
    stuck = {f: a for a, b in spans for f in range(a + 1, b + 1)}
    seat = np.array([group.get(stuck.get(f), group[f])["torso"] for f in ticks]) @ basis.T
    uv = np.array([0.5 * (group[f]["uv"]["hip"] + group[f]["uv"]["neck"]) for f in ticks])
    gain = 2 * math.tan(math.radians(fov / 2))
    depth = (eye[..., 2] - seat[:, 2]) * gain
    if depth.min() < 0.4:
        return
    residual = (seat[:, :2] - eye[..., :2]) / depth[:, None] - (uv - 0.5) * [plan["aspect"], -1.0]
    err = np.linalg.norm(residual, axis=1)
    if max(err) < 0.054 or np.percentile(err, 88) > 0.16:
        return
    if still:
        # Find one feasible optical centre for the entire shot. Changing
        # the lens on one frame would introduce a spurious camera accent.
        delta = np.zeros(2)
        for _ in range(16):
            v = residual - delta / depth[:, None]
            size = np.linalg.norm(v, axis=1)
            i = np.argmax(size)
            if size[i] < 0.052:
                break
            delta += depth[i] * v[i] * (1 - 0.051 / size[i])
        correction = np.tile(delta, (len(ticks), 1))
    else:
        raw = residual * np.maximum(0.0, 1.0 - 0.036 / np.maximum(1.0e-6, err))[:, None]
        weight = np.ones(len(ticks))
        correction = spacing(
            np.array(ticks), raw * depth[:, None], weight, 1.4 * (plan["fps"] / 24.0) ** 4
        )
        # Keep a locked drawing still when its camera has no pan.
        if plan.get("hold_camera"):
            for a, b in spans:
                if a in plan.get("pan_holds", []):
                    continue
                run = (np.array(ticks) >= a) & (np.array(ticks) <= b)
                correction[run] = np.mean(correction[run], axis=0)
    size = np.linalg.norm(correction, axis=1) / depth
    if still:
        correction *= min(1.0, 0.067 / max(1.0e-6, max(size)))
    else:
        correction *= np.minimum(1.0, 0.067 / np.maximum(1.0e-6, size))[:, None]
    new = np.linalg.norm(residual - correction / depth[:, None], axis=1)
    if max(new) >= max(err) - 0.005 or np.mean(new) > np.mean(err) + 0.018:
        return
    if still:
        eye[:2] += correction[0]
    else:
        eye[:, :2] += correction
