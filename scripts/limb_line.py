"""Preserve the silhouette of a straight measured limb as well as its endpoint."""

import numpy as np
from capture_rig import dot, HALF, CHEST, HEAD
from capture_support import norm, unit
from turn_wrist import change
from paired_fit import gap, shoulder, solve, portrait


def fit(body, j, origin, rays, roots, fps):
    chest = body[0]
    c0, r0 = body[j]
    mid, basis = chest
    side = 1.0 if j in (2, 4) else -1.0
    arm = j < 4
    count = len(c0)
    normal = unit(np.cross(rays, roots))
    weight = 11.0
    if arm:
        face = portrait(origin, body[1][0], unit(0.42 * roots + 0.58 * rays), 0.24)

    def move(x):
        return c0 + x[..., :3], change(x[..., 3:]) @ r0

    def sample(x, strength):
        c, r = move(x)
        axis = r[..., 2]
        tip = c - axis
        upper = c + axis
        delta = tip - origin
        v = delta - dot(delta, rays)[..., None] * rays
        toward = upper - origin
        screen = toward - dot(toward, roots)[..., None] * roots
        da = axis - r0[..., 2]
        y = tip - c0 + r0[..., 2]
        h = c[..., 2] - np.abs(r[..., 2, :]) @ HALF
        seam = gap(chest, (c, r), CHEST)
        top = gap(chest, (c + 0.5 * axis, r), CHEST, [0.5, 0.5, 0.5])
        bottom = gap(chest, (c - 0.5 * axis, r), CHEST, [0.5, 0.5, 0.5])
        terms = [
            (8.0 if arm else 16.0) * v,
            (weight if arm else 4.0) * dot(normal, axis)[..., None],
            (1.65 if arm else 0.88) * screen,
            1.24 * x,
            1.4 * y,
            strength * (np.maximum(seam + 0.048, 0.0) + np.minimum(seam + 0.36, 0.0)),
            strength * 0.9 * np.maximum(top + 0.037, 0.0),
            strength * 0.5 * np.minimum(bottom + 0.185, 0.0),
            strength * np.minimum(h[..., None] - 0.016, 0.0),
        ]
        if arm:
            miss, end = shoulder(chest, (c, r), side)
            terms.extend(
                [
                    10.0 * face(c, r),
                    5.5 * miss,
                    15.0 * np.maximum(norm(miss)[..., None] - 0.20, 0.0),
                    10.0 * np.maximum(end[..., None] - 0.89, 0.0),
                ]
            )
        else:
            hip = mid - 0.85 * basis[..., 2] + [0.5 * side, 0.0, -0.15]
            terms.extend(
                [1.25 * (upper - hip), 7.0 * np.maximum(norm(upper - hip)[..., None] - 0.59, 0.0)]
            )
        for k in [1, 2, 3, 4, 5]:
            if k == j:
                continue
            d = gap(body[k], (c, r), HEAD if k == 1 else HALF)
            terms.append(strength * np.minimum(d + 0.074, 0.0))
        path = np.concatenate([x, 1.1 * y, da, 0.60 * axis, 0.55 * (upper - mid)], -1)
        return np.concatenate(terms, -1), path

    return move(solve(sample, count, 6, fps))


def straight(group, samples, observed, plan, classic):
    from landmarks import CHAINS
    from paired_fit import Drawings

    clip = Drawings(group, samples, observed, plan, {}, classic)
    if not clip.body:
        return []
    changed = []
    for j, part in enumerate(clip.keys):
        if part not in CHAINS or any(part not in samples[f] for f in clip.ticks):
            continue
        a, b, c = CHAINS[part]
        if not all({a, b, c} <= d["uv"].keys() for d in clip.data):
            continue
        pv = np.array([[d["uv"][k] for k in (a, b, c)] for d in clip.data]) * [clip.aspect, 1.0]
        p, q = unit(np.diff(pv, axis=1)).transpose(1, 0, 2)
        if np.median(dot(p, q)) < 0.75 or np.min(dot(p, q)) < 0.43:
            continue
        try:
            target = fit(clip.body, j, clip.origins, clip.ray(c), clip.ray(a), plan["fps"])
        except np.linalg.LinAlgError:
            continue
        if clip.update(samples, {j: target}):
            changed.append(part)
    return changed
