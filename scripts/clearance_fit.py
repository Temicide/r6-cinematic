"""Separate thick sleeves along the current view while keeping the shoulder seated."""

import numpy as np

from landmarks import CHAINS
from retarget import unit
from seating import CHEST, HALF, HEAD, projections, sole


def distances(block, size, other, radius):
    a, normals = projections(block, size, other, radius)
    # Keep both exit directions. A crossing may need to open along the
    # camera axis, even if another separating direction is shorter.
    return np.r_[a, a - 2 * np.abs(normals @ (other[0] - block[0]))], np.vstack((normals, -normals))


def sleeve(blocks, part, ray, measured, prior):
    arm = blocks[part]
    p, r = arm
    chest = blocks["torso"]
    seam, axes = distances(chest, CHEST, arm, HALF)
    prox, top = distances(chest, CHEST, (p + 0.58 * r[:, 2], r), np.array([0.5, 0.5, 0.42]))
    occluders = [
        distances(b, HEAD if k == "head" else HALF, arm, HALF)
        for k, b in blocks.items()
        if k not in ("torso", part)
    ]
    if -0.51 < seam.max() < 0.009 and all(g.max() > -0.138 for g, _ in occluders):
        return np.zeros(3)
    radius = 0.49 if measured else 0.96
    # Solve each candidate plane once with a screen penalty and once
    # with an ordinary Euclidean norm. A near-aligned view can save a wrist arc.
    directions = [np.zeros((1, 3)), prior[None], seam.max() * -axes[np.argmax(seam)][None]]
    strengths = np.array([0.1, 0.19, 0.31, 0.44, 0.63, 0.84])
    directions.append(np.r_[strengths, -strengths][:, None] * ray)
    for g, n in occluders:
        if g.max() > -0.13:
            continue
        keep = g > -0.13 - radius
        if not keep.any():
            continue
        d = n[keep]
        target = (-0.123 - g[keep])[:, None]
        directions.append(target * d)
        align = (d @ ray)[:, None]
        for strength in (7.0, 56.0):
            directions.append((d + strength * align * ray) * target / (1 + strength * align**2))
    delta = np.vstack(directions)
    delta = delta[np.linalg.norm(delta, axis=1) <= radius]
    # Recover attachment without sinking into the floor.
    index = np.arange(len(delta))
    floor = -sole(arm)
    for _ in range(4):
        d = delta @ top.T + prox
        axis = d.argmax(1)
        delta -= top[axis] * np.maximum(d[index, axis] + 0.015, 0.0)[:, None]
        delta[:, 2] = np.maximum(delta[:, 2], floor)
    delta = np.vstack((np.zeros((1, 3)), delta))
    gap = np.max(delta @ axes.T + seam, axis=1)
    valid = (
        (np.linalg.norm(delta, axis=1) <= radius)
        & (gap <= max(0.006, seam.max()))
        & (gap >= min(-0.5, seam.max()))
    )
    depth = delta @ ray
    if measured:
        valid &= np.linalg.norm(delta - depth[:, None] * ray, axis=1) < 0.009
    norm2 = np.sum(delta**2, axis=1)
    cost = 150 * np.maximum(0, gap + 0.009) ** 2 + 12 * np.minimum(0, gap + 0.39) ** 2
    for g, n in occluders:
        v = np.max(delta @ n.T + g, axis=1)
        valid &= v >= min(-0.158, g.max() - 0.003)
        cost += 42 * np.minimum(0, v + 0.138) ** 2
    cost += (
        (2.9 if measured else 0.28) * (norm2 - depth**2)
        + 0.08 * norm2
        + 0.15 * np.sum((delta - prior) ** 2, axis=1)
    )
    cost[~valid] = np.inf
    return delta[np.argmin(cost)]


def enter(samples, observed, cuts, fps):
    """Borrow the first arm drawing of a new shot when its entry is obscured.

    An interpolator spanning a hard cut otherwise drags the sleeve from the old shot.
    Only the rig channel is filled. Missing measurements stay hidden.
    """
    from leg_spacing import interpolate

    for a, b in zip(cuts[1:], [*cuts[2:], float("inf")]):
        ticks = sorted(t for t in samples if a <= t < b)
        if not ticks or ticks[0] != a:
            continue
        if any(observed[i]["method"] != "2d" or observed[i].get("corrected") for i in ticks):
            continue
        for part in ["right_arm", "left_arm"]:
            first = next((i for i in ticks if part in samples[i]), None)
            if first is None or first == a or first - a > fps * 0.50:
                continue
            interpolate(samples, [t for t in ticks if t <= first], part, fps)


def fit(samples, rows, plan, classic, cuts):
    if not classic:
        from body import Actor
        from seating import portable_pose

        actor = Actor("Fit", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])
    prev = {}
    for f, row in sorted(samples.items()):
        d = rows.get(f)
        if f in cuts:
            prev.clear()
        if not d or "body" not in d or d.get("method") not in ("2d", "3d") or d.get("corrected"):
            prev.clear()
            continue
        if classic:
            from seating import classic_pose

            pos = classic_pose(row, {})
        else:
            pos = portable_pose(row, actor)
        if "projection" not in d:
            continue
        base = d["body"]["torso"][0] - pos["torso"][0]
        for part in ("right_arm", "left_arm"):
            if part not in row or part not in pos:
                continue
            tip = CHAINS[part][-1]
            p, m = pos[part]
            direction = unit(p - m[:, 2] + base - d["projection"][:3])
            if np.linalg.norm(direction) < 0.98:
                continue
            diff = sleeve(pos, part, direction, tip in d["uv"], prev.get(part, np.zeros(3)))
            prev[part] = diff
            key = part + "_shift"
            x = row.get(key, np.zeros(3)) + diff
            if np.linalg.norm(x) <= 1.58 and np.linalg.norm(diff) > 0.0001:
                row[key] = x
                pos[part] = (p + diff, m)
                d["body"][part] = (p + diff + base, m)
