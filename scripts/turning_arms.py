"""Trace the acting end of each arm during a sustained turn on a fixed stage."""

import numpy as np
from capture_rig import frame, swing, dot
from capture_support import unit, norm, smooth
from capture_rig import separate, HALF, CHEST, HEAD, clearance
from camera_reach import sightline


def signals(block, observed, plan, side):
    n = len(block[0])
    j = "right_wrist" if side > 0 else "left_wrist"
    pos, rot = block
    prev = pos - rot[:, :, 2]
    anchors = {}
    for f, d in observed.items():
        if j in d["uv"] and j not in d.get("discounted", {}):
            anchors[f - 1] = sightline(np.asarray(d["projection"]), plan["aspect"], d["uv"][j])[0]
    eye = np.asarray(observed[min(observed)]["projection"][:3])
    original = unit(prev - eye)
    if len(anchors) <= n * 0.29:
        return eye, original
    ticks = sorted(anchors)
    rays = np.stack([anchors[k] for k in ticks])
    ray = unit(np.array([np.interp(np.arange(n), ticks, y) for y in rays.T]).T)
    seen = np.interp(np.arange(n), ticks, np.ones(len(ticks)), left=0, right=0)
    for a, b in zip(ticks, ticks[1:]):
        if b - a > max(4, round(plan["fps"] * 0.13)):
            seen[a + 1 : b] = 0
    w = seen * 0.94
    blend = unit((1.0 - w[:, None]) * original + w[:, None] * ray)
    return eye, unit(0.27 * blend + 0.73 * smooth(blend, 0.021, plan["fps"]))


def route(cost, target, pivot, rate, chest):
    # Compare relative motion as well as depth. A wrist at rest should not
    # jump across the chest just because it passes over the elbow.
    move = np.einsum("nji,nkj->nki", chest, target - pivot[:, None])
    scale = (rate / 50.0) ** 2
    previous = cost[0].copy()
    links = []
    for t, energy in enumerate(cost[1:]):
        dx = move[t + 1, :, None, :] - move[t, None, :, :]
        edge = scale * (
            3.0 * dot(dx, dx) + 4.6 * np.maximum(norm(dx) - 0.31 * 50.0 / rate, 0.0) ** 2
        )
        change = edge + previous[None]
        links.append(np.argmin(change, axis=1))
        previous = energy + change.min(axis=1)
    path = [np.argmin(previous)]
    for link in links[::-1]:
        path.append(link[path[-1]])
    return np.array(path[::-1])


def aim(mid, chest, crown, head, legs, eye, ray, side, fps, gather=None):
    n = len(mid)
    x = chest[:, :, 0]
    up = chest[:, :, 2]
    forward = chest[:, :, 1]
    pivot = mid + side * 1.40 * x + 0.69 * up
    foot = eye + ray * dot(pivot - eye, ray)[:, None]
    levels = np.linspace(-2.7, 2.7, 31)
    tips = foot[:, None] + levels[None, :, None] * ray[:, None]
    # Some bent arms cannot hit the exact pixel at any depth without
    # separating the shoulder or taking an implausible path round the body.
    # Explore forward arcs in shoulder space too, at the indicated elevation.
    across = np.radians(np.arange(-110, 81, 10))[None]
    high = dot(foot - pivot, up)
    spread = np.sqrt(np.maximum(3.61 - np.clip(high, -1.87, 1.87) ** 2, 0.2))
    cross = 0.875 * np.clip((across - 0.17) * 2, 0, 1)
    lateral = -np.sin(across) * spread[:, None]
    advance = np.cos(across) * spread[:, None] + cross
    lift = np.clip(high, -1.87, 1.87)
    curved = (
        pivot[:, None]
        + (side * lateral[:, :, None]) * x[:, None]
        + advance[:, :, None] * forward[:, None]
        + lift[:, None, None] * up[:, None]
    )
    tips = np.concatenate([tips, curved], axis=1)
    # Keep all time links but bound the large arrays of separating axes.
    parts = []
    for a in range(0, n, 96):
        q = slice(a, a + 96)
        parts.append(
            score(
                mid[q],
                chest[q],
                crown[q],
                head[q],
                [(c[q], r[q]) for c, r in legs],
                pivot[q],
                tips[q],
                ray[q],
                side,
                foot[q],
            )
        )
    cost = np.concatenate(parts)
    if gather is not None:
        from gather import reach_cost

        cost += reach_cost(tips, mid, chest, ray, foot, side, gather)
    choice = route(cost, tips, pivot, fps, chest)
    endpoint = tips[np.arange(n), choice]
    drift = endpoint - foot
    endpoint = foot + 0.83 * smooth(drift, 0.043, fps) + 0.17 * drift
    # Let the shoulder come forward with a folded elbow.
    offset = endpoint - pivot
    turn = np.clip((-dot(offset, x) * side - 0.17) / 1.45, 0, 1) * np.clip(
        (dot(offset, forward) - 0.43) / 1.4, 0, 1
    )
    axis = unit(pivot + 0.58 * turn[:, None] * forward - endpoint)
    axis = unit(0.28 * axis + 0.72 * smooth(axis, 0.040, fps))
    return endpoint + axis, swing(axis, chest, fps)


def score(mid, chest, crown, head, legs, pivot, tips, ray, side, foot):
    n, width = tips.shape[:2]
    x, forward, up = chest[:, :, 0], chest[:, :, 1], chest[:, :, 2]

    def many(x):
        return np.repeat(x, width, axis=0)

    motion = tips.reshape(-1, 3)
    z = unit(many(pivot) - motion)
    # Project a natural swing axis onto the normal plane of the sleeve.
    xq = many(x)
    a = many(up)
    pole = xq - dot(xq, z)[:, None] * (a + z) / np.maximum(0.03, 1 + dot(a, z))[:, None]
    # A sightline may pass right through the pivot. Exclude just the
    # singular candidate and keep the other depth and arc choices.
    invalid = (norm(z) < 0.99) | (norm(np.cross(z, pole)) < 1.0e-6)
    z[invalid] = a[invalid]
    pole[invalid] = xq[invalid]
    r = frame(pole, z)
    c = motion + z
    seat = c + z
    g = separate(many(mid), many(chest), CHEST, c, r, HALF)
    seam, _ = g(many(mid), c)
    extent = norm(seat - many(pivot))
    # A bent elbow needs a forward shoulder to avoid pushing the hand behind the body.
    ahead = dot(motion - many(pivot), many(forward))
    attached = np.maximum(seam + 0.025, 0) ** 2 + np.minimum(seam + 0.33, 0) ** 2
    # A wrist beside the chest normally stays on the front side of the seam.
    # Only a clear reach should take the whole block behind the shoulder.
    at = many(mid + chest @ [float(side), 0.0, 0.5])
    local = np.einsum("nji,nj->ni", r, at - c)
    gap = norm(local - np.clip(local, [-0.5, -0.5, 0.08], [0.5, 0.5, 1.0]))
    near = norm(local - [0, 0, 1.0])
    loss = np.maximum(
        np.maximum(gap - 0.33, 0),
        np.minimum(np.maximum(gap - 0.17, 0), np.maximum(near - 0.9, 0)),
    )
    cost = (
        0.41 * extent**2
        + 3.7 * loss**2
        + 1.08 * (np.minimum(ahead - 0.42, 0)) ** 2
        + 0.37 * (np.maximum(ahead - 2.34, 0)) ** 2
    )
    cost += (
        0.25 * np.minimum((np.sum(many(x) * side * (motion - many(mid)), axis=1) + 0.55), 0.0) ** 2
    )
    cost += 3.9 * attached
    miss = motion - many(foot)
    miss -= dot(miss, many(ray))[:, None] * many(ray)
    cost += 1.7 * dot(miss, miss)

    def avoid(center, angle, half):
        other = many(center)
        gap, _ = separate(other, many(angle), half, c, r, HALF)(other, c)
        return np.minimum(gap + 0.11, 0) ** 2

    cost += 5.8 * avoid(crown, head, HEAD)
    for block in legs:
        cost += 4.4 * avoid(*block, HALF)
    cost += 10 * np.minimum(clearance(c, r, HALF), 0) ** 2
    cost[invalid] = np.inf
    return cost.reshape(n, width)
