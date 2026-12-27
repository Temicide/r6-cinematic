"""Keep a two-handed swing connected in depth during the follow-through."""

import numpy as np
from camera_reach import sightline
from capture_support import norm, intervals, smooth, unit
from capture_rig import separate, HALF, CHEST, HEAD, dot, frame
from path_bridge import between


def swing(observed, plan, n):
    """Both wrists travel together over a wide arc for a sustained interval."""
    fps = plan["fps"]
    if (
        not plan.get("fit_travel")
        or plan.get("pins")
        or plan.get("holds")
        or plan.get("flights")
        or plan.get("advancing")
        or plan.get("motion_reader")
        or n < 0.8 * fps
        or fps < 16
        or len(observed) != n
        or min(observed, default=1) != 1
        or max(observed, default=n) != n
        or any(k != 1 for k in plan.get("cuts", ()))
    ):
        return False
    rows = [observed[i] for i in range(1, n + 1)]
    names = ("hip", "neck", "right_wrist", "left_wrist")
    if any(
        "projection" not in row
        or row.get("corrected")
        or row.get("identity_review")
        or row.get("method") != "2d"
        or any(k not in row["uv"] or k in row.get("discounted", {}) for k in names)
        for row in rows
    ):
        return False
    if not np.allclose([r["projection"] for r in rows], rows[0]["projection"], atol=1e-5, rtol=0):
        return False
    pix = np.array([[r["uv"][k] for k in names] for r in rows]) * [plan["aspect"], 1.0]
    size = np.percentile(norm(pix[:, 0] - pix[:, 1]), 75)
    if size < 0.07 or not np.isfinite(pix).all():
        return False
    tips = (pix[:, 2:] - pix[:, :2].mean(1, keepdims=True)) / size
    gap = norm(tips[:, 0] - tips[:, 1])
    if np.percentile(gap, 94) > 0.43 or gap.max() > 0.56:
        return False
    path = smooth(tips, 0.042, fps)
    span = np.diff(np.percentile(path.mean(1), [6, 94], axis=0), axis=0)[0]
    speed = np.diff(path, axis=0) * fps
    same = dot(speed[:, 0], speed[:, 1])
    active = norm(speed.mean(1)) > 1.0
    return norm(span) > 1.15 and active.sum() > 0.22 * fps and np.mean(same[active] > 0.0) > 0.82


def closest(x, c, r):
    axis = r[:, :, :2]
    delta = np.einsum("nji,nj->ni", axis, x - c)
    return c + np.einsum("nij,nj->ni", axis, delta.clip(-0.5, 0.5))


def shortest(first, second, u, v):
    s = first
    for _ in range(5):
        t = closest(s, second, v)
        s = closest(t, first, u)
    return t - s


def cap(v, length):
    return v * np.minimum(1.0, length / np.maximum(1e-7, norm(v)))[:, None]


def slide(blocks, o, p, rays, base):
    arms = blocks[-2:]
    fps = p["fps"]
    eye = o[1]["projection"][:3]
    # Work along the camera rays. Use the last passes for contact and
    # separation only. Each projected correction is bounded in studs.
    iterations = 60
    rate, push, half, shrink, spin = 0.43, 3.4, 0.46, 0.039, 0.63
    for i in range(iterations + 12):
        (a, u), (b, v) = arms
        tip = (a - u[:, :, 2], b - v[:, :, 2])
        bridge = shortest(*tip, u, v)
        move = tip[1] - tip[0]
        bridge = bridge * np.maximum(0.0, 1.0 - 0.058 / np.maximum(1.0e-7, norm(bridge)))[:, None]
        pull = move * np.maximum(0.0, 1.0 - 0.91 / np.maximum(1.0e-7, norm(move)))[:, None]
        force = 0.52 * bridge + 0.28 * pull
        for j, ((c, r), (old, turn), ray) in enumerate(zip(arms, base, rays)):
            if i < iterations:
                step = 0.34 * rate * (1.0 - 0.8 * i / iterations)
                vec = tip[j] - eye
                miss = dot(vec, ray)[:, None] * ray - vec
                extra = (1 - 2 * j) * force
                diff = tip[j] - (old - turn[:, :, 2])
                action = (
                    push * extra
                    + 1.48 * miss
                    - shrink * diff
                    + 1.34 * (smooth(diff, 0.038, fps) - diff)
                )
                local = tip[j] - blocks[0][0]
                depth = smooth(local, 0.053, fps) - local
                action += 4.4 * dot(depth, ray)[:, None] * ray
                d = cap(step * action, 0.152)
                axis = r[:, :, 2]
                # Keep the upper end attached as the cuff takes up depth.
                turn_by = axis - turn[:, :, 2]
                aim = (
                    axis
                    - spin * d
                    - 0.25 * (c + axis - old - turn[:, :, 2])
                    + step * (smooth(turn_by, 0.038, fps) - turn_by)
                )
                aim += step * 2.6 * (smooth(axis, 0.053, fps) - axis)
                upright = unit(aim)
                start = turn[:, :, 2]
                direction = turn[:, :, 0]
                x = (
                    direction
                    - (start + upright)
                    * (dot(direction, upright) / np.maximum(1.0 + dot(start, upright), 0.15))[
                        :, None
                    ]
                )
                r[:] = frame(x, upright)
                c[:] = tip[j] + d + upright
            for (x, q), size in zip(blocks[1:4], (HEAD, HALF, HALF)):
                g, n = separate(x, q, size, c, r, HALF)(x, c)
                c += n * np.maximum(-0.13 - g, 0.0)[:, None]
            (x, q) = blocks[0]
            g, n = separate(x, q, CHEST, c, r, HALF)(x, c)
            c += n * (np.clip(g, -half, -0.016) - g)[:, None]
            c[:, 2] = np.maximum(np.abs(r[:, 2]) @ HALF, c[:, 2])
        g, n = separate(a, u, HALF, b, v, HALF)(a, b)
        delta = n * (0.5 * np.maximum(0.0, -0.119 - g))[:, None]
        a -= delta
        b += delta
    return arms


def faces(arms):
    (x, r), (y, q) = arms
    return norm(shortest(x - r[:, :, 2], y - q[:, :, 2], r, q))


def verify(parts, before, rays, eye, w):
    # Do not spend good timing or a sound shoulder to force a grip.
    arms = parts[-2:]
    active = w > 0.0
    old = faces(before)
    new = faces(arms)
    if new[active].max() > 0.235 or new[active].mean() > 0.58 * old[active].mean():
        return False
    distances = []
    for j, ((c, r), (x, u), ray) in enumerate(zip(arms, before, rays)):
        if not np.isfinite(c).all() or not np.isfinite(r).all() or np.linalg.det(r).min() < 0.999:
            return False
        v = c - r[:, :, 2]
        prev = x - u[:, :, 2]
        if norm(v - prev).max() > 0.93:
            return False
        err = []
        for pos in (prev, v):
            d = pos - eye
            err.append(norm(d - dot(d, ray)[:, None] * ray))
        if np.max(err[1] - err[0]) > 0.19:
            return False
        distances.append(err)
        for degree in (1, 2):
            now = norm(np.diff(v, n=degree, axis=0))
            then = norm(np.diff(prev, n=degree, axis=0))
            if now.max() > 1.08 * then.max() + 0.018 or now.mean() > 1.09 * then.mean() + 0.002:
                return False
        for k, ((b, q), size) in enumerate(
            zip(parts[:4] + [arms[1 - j]], (CHEST, HEAD, HALF, HALF, HALF))
        ):
            g = separate(b, q, size, c, r, HALF)(b, c)[0][active]
            if k == 0 and (g.min() < -0.55 or g.max() > 0.02) or k > 0 and g.min() < -0.16:
                return False
        if np.min(c[active, 2] - np.abs(r[active, 2]) @ HALF) < -0.017:
            return False
    olderr, err = np.mean(distances, axis=(0, 2))
    return err <= olderr + 0.007


def guide(mid, chest, crown, head, blocks, observed, plan):
    n = len(mid)
    if not swing(observed, plan, n):
        return []
    fps = plan["fps"]
    before = blocks[2:]
    bad = faces(before) > 0.28
    w = np.zeros(n)
    for a, b in intervals(bad):
        if b - a < max(3, round(0.16 * fps)):
            continue
        distance = np.maximum(a - np.arange(n), np.arange(n) - b + 1)
        w = np.maximum(w, np.clip(1.0 - distance / max(2, round(0.22 * fps)), 0.0, 1.0))
    if not w.any():
        return []
    w = w * w * (3.0 - 2.0 * w)
    rays = []
    for name in ("right_wrist", "left_wrist"):
        rays.append(
            np.array(
                [
                    sightline(
                        np.asarray(observed[f]["projection"]),
                        plan["aspect"],
                        observed[f]["uv"][name],
                    )[0]
                    for f in range(1, n + 1)
                ]
            )
        )
    trial = [(mid, chest), (crown, head), *blocks[:2]] + [(c.copy(), r.copy()) for c, r in before]
    try:
        arms = slide(trial, observed, plan, rays, before)
        for (c, r), (x, u) in zip(arms, before):
            c[:] = x + w[:, None] * (c - x)
            for k in range(n):
                r[k] = between(u[k], r[k], w[k])
        if not verify(trial, before, rays, observed[1]["projection"][:3], w):
            return []
    except ValueError:
        return []
    for (c, r), (x, u) in zip(before, arms):
        c[:], r[:] = x, u
    return [(a + 1, b) for a, b in intervals(w > 0.0)]


def windup(angle, width, neutral, observed, plan, back):
    """Let the chest lead from the loaded side while the head tracks the play.

    In a front view, nose direction alone can face the intended target
    throughout a two-hand swing. Only use the grip if it crosses the full
    body, the shoulders stay frontal and it lasts through the follow-through.
    """
    if back[1] < 0.9 or not swing(observed, plan, len(angle)):
        return angle
    fps = plan["fps"]
    keys = ("right_wrist", "left_wrist", "hip", "neck")
    x = np.array([[row["uv"][k][0] for k in keys] for _, row in sorted(observed.items())])
    side = smooth((x[:, :2].mean(1) - x[:, 2:].mean(1)) * plan["aspect"] / neutral, 0.05, fps)
    lo, hi = np.argmin(side), np.argmax(side)
    first, last = sorted([lo, hi])
    if side[lo] > -0.38 or side[hi] < 0.38 or last - first < 0.18 * fps or last - first > 1.6 * fps:
        return angle
    if np.median(width) < 0.43 * neutral or np.min(width) < 0.18 * neutral:
        return angle
    target = np.sign(side[first]) * np.arccos(np.clip(width / (0.83 * neutral), 0.55, 1.0))
    centre = first + np.argmin(np.abs(side[first:last]))
    radius = max(1, 0.22 * fps)
    w = np.clip((centre + radius - np.arange(len(side))) / (2 * radius), 0.0, 1.0)
    # Long approaches should retain their independently observed orientation.
    w *= np.clip((np.arange(len(w)) - first + 2.0 * fps) / (0.45 * fps), 0.0, 1.0)
    return angle + 0.76 * w * w * (3.0 - 2.0 * w) * (target - angle)
