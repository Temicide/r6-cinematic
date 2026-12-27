"""Fold one trailing leg beneath a low reach without moving the support."""

import numpy as np
from capture_support import norm, smooth, intervals, unit
from capture_rig import frame, HALF
from path_bridge import between


def kneeling(observed, plan, hold):
    """Require agreement over time. A single bent knee is not a kneel."""
    n, fps = len(hold), plan["fps"]
    if (
        not plan.get("fit_travel")
        or plan.get("advancing")
        or plan.get("flights")
        or plan.get("pins")
        or plan.get("holds")
        or n < fps * 0.75
        or len(observed) < 0.86 * n
        or any(c != 1 for c in plan.get("cuts", ()))
    ):
        return []
    ticks = np.array(sorted(observed)) - 1
    rows = [observed[i + 1] for i in ticks]
    if any(r.get("corrected") or r.get("identity_review") or "projection" not in r for r in rows):
        return []
    if not np.allclose([r["projection"] for r in rows], rows[0]["projection"], rtol=0, atol=1e-5):
        return []
    keys = ("hip", "neck", "right_knee", "left_knee", "right_ankle", "left_ankle")
    uv = np.full((n, len(keys), 2), np.nan)
    uv[ticks] = np.array([[r["uv"].get(k, (np.nan, np.nan)) for k in keys] for r in rows]) * [
        plan["aspect"],
        1,
    ]
    visible = np.isfinite(uv).all((1, 2))
    if visible.sum() < 0.60 * n:
        return []
    size = np.percentile(norm(uv[visible, 1] - uv[visible, 0]), 80)
    if size < 0.08:
        return []
    uv /= size
    low = uv[:, 4:, 1].max(1)
    h = low[:, None] - uv[:, :, 1]
    upright = np.percentile(h[visible, 0], 86)
    if upright < 1.23:
        return []
    near = (
        visible
        & (h[:, 0] < min(1.09, 0.70 * upright))
        & (h[:, 0] > 0.4)
        & (h[:, 1] - h[:, 0] > 0.5)
    )
    folds = []
    for j in range(2):
        # Low hip, long fixed partner and one shin almost horizontal.
        toe = uv[:, 4 + j, 0] - uv[:, 5 - j, 0]
        deep = (
            (h[:, 2 + j] - h[:, 4 + j] < 0.32)
            & (h[:, 3 - j] - h[:, 5 - j] > 0.36)
            & (abs(toe) > 0.34)
        )
        for a, b in intervals(near & (hold[:, 1 - j] > 0.99) & (hold[:, j] < 0.01)):
            if b - a < max(4, round(fps * 0.26)):
                continue
            votes = deep[a:b]
            if votes.sum() < max(0.36 * (b - a), fps * 0.16):
                continue
            side = np.sign(toe[a:b][votes])
            if abs(side.mean()) < 0.88 or np.median(h[a:b, 0]) > 0.95:
                continue
            folds.append((a, b, j))
    return sorted(folds)


def strength(n, fps, folds):
    w = np.zeros(n)
    for a, b, j in folds:
        w[a:b] = 1.0
    return np.minimum(1.0, 1.06 * smooth(w, 0.085, fps))


def trail(mid, chest, blocks, hold, folds, fps, observed, plan):
    from camera_reach import sightline

    n = len(mid)
    flat = unit(chest[:, :, 1] * [1.0, 1.0, 0.0])
    across = np.cross(flat, [0.0, 0.0, 1.0])
    stamps = []
    for a, b, j in folds:
        c, r = blocks[j]
        band = np.arange(a, b)
        low = band[mid[a:b, 2] < 2.01]
        low = low[(low >= a + round(0.14 * fps)) & (low <= b - 1 - round(0.18 * fps))]
        if len(low) < max(3, round(0.14 * fps)):
            continue
        lo, hi = low[0], low[-1] + 1
        if np.min(norm(across[low])) < 0.99 or hi - lo != len(low):
            continue
        # Use the hip at the bottom of the reach, before the shoulders
        # rotate out of the crouch. Keep the shin in stage space.
        forward = unit(np.median(flat[lo:hi], axis=0))
        if norm(forward) < 0.99 or (flat[lo:hi] @ forward).min() < 0.67:
            continue
        right = np.cross(forward, [0.0, 0.0, 1.0])
        hip = mid - chest[:, :, 2] + (0.5 - j) * across
        rest = np.median(hip[lo:hi], axis=0) - 1.12 * forward
        name = ("right_ankle", "left_ankle")[j]
        positions = []
        for k in range(lo, hi):
            row = observed[k + 1]
            camera = np.array(row["projection"])
            ray = sightline(camera, plan["aspect"], row["uv"][name])[0]
            origin = camera[:3]
            positions.append(origin + ray * ((rest - origin) @ ray))
        hint = np.median(positions, axis=0)
        pull = hint[:2] - rest[:2]
        rest[:2] += pull * min(1.0, 0.35 / max(1e-5, norm(pull)))
        # Let a dragging heel move. Require a tight cluster for a new print.
        fixed = np.percentile(norm(np.array(positions)[:, :2] - hint[:2]), 88) < 0.245
        if fixed:
            stamps.append((int(lo), int(hi), j))
        base = frame(right, forward)
        ticks = np.arange(n)
        fade = max(2, round(0.19 * fps))
        w = np.clip(1.0 - np.maximum(lo - ticks, ticks - hi + 1) / fade, 0.0, 1.0)
        w[hold[:, j] > 0.99] = 0.0
        w[:lo] = np.minimum(w[:lo], np.clip((ticks[:lo] - a + 1) / max(1, lo - a + 1), 0, 1))
        w = w * w * (3.0 - 2.0 * w)
        for k in np.flatnonzero(w > 0.0):
            begin = c[k].copy() - r[k, :, 2]
            r[k] = between(r[k], base, w[k])
            move = rest.copy()
            if not fixed and lo <= k < hi:
                move[:2] += (positions[k - lo][:2] - hint[:2]) * 0.5
            c[k] = begin + w[k] * (move - begin) + r[k, :, 2]
            c[k, 2] = np.abs(r[k, 2]) @ HALF
    return stamps


def choose(px, side):
    from itertools import product
    from played_arc import HALVES
    from capture_rig import separate

    n = len(px)
    source = px[:, 4, :3, 3]
    rotation = px[:, 4, :3, :3]
    s = np.linspace(0.0, 1.0, n)
    level = np.sin(np.pi * s)
    right = px[:, 0, :3, 0] * [1, 1, 0] * side
    fwd = px[:, 0, :3, 1] * [1, 1, 0]
    right = unit(np.mean(right, axis=0))
    fwd = unit(np.mean(fwd, axis=0))
    if norm(right) < 0.98 or norm(fwd) < 0.98:
        return
    # Slow the hinge near the heel and the knee. Move around the loaded hip in depth.
    ease = np.array([s, s * s * (3.0 - 2.0 * s), s + 0.17 * level, s - 0.17 * level])
    bend = np.stack([[between(rotation[0], rotation[-1], t) for t in q] for q in ease])
    params = np.array(
        list(
            product(
                range(4),
                range(4),
                [0.4, 0.55, 0.7, 0.85, 1.0],
                [0.0, -0.18, -0.38],
                [-0.24, 0, 0.24],
            )
        )
    )
    p, q, lateral, lead, bank = params.T
    poses = bend[p.astype(int)]
    target = unit(poses[:, :, :, 2] + bank[:, None, None] * right * level[None, :, None])
    yaw = frame(poses[:, :, :, 0], target)
    tau = ease[q.astype(int)][:, :, None]
    pos = (1.0 - tau) * source[0] + tau * source[-1]
    pos += level[None, :, None] * (lateral[:, None, None] * right + lead[:, None, None] * fwd)
    pos[:, :, 2] = np.abs(yaw[:, :, 2]) @ HALF
    N = len(pos)

    def gap(x):
        q = np.broadcast_to(px[:, x], (N, n, 4, 4)).reshape(-1, 4, 4)
        a = q[:, :3, 3]
        b = pos.reshape(-1, 3)
        return separate(a, q[:, :3, :3], HALVES[x], b, yaw.reshape(-1, 3, 3), HALF)(a, b)[
            0
        ].reshape(N, n)

    seam = gap(0)
    peers = np.min([gap(k) for k in (1, 2, 3, 5)], axis=0)
    tip = pos - yaw[:, :, :, 2]
    distances = norm(np.diff(pos, axis=1))
    tipdist = norm(np.diff(tip, axis=1))
    score = 3 * distances.max(1) + 2 * tipdist.max(1) + np.mean(distances * distances, axis=1)
    score += np.mean(norm(np.diff(pos, 2, axis=1)), axis=1) * 0.8 + np.mean(
        norm(np.diff(tip, 2, axis=1)), axis=1
    )
    score += (
        50.0 * np.maximum(0.0, -0.57 - seam.min(1))
        + 50.0 * np.maximum(0.0, seam.max(1) - 0.01)
        + 70.0 * np.maximum(0.0, -0.145 - peers.min(1))
    )
    i = np.argmin(score)

    if seam[i].min() < -0.58 or seam[i].max() > 0.012 or peers[i].min() < -0.148:
        return
    if not np.isfinite(score[i]) or np.linalg.det(yaw[i]).min() < 0.999:
        return
    old_end = source - rotation[:, :, 2]
    motion = norm(np.diff(source, axis=0))
    toe = norm(np.diff(old_end, axis=0))
    if distances[i].max() > motion.max() or tipdist[i].max() > toe.max() * 0.89:
        return
    if norm(np.diff(tip[i], 2, axis=0)).max() > norm(np.diff(old_end, 2, axis=0)).max():
        return
    return pos[i], yaw[i]


def bridge(mid, chest, crown, head, blocks, hold, folds, fps):
    """Recheck entry to a kneel after support and collision solving."""
    for a, b, j in folds:
        c, r = blocks[j]
        stamps = [(lo, hi) for lo, hi in intervals(hold[:, j] > 0.999) if a <= lo and hi <= b]
        if not stamps:
            continue
        lo = stamps[0][0]
        prior = np.flatnonzero(hold[:a, j] > 0.999)
        if not len(prior) or not 3 <= lo - prior[-1] <= 0.29 * fps:
            continue
        region = slice(prior[-1], lo + 1)
        if norm(np.diff(c[region], axis=0)).max() * fps < 12.0:
            continue
        parts = [(mid, chest), (crown, head), blocks[2], blocks[3], blocks[j], blocks[1 - j]]
        count = lo + 1 - prior[-1]
        px = np.zeros((count, 6, 4, 4))
        for i, (x, u) in enumerate(parts):
            px[:, i, :3, 3] = x[region]
            px[:, i, :3, :3] = u[region]
        try:
            option = choose(px, 1 if j == 0 else -1)
        except ValueError:
            continue
        if option is not None:
            inner = slice(prior[-1] + 1, lo)
            c[inner], r[inner] = [v[1:-1] for v in option]
