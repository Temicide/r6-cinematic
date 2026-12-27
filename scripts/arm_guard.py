"""Limit edits to improved shoulder, head or wrist intervals. Preserve anchors."""

import numpy as np
from capture_support import norm, unit, intervals
from capture_rig import dot, clearance, HALF, CHEST, HEAD, separate
from path_bridge import between, ramp


def flat(x, v):
    return x - dot(x, v)[:, None] * v


def loss(c, r, anchor, crown, radial, intent):
    local = np.einsum("nji,nj->ni", r, anchor - c)
    near = np.clip(local, [-0.50, -0.50, 0.08], [0.50, 0.50, 1.0])
    gap = norm(local - near)
    top = norm(local - [0.0, 0.0, 1.0])
    miss = np.maximum(gap - 0.406, np.minimum(gap - 0.221, 0.48 * (top - 1.017)))
    z = r[:, :, 2]
    across = flat(z, radial)
    at = np.clip(dot(crown - c, across) / np.maximum(dot(across, across), 1.0e-6), -1.0, 1.0)
    point = c + z * at[:, None] - crown
    front = np.clip((-dot(point, radial) - 0.08) / 0.66, 0.0, 1.0)
    mask = (
        intent
        * front
        * np.maximum(0.0, 0.683 - norm(flat(point, radial)))
        * np.clip((at + 0.82) * 2, 0.0, 1.0)
    )
    return np.maximum(miss, 0.0), mask


def importance(before, data, crown, head, radial, keep, fps):
    radius = max(2, round(0.085 * fps))
    influence = np.zeros_like(keep, float)
    for j, (c, r) in enumerate(before):
        mid, old, anchor, _, _, _, intent = data[j]
        miss, mask = loss(c, r, anchor, crown, radial, intent)
        moved = norm((c - r[:, :, 2]) - (mid - old[:, :, 2])) > 0.00001
        hidden = separate(crown, head, HEAD, c, r, HALF)(crown, c)[0] < -0.152
        active = (miss > 0.005) | (mask > 0.010) | moved | hidden
        for a, e in intervals(active & ~keep[:, j]):
            lo, hi = max(0, a - radius), min(len(c), e + radius)
            x = np.arange(lo, hi)
            w = 1.0 - np.maximum(0, np.maximum(a - x, x - e + 1)) / (radius + 1)
            influence[lo:hi, j] = np.maximum(influence[lo:hi, j], w * w * (3.0 - 2.0 * w))
        for a, e in intervals(keep[:, j]):
            lo, hi = max(0, a - radius), min(len(c), e + radius)
            x = np.arange(lo, hi)
            w = np.clip(np.maximum(a - x, x - e + 1) / radius, 0.0, 1.0)
            influence[lo:hi, j] *= w * w * (3.0 - 2.0 * w)
    return influence


def space(mid, chest, crown, head, blocks, c, r):
    seam = separate(mid, chest, CHEST, c, r, HALF)(mid, c)[0]
    fail = (seam > 0.009) | (seam < -0.522) | (clearance(c, r, HALF) < -0.003)
    for p, u, size in ((crown, head, HEAD), (*blocks[0], HALF), (*blocks[1], HALF)):
        fail |= separate(p, u, size, c, r, HALF)(p, c)[0] < -0.151
    return fail


def commit(mid, chest, crown, head, blocks, before, data, region, eye, keep, fps):
    """Accept a local change only where it passes on both arms, including both joins."""
    n = len(mid)
    radial = unit(crown - eye)
    target = []
    radius = max(2, round(0.088 * fps))
    for j, (c, r) in enumerate(blocks[2:]):
        p, u = before[j]
        _, _, anchor, _, end, ray, intent = data[j]
        base = p - u[:, :, 2]
        off = c - r[:, :, 2] - base
        hitch = norm(base - end) > 0.00001
        before_face = separate(crown, head, HEAD, p, u, HALF)(crown, p)[0]
        prior = (*loss(p, u, anchor, crown, radial, intent), before_face)
        hit = region[:, j]
        target.append((base, off, r.copy(), hitch, prior))
        for d, cap in (
            (norm(off), np.where(hitch, 1.4, 0.55)),
            (norm(flat(off, unit(base - eye))), np.where(hitch, 0.85, 0.075)),
        ):
            hit[:] = np.minimum(hit, cap / np.maximum(d, 1.0e-6))
        hit[keep[:, j]] = 0.0
        ramp(hit, radius)
    # Check both arms together, including the joins to unmodified curves.
    # Ease the correction out around a failed constraint and test again.
    for iteration in range(14):
        fail = np.zeros_like(region, bool)
        for j, (c, r) in enumerate(blocks[2:]):
            p, u = before[j]
            _, _, anchor, _, end, ray, intent = data[j]
            base, off, tr, hitch, (old, cover, face) = target[j]
            hit = region[:, j]
            r[:] = tr
            for i in np.flatnonzero((hit > 0) & (hit < 0.999999)):
                r[i] = between(u[i], tr[i], hit[i])
            c[:] = base + off * hit[:, None] + r[:, :, 2]
            c[hit == 0] = p[hit == 0]
            r[hit == 0] = u[hit == 0]
            bad = fail[:, j]
            bad |= space(mid, chest, crown, head, blocks, c, r)
            new, mask = loss(c, r, anchor, crown, radial, intent)
            bad |= (new > old + 0.021) | (mask > cover + 0.065)
            debt = np.maximum(-0.136 - face, 0.0)
            for a, e in intervals(hit > 0):
                area = slice(a, e)
                improvement = np.sum((old - new + 0.55 * (cover - mask) + 2.0 * debt)[area])
                if improvement < 0.003 and not hitch[area].any():
                    bad[area] = True
            for source, take, tolerance in (
                (base, c - r[:, :, 2], 0.13),
                (p + u[:, :, 2], c + r[:, :, 2], 0.165),
            ):
                acc = norm(np.diff(take, n=2, axis=0))
                was = norm(np.diff(source, n=2, axis=0))
                excess = (acc > np.maximum(was + tolerance, 0.231)) & (acc > was * 1.18)
                for k in range(3):
                    bad[k : n + k - 2] |= excess
        a, u = blocks[2]
        b, v = blocks[3]
        peer = separate(a, u, HALF, b, v, HALF)(a, b)[0] < -0.151
        fail |= peer[:, None]
        fail &= region > 0
        if not fail.any():
            return
        region[fail] *= 0.44 if iteration < 5 else 0.0
        region[region < 0.05] = 0.0
        ramp(region, radius)
    for (c, r), (p, w) in zip(blocks[2:], before):
        c[:] = p
        r[:] = w
