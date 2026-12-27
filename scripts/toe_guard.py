"""Test complete footprint adjustments before writing any channels."""

import numpy as np
from capture_rig import dot, separate, clearance, CHEST, HEAD, HALF, PARTS
from capture_support import norm
from path_bridge import between, ramp


def safe(mid, chest, crown, head, blocks, before, data, plan, support):
    n = len(mid)
    fps = plan["fps"]
    ratio = np.ones((n, 2))
    immutable = np.zeros(n, bool)
    for a, b in plan.get("holds", ()):
        immutable[a - 1 : b] = True
    for k in plan.get("pins", ()):
        immutable[k - 1] = True
    for flight in plan.get("flights", ()):
        a, b = flight["from"], flight["to"]
        immutable[max(0, a - 3) : min(n, b + 2)] = True
    ratio[immutable] = 0.0
    trials = []
    for j, (c, r) in enumerate(blocks[:2]):
        p, u = before[j]
        sole, tip, ray, origin, weight, contact, anchors = data[j]
        correction = c - r[:, :, 2] - tip
        # Keep the same two horizontal coordinates across a loaded footing.
        for a, e, at in anchors:
            correction[a:e, :2] = np.median(correction[a:e, :2], axis=0)
        trials.append((r.copy(), correction))
    radius = max(2, round(0.086 * fps))

    def restrict():
        # One weight over the whole print keeps the two horizontal
        # coordinates identical. Taper the free frames on either side.
        for _ in range(2):
            ramp(ratio, radius)
            for j, d in enumerate(data):
                for a, e, _ in d[-1]:
                    ratio[a:e, j] = ratio[a:e, j].min()

    restrict()
    for step in range(16):
        flags = np.zeros_like(ratio, bool)
        for j, (c, r) in enumerate(blocks[:2]):
            p, u = before[j]
            sole, tip, ray, origin, weight, contact, anchors = data[j]
            trial, offset = trials[j]
            w = ratio[:, j]
            r[:] = trial
            for i in np.flatnonzero((w > 0) & (w < 0.999999)):
                r[i] = between(u[i], trial[i], w[i])
            c[:] = tip + offset * w[:, None] + r[:, :, 2]
            height = clearance(c, r, HALF)
            c[:, 2] += np.where(
                contact | (sole < 0.022),
                -height,
                np.clip(height, np.maximum(0, sole - 0.055), sole + 0.079) - height,
            )
            r[w == 0] = u[w == 0]
            c[w == 0] = p[w == 0]
            end = c - r[:, :, 2]
            bad = flags[:, j]
            old = separate(mid, chest, CHEST, p, u, HALF)(mid, p)[0]
            now = separate(mid, chest, CHEST, c, r, HALF)(mid, c)[0]
            bad |= (now > np.maximum(0.016, old + 0.001)) | (now < np.minimum(-0.555, old - 0.001))
            for x, y, q in ((crown, head, HEAD), (*blocks[2], HALF), (*blocks[3], HALF)):
                gap = separate(x, y, q, c, r, HALF)(x, c)[0]
                bad |= gap < -0.152
            for base, current in ((tip, end), (p + u[:, :, 2], c + r[:, :, 2])):
                old = norm(np.diff(base, n=2, axis=0))
                new = norm(np.diff(current, n=2, axis=0))
                poor = (new > np.maximum(old + 0.085, 0.175)) & (new > old * 1.18)
                for k in range(3):
                    bad[k : n + k - 2] |= poor

            def cost(v):
                delta = v - origin
                return norm(delta - ray * dot(ray, delta)[:, None])

            before_error = cost(tip)
            after_error = cost(end)
            rel = after_error - before_error
            bad |= (rel > 0.113) & (weight > 0.35)
            for a, e, _ in anchors:
                if np.sum((rel * weight)[a:e]) > 0.02:
                    bad[a:e] = True
        a, u = blocks[0]
        b, v = blocks[1]
        peer = separate(a, u, HALF, b, v, HALF)(a, b)[0] < -0.151
        flags |= peer[:, None]
        flags &= ratio > 0
        if not flags.any():
            for note in support:
                j = PARTS.index(note["part"])
                f = note["from"] - 1
                q, r = blocks[j]
                note["at"] = (q[f, :2] - r[f, :2, 2]).round(6).tolist()
            return ratio
        ratio[flags] *= 0.56 if step < 8 else 0.0
        ratio[ratio < 0.047] = 0.0
        restrict()
    for (c, r), (x, u) in zip(blocks[:2], before):
        c[:] = x
        r[:] = u
    return np.zeros_like(ratio)
