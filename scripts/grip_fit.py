"""Keep projected hand arcs while the two rigid sleeves negotiate a grip."""

import numpy as np
from capture_rig import separate, dot, HALF, CHEST, HEAD
from capture_support import smooth, norm
from camera_reach import sightline


def aim(mid, chest, crown, head, blocks, observed, plan, *, pair_overlap=0.125):
    n = len(mid)
    fps = plan["fps"]
    base = [p.copy() for p, r in blocks[2:]]
    data = []
    for j, (c, u) in enumerate(blocks[2:]):
        mark = ("right", "left")[j] + "_wrist"
        ray = np.zeros((n, 3))
        origin = np.zeros_like(ray)
        weight = np.zeros((n, 1))
        tip = c - u[:, :, 2]
        for f, d in observed.items():
            if mark not in d["uv"] or mark in d.get("discounted", {}):
                continue
            sight, delta = sightline(np.asarray(d["projection"]), plan["aspect"], d["uv"][mark])
            ray[f - 1] = sight
            origin[f - 1] = d["projection"][:3]
            weight[f - 1] = min(1, 0.40 / max(norm(delta(tip[f - 1])), 1.0e-5))
        others = [
            (x, separate(x, r, size, c, u, HALF))
            for x, r, size in (
                (crown, head, HEAD),
                (*blocks[0], HALF),
                (*blocks[1], HALF),
            )
        ]
        data.append((ray, origin, weight, separate(mid, chest, CHEST, c, u, HALF), others))
    pair = separate(*blocks[2], HALF, *blocks[3], HALF)
    for i in range(30):
        for j, (c, u) in enumerate(blocks[2:]):
            ray, origin, w, seam, others = data[j]
            if i < 20:
                # Penalise movement perpendicular to the sight line most strongly.
                # Ease out of the solve as the two cuffs approach each other.
                gap = c - u[:, :, 2] - origin
                correction = (ray * dot(gap, ray)[:, None] - gap) * w
                offset = c - base[j]
                smoothness = smooth(offset, 0.024, fps) - offset
                step = 0.36 * (1 - i / 22)
                c += step * (correction - 0.12 * offset + 1.4 * smoothness)
            for p, plane in others:
                g, d = plane(p, c)
                c += d * np.maximum(-0.133 - g, 0.0)[:, None]
            g, d = seam(mid, c)
            c -= d * (np.minimum(g + 0.455, 0) + np.maximum(g + 0.009, 0.0))[:, None]
            c[:, 2] = np.maximum(c[:, 2], np.abs(u[:, 2]) @ HALF)
        a, b = blocks[2][0], blocks[3][0]
        g, d = pair(a, b)
        shift = 0.5 * d * np.maximum(-pair_overlap - g, 0.0)[:, None]
        a -= shift
        b += shift
    restore = np.zeros(n, bool)
    for j, (c, u) in enumerate(blocks[2:]):
        ray, origin, w, seam, others = data[j]
        g, d = seam(mid, c)
        restore |= (g > 0.02) | (g < -0.54) | (norm(c - base[j]) > 0.55)
        for p, plane in others:
            restore |= plane(p, c)[0] < -0.163
    for j, (c, u) in enumerate(blocks[2:]):
        c[restore] = base[j][restore]
