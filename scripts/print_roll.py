"""Revisit a reversing thigh while the sole remains planted."""

import numpy as np
from capture_rig import PARTS, CHEST, HALF, HEAD, separate
from capture_support import norm
from path_bridge import between


def angles(r):
    return np.arccos(np.clip(0.5 * (np.einsum("nij,nij->n", r[1:], r[:-1]) - 1), -1.0, 1.0))


def reverse(r, fps):
    speed = angles(r)
    delta = np.diff(r, axis=0).reshape(len(r) - 1, 9)
    length = norm(delta)
    dot = (delta[1:] * delta[:-1]).sum(1)
    return 1 + np.flatnonzero(
        (np.minimum(speed[:-1], speed[1:]) > np.radians(max(7.0, 330 / fps)))
        & (np.maximum(speed[:-1], speed[1:]) > np.radians(max(12.0, 605 / fps)))
        & (dot < -0.42 * length[:-1] * length[1:])
    )


def energy(q):
    turns = angles(q)
    return np.max(turns) + 0.5 * norm(np.diff(q.reshape(len(q), 9), n=2, axis=0)).max()


def repair(mid, chest, crown, head, blocks, observed, plan, support):
    n = len(mid)
    fps = plan["fps"]
    if fps < 20 or n < 5:
        return
    safe = np.ones(n, bool)
    for a, b in plan.get("holds", ()):
        safe[a - 1 : b] = False
    for f in plan.get("pins", ()):
        safe[f - 1] = False
    for f, row in observed.items():
        if row.get("corrected") or row.get("method") == "marks":
            safe[f - 1] = False
    for t in plan.get("flights", ()):
        safe[max(0, t["from"] - 2) : t["to"] + 1] = False
    for record in support:
        j = PARTS.index(record["part"])
        if j > 1:
            continue
        a, b = record["from"] - 1, record["to"]
        if b - a < 5:
            continue
        c, r = blocks[j]
        other = [(crown, head, HEAD)] + [
            (*pair, HALF) for side, pair in enumerate(blocks) if side != j
        ]
        for i in a + reverse(r[a:b], fps):
            if not safe[i] or 1 not in reverse(r[i - 1 : i + 2], fps):
                continue
            # The failure is often a single alternative chosen by the box
            # separation pass. Test the arc along the same loaded sole.
            low = max(a, i - 4)
            high = min(b, i + 5)
            base = energy(r[low:high])
            best = base * 0.80
            choice = None
            for left, right in [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3)]:
                start, end = i - left, i + right
                sl = slice(start + 1, end)
                if start < a or end >= b or not safe[sl].all():
                    continue
                tangents = np.asarray(
                    [between(r[start], r[end], k / (end - start)) for k in range(1, end - start)]
                )
                x = c[sl] - r[sl, :, 2] + tangents[:, :, 2]
                x[:, 2] = np.abs(tangents[:, 2]) @ HALF
                if norm(x - c[sl]).max() > 0.50:
                    continue

                def test(v, w, extent):
                    return separate(v[sl], w[sl], extent, x, tangents, HALF)(v[sl], x)[0]

                seam = test(mid, chest, CHEST)
                if seam.min() < -0.54 or seam.max() > 0.012:
                    continue
                if any(np.min(test(*p)) < -0.151 for p in other):
                    continue
                trial = r[low:high].copy()
                trial[start - low + 1 : end - low] = tangents
                cost = energy(trial) + 0.006 * (end - start)
                if cost < best:
                    choice = sl, x, tangents
                    best = cost
            if choice is not None:
                sl, x, tangents = choice
                r[sl] = tangents
                c[sl] = x
                plan.setdefault("settled_rolls", []).append(
                    (PARTS[j], int(sl.start + 1), int(sl.stop))
                )
