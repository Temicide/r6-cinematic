"""Check the corners of two loaded shoes as a second foot takes weight."""

import numpy as np
from capture_rig import PARTS, CHEST, HALF, HEAD, separate
from capture_support import norm
from path_bridge import between
from print_roll import angles


def dense(c, r):
    samples = np.arange(4 * len(c) - 3) * 0.25
    k = np.minimum(samples.astype(int), len(c) - 2)
    w = samples - k
    return (
        c[k] + (c[k + 1] - c[k]) * w[:, None],
        np.array([between(r[a], r[a + 1], t) for a, t in zip(k, w)]),
    )


def gap(a, b, size=HALF):
    return separate(*a, HALF, *b, size)(a[0], b[0])[0]


def inside(mid, chest, crown, head, blocks, observed, plan, support):
    if (
        plan.get("flights")
        or plan.get("plants")
        or plan.get("motion_reader")
        or plan["fps"] < 20
        or any(k != 1 for k in plan.get("cuts", ()))
    ):
        return []
    n = len(mid)
    result = []
    for rec in support:
        j = PARTS.index(rec["part"])
        if j > 1:
            continue
        i = rec["from"] - 1
        if i < 4 or i + 4 >= n or rec["to"] - i < 4:
            continue
        if not any(
            q["part"] == PARTS[1 - j] and q["from"] <= i - 2 and q["to"] >= i + 3 for q in support
        ):
            continue
        s = slice(i - 3, i + 4)
        if any(i - 2 <= f <= i + 4 for f in plan.get("pins", ())):
            continue
        if any(b >= i - 2 and a <= i + 4 for a, b in plan.get("holds", ())):
            continue
        if any(
            f not in observed or observed[f].get("corrected") or observed[f].get("method") != "2d"
            for f in range(i - 2, i + 5)
        ):
            continue
        c, r = blocks[1 - j]
        x, R = blocks[j]
        base = dense(c[s], r[s])
        other = dense(x[s], R[s])
        prior = gap(base, other)
        if prior[::4].min() < -0.176 or prior.min() > -0.176:
            continue
        obstacles = [
            (dense(v[s], u[s]), size)
            for v, u, size in (
                (mid, chest, CHEST),
                (crown, head, HEAD),
                (*blocks[2], HALF),
                (*blocks[3], HALF),
            )
        ]
        # Pivot the loaded leg about its own bottom face. Check existing
        # marks at both ends, both soles, the hip attachment and the arms.
        best = None
        energy = np.inf
        from itertools import product
        from turn_wrist import change

        # Opposite signs visit both senses of every edge, corner and face.
        for direction in product((-1, -0.5, 0, 0.5, 1), repeat=3):
            if direction <= (0, 0, 0) or max(map(abs, direction)) < 1:
                continue
            axis = np.asarray(direction) / norm(direction)
            for sign in [-1, 1]:
                for degree in [1.5, 3.0, 4.5]:
                    if degree >= energy:
                        continue
                    theta = np.radians(degree * sign) * np.array([0, 0.2, 0.7, 1.0, 0.7, 0.2, 0.0])
                    b = r[s] @ change(theta[:, None] * axis)
                    a = c[s] - r[s, :, 2] + b[:, :, 2]
                    a[:, 2] = np.abs(b[:, 2]) @ HALF
                    a[[0, -1]] = c[s][[0, -1]]
                    if (
                        norm(a - c[s]).max() > 0.075
                        or np.max(angles(b)) > np.max(angles(r[s])) + 0.016
                    ):
                        continue
                    moved = dense(a, b)
                    if gap(moved, other).min() < -0.165:
                        continue
                    if (moved[0][:, 2] - np.abs(moved[1][:, 2]) @ HALF).min() < -0.014:
                        continue
                    hip = gap(moved, *obstacles[0])
                    if hip.max() > 0.015 or hip.min() < -0.54:
                        continue
                    if any(np.min(gap(moved, *q)) < -0.159 for q in obstacles[1:]):
                        continue
                    cost = degree + 9.0 * norm(np.diff(a, n=2, axis=0)).max()
                    if cost < energy:
                        best, energy = (a, b), cost
        if best is not None:
            c[s], r[s] = best
            result.append((PARTS[1 - j], int(i - 1), int(i + 3)))
    return result
