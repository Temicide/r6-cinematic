"""A loaded foot can stay put while its thigh changes direction in one frame.

Test a short continuous roll through release. Rotate about the shoe, keeping the
horizontal end and each original floor clearance. Verify both joins and alternate
views before accepting an edit. Leave flights, hand keys and holds alone.
"""

import numpy as np
from capture_rig import HALF, CHEST, HEAD, PARTS
from capture_support import norm
from path_bridge import between
from print_roll import angles
from rig_clearance import gap, fraction, upper_gap
from seat_sleeve import matrices
from sole_corner import dense
from turn_wrist import change


def footprint(pair):
    c, r = pair
    return c[:, 2] - abs(r[:, 2]) @ HALF


def options(parts, j, a, b):
    span = slice(a, b + 1)
    c, r = parts[j]
    u = np.linspace(0.0, 1.0, b - a + 1)
    base = np.array([between(r[a], r[b], w) for w in u * u * (3 - 2 * u)])
    # A constant axis in stage space with a vanishing offset at both joins.
    grid = [-0.22, -0.12, 0, 0.12, 0.22]
    offsets = np.stack(np.meshgrid(grid, grid, grid), -1).reshape(-1, 3)
    curves = change((4 * u * (1 - u))[None, :, None] * offsets[:, None, :]) @ base
    n, m = curves.shape[:2]
    toe = c[span] - r[span, :, 2]
    floor = footprint((c[span], r[span]))
    loc = toe + curves[:, :, :, 2]
    loc[:, :, 2] = floor + abs(curves[:, :, 2]) @ HALF
    boxes = matrices((loc.reshape(-1, 3), curves.reshape(-1, 3, 3)))

    def extent(i):
        track = np.tile(matrices(tuple(x[span] for x in parts[i])), (n, 1, 1))
        return gap(boxes, HALF, track, CHEST if i == 0 else HALF).reshape(n, m)

    seam = extent(0)
    other = extent(5 - j)
    eligible = (seam[:, 1:-1].max(1) < -0.025) & (seam.min(1) > -0.44) & (other.min(1) > -0.166)
    if not eligible.any():
        return
    pelvis = parts[0][0][span] + parts[0][1][span] @ [0.5 * (5 - 2 * j), 0.0, -1.0]
    misfit = norm(loc + curves[:, :, :, 2] - pelvis)
    acceleration = norm(np.diff(loc, n=2, axis=1))
    distance = norm(loc - c[span])
    shift = norm(np.diff(loc - curves[:, :, :, 2], axis=1))
    height_error = abs(toe[:, 2] - (loc - curves[:, :, :, 2])[:, :, 2])
    loss = (
        0.82 * np.sum(misfit**2, 1)
        + 1.2 * np.sum(distance**2, 1)
        + 2.0 * np.sum(acceleration**2, 1)
        + 1.25 * misfit.max(1)
        + 3 * acceleration.max(1)
        + 3 * shift.max(1)
        + 5 * height_error.max(1)
    )
    for ix in np.argsort(np.where(eligible, loss, np.inf))[:5]:
        if not eligible[ix] or distance[ix].max() > 0.72 or height_error[ix].max() > 0.235:
            continue
        yield loc[ix], curves[ix], loss[ix] / m


def verified(before, trial, obstacles, fringe):
    c, r, _ = trial
    a, u = before
    full = np.concatenate([fringe[0][None], r, fringe[1][None]])
    change_rate = angles(full)
    peak = np.max(angles(u))
    if max(change_rate) > 0.69 * peak or np.max(norm(np.diff(c, n=2, axis=0))) > 0.86 * np.max(
        norm(np.diff(a, n=2, axis=0))
    ):
        return
    dense_pair = dense(c, r)
    if footprint(dense_pair).min() < -0.014:
        return
    leg = matrices(dense_pair)
    body = obstacles[0][0]
    if upper_gap(leg, body).max() > 0.025 or gap(leg, HALF, body, CHEST).min() < -0.49:
        return
    for other, size in obstacles[1:]:
        if gap(leg, HALF, other, size).min() < -0.17:
            return
    if (
        fraction(leg, body, CHEST, near=True).min() < 0.016
        or fraction(leg, body, CHEST).max() > 0.27
    ):
        return
    return max(change_rate) + 0.6 * max(norm(np.diff(c, n=2, axis=0))) + 0.24 * trial[2]


def repair(mid, chest, crown, head, blocks, observed, plan, support):
    rate = plan["fps"]
    n = len(mid)
    if (
        rate < 20
        or rate > 75
        or plan.get("flights")
        or plan.get("plants")
        or plan.get("motion_reader")
        or any(k != 1 for k in plan.get("cuts", ()))
    ):
        return []
    parts = [(mid, chest), (crown, head), *blocks]
    keep = np.zeros(n, bool)
    for low, high in plan.get("holds", ()):
        keep[low - 1 : high] = True
    for t in plan.get("pins", ()):
        keep[t - 1] = True
    for t, row in observed.items():
        if row.get("corrected") or row["method"] != "2d" or row.get("rechecked"):
            keep[t - 1] = True
    results = []
    for rec in support:
        name = rec["part"]
        if name not in PARTS[:2]:
            continue
        j = PARTS.index(name) + 2
        start, end = rec["from"] - 1, rec["to"]
        if end - start < 5:
            continue
        c, r = parts[j]
        steps = angles(r[start:end])
        peak = np.argmax(steps)
        hit = start + peak + 1
        if (
            steps[peak] < np.radians(max(19.0, 900.0 / rate))
            or end - hit > max(3, round(0.13 * rate))
            or hit - start < 2
        ):
            continue
        near = slice(hit - 1, end)
        margin = fraction(
            matrices((c[near], r[near])), matrices((mid[near], chest[near])), CHEST, near=True
        )
        if margin.min() > 0.013:
            continue
        best = None
        for pad in (max(2, round(0.055 * rate)), max(3, round(0.085 * rate))):
            a = max(start, hit - pad)
            b = min(n - 2, end - 1 + pad)
            if (
                a < 1
                or b < end + 1
                or keep[a : b + 1].any()
                or not all(t + 1 in observed for t in range(a, b + 1))
            ):
                continue
            if any(z["part"] == name and end < z["from"] <= b + 1 for z in support):
                continue
            span = slice(a, b + 1)
            others = [
                (matrices(dense(v[span], u[span])), (CHEST, HEAD, HALF)[min(2, i)])
                for i, (v, u) in enumerate(parts)
                if i != j
            ]
            for trial in options(parts, j, a, b):
                loss = verified((c[span], r[span]), trial, others, (r[a - 1], r[b + 1]))
                if loss is not None and (best is None or loss < best[0]):
                    best = (loss, trial, a, b)
        if best is not None:
            _, (position, rotation, _), a, b = best
            c[a + 1 : b] = position[1:-1]
            r[a + 1 : b] = rotation[1:-1]
            results.append((name, int(a + 2), int(b)))
    return results
