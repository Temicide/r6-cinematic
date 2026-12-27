"""Reseat a folded-back arm only if a low wrist path survives the occlusion.

R6 has no elbow. A wrist buried in a shoulder can fake a joint under an
orthographic lens. Keep two drawings on each end and the rest of the take
fixed. Infer a short hidden passage from the surrounding observed swing.
"""

import numpy as np

from arc_return import preserve
from camera_reach import sightline
from capture_support import intervals, norm
from rig_clearance import HALF, fraction, upper_gap
from turn_wrist import measure, solve, valid


def matrices(pair):
    locations, turns = pair
    m = np.tile(np.eye(4), (len(locations), 1, 1))
    m[:, :3, :3] = turns
    m[:, :3, 3] = locations
    return m


def evidence(observed, plan, side, span):
    """Keep an isolated reading between missing samples out of a hidden arc."""
    stem = ("right_", "left_")[side]
    keys = [stem + k for k in ("wrist", "elbow", "shoulder")] + ["neck", "hip"]
    fps = plan["fps"]
    aspect = plan["aspect"]
    points, cam = [], []
    for i in range(span.start, span.stop):
        row = observed.get(i + 1)
        if not row or row.get("projection") is None or row.get("corrected"):
            return
        raw = row["uv"]
        current = [raw.get(k, [np.nan] * 2) for k in keys]
        if keys[0] in row.get("discounted", {}) or "arm" in row.get("identity_review", ()):
            current[0] = [np.nan] * 2
        points.append(current)
        cam.append(row["projection"])
    uv = np.asarray(points, float)
    n = len(uv)
    v = uv * [aspect, 1.0]
    trunk = v[:, 4] - v[:, 3]
    lengths = norm(trunk)
    if (
        not np.isfinite(lengths).all()
        or np.min(lengths) < 0.065
        or np.min(trunk[:, 1] / lengths) < 0.62
    ):
        return
    if np.any(~np.isfinite(v[:, 2])):
        return
    wrist = (v[:, 0] - v[:, 2]) / lengths[:, None]
    elbow = (v[:, 1] - v[:, 2]) / lengths[:, None]
    seen = np.isfinite(wrist).all(1)
    isolated = seen & ~np.r_[True, seen[:-1]] & ~np.r_[seen[1:], True]
    seen &= ~isolated
    if not seen[:3].all() or not seen[-3:].all() or seen.mean() < 0.64:
        return
    if any(b - a > max(2, round(0.14 * fps)) for a, b in intervals(~seen)):
        return
    lo = elbow[:, 1]
    good = seen & np.isfinite(lo)
    if (
        good.sum() < 0.62 * n
        or np.mean(lo[good] > 0.19) < 0.72
        or np.mean(wrist[good, 1] > 0.52) < 0.72
    ):
        return
    # A reach above the shoulder, throw or purposeful change of direction
    # is outside this repair. Infer in shoulder-relative coordinates.
    if wrist[seen, 1].min() < 0.23 or norm(wrist[seen]).max() > 1.95:
        return
    for a, b in intervals(~seen):
        if norm(wrist[b] - wrist[a - 1]) > 0.60 or min(wrist[b, 1], wrist[a - 1, 1]) < 0.56:
            return
    for axis in range(2):
        wrist[:, axis] = np.interp(np.arange(n), np.flatnonzero(seen), wrist[seen, axis])
    if np.max(norm(np.diff(wrist, axis=0))) * fps > 14.0:
        return
    xy = (v[:, 2] + wrist * lengths[:, None]) / [aspect, 1.0]
    rays = np.array([sightline(np.asarray(c), aspect, p)[0] for c, p in zip(cam, xy)])
    hang = np.clip((wrist[:, 1] - 0.61) / 0.40, 0.0, 1.0) * np.clip(
        (0.72 - abs(wrist[:, 0])) / 0.45, 0.0, 1.0
    )
    return np.asarray(cam)[:, :3], rays, hang, seen


def repair(mid, chest, crown, head, blocks, observed, plan):
    rate = plan["fps"]
    n = len(mid)
    if not 18 <= rate <= 75 or n < 14 or any(k != 1 for k in plan.get("cuts", ())):
        return []
    parts = [(mid, chest), (crown, head), *blocks]
    anchor = preserve(n, observed, plan)
    torso = matrices(parts[0])
    changes = []
    for side, part in enumerate(("right_arm", "left_arm")):
        j = 4 + side
        last = 0
        depth = upper_gap(matrices(parts[j]), torso)
        for a, b in intervals(depth > 0.085):
            if depth[a:b].max() < 0.155 or b - a < max(2, round(0.04 * rate)):
                continue
            lo = max(0, a - round(0.30 * rate))
            hi = min(n, b + round(0.25 * rate))
            span = slice(lo, hi)
            if lo < last or a - lo < 4 or hi - b < 4 or hi - lo > 72 or anchor[span, side].any():
                continue
            obs = evidence(observed, plan, side, span)
            if obs is None:
                continue
            origins, rays, hanging, seen = obs
            subset = [(x[span], r[span]) for x, r in parts]
            sign = 1 - 2 * side
            before = measure(subset, j, origins, rays, sign)

            def misses(pair):
                c, r = pair
                return norm(np.cross(c - r[:, :, 2] - origins, rays))[seen]

            parts_slice = subset[j]
            trusted = misses(parts_slice)
            try:
                trial = solve(subset, j, origins, rays, sign, hanging, rate, reseat=True)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not all(np.isfinite(v).all() for v in trial):
                continue
            subset[j] = trial
            after = measure(subset, j, origins, rays, sign)
            current = misses(trial)
            if (
                after[0] > before[0]
                or after[1] > 0.85 * before[1]
                or after[2] > max(0.21, before[2])
                or after[3] > max(0.16, 0.8 * before[3])
                or after[4] > min(1.05, 0.90 * before[4])
                or current.mean() > trusted.mean() + 0.002
                or current.max() > max(0.45, trusted.max() + 0.06)
                or not valid(subset, j)
            ):
                continue
            arm = matrices(trial)
            if (
                upper_gap(arm, torso[span]).max() > 0.035
                or fraction(arm, torso[span], HALF["torso"]).max() > 0.29
                or fraction(arm, torso[span], HALF["torso"], near=True).min() < 0.016
            ):
                continue
            for previous, updated in zip(parts_slice, trial):
                previous[2:-2] = updated[2:-2]
            last = hi
            changes.append((part, lo + 3, hi - 2))
    return changes
