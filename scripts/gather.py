"""Keep a raised, gathered pair of cuffs together during a turn in profile."""

import numpy as np
from capture_rig import dot
from capture_support import norm, smooth, unit, intervals


def lifts(observed, plan, n):
    fps = plan["fps"]
    if (
        fps < 16
        or n < fps
        or not plan.get("fit_travel")
        or any(plan.get(k) for k in ("flights", "motion_reader", "advancing"))
        or len(observed) != n
        or any(k != 1 for k in plan.get("cuts", ()))
    ):
        return []
    points = np.full((n, 6, 2), np.nan)
    names = ("hip", "neck", "right_wrist", "left_wrist", "right_elbow", "left_elbow")
    for f, row in observed.items():
        if (
            row.get("corrected")
            or row.get("method") != "2d"
            or "projection" not in row
            or not 1 <= f <= n
        ):
            return []
        for j, name in enumerate(names):
            if name in row["uv"] and name not in row.get("discounted", {}):
                points[f - 1, j] = row["uv"][name] * [plan["aspect"], 1.0]
    height = norm(points[:, 0] - points[:, 1])
    if np.isfinite(height).mean() < 0.87:
        return []
    scale = np.nanpercentile(height, 78)
    if scale < 0.065:
        return []
    hands = (points[:, 2:4] - points[:, :2].mean(1, keepdims=True)) / scale
    line = norm(points[:, 2:4] - points[:, 4:]) / scale
    gap = norm(hands[:, 0] - hands[:, 1])
    mid = hands.mean(1)
    strong = (gap < 0.32) & (mid[:, 1] < -0.18) & (abs(mid[:, 0]) > 0.53) & (line.min(1) > 0.25)
    # A brief crossing, a downward swing or a single arm raised by a
    # duplicate wrist detection are weak evidence for a two-handed reach.
    result = []
    for i, j in intervals(gap < 0.57):
        hits = np.flatnonzero(strong[i:j])
        if j - i < 0.42 * fps or len(hits) < 0.24 * fps:
            continue
        if np.ptp(mid[i:j, 1]) < 0.65 or mid[i, 1] < mid[j - 1, 1] + 0.5:
            continue
        if abs(mid[i + hits, 0].mean()) < 0.5 or np.median(gap[i + hits]) > 0.2:
            continue
        a = max(i, i + hits[0] - round(0.12 * fps))
        if any(observed[k + 1].get("identity_review") for k in range(a, j)):
            continue
        margin = round(fps * 0.38)
        left, right = a - margin + 1, j + margin
        if left < 2 or right >= n or any(left <= f <= right for f in plan.get("pins", ())):
            continue
        if any(start <= right and end >= left for start, end in plan.get("holds", ())):
            continue
        result.append((a, j))
    return result


def reach_cost(tips, mid, chest, ray, foot, side, w):
    # Choose depth along each observed ray. Bring the arms forward
    # together using the *current* chest axes so that the torso can turn.
    x, forward, up = (chest[:, :, j] for j in range(3))
    guide = (
        mid
        + side * 0.26 * x
        + 1.60 * forward
        + np.clip(dot(foot - mid, up), -1.1, 1.16)[:, None] * up
    )
    delta = tips - guide[:, None]
    line = ray[:, None]
    along = dot(delta, line)
    cross = delta - along[:, :, None] * line
    miss = tips - foot[:, None]
    miss -= dot(miss, line)[:, :, None] * line
    return w[:, None] * (9 * (along**2 + 0.24**2 * dot(cross, cross)) + 1.95 * dot(miss, miss))


def weight(a, b, n, fps):
    mask = np.zeros(n)
    mask[a:b] = 1.0
    return np.clip(smooth(mask, 0.118, fps) * 1.45, 0.0, 1.0)


def pose(mid, chest, crown, head, blocks, observed, plan, a, b, depth=0.33, extra=0.23):
    from turning_arms import aim, signals
    from grip_fit import aim as fit
    from path_bridge import between

    n = len(mid)
    w = weight(a, b, n, plan["fps"])
    eye = np.asarray(observed[1]["projection"][:3])
    facing = dot(chest[:, :, 0], unit(eye - mid))
    if np.mean(abs(facing[a:b]) > 0.66) < 0.53:
        return
    # Where both observations coincide in profile let the farther sleeve
    # support the near one. This is an inferred pose, never a measured point.
    amount = np.clip((abs(facing) - 0.45) / 0.47, 0, 1) * w * depth
    draft = {}
    for f, row in observed.items():
        k = f - 1
        name = "left_wrist" if facing[k] > 0 else "right_wrist"
        uv = row["uv"]
        if amount[k] and name in uv and "neck" in uv and "hip" in uv:
            height = norm(np.asarray(uv["neck"]) - uv["hip"])
            uv = {**uv, name: np.asarray(uv[name]) + [0.0, amount[k] * height / 2]}
        draft[f] = {**row, "uv": uv}
    new = blocks[:2].copy()
    for side, block in zip((1, -1), blocks[2:]):
        eye, ray = signals(block, observed, plan, side)
        far = np.maximum(-side * np.sign(facing), 0) * amount
        ray = unit(ray - (far / np.maximum(1, norm(eye - mid)))[:, None] * [0.0, 0.0, 1.0])
        new.append(aim(mid, chest, crown, head, blocks[:2], eye, ray, side, plan["fps"], w))
    lo, hi = (
        max(0, a - round(extra * plan["fps"])),
        min(n, b + round(extra * plan["fps"])),
    )
    x = np.arange(n)
    ease = np.clip(np.minimum((x - lo) / max(a - lo, 1), (hi - 1 - x) / max(hi - b, 1)), 0, 1)
    ease = ease**2 * (3 - 2 * ease)
    for (u, v), (c, r) in zip(blocks[2:], new[2:]):
        c[:] = u + (c - u) * ease[:, None]
        r[:] = np.stack([between(i, j, k) for i, j, k in zip(v, r, ease)])
    fit(mid, chest, crown, head, new, draft, plan, pair_overlap=0.04)
    for (u, v), (c, r) in zip(blocks[2:], new[2:]):
        a0 = np.clip(ease * 2, 0, 1)
        c[:] = u + (c - u) * a0[:, None]
        r[ease == 0] = v[ease == 0]
    return new, lo, hi


def compare(parts, new, observed, plan, a, b, lo, hi):
    from turn_wrist import valid
    from print_roll import angles
    from camera_reach import sightline

    sample = slice(lo - 1, hi + 1)
    fps = plan["fps"]
    trial = [(x[sample], r[sample]) for x, r in (parts[:2] + new)]
    for j in (4, 5):
        if not valid(trial, j):
            return False

    def wrists(p):
        return np.stack([x - r[:, :, 2] for x, r in p[-2:]], 1)

    originals = wrists(parts)
    revised = wrists(new)
    if not np.isfinite(revised).all():
        return False
    active = slice(a, b)
    first = norm(originals[active, 0] - originals[active, 1])
    last = norm(revised[active, 0] - revised[active, 1])
    if (
        np.median(first) < 1.7
        or np.median(last) > 0.64 * np.median(first)
        or np.percentile(last, 92) > 1.54
    ):
        return False
    delta = np.max(norm(np.diff(revised[sample], axis=0)))
    if delta * fps > max(24, 1.08 * fps * np.max(norm(np.diff(originals[sample], axis=0)))):
        return False
    for j in (4, 5):
        if np.max(angles(trial[j][1])) * fps > max(
            np.radians(675), 1.08 * np.max(angles(parts[j][1][sample])) * fps
        ):
            return False
    # A moderate offset is possible on the hidden hand. Preserve the measured
    # performance across the surrounding approach and exit as well.
    loss = []
    for k in range(lo, hi):
        row = observed[k + 1]
        for j, key in enumerate(("right_wrist", "left_wrist")):
            if key not in row["uv"] or key in row.get("discounted", {}):
                continue
            _, distance = sightline(np.asarray(row["projection"]), plan["aspect"], row["uv"][key])
            loss.append([norm(distance(t[k, j])) for t in (originals, revised)])
    if not loss:
        return False
    old, current = np.mean(loss, 0)
    return current < old + 0.14


def repair(mid, chest, crown, head, blocks, observed, plan):
    result = []
    parts = [(mid, chest), (crown, head)] + blocks
    for a, b in lifts(observed, plan, len(mid)):
        if result and a < result[-1][1] + 0.36 * plan["fps"]:
            continue
        if any(
            start <= b + 0.32 * plan["fps"] and end >= a - 0.32 * plan["fps"]
            for _, start, end in plan.get("turn_repairs", ())
        ):
            continue
        try:
            trial = pose(mid, chest, crown, head, blocks, observed, plan, a, b)
            if trial is None:
                continue
            new, lo, hi = trial
            if not compare(parts, new, observed, plan, a, b, lo, hi):
                continue
        except (ValueError, FloatingPointError):
            continue
        for (c, r), (x, u) in zip(blocks[2:], new[2:]):
            c[lo:hi], r[lo:hi] = x[lo:hi], u[lo:hi]
        result.append((lo + 1, hi))
    return result
