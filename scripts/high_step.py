"""Recognise a repeated high knee with a supporting foot and a two-hand reach."""

import numpy as np
from capture_support import norm, unit, smooth, intervals
from camera_reach import sightline
from capture_rig import dot, frame
from refine import axes
from step_floor import measure


def sequence(observed, plan, hold):
    """All gates use measured pixels and independent prints, before fitting."""
    times = np.array(sorted(observed))
    n = len(hold)
    fps = plan["fps"]
    if n < max(20, fps) or fps < 18 or not np.array_equal(times, np.arange(1, n + 1)):
        return []
    if not plan.get("clip") or any(k != 1 for k in plan.get("cuts", ())):
        return []
    if any(plan.get(k) for k in ("advancing", "holds", "pins", "motion_reader", "flights")):
        return []
    rows = [observed[t] for t in times]
    if any(r.get("corrected") or r["method"] != "2d" or "projection" not in r for r in rows):
        return []
    if any(not {"head", "neck", "hip"}.issubset(r["uv"]) for r in rows):
        return []
    camera = np.asarray(rows[0]["projection"])
    if not np.allclose([r["projection"] for r in rows], camera, atol=1.0e-5, rtol=0):
        return []
    if camera[2] < 0.6 or abs(axes(rows)[2, 2]) > 0.01 or abs(camera[7]) > 0.01:
        return []
    aspect = plan["aspect"]
    raw = measure(rows, times, aspect, fps)
    if raw is None:
        return []
    _, q, seen, size = raw
    if not np.isfinite(size) or size < 0.09 or not seen[:, 2:].any(1).all():
        return []

    def mark(name):
        uv = np.array(
            [
                r["uv"].get(name, [np.nan, np.nan])
                if name not in r.get("discounted", {})
                else [np.nan, np.nan]
                for r in rows
            ]
        )
        return uv * [aspect, 1.0] / size

    # This depth ambiguity is specific to a front or rear view. A turn,
    # pitched camera or side view should use the ordinary silhouette fit.
    width = (mark("left_shoulder") - mark("right_shoulder"))[:, 0]
    sign = np.sign(np.nansum(width))
    if np.mean(width * sign > 0.5) < 0.86 or np.min(unit(q[:, 0] - q[:, 1])[:, 1]) < 0.81:
        return []
    left, right = mark("left_wrist"), mark("right_wrist")
    lifts = []
    reaches = []
    for j, side in enumerate(("right", "left")):
        knee = mark(side + "_knee")
        height = knee[:, 1] - q[:, 0, 1]
        lifted, stance = 2 + j, 3 - j
        lift = q[:, stance, 1] - q[:, lifted, 1]
        visible = seen[:, lifted].copy()
        for t, row in enumerate(rows):
            if side + "_ankle" in row.get("discounted", {}):
                visible[t] = False
        for a, b in intervals(lift > 0.65):
            if b - a < max(5, round(0.23 * fps)) or np.max(lift[a:b]) < 0.94:
                continue
            if (
                not seen[a:b, stance].all()
                or np.mean(hold[a:b, 1 - j]) < 0.87
                or np.any(hold[a:b, j])
            ):
                continue
            shoe = q[a:b, stance]
            if np.max(norm(shoe - np.median(shoe, axis=0))) > 0.215:
                continue
            if (height[a:b] < 0.26).sum() < max(2, round(0.045 * fps)) or visible[
                a:b
            ].mean() < 0.32:
                continue
            diff = q[a:b, lifted] - q[a:b, 0]
            if np.median(norm(diff)) > 1.04 or np.median(abs(diff[:, 0])) > 0.76:
                continue
            # The wrists should converge near the lifted knee. Missing
            # hands alone do not count as evidence for a carrying pose.
            far = np.maximum(norm(left[a:b] - knee[a:b]), norm(right[a:b] - knee[a:b]))
            close = (far < 0.83) & (norm(left[a:b] - right[a:b]) < 0.80)
            if np.mean(np.isfinite(far) & (far > 1.04)) > 0.20:
                return []
            reaches.append(close.mean() >= 0.16)
            lo, hi = a, b
            while lo > 0 and a - lo < 0.33 * fps and not hold[lo - 1, j] and lift[lo - 1] > 0.05:
                lo -= 1
            while hi < n and hi - b < 0.33 * fps and not hold[hi, j] and lift[hi] > 0.05:
                hi += 1
            lifts.append((j, lo, hi, a, b, lift, visible))
    if len(lifts) < 2 or sum(reaches) < max(2, 0.66 * len(lifts)):
        return []
    lifts.sort(key=lambda event: event[1])
    if any(
        x[0] == y[0] or x[2] > y[1] or y[1] - x[2] > 0.65 * fps for x, y in zip(lifts, lifts[1:])
    ):
        return []
    if sum(e[2] - e[1] for e in lifts) < 0.53 * n:
        return []
    return lifts


def weight(t, lo, hi, a, b, n):
    ease = np.minimum((t - lo) / max(1, a - lo), (hi - t - 1) / max(1, hi - b))
    if a == 0:
        ease[t < b] = 1.0
    if b == n:
        ease[t >= a] = 1.0
    return np.clip(ease, 0.0, 1.0)


def direct(mid, chest, crown, head, blocks, observed, plan, lifts):
    """Estimate approach from low foot and scale. Use the pair of hands to steer the chest."""
    rows = [observed[k] for k in sorted(observed)]
    right, _, back = axes(rows)
    cam = np.asarray(rows[0]["projection"])
    eye = cam[:3]
    gain = 2 * np.tan(np.radians(cam[6] / 2))
    fps = plan["fps"]
    n = len(mid)
    low = np.array(
        [max(r["uv"].get(k, [0, 0])[1] for k in ("right_ankle", "left_ankle")) for r in rows]
    )
    face = np.array([r["uv"]["head"][1] for r in rows])
    profile = smooth(low, 0.35, fps)
    tall = smooth(low - face, 0.45, fps)
    old = dot(eye - mid, back)
    if np.min(old) < 2 or np.min(profile) < 0.61 or np.min(tall) < 0.22 or gain < 0.05:
        return False
    ground = (eye[2] - 0.19) / (gain * np.clip(profile - 0.5, 0.15, 0.55))
    size = 4.46 / (gain * np.maximum(tall, 0.29))
    d = 0.82 * ground + 0.18 * size
    if not np.isfinite(d).all() or np.any((d / old < 0.79) | (d / old > 1.24)):
        return False
    drift = (mid - eye) * ((d - old) / old)[:, None]
    drift[:, 2] = np.clip(
        3.02 + np.clip(mid[:, 2] - np.median(mid[:, 2]), -0.075, 0.075) - mid[:, 2], -0.43, 0.16
    )
    centre = mid + drift
    lateral = (centre[-1] - centre[0]) @ right
    angle = (
        0.52 * np.clip(np.arctan2(-lateral, d[-1] - d[0]), -0.52, 0.52)
        if d[-1] - d[0] > 0.2
        else 0.0
    )
    try:
        turn = frame(
            chest[:, :, 0] * np.cos(angle) + chest[:, :, 1] * np.sin(angle), chest[:, :, 2]
        )
    except ValueError:
        return False
    shift = np.zeros(n)
    for j, lo, hi, a, b, *_ in lifts:
        guides = []
        for f in range(a, b):
            row = rows[f]
            uv = row["uv"]
            if any(
                key not in uv or key in row.get("discounted", {})
                for key in ("right_wrist", "left_wrist")
            ):
                continue
            point = 0.5 * (uv["left_wrist"] + uv["right_wrist"])
            ray = sightline(cam, plan["aspect"], point)[0]
            goal = centre[f] + 1.46 * turn[f, :, 1] + (0.09 if j == 0 else -0.09) * turn[f, :, 0]
            # Project the tangent of the hand arc onto the image plane.
            tangent = np.cross([0, 0, 1.0], turn[f, :, 1]) * 1.46
            u = tangent - ray * dot(tangent, ray)
            guides.append(((eye - goal) @ u) / max(0.25, u @ u))
        if len(guides) < 0.2 * (b - a):
            continue
        w = smooth(weight(np.arange(n), lo, hi, a, b, n), 0.07, fps)
        shift += np.clip(np.median(guides), -0.43, 0.43) * w
    c, s = np.cos(shift), np.sin(shift)
    rotation = np.array([[c, -s, 0 * c], [s, c, 0 * c], [0 * c, 0 * c, 0 * c + 1]]).transpose(
        2, 0, 1
    )
    turn = rotation @ turn
    change = turn @ chest.transpose(0, 2, 1)
    if np.min(abs(dot(turn[:, :, 1], back))) < 0.48:
        return False
    for c, r in blocks[2:]:
        c[:] = centre + np.einsum("nij,nj->ni", change, c - mid)
        r[:] = change @ r
    for c, _ in blocks[:2]:
        c += drift
    mid[:] = centre
    chest[:] = turn
    head[:] = change @ head
    crown[:] = mid + chest[:, :, 2] + 0.5 * head[:, :, 2]
    return True
