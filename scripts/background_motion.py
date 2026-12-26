"""Track the picture behind a single moving player, then test both shoes for lift."""

import cv2
import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def plate(path, points):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    h, w = gray.shape
    scale = min(1.0, 640 / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, (round(scale * w), round(scale * h)), interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    px = np.array(list(points.values())) * [w, h]
    size = norm((points["neck"] - points["hip"]) * [w, h])
    mask = np.full_like(gray, 255)
    hull = cv2.convexHull(np.rint(px).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 0)
    cv2.polylines(mask, [hull], True, 0, max(4, round(1.25 * size)))
    return gray, mask


def displacement(one, two):
    if one is None or two is None:
        return None
    a, mask = one
    b, second = two
    if a.shape != b.shape:
        return None
    features = cv2.goodFeaturesToTrack(a, 220, 0.01, 7, mask=mask)
    if features is None or len(features) < 14:
        return None
    other, valid, cost = cv2.calcOpticalFlowPyrLK(
        a, b, features, None, winSize=(27, 27), maxLevel=3
    )
    if other is None:
        return None
    h, w = a.shape
    choices = np.rint(other[:, 0]).astype(int)
    ok = (
        (valid[:, 0] > 0)
        & (cost[:, 0] < 32)
        & (choices[:, 0] >= 0)
        & (choices[:, 0] < w)
        & (choices[:, 1] >= 0)
        & (choices[:, 1] < h)
    )
    ok[ok] &= second[choices[ok, 1], choices[ok, 0]] > 0
    if ok.sum() < 12:
        return None
    f, g = features[ok, 0], other[ok, 0]
    vel = g - f
    centre = np.median(vel, axis=0)
    agree = norm(vel - centre) < max(2.4, 0.008 * h)
    if agree.mean() < 0.51 or agree.sum() < 12:
        return None
    if max(np.ptp(f[agree], axis=0) / [w, h]) < 0.35:
        return None
    return np.median(vel[agree], axis=0) / h


def analyse(paths, rows, frames, aspect, rate):
    # No depth boundary or distant background to trust on a heavily cropped player.
    size = np.median(
        [norm((rows[f]["uv"]["neck"] - rows[f]["uv"]["hip"]) * [aspect, 1]) for f in frames]
    )
    if size < 0.055 or size > 0.31:
        return
    last = None
    vel = [np.zeros(2)]
    for f in frames:
        current = plate(paths[f], rows[f]["uv"])
        if current is None:
            return
        if last is not None:
            diff = displacement(last, current)
            vel.append(diff if diff is not None else np.full(2, np.nan))
        last = current
    vel = np.array(vel)
    good = np.flatnonzero(np.isfinite(vel[:, 0]))
    if (
        len(good) < 0.87 * len(frames)
        or len(good) < 2
        or np.diff(good).max() > 2
        or good[-1] < len(frames) - 2
    ):
        return
    speed = np.stack([np.interp(np.arange(len(frames)), good, col[good]) for col in vel.T], axis=1)
    if (norm(speed) > 0.20).any():
        return
    keys = ("hip", "neck", "right_ankle", "left_ankle")
    pts = np.array([[rows[f]["uv"].get(k, [np.nan, np.nan]) for k in keys] for f in frames])
    scene = np.cumsum(speed, 0)
    pts = (pts * [aspect, 1] - scene[:, None, :]) / size
    return pts, scene, size


def tucked(pts, rate):
    """A tossed jump can tuck the knees twice while the chest draws one arc."""
    # Require the end of one print and the start of another, on either foot.
    spans = quiet_spans(pts, True, [], rate)
    proposals = []
    # Starts are sorted. Only adjacent contacts separated by a credible
    # flight duration can bracket the arc.
    for i, (_, a, _) in enumerate(spans):
        for j in range(i + 1, len(spans)):
            b = spans[j][0]
            if b - a > 0.91 * rate:
                break
            if not 0.34 <= (b - a) / rate <= 0.91:
                continue
            if any(a <= f <= g < b for f, g, _ in spans[i + 1 : j]):
                continue
            band = pts[a : b + 1, :, 1]
            if not np.isfinite(band).all():
                continue
            low = np.max(band[:, 2:], axis=1)
            core = np.mean(band[:, :2], axis=1)
            if abs(low[0] - low[-1]) > 0.52 or abs(core[0] - core[-1]) > 0.62:
                continue
            t = np.linspace(0, 1, len(core))
            arc = 4 * t * (1 - t)

            def estimate(track):
                rise = track[0] + t * (track[-1] - track[0]) - track
                amplitude = (arc @ rise) / (arc @ arc)
                residual = np.sqrt(np.mean((rise - amplitude * arc) ** 2))
                return rise, amplitude, residual

            y, gain, err = estimate(core)
            shoe, lift, dev = estimate(low)
            if gain < 0.50 or err > 0.135 * gain or lift < 0.47 or dev > 0.39 * lift:
                continue
            if not 0.46 <= gain / lift <= 1.76 or not 0.32 <= t[np.argmax(y)] <= 0.68:
                continue
            if np.min(shoe[arc >= 0.62]) < max(0.22, lift * 0.34) or np.min(shoe) < -0.13:
                continue
            height = float(np.clip((0.85 * gain + 0.15 * lift) * 1.7, 0.58, 5))
            proposals.append((err + 0.45 * dev, a, b, height))
    return proposals


def departures(pts, rate):
    # Only accept an interior arc with an observed floor at either end.
    h = np.max(pts[:, 2:, 1], axis=1)
    core = np.mean(pts[:, :2, 1], axis=1)
    attempts = []
    n = len(pts)
    reach = round(0.58 * rate)
    r = max(2, round(0.09 * rate))
    for i in range(r + 1, n - r - 1):
        if not np.isfinite(h[i]) or h[i] > np.min(h[i - r : i + r + 1]):
            continue
        start = max(i - reach, 0)
        u = min(i + reach + 1, n)
        if not np.isfinite(h[i - r : i + r + 1]).all():
            continue
        back = np.where(~np.isfinite(h[start:i]))[0]
        ahead = np.where(~np.isfinite(h[i:u]))[0]
        if len(back):
            start += back[-1] + 1
        if len(ahead):
            u = i + ahead[0]
        if i - start <= r or u - i <= r:
            continue
        left = np.percentile(h[start:i], 89)
        right = np.percentile(h[i + 1 : u], 89)
        if min(left, right) - h[i] < 0.42 or abs(left - right) > 0.47:
            continue
        a = np.flatnonzero(h[start:i] >= left - max(0.10, (left - h[i]) * 0.17))
        b = np.flatnonzero(h[i + 1 : u] >= right - max(0.10, (right - h[i]) * 0.17))
        if not len(a) or not len(b):
            continue
        a, b = int(start + a[-1]), int(i + 1 + b[0])
        if not (0.24 < (b - a) / rate < 0.93 and 0.26 < (i - a) / (b - a) < 0.74):
            continue
        x = np.linspace(0, 1, b - a + 1)
        parabola = 4 * x * (1 - x)

        def curve(v):
            y = (1 - x) * v[a] + x * v[b] - v[a : b + 1]
            gain = (parabola @ y) / (parabola @ parabola)
            residual = np.sqrt(np.mean((y - parabola * gain) ** 2))
            return gain, residual

        leg, err = curve(h)
        trunk, res = curve(core)
        if (
            leg < 0.34
            or trunk < 0.35
            or res > 0.22 * trunk
            or err > 0.32 * leg
            or not 0.5 < trunk / leg < 1.9
        ):
            continue
        height = float(np.clip((0.64 * trunk + 0.36 * leg) * 1.7, 0.58, 5))
        attempts.append((float(res + err), a, b, height))
    # A stationary print at each end constrains takeoff and landing more
    # tightly than a percentile of the moving shoes.
    attempts.extend(tucked(pts, rate))
    arcs = []
    for err, a, b, v in sorted(attempts):
        if all(b < x - 1 or a > y + 1 for x, y, _ in arcs):
            arcs.append((a, b, v))
    return sorted(arcs)


def quiet_spans(pts, side, arcs, fps):
    blocks = np.zeros(len(pts), bool)
    for a, b, _ in arcs:
        blocks[a + 1 : b] = True
    min_len = max(3, round(fps * 0.14))
    spans = []
    for j in range(2):
        shoe = pts[:, j + 2]
        other = pts[:, 3 - j]
        contact = (shoe[:, 1] >= other[:, 1] - 0.42) & ~blocks
        # A planted toe can roll through a heel lift. In a profile view
        # give the vertical component more leeway than the forward sweep.
        stable = np.abs(np.diff(shoe, axis=0)) * (fps / 24)
        steady = (stable[:, 0] < 0.075) & (stable[:, 1] < (0.158 if side else 0.10))

        i = 0
        while i < len(pts):
            if not contact[i]:
                i += 1
                continue
            k = i
            while k + 1 < len(pts) and contact[k + 1] and steady[k]:
                k += 1
            if k - i + 1 >= min_len:
                # Ignore a pass through a slow apex, or two planted
                # shoes moving together with the same camera tracking error.
                # Retain the longest contiguous core. A slight motion of
                # the recovering heel can invalidate a whole otherwise quiet step.
                first = i
                best = None
                for last in range(i, k + 1):
                    window = shoe[first : last + 1]
                    while np.ptp(window[:, 0]) > 0.19 or np.ptp(window[:, 1]) > (
                        0.55 if side else 0.21
                    ):
                        first += 1
                        window = shoe[first : last + 1]
                    rank = (last - first, -np.ptp(window[:, 0]), -np.ptp(window[:, 1]))
                    if best is None or rank > best[0]:
                        best = (rank, first, last)
                if best and best[2] - best[1] + 1 >= min_len:
                    a, b = best[1:]
                    # Capture the first loading tick even if the ankle is
                    # moving over a planted toe. Stop at an airborne boundary.
                    if (
                        a > 0
                        and contact[a - 1]
                        and stable[a - 1, 0] < 0.165
                        and stable[a - 1, 1] < 0.065
                    ):
                        a -= 1
                    spans.append([a, b, j])
            i = k + 1
    return sorted(spans)


def infer(rows, samples, cuts, plan, pins, classic):
    from walk_fit import relocate
    from sole_roll import pitch
    from refine import axes, spacing
    from grounding import LEGS
    from math import radians, cos, sin

    if (
        plan.get("plants")
        or plan.get("flights")
        or plan.get("holds")
        or plan.get("tripod")
        or len(cuts) > 1
        or not plan.get("clip")
        or "_images" not in plan
    ):
        return []
    paths = plan["_images"]
    fps = plan["fps"]
    if any(d.get("method") not in ("2d", "3d") or d.get("corrected") for d in rows.values()):
        return []
    ticks = sorted(rows)
    seq = []
    for f in ticks:
        if not seq or seq[-1][-1] + 1 != f:
            seq.append([])
        seq[-1].append(f)
    group = max(seq, key=len)
    if len(group) < max(11, fps * 0.55, 0.50 * plan["frames"]):
        return []
    basis = axes([rows[f] for f in group])
    if abs(basis[2, 2]) > 0.4:
        return []
    readings = analyse(paths, rows, group, plan["input_aspect"], fps)
    if readings is None:
        return []
    pts, scene, size = readings
    arcs = departures(pts, fps)
    profile = abs(basis[0, 1]) > 0.85
    straight = abs(basis[0, 0]) > 0.85
    if not profile and not straight:
        return []
    spans = quiet_spans(pts, profile, arcs, fps)
    if not arcs and (len(set(j for i, k, j in spans)) < 2 or len(spans) < 2):
        return []
    if not arcs and np.ptp(pts[:, 0, 0]) < 0.29:
        return []
    z0 = pts[:, 0, 0]
    root = spacing(np.array(group), z0, np.ones(len(z0)), 2.5 * np.clip((fps / 24) ** 4, 0.3, 90))
    pivot = root[0]
    rate = 1.40 if profile else 1.12
    axis = (
        np.array([0.0, np.sign(basis[0, 1]), 0.0])
        if profile
        else np.array([np.sign(basis[0, 0]), 0.0, 0.0])
    )
    travel = (root - pivot)[:, None] * rate * axis[None, :]
    if np.max(norm(np.diff(travel, axis=0))) * fps > 25:
        return []
    if arcs and len(arcs) > max(1, int(len(group) / fps)):
        return []
    prints = []
    for a, b, j in spans:
        s = 1 - 2 * j
        target = axis * (np.median(pts[a : b + 1, 2 + j, 0]) - pivot) * rate
        if profile:
            target[0] = 0.54 * s
            # A few ticks of heel lift can extend a quiet print beyond
            # the rigid leg's reach. Keep the central, supportable part.
            while b - a >= max(3, round(0.14 * fps)) and np.ptp(travel[a : b + 1, 1]) > 2.36:
                if abs(travel[a, 1] - target[1]) > abs(travel[b, 1] - target[1]):
                    a += 1
                else:
                    b -= 1
            bottom = max(travel[a : b + 1, 1]) - 1.18
            top = min(travel[a : b + 1, 1]) + 1.18
            if bottom > top or target[1] < bottom - 0.85 or target[1] > top + 0.85:
                continue
            target[1] = np.clip(target[1], bottom, top)
        else:
            bottom = max(travel[a : b + 1, 0] * s) + 0.43
            top = min(travel[a : b + 1, 0] * s) + 1.01
            if bottom > top or s * target[0] < bottom - 0.84 or s * target[0] > top + 0.68:
                continue
            target[0] = s * np.clip(s * target[0], bottom, top)
        prints.append(
            dict(
                part=LEGS[j],
                at=np.round(target[:2], 5).tolist(),
                yaw=0.0,
                roll=bool(profile),
                blend=1,
                **{"from": group[a], "to": group[b]},
            )
        )
    if not arcs and len(prints) < 2:
        return []
    bridges = [
        {"from": group[a], "to": group[b], "height": round(height, 4)} for a, b, height in arcs
    ]
    verified = []
    for pr in prints:
        if any(old["part"] == pr["part"] and old["to"] + 2 >= pr["from"] for old in verified):
            continue
        verified.append(pr)
    for pr in verified:
        before = [
            pr["from"] - old["to"]
            for old in verified
            if old["part"] == pr["part"] and old["to"] < pr["from"]
        ]
        after = [
            old["from"] - pr["to"]
            for old in verified
            if old["part"] == pr["part"] and old["from"] > pr["to"]
        ]
        pr["blend"] = max(1, min(round(0.13 * fps), min([2 * fps, *before, *after]) // 2))
    plan["plants"].extend(verified)
    plan["flights"].extend(bridges)
    for r in verified + bridges:
        pins.update((r["from"], r["to"]))
    for r in bridges:
        pins.update((r["from"] + 1, r["to"] - 1, (r["to"] + r["from"]) // 2))
    pins.update([group[0], group[-1]])
    motion = "move" if classic else "travel"
    for f in ticks:
        i = min(len(travel) - 1, max(0, f - group[0]))
        row = samples[f]
        hip = row["hip"]
        for r in verified:
            if not r["from"] <= f <= r["to"]:
                continue
            tilt = radians(pitch(r["at"][1] - travel[i, 1])) if profile else 0
            hip = min(hip, 2 * cos(tilt) + 0.5 * abs(sin(tilt)) - 0.07)
        relocate(rows[f], row, motion, travel[i], hip)
    plan["automatic_travel"] = True
    return [
        f"Estimated {len(verified)} plant{'s' if len(verified) != 1 else ''} and {len(arcs)} jump{'s' if len(arcs) != 1 else ''} from background travel F{group[0]}–{group[-1]}. Check slip, push-off, flight and landing. Use --support free to disable."
    ]
