"""Infer unsupported intervals when the floor is seen in a locked shot."""

import numpy as np
from refine import spacing
from retarget import bar


def measure(rows, t, aspect, fps):
    pts = np.array(
        [
            [d["uv"].get(k, (np.nan, np.nan)) for k in ("hip", "neck", "right_ankle", "left_ankle")]
            for d in rows
        ]
    )
    size = np.median([bar(d, aspect) for d in rows])
    full = np.arange(t[0], t[-1] + 1)
    q = np.full((len(full), 4, 2), np.nan)
    if size < 0.04 or size > 0.42:
        return
    q[t - full[0]] = pts * [aspect, 1] / size
    seen = np.isfinite(q[:, :, 0])
    if np.min(seen.mean(0)) < 0.58:
        return
    for j in range(4):
        v = q[seen[:, j], j]
        for r in range(2):
            q[:, j, r] = np.interp(full, full[seen[:, j]], v[:, r])
    return full, q, seen, size


def clearance_threshold(heel, trunk):
    """Allow a rolling toe only when heel height outpaces the chest."""
    if trunk > heel and heel > 0.405 and trunk > 0.5:
        return min(0.28, heel * 0.58)
    return float(np.clip(0.11 + 0.37 * (heel - 1.25 * trunk), 0.16, 0.29))


def airborne(pts, seen, rate):
    from played_arc import spans

    low = pts[:, 2:, 1].max(1)
    centre = pts[:, :2, 1].mean(1)
    both = seen[:, 2:].all(1)
    # A swing foot leaves the other heel low. Require two raised ankles
    # and a rise of the trunk confirmed against local stance on both sides.
    length = len(low)
    margin = max(3, round(rate * 0.14))
    if length < 2 * margin + 3:
        return []
    sample = np.arange(length)
    reach = max(5, round(rate * 0.56))
    width = np.clip((rate / 30) ** 4, 0.12, 40)
    smooth = spacing(sample, low, np.where(both, 1.0, 0.02), 0.14 * width)
    spine = spacing(sample, centre, np.ones(length), 0.4 * width)
    baseline = np.array([np.percentile(low[max(0, i - reach) : i + reach + 1], 81) for i in sample])
    raw = baseline - smooth
    result = []
    for i, j in spans(raw > 0.16):
        a = i - 2
        b = j
        if a < margin or b >= length - margin or not 0.115 <= (b - a) / rate <= 1.05:
            continue
        if not both[a : b + 1].all():
            continue
        if not (
            seen[a - margin : a, :2].all(1).mean() > 0.65
            and seen[b + 1 : b + margin + 1, :2].all(1).mean() > 0.65
        ):
            continue
        rise = raw[a : b + 1]
        peak = np.max(rise)
        top = a + np.argmax(rise)
        if peak < 0.365 or abs((top - a) / (b - a) - 0.5) > 0.32:
            continue
        before = np.percentile(spine[a - margin : a + 1], 75)
        after = np.percentile(spine[b : b + margin + 1], 75)
        vertical = min(before, after) - np.percentile(spine[a : b + 1], 22)
        if vertical < 0.16 or abs(after - before) > 0.57 or vertical > 0.24 + peak * 1.55:
            continue
        u = np.linspace(0.0, 1.0, b - a + 1)
        residual = (1 - u) * spine[a] + u * spine[b] - spine[a : b + 1]
        arc = 4 * u * (1 - u)
        gain = (residual @ arc) / (arc @ arc)
        if gain < 0.03 or np.std(residual - arc * gain) > 0.09:
            continue
        # A tucked leg can carry the heel far above a toe that still
        # supports the load. The chest hardly rises in that part of a
        # heel roll. Trim only a bracketed, high-contrast tuck.
        lift = clearance_threshold(peak, vertical)
        if lift > 0.172 and (b - a) / rate > 0.20:
            first, last = a, b
            pad = max(1, round(0.052 * rate))
            while first < min(a + pad, top - 1) and raw[first + 1] < lift:
                first += 1
            while last > max(b - pad, top + 1) and raw[last - 1] < lift:
                last -= 1
            if (last - first) / rate >= 0.139:
                a, b = first, last
        if result and a <= result[-1][1] + 1:
            continue
        result.append((int(a), int(b), float(peak), float(vertical), float(gain)))
    return result


def support(observed, samples, cuts, plan, pins, classic):
    from grounding import flight_preview, LEGS
    from seating import sole

    ticks = np.array(sorted(observed))
    rows = [observed[t] for t in ticks]
    data = measure(rows, ticks, plan["aspect"], plan["fps"])
    if data is None:
        return []
    full, pts, seen, size = data
    arcs = airborne(pts, seen, plan["fps"])
    notes = []
    mass = (0.48, 0.08, 0.055, 0.055, 0.165, 0.165) if classic else (2, 1, 1, 1, 1, 1)
    parts = ("torso", "head", "right_arm", "left_arm", *LEGS)
    for a, b, peak, rise, gain in arcs:
        if plan.get("advancing"):
            from approach_depth import roll

            a, b = roll(a, b, pts, seen, plan["fps"])
        lo, hi = int(full[a]), int(full[b])
        if any(x < hi and y > lo for x, y in plan.get("holds", [])):
            continue
        if any(
            f not in observed or not set(LEGS) <= observed[f]["body"].keys()
            for f in range(lo, hi + 1)
        ):
            continue
        group = [observed[f] for f in range(lo, hi + 1)]
        z = np.array([x["body"]["torso"][0][2] for x in group])
        plane = np.array([min(sole(x["body"][leg]) for leg in LEGS) for x in group])
        if np.max(abs(plane[[0, -1]])) > 0.085:
            continue
        eye = group[0]["projection"]
        scale = (
            2
            * np.tan(np.radians(eye[6] / 2))
            * np.linalg.norm(eye[:3] - group[len(group) // 2]["torso"])
        )
        scale = min(scale, 2.0 / size)

        def center(d):
            z, w = zip(*[(d["body"][k][0][2], m) for k, m in zip(parts, mass) if k in d["body"]])
            return np.average(z, weights=w)

        current = np.array([center(x) for x in group])
        u = np.linspace(0.0, 1.0, len(group))
        gravity = 4 * u * (1 - u)
        linear = (1.0 - u) * current[0] + u * current[-1]
        target = (0.5 - pts[a : b + 1, :2, 1].mean(1) * size) * scale + eye[2]
        if plan.get("advancing"):
            gain_fov = 2 * np.tan(np.radians(eye[6] / 2))
            back = eye[:3] - eye[3:6]
            back /= np.linalg.norm(back)
            distances = gain_fov * ((eye[:3] - np.array([x["torso"] for x in group])) @ back)
            target = (
                eye[2]
                + (
                    np.sqrt(1 - back[2] ** 2) * (0.5 - pts[a : b + 1, :2, 1].mean(1) * size)
                    - back[2] / gain_fov
                )
                * distances
            )
        # The mass centre rises as the legs tuck. Match the measured trunk,
        # then make sure no intervening block touches ground in flight.
        value = (gravity @ (target - z + current - linear)) / (gravity @ gravity)
        floor = np.max(((current - linear - plane) / np.maximum(gravity, 1e-3))[1:-1])
        tuck = clearance_threshold(peak, rise) > 0.172
        if tuck:
            # The folded shin travels above the hips during a heel flick.
            # Cap the lift from the visible chest arc and keep the whole
            # figure clear of the ground between the two loaded frames.
            value = min(value, max(0.26, (gain + 0.14 * peak) * size * scale))
        if plan.get("advancing") and not tuck:
            # Use the two observed prints to remove the moving ground
            # line. The approach must not become extra hang or lift.
            from approach_depth import lift_limit

            value = min(value, lift_limit(pts[a : b + 1], size, scale))
        height = max(0.14, value, 0.08 + floor)
        if height > min(5.0, 2 * size * scale * max(peak, rise)):
            continue
        plan["flights"].append({"from": lo, "to": hi, "height": round(float(height), 4)})
        if tuck:
            plan.setdefault("toe_rolls", []).append((lo, hi))
        pins.update((lo, lo + 1, (lo + hi) // 2, hi - 1, hi))
        notes.append(
            f"Estimated flight F{lo}–{hi} from both ankles and the rising chest. Check the first and last loaded frames."
        )
    if notes:
        plan["automatic_travel"] = True
        flight_preview(observed, plan["flights"], classic)
    return notes
