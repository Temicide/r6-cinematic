"""Solve a lens from the posed actor and correct visible endpoint paths, in studs."""

import math
import numpy as np
from landmarks import CHAINS
from view_hints import basis as lens_basis
from retarget import length, simplify, unit


def axes(data):
    yaw = np.median(np.unwrap(np.radians([d["angle"][0] for d in data])))
    pitch = np.radians(np.clip(np.median([d["angle"][1] for d in data]), -65, 65))
    return lens_basis(
        math.degrees(yaw), math.degrees(pitch), np.median([d.get("bank", 0.0) for d in data])
    )


def landmarks(blocks):
    p, m = blocks["torso"]
    result = {"hip": p - m[:, 2], "neck": p + m[:, 2], "head": blocks["head"][0]}
    for part, (a, _, b) in CHAINS.items():
        if part in blocks:
            centre, rot = blocks[part]
            result[a], result[b] = centre + rot[:, 2], centre - rot[:, 2]
    return result


def align(data, basis, aspect, fov, prior):
    """Fit horizontal and vertical shift plus distance. Keep one orientation per shot."""
    positions = landmarks(data["body"])
    rows = []
    gain = 2 * math.tan(math.radians(fov / 2))
    for k, world in positions.items():
        if k not in data["uv"]:
            continue
        u, v = data["uv"][k]
        q = basis @ world
        ray = gain * np.array([(u - 0.5) * aspect, 0.5 - v])
        # A person's wrist does not have the same reach relative to their
        # shoulder as an R6 end cap. Prioritise the trunk when proportions differ.
        confidence = {"neck": 3.0, "hip": 2.6, "head": 1.7}.get(k, 1.0 if data["rigid"] else 0.32)
        if data["method"] in ("2d", "3d"):
            # An R6 torso is taller relative to the full figure than a human
            # chest. Fit the delivery size to the full line of action. The
            # ankles and head reveal the contact plane even in a side view.
            confidence = {"head": 3.5, "neck": 2.8, "hip": 1.1}.get(
                k, 1.65 if k.endswith("_ankle") else 0.75 if k.endswith("_wrist") else 0.28
            )
        if "uncertainty" in data and k in data["uncertainty"]:
            confidence /= max(1.0, data["uncertainty"][k] / 0.055)
        rows.append((q[:2] + ray * q[2], ray, confidence))
    targets, slopes, weights = map(np.array, zip(*rows))
    w = weights
    for _ in range(3):
        # Solving the centred system avoids a nearly singular translation
        # when only one small part of the torso is visible.
        centre = np.average(targets, axis=0, weights=w)
        mean = np.average(slopes, axis=0, weights=w)
        v = slopes - mean
        reg = (
            0.0018 if data["rigid"] else 0.0035 if data["method"] in ("2d", "3d") else 0.010
        ) * w.sum()
        z = (np.sum(w[:, None] * v * (targets - centre)) + reg * prior) / (
            np.sum(w[:, None] * v * v) + reg
        )
        z = float(np.clip(z, 0.65 * prior, 1.6 * prior))
        shift = centre - z * mean
        error = np.linalg.norm(targets - (shift + z * slopes), axis=1)
        w = weights / np.maximum(1.0, error / 0.3)
    return np.r_[shift, z]


def fit_shot(group, plan, first, base):
    """Fit changing framing only when the observation shows a sustained move."""
    ticks = sorted(group)
    t = np.asarray(ticks)
    basis = axes([group[f] for f in ticks])
    distance = length(np.subtract(base[:3], base[3:6]))
    depth = distance + basis[2] @ base[3:6]
    q = np.array([align(group[f], basis, plan["aspect"], base[6], depth) for f in ticks])
    if all(d.get("angled") for d in group.values()) and not plan.get("tripod"):
        from oblique_pose import compose

        compose(group, ticks, basis, plan["aspect"], base[6], q)
    midpoint = np.median(q, axis=0)
    spread = np.percentile(q, 85, axis=0) - np.percentile(q, 15, axis=0)
    lock = plan.get("tripod") or len(t) < 2 or (not plan["clip"] and len(t) < 3)
    # Unreliable depth must not turn a quiet gesture into a pulsing zoom.
    if lock or spread[2] < distance * 0.12:
        for i, f in enumerate(ticks):
            d = group[f]
            z = midpoint[2] - basis[2] @ d["torso"]
            u, v = (d["uv"]["hip"] + d["uv"]["neck"]) * 0.5
            centre = basis[:2] @ d["torso"] - 2 * math.tan(
                math.radians(base[6] / 2)
            ) * z * np.array([(u - 0.5) * plan["aspect"], 0.5 - v])
            delta = midpoint[2] - q[i, 2]
            q[i, :2] -= (
                delta
                * 2
                * math.tan(math.radians(base[6] / 2))
                * np.array([(u - 0.5) * plan["aspect"], 0.5 - v])
            )
            q[i, :2] = 0.72 * q[i, :2] + 0.28 * centre
            q[i, 2] = midpoint[2]
    ref = np.median(q, axis=0)
    height = distance * 2 * math.tan(math.radians(base[6] / 2))

    def camera(val):
        eye = basis.T @ val
        return np.round(np.r_[eye, eye - basis[2] * distance, base[6:]], 6).tolist()

    if lock or max(spread[0], spread[1], 0.25 * np.ptp(q[:, 2])) < height * 0.025:
        from frame_limits import place

        if not lock:
            place(group, plan, ticks, basis, ref, base[6])
            from spine_scale import fit as match_scale

            match_scale(group, plan, ticks, basis, ref, base[6])
        return {str(first): camera(ref)}
    # A moving average comes to rest at the edge of every shot, even
    # during a constant-speed pan. Penalise acceleration, keeping the
    # measured slope at the boundary. Marks carry more weight.
    weights = np.array([8.0 if group[f]["method"] == "marks" else 1.0 for f in ticks])
    damp = np.clip((plan["fps"] / 24) ** 4, 0.12, 60)
    smooth = spacing(t, q, weights, 3.5 * damp)
    smooth[:, 2] = spacing(t, q[:, 2], weights, 10.0 * damp)
    fixed = set()
    if plan.get("pan_holds") or len(plan.get("holds", ())) >= 3:
        # Keep the chest on the drawn arc during a fast pan. Off-screen
        # extremities can pull a full-body fit out of the framing. Use
        # only the excess over a small tolerance to avoid following noise.
        stuck = {f: a for a, b in plan.get("holds", ()) for f in range(a + 1, b + 1)}
        for i, f in enumerate(ticks):
            d = group[f]
            if d["method"] not in ("2d", "3d"):
                continue
            torso = group.get(stuck.get(f, f), d)["torso"]
            plane = 2 * math.tan(math.radians(base[6] / 2)) * (smooth[i, 2] - basis[2] @ torso)
            if plane <= 0:
                continue
            u, v = 0.5 * (d["uv"]["hip"] + d["uv"]["neck"])
            delta = (
                basis[:2] @ torso
                - plane * np.array([(u - 0.5) * plan["aspect"], 0.5 - v])
                - smooth[i, :2]
            )
            scale = length(delta) / plane
            if scale > 0.036:
                smooth[i, :2] += delta * (1 - 0.036 / scale)
                fixed.add(f)
    from frame_limits import guard

    guard(group, plan, ticks, basis, smooth, distance, base[6], damp)
    from frame_limits import place

    place(group, plan, ticks, basis, smooth, base[6])
    from spine_scale import fit as match_scale

    match_scale(group, plan, ticks, basis, smooth, base[6])
    if plan.get("hold_camera"):
        where = {f: i for i, f in enumerate(ticks)}
        for a, b in plan.get("holds", []):
            if a in plan.get("pan_holds", ()):
                fixed.update((a, b, b + 1))
                continue
            if a in where and b in where:
                smooth[where[a] : where[b] + 1] = smooth[where[a]]
                fixed.update((a, b, b + 1))
    keep = simplify(ticks, smooth, np.array([0.007, 0.007, 0.025]) * height, fixed)
    return {str(first if i == 0 else ticks[i]): camera(smooth[i]) for i in keep}


def spacing(frames, values, weights, strength):
    """Fit noisy tracks with a second-difference penalty in linear time.

    Each row of D uses actual sample intervals. Solve the five-band system
    (W + strength D.T D) x = W y with a banded Cholesky factor.
    """
    n = len(frames)
    if n < 3:
        return values
    h = np.diff(frames)
    width = 2 / (h[:-1] + h[1:])
    a, c = width / h[:-1], width / h[1:]
    b = -a - c
    diag = np.asarray(weights, float).copy()
    diag[:-2] += strength * a * a
    diag[1:-1] += strength * b * b
    diag[2:] += strength * c * c
    off = np.zeros(n)
    off[1:-1] += strength * a * b
    off[2:] += strength * b * c
    far = np.r_[0.0, 0.0, strength * a * c]
    answer = np.copy(values).astype(float)
    for i in range(n):
        y = weights[i] * values[i]
        if i >= 2:
            far[i] /= diag[i - 2]
            off[i] -= far[i] * off[i - 1]
            y -= far[i] * answer[i - 2]
        if i:
            off[i] /= diag[i - 1]
            y -= off[i] * answer[i - 1]
        diag[i] = math.sqrt(max(1e-8, diag[i] - off[i] ** 2 - far[i] ** 2))
        answer[i] = y / diag[i]
    for i in reversed(range(n)):
        if i + 1 < n:
            answer[i] -= off[i + 1] * answer[i + 1]
        if i + 2 < n:
            answer[i] -= far[i + 2] * answer[i + 2]
        answer[i] /= diag[i]
    return answer


def stabilize(samples, observed, cuts, pins, fps):
    """Dampen detector buzz in the actor's frame. Keep every named accent and animator mark."""
    for a, b in zip(cuts, [*cuts[1:], math.inf]):
        keys = sorted(f for f in samples if a <= f < b)
        fixed = pins | {f for f in keys if observed[f]["method"] in ("marks", "track", "R6")}
        if len(keys) < 3 or fixed.issuperset(keys):
            continue
        for name in sorted({k for f in keys for k in samples[f]}):
            times = [f for f in keys if name in samples[f]]
            if len(times) < 3:
                continue
            if name == "twist" and all(observed[f].get("paired") for f in times):
                continue
            values = np.array([samples[f][name] for f in times], float)
            # Stabilise the torso more than the wrists so a passing drawing
            # retains its shape. Avoid washing a one-frame impulse into a cut.
            base = 0.62 if name in CHAINS or name.endswith(("_knee", "_elbow")) else 1.3
            weight = np.ones(len(times))
            weight[[i for i, f in enumerate(times) if f in fixed]] = 1e7
            for i in range(1, len(times) - 1):
                if times[i + 1] - times[i - 1] != 2 or times[i] in fixed:
                    continue
                d = values[i] - 0.5 * (values[i - 1] + values[i + 1])
                if np.linalg.norm(d) > 38 and np.linalg.norm(values[i + 1] - values[i - 1]) < 28:
                    weight[i] = 0.13
            new = spacing(times, values, weight, base * np.clip((fps / 24) ** 4, 0.15, 96))
            if name.endswith(("_knee", "_elbow")):
                # The guide is a point on one block. A temporary loss of the
                # middle joint can drive an unrestricted spline through the end.
                new[:, 2] = np.clip(new[:, 2], 0.0, 1.0)
            for i, f in enumerate(times):
                if f not in fixed:
                    samples[f][name] = new[i]


def calibrate(observed, cuts, plan):
    from observed_plan import lens

    cameras = {}
    for first, last in zip(cuts, [*cuts[1:], plan["frames"] + 1]):
        group = {f: d for f, d in sorted(observed.items()) if first <= f < last}
        # Fit on a moving stage for a clear tracking pass. Stabilising
        # the absolute depth instead would dolly through the actor on
        # oblique angles and change the size of the near hand.
        fit = group
        offset_key = "follow" if any("follow" in d for d in group.values()) else "stage_offset"
        if group and all(offset_key in d for d in group.values()):
            fit = {
                f: {
                    **d,
                    "torso": d["torso"] - d[offset_key],
                    "body": {p: (x - d[offset_key], r) for p, (x, r) in d["body"].items()},
                }
                for f, d in group.items()
            }
        base = lens(fit, plan["input_aspect"], plan["aspect"])
        if fit and all(d.get("angled") for d in fit.values()) and not plan.get("tripod"):
            from oblique_pose import foreshorten

            base = foreshorten(base, fit, plan["aspect"])
        cams = fit_shot(fit, plan, first, base)
        if fit is not group:
            if len(cams) == 1:
                cams[str(max(group))] = cams[str(first)]
            for key, cam in list(cams.items()):
                offset = group.get(int(key), group[min(group)])[offset_key]
                cams[key] = np.round(np.array(cam) + np.r_[offset, offset, 0.0, 0.0], 6).tolist()
        cameras[first] = cams
        ticks = sorted(map(int, cams))
        for f, d in group.items():
            i = max(0, np.searchsorted(ticks, f, side="right") - 1)
            a, b = ticks[i], ticks[min(i + 1, len(ticks) - 1)]
            u = 0 if a == b else (f - a) / (b - a)
            d["projection"] = (1 - u) * np.array(cams[str(a)]) + u * np.array(cams[str(b)])
    plan["fitted"] = cameras


def adjust_tips(samples, observed, plan):
    """Small, camera-aware offset corrections, accepted only with a sound shoulder."""
    from seating import CHEST, HALF, HEAD, gap, projections

    for f, d in observed.items():
        blocks = d["body"]
        camera = d["projection"]
        eye = camera[:3]
        back = unit(eye - camera[3:6])
        right = unit(np.cross([0.0, 0.0, 1.0], back))
        up = np.cross(back, right)
        bank = math.radians(float(camera[7]))
        c, s = math.cos(bank), math.sin(bank)
        right, up = c * right + s * up, -s * right + c * up
        gain = 2 * math.tan(math.radians(camera[6] / 2))
        for part, (base, _, end) in CHAINS.items():
            if (
                not part.endswith("_arm")
                or part not in samples[f]
                or end not in d["uv"]
                or base not in d["uv"]
            ):
                continue
            p, m = blocks[part]

            def delta(pt, k):
                u, v = d["uv"][k]
                depth = (eye - pt) @ back
                return (
                    eye
                    - depth * back
                    + gain * depth * ((u - 0.5) * plan["aspect"] * right + (0.5 - v) * up)
                ) - pt

            dest = delta(p - m[:, 2], end)
            if length(dest) < 0.036:
                continue
            proximal = delta(p + m[:, 2], base)
            goal = 0.82 * dest + 0.18 * proximal
            goal *= min(1.0, 0.36 / max(length(goal), 1.0e-8))
            if d["method"] in ("r6", "2d", "3d"):
                goal *= 0.78
            # Reproject the upper end onto the chest before scoring. Respect
            # real intersections in 3D even if they are hidden by this lens.
            for _ in range(3):
                distances, normal = projections(
                    blocks["torso"], CHEST, (p + goal + 0.55 * m[:, 2], m), [0.5, 0.5, 0.45]
                )
                j = int(distances.argmax())
                if distances[j] <= -0.017:
                    break
                goal -= normal[j] * (distances[j] + 0.02)
            if length(goal) > 0.42 or length(goal) < 0.01:
                continue
            existing = samples[f].get(part + "_shift", np.zeros(3))
            other = "right_arm" if part == "left_arm" else "left_arm"
            limits = [
                (k, HEAD if k == "head" else HALF)
                for k in ("head", "left_leg", "right_leg", other)
                if k in blocks
            ]
            before = [min(-0.16, gap(blocks[k], size, (p, m))) for k, size in limits]
            for frac in (1.0, 0.65, 0.35):
                move = frac * goal
                if length(dest - move) > 0.98 * length(dest):
                    continue
                trial = (p + move, m)
                if not -0.5 < gap(blocks["torso"], CHEST, trial) < 0.005:
                    continue
                if any(
                    gap(blocks[k], size, trial) < old - 0.002
                    for (k, size), old in zip(limits, before)
                ):
                    continue
                samples[f][part + "_shift"] = existing + move
                blocks[part] = trial
                break
    for part in ("left_arm", "right_arm"):
        if any(part + "_shift" in row for row in samples.values()):
            for row in samples.values():
                if part in row:
                    row.setdefault(part + "_shift", np.zeros(3))
