"""Resolve a diagonal reach whose shoulders, hips and spine project onto one another."""

import math

import numpy as np

from landmarks import CHAINS
from retarget import length, spin, unit


def basis(p):
    # Weak perspective. For a pair of perpendicular unit axes the larger
    # singular value of their projection is the common scale. Choose the
    # forward branch only after checking the head, knees and trailing limb.
    side = (p["right_shoulder"] - p["left_shoulder"]) / 0.76
    back = p["neck"] - p["hip"]
    proj = np.column_stack((side, back))[[0, 2]]
    size = np.linalg.svd(proj, compute_uv=False)[0]
    if not size > 0.1:
        return
    x, z = (proj / size).T
    y = math.sqrt(max(0.0, 1.0 - z @ z))
    if y < 0.15 or x[0] < 0.12 or z[1] < 0.08:
        return
    across = np.array([x[0], -(x @ z) / y, x[1]])
    up = np.array([z[0], y, z[1]])
    front = np.cross(up, across)
    lean = math.degrees(math.atan2(up[1], up[2]))
    twist = math.degrees(math.atan2(-front[0], across[0]))
    # In a drawing the two shoulders can be compressed for the silhouette.
    # The full orthographic solution can put the sleeve over the head.
    # Keep the projected spine angle while tempering the inferred depth.
    lean *= 0.83
    tilt = math.degrees(math.atan2(-z[0] * math.cos(math.radians(lean)), z[1]))
    return lean, tilt, 0.83 * twist


def trailing(data):
    """Look for one extended trailing leg leaving the picture and a tucked knee."""
    p = data.get("xyz", {})
    needed = {
        "neck",
        "hip",
        "head",
        "right_shoulder",
        "left_shoulder",
        "right_hip",
        "left_hip",
        "left_knee",
        "right_knee",
    }
    if (
        data.get("method") != "2d"
        or data.get("corrected")
        or not needed <= p.keys()
        or data.get("angle", (None,))[0] not in (0.0, 180.0, -180.0)
        or data.get("hint", "auto") != "auto"
        or data.get("turn")
        or data.get("rigid")
    ):
        return
    back = p["neck"] - p["hip"]
    h = length(back)
    if (
        h < 0.125
        or not 0.16 < back[2] / h < 0.75
        or np.dot(p["head"] - p["neck"], back) < 0.06 * h * h
    ):
        return
    for joint in ("shoulder", "hip"):
        line = p["right_" + joint] - p["left_" + joint]
        if (
            line[0] <= 0.0
            or not 0.20 < length(line) / h < 1.08
            or abs(np.dot(unit(line), unit(back))) < 0.46
        ):
            return
    tips = [k for k in ("right_ankle", "left_ankle") if k in p and k in data["uv"]]
    if len(tips) != 1:
        return
    tip = tips[0]
    uv = data["uv"][tip]
    axis = p[tip] - p[tip.replace("_ankle", "_hip")]
    if (
        min(*uv, 1 - uv[0], 1 - uv[1]) > 0.088
        or length(axis) < 1.55 * h
        or unit(axis) @ unit(back) > -0.77
    ):
        return
    other = "left_leg" if tip.startswith("right") else "right_leg"
    hip, knee, ankle = CHAINS[other]
    upper = p[knee] - p[hip]
    if (
        ankle in data.get("inferred", {})
        or not 0.35 < length(upper) / h < 1.6
        or unit(upper)[2] > -0.45
    ):
        return
    return other


def suggest(group, holds):
    repeated = {f for a, b in holds for f in range(a + 1, b + 1)}
    frames = sorted(group)
    if (
        len(group) < 6
        or frames[-1] - frames[0] != len(group) - 1
        or len(repeated.intersection(group)) < 2
        or not 4 <= len(set(group) - repeated) <= 40
    ):
        return {}
    legs = {trailing(d) for d in group.values()}
    if len(legs) != 1 or None in legs:
        return {}
    side = legs.pop()
    angles = {f: basis(d["xyz"]) for f, d in group.items()}
    if any(v is None for v in angles.values()):
        return {}
    values = np.array(list(angles.values()))
    if np.max(np.ptp(values, axis=0)) > 29 or abs(values).max() > 75:
        return {}
    return {f: (theta, side) for f, theta in angles.items()}


def guide(data, reading):
    """Give the rigid leg a forward bend. Never add an observed ankle or a plant."""
    angles, side = reading
    hip, knee, ankle = CHAINS[side]
    p = data["xyz"]
    height = length(p["neck"] - p["hip"])
    upper = unit(p[knee] - p[hip])
    proposal = p[knee] + height * 0.55 * unit(upper + [0.0, 1.0, 0.0])
    return dict(data, inferred={**data.get("inferred", {}), ankle: proposal}, inclined=angles)


def attitude(angles):
    lean, tilt, twist = angles
    return lean, tilt, twist, spin(0, -lean) @ spin(1, -tilt) @ spin(2, twist)


def compose(group, ticks, basis, aspect, fov, eyes):
    """An edge crop is a lower bound on reach. Use one bounded dolly for the shot."""
    gain = 2 * math.tan(math.radians(fov / 2))
    ratio = []
    for f, eye in zip(ticks, eyes):
        d = group[f]
        for part in ("left_leg", "right_leg"):
            key = CHAINS[part][2]
            if key not in d["uv"] or part not in d["body"]:
                continue
            c, r = d["body"][part]
            points = np.array([c - r[:, 2], d["torso"]]) @ basis.T
            span = gain * (eye[2] - points[:, 2:])
            if span.min() < 0.25:
                return
            q = (points[:, :2] - eye[:2]) / span
            uv = d["uv"]
            aim = (uv[key] - 0.5 * (uv["hip"] + uv["neck"])) * [aspect, -1.0]
            ratio.append(length(q[0] - q[1]) / max(0.12, length(aim)))
    if len(ratio) < 0.8 * len(ticks):
        return
    fit = np.clip(0.29 + 0.71 * np.median(ratio), 0.80, 1.0)
    corrections = []
    for eye, f in zip(eyes, ticks):
        d = group[f]
        center = d["torso"]
        uv = (d["uv"]["hip"] + d["uv"]["neck"]) / 2
        diff = (basis[2] @ center - eye[2]) * (1 - fit)
        eye[2] += diff
        eye[:2] -= gain * diff * (uv - 0.5) * [aspect, -1.0]
        c, r = d["body"]["torso"]
        xyz = basis @ (c + r[:, 2])
        xy = (d["uv"]["neck"] - 0.5) * [aspect, -1.0]
        scale = (eye[2] - xyz[2]) * gain
        corrections.append(xyz[:2] - eye[:2] - xy * scale)
    # Use one bounded neck correction across the shot.
    value = np.median(corrections, axis=0) * 0.70
    eyes[:, :2] += value * min(1.0, 0.18 / max(length(value), 1.0e-8))


def foreshorten(base, group, aspect):
    """Use perspective for a sustained trailing limb much larger than the receding trunk."""
    span = []
    for d in group.values():
        if not d.get("angled") or set(d) & {"camera", "fov", "stage_offset", "follow"}:
            return base
        u = d["uv"]
        h = length((u["hip"] - u["neck"]) * [aspect, 1.0])
        if h < 0.08:
            return base
        tips = [k for k in ("right_ankle", "left_ankle") if k in u]
        if len(tips) != 1:
            return base
        span.append(length((u[tips[0]] - u["hip"]) * [aspect, 1.0]) / h)
    if not span or np.percentile(span, 20) < 1.65:
        return base
    theta = float(np.clip(36.0 + 60.0 * (np.median(span) - 1.70), 36.0, 68.0))
    if theta <= base[6]:
        return base
    cam = np.array(base, float)
    cam[:3] = cam[3:6] + (cam[:3] - cam[3:6]) * np.tan(np.radians(0.5 * base[6])) / np.tan(
        np.radians(0.5 * theta)
    )
    cam[6] = theta
    return cam.tolist()


def suspend(samples, observed, plan, classic):
    """A tucked knee with a long airborne silhouette supplies no usable floor print.

    A provisional stage height preserves the composition. This gives the
    director space to set a real trajectory once takeoff and support are known.
    """
    if (
        plan.get("tripod")
        or plan.get("plants")
        or plan.get("flights")
        or set(plan.get("fitted", {})) != {1}
        or len(observed) != plan["frames"]
        or not all(d.get("angled") for d in observed.values())
    ):
        return False
    from seating import sole, classic_pose, portable_pose

    if not classic:
        from body import Actor

        actor = Actor("Sample", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])
    low = []
    for row in samples.values():
        q = classic_pose(row, {}) if classic else portable_pose(row, actor)
        if not {"right_leg", "left_leg"} <= q.keys():
            return False
        low.extend(sole(q[k]) for k in ("left_leg", "right_leg"))
    if min(low) < -0.20 or min(low) > 0.42:
        return False
    rise = 0.48 - min(low)
    for row in samples.values():
        if classic:
            row.pop("up", None)
        row["hip"] += rise
    for cam in plan["fitted"][1].values():
        cam[2] += float(rise)
        cam[5] += float(rise)
    for d in observed.values():
        d["projection"][[2, 5]] += rise
    return True


def head_tilt(samples, observed, plan):
    """A foreshortened ear pair can suggest a nod the rest of the face never made.

    Use the nose to check the neck-to-ear direction. Only replace a
    collapsed reading in a quiet diagonal pose, on its exposure clock.
    Never change the head points themselves or bridge a long loss.
    """
    if len(plan.get("holds", ())) < 3 or not plan.get("hold_camera"):
        return []
    skipped = {f for a, b in plan["holds"] for f in range(a + 1, b + 1)}
    ticks = [f for f in sorted(observed) if f not in skipped]
    if not 5 <= len(ticks) <= 40 or any(
        d.get("method") != "2d"
        or d.get("corrected")
        or not d.get("angled")
        or d.get("detector") != "rtmw"
        or d.get("hint") not in (None, "auto")
        or not {"head", "neck", "nose"} <= d["uv"].keys()
        or "look" not in samples[f]
        for f, d in observed.items()
    ):
        return []
    neck, ears, nose = np.array(
        [[observed[f]["uv"][k] for f in ticks] for k in ("neck", "head", "nose")]
    )
    vertical = neck[:, 1] - ears[:, 1]
    span = np.median(vertical)
    if span < 0.04 or np.min(vertical) < 0.003:
        return []
    # A real nod shortens both projected offsets. Require the second
    # facial cue to stay at normal height, and agreement on nearby keys.
    face = neck[:, 1] - nose[:, 1]
    typical = np.median(face)
    if typical < 0.04:
        return []
    bad = (vertical < 0.73 * span) & (face >= 0.88 * typical) & (face - vertical > 0.32 * span)
    stable = np.flatnonzero(~bad)
    roll = np.array([samples[f]["look"][2] for f in ticks])
    if len(stable) < 4 or len(stable) < 0.65 * len(ticks) or np.ptp(roll[stable]) > 15.0:
        return []
    changes = []
    for i in np.flatnonzero(bad):
        if min(abs(i - stable)) > 1:
            continue
        replacement = float(np.interp(i, stable, roll[stable]))
        if not 9.0 < abs(replacement - roll[i]) < 36.0:
            continue
        f = ticks[i]
        samples[f]["look"] = np.r_[samples[f]["look"][:2], replacement]
        changes.append(f)
    return changes
