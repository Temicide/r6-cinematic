"""Plan a lens from the action. Test occlusion in the projected scene, including unseen actors."""

import math
from collections import defaultdict
import numpy as np
from space import PARTS, SIZES, SIGN, camera, project
from timing import fields, number, span


def ranges(numbers):
    spans = []
    for x in sorted(set(numbers)):
        if spans and x == spans[-1][1] + 1:
            spans[-1][1] = x
        else:
            spans.append([x, x])
    return spans


def resolve(ref, t):
    if ref in t.props:
        return [ref]
    if ref in t.spec:
        return [ref + "." + p for p in PARTS]
    if isinstance(ref, str) and ref.endswith(".upper") and ref[:-6] in t.spec:
        return [ref[:-6] + "." + p for p in PARTS[:4]]
    t.part(ref)
    return [ref]


def shape(t, ref, i):
    if ref in t.props:
        return t.objects[ref][i], np.asarray(t.props[ref]["size"]) * 0.5
    owner, part = ref.split(".")
    return t.poses[owner][i][part], SIZES[part] * 0.5


def lens(t, shot):
    """Recover sparse start and end keys from a framing instruction, including an off-centre composition."""
    first, last = shot["frame"], shot["end"]
    spec = shot["aim"]
    fields(spec, "target yaw pitch roll fov height anchor pan dolly follow", "aim")
    target = spec.get("target")
    refs = [target] if isinstance(target, str) else target
    if not isinstance(refs, list) or not refs or not all(isinstance(k, str) for k in refs):
        raise ValueError("Choose one or more subjects for aim.target")
    parts = [q for ref in refs for q in resolve(ref, t)]
    from scene_sources import fraction

    anchor = fraction(spec.get("anchor", [0.5, 0.5]), "anchor")

    def value(k, d=0):
        return number(spec.get(k, d), k)

    fov = value("fov", 34)
    pitch = value("pitch", 6.0)
    follow = value("follow")
    if not 5 <= fov <= 110 or abs(pitch) > 85 or not 0 <= follow <= 1:
        raise ValueError(
            "Use fov from 5 to 110, a pitch within 85 degrees and follow between 0 and 1"
        )
    targets = []
    extents = []
    for i in range(first - 1, last):
        points = []
        for ref in parts:
            m, size = shape(t, ref, i)
            points.extend(m[:3, 3] + (SIGN * size) @ m[:3, :3].T)
        points = np.asarray(points)
        targets.append((points.max(0) + points.min(0)) / 2)
        extents.append(np.ptp(points, axis=0))
    # A fitted lens may expand for the whole shot. A face or inset may intentionally fill and crop it.
    scale = value(
        "height", max(max(e[2], np.linalg.norm(e[:2]) / t.aspect) for e in extents) * 1.35
    )
    if not 0.25 <= scale <= 1000:
        raise ValueError("Specify the picture height in studs at the subject")
    centre = np.mean(targets, axis=0)
    keys = {}
    hop = max(2, round(t.fps * 0.25))
    times = {first, last}
    if follow:
        times.update(range(first, last + 1, hop))
    if value("pan"):
        times.update(range(first, last + 1, max(1, math.ceil((last - first) / 12))))
    for f in sorted(times):
        u = (f - first) / max(1, last - first)
        yaw = math.radians(value("yaw") + u * value("pan"))
        p = math.radians(pitch)
        back = np.array([math.sin(yaw) * math.cos(p), math.cos(yaw) * math.cos(p), math.sin(p)])
        view, _ = camera(np.r_[back, 0.0, 0.0, 0.0, fov, value("roll")])
        window = targets[max(0, f - first - hop // 2) : f - first + 1 + hop // 2]
        focus = centre * (1 - follow) + np.mean(window, axis=0) * follow
        depth = scale / (2 * math.tan(math.radians(0.5 * fov))) + value("dolly") * u
        if depth <= 0.1:
            raise ValueError("Dolly moves through the subject")
        field = 2 * depth * math.tan(math.radians(0.5 * fov))
        dx = (anchor[0] - 0.5) * t.aspect * field
        dy = (0.5 - anchor[1]) * field
        focus = focus - view[:3, 0] * dx - view[:3, 1] * dy
        keys[str(f)] = np.r_[focus + depth * back, focus, fov, value("roll")].round(7).tolist()
    return keys


def cameras(t, shots):
    result = []
    for shot in shots:
        item = {
            k: v
            for k, v in shot.items()
            if k in ("frame", "label", "keys", "fit", "margin", "linear", "tangents")
        }
        if "aim" in shot:
            item["keys"] = lens(t, shot)
        result.append(item)
    return result


def view_sample(names, centres, axes, half, spheres, optics, aspect):
    """Cast rays to each solid. Compare the first surface, including self-occlusion.

    This is a conservative block proxy, not a segmentation of the final render. The
    head and non-spherical props are boxes. Each subject is judged on the same rays.
    """
    cam, fov = optics
    eye = cam[:3, 3]
    j = np.vstack((np.zeros((1, 3)), SIGN * 0.715, np.eye(3) * 0.86, -np.eye(3) * 0.86))
    local = half[:, None, :] * j
    local[spheres, 1:9] *= 0.71
    pts = centres[:, None, :] + np.einsum("bij,bkj->bki", axes, local)
    rays = pts.reshape(-1, 3) - eye
    origins = np.einsum("bi,bij->bj", eye - centres, axes)
    v = np.einsum("ri,bij->brj", rays, axes)
    near_zero = abs(v) < 1.0e-10
    v = np.where(near_zero, 1.0e-10, v)
    lo = (-half - origins)[:, None, :] / v
    hi = (half - origins)[:, None, :] / v
    start = np.minimum(lo, hi).max(axis=-1)
    end = np.maximum(lo, hi).min(axis=-1)
    front = np.where(end >= np.maximum(start, 0), np.maximum(start, 0), np.inf)
    for k in np.flatnonzero(spheres):
        dv = rays / half[k]
        base = (eye - centres[k]) / half[k]
        a = (dv * dv).sum(1)
        b = dv @ base
        c = base @ base - 1
        disc = b * b - a * c
        root = (-b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1.0e-12)
        front[k] = np.where((disc >= 0) & (root >= 0), root, np.inf)
    target = np.repeat(np.arange(len(names)), len(j))
    own = front[target, np.arange(len(rays))]
    other = front.argmin(axis=0)
    best = front.min(axis=0)
    xy = project(cam, fov, aspect, pts)
    on = (xy[..., 2] > 0.05) & (xy[..., 2] < 2000) & (np.abs(xy[..., :2] - 0.5).max(axis=2) <= 0.5)
    visible = on & (np.isfinite(own) & (own <= best + 0.0001)).reshape(on.shape)
    result = {}
    for k, name in enumerate(names):
        blocked = other.reshape(on.shape)[k][on[k] & ~visible[k]]
        result[name] = (
            float(on[k].mean()),
            float(visible[k].mean()),
            names[np.bincount(blocked).argmax()] if len(blocked) else None,
        )
    return result


def samples(t):
    names = [r + "." + p for r in t.spec for p in PARTS] + list(t.props)
    spheres = np.array([t.props.get(ref, {}).get("shape") == "sphere" for ref in names])
    for i in range(t.n):
        mats, half = zip(*(shape(t, k, i) for k in names))
        m = np.asarray(mats)
        yield view_sample(
            names, m[:, :3, 3], m[:, :3, :3], np.asarray(half), spheres, t.camera[i], t.aspect
        )


def check(t, rules):
    """Check cast visibility and explicit requirements over each complete interval."""
    if not isinstance(rules, list):
        raise ValueError("visibility must be a list")
    summaries = []
    if not rules:
        return summaries
    pictures = list(samples(t))
    for rule in rules:
        fields(rule, "from to target state minimum min_length", "visibility")
        lo, hi = span(rule, t.n, "visibility")
        target = rule.get("target")
        if not isinstance(target, str):
            raise ValueError("Name a role, prop or specific block for visibility")
        parts = resolve(target, t)
        state = rule.get("state", "visible")
        if state == "face" and not target.endswith(".head"):
            raise ValueError("A face check needs the actor head")
        if state not in ("visible", "out", "occluded", "absent", "face"):
            raise ValueError("Choose visible, face, out, occluded or absent")
        threshold = number(rule.get("minimum", 0.5), "minimum visibility")
        if not 0 < threshold <= 1:
            raise ValueError("Visibility fraction must be between zero and one")
        required = None
        if "min_length" in rule:
            key = target.partition(".")[2]
            if state != "visible" or key not in PARTS[2:] or len(parts) != 1 or target in t.props:
                raise ValueError("min_length needs one visible arm or leg")
            required = number(rule["min_length"], "min_length")
            if required <= 0:
                raise ValueError("Give a positive limb length in picture heights")
        warnings = []
        lengths = []
        scores = []
        blockers = defaultdict(list)
        for f in range(lo, hi + 1):
            shot = pictures[f - 1]
            placed, visible, other = zip(*(shot[k] for k in parts))
            scores.append(round(float(np.mean(visible)), 4))
            facing = False
            if state == "face":
                head = t.poses[target.split(".")[0]][f - 1]["head"]
                v = t.camera[f - 1][0][:3, 3] - head[:3, 3]
                facing = float(v @ head[:3, 1]) > 0.1 * np.linalg.norm(v)
            ok = {
                "face": facing and np.mean(visible) >= threshold,
                "visible": np.mean(visible) >= threshold,
                "out": max(placed) == 0,
                "absent": max(visible) == 0,
                "occluded": np.mean(placed) >= threshold and max(visible) == 0,
            }[state]
            if required is not None:
                m, half = shape(t, target, f - 1)
                points = m[:3, 3] + np.array([[-1.0], [1.0]]) * half[2] * m[:3, 2]
                xy = project(*t.camera[f - 1], t.aspect, points)
                projected = (
                    0.0
                    if np.min(xy[:, 2]) <= 0.05
                    else float(np.linalg.norm((xy[0, :2] - xy[1, :2]) * [t.aspect, 1]))
                )
                lengths.append(projected)
                ok = ok and projected + 1.0e-6 >= required
            if not ok:
                warnings.append(f)
                for k in set(other) - {None}:
                    blockers[k].append(f)
        summaries.append(
            {
                "target": target,
                "from": lo,
                "to": hi,
                "state": state,
                "failed": ranges(warnings),
                "range": [min(scores), max(scores)],
                **(
                    {
                        "shortest": round(min(lengths), 6),
                        "frame": lo + int(np.argmin(lengths)),
                        "min_length": required,
                    }
                    if lengths
                    else {}
                ),
                "blockers": {p: ranges(v) for p, v in sorted(blockers.items())},
            }
        )
    return summaries
