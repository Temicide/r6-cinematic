"""Bounded adjustments to an artist's starting pose or lens using measured picture landmarks."""

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np

from body import tip
from inspect_motion import judge
from space import LEGS, PARTS, camera, project, sole
from study import reference
from take import Take, load, series


def minimise(fn, dimensions):
    """Damped least squares in units of allowable edits. Keep the prior in underdetermined views."""
    x = np.zeros(dimensions)
    error = fn(x)
    mu = 0.0006
    for _ in range(20):
        jac = np.column_stack([(fn(x + v) - error) / 0.0008 for v in np.eye(dimensions) * 0.0008])
        step = np.linalg.solve(jac.T @ jac + mu * np.eye(dimensions), -jac.T @ error)
        new = np.clip(x + step, -1, 1)
        if np.linalg.norm(new - x) < 2e-5:
            break
        e = fn(new)
        if e @ e < error @ error:
            x, error = new, e
            mu = max(mu * 0.42, 0.00001)
        else:
            mu *= 6
    return x


def mismatch(t, f, ref, uv):
    seen = project(*t.camera[f - 1], t.aspect, t.pose(ref, f - 1))[:2]
    return float(np.linalg.norm((seen - uv) * (t.aspect, 1)))


def pose_fit(t, b, role, target):
    f = b["frame"]
    a = t.actors[role]
    wants = {n.split(".")[1]: v for n, v in b["points"].items() if n.startswith(role + ".")}
    if not wants:
        return
    base = a.channels(f)
    unknown = []
    # With one hand landmark, rotate that hand. Moving the entire character would fake the reach.
    if "head" in wants or "torso" in wants:
        for key, width in (("move", [0.3, 0.30]), ("hip", [0.20]), ("lean", [14]), ("tilt", [12])):
            if a.stride and key == "move":
                continue
            for j, limit in enumerate(width):
                unknown.append((key, j, limit))
    for p in wants:
        if p not in PARTS[2:] or p in a.fixed or (p in LEGS and a.stride):
            continue
        if any(part == p and lo <= f <= hi for part, lo, hi, _, _ in a.plants):
            continue
        if any(
            c["a"] == role + "." + p and c.get("from", 1) <= f <= c.get("to", c.get("from", 1))
            for c in t.contacts
        ):
            continue
        unknown.extend(((p, 0, 35.0), (p, 1, 28.0)))
    if not unknown:
        return

    def channels(x):
        d = deepcopy(base)
        for v, (k, j, limit) in zip(x, unknown):
            if k == "move":
                d.setdefault(k, np.zeros(2))
            if k in PARTS:
                d.setdefault(k, np.zeros(3))
            if k in PARTS or k == "move":
                d[k][j] += v * limit
            else:
                d[k] = d.get(k, 2 if k == "hip" else 0) + v * limit
        return d

    def residual(x):
        row, _ = a.evaluate(f, channels(x))
        out = []
        for p, uv in wants.items():
            q = project(*t.camera[f - 1], t.aspect, tip(row[p], p))
            out.extend((q[:2] - uv) * (t.aspect, 1))
        out.extend(min(0.0, sole(row[p]) - a.at[2]) * 0.3 for p in LEGS)
        return np.r_[out, x * 0.011]

    x = minimise(residual, len(unknown))
    values = channels(x)
    row = target["actors"][role]["keys"].setdefault(str(f), {})
    for v, (k, j, limit) in zip(x, unknown):
        if abs(v) < 0.0001:
            continue
        row[k] = np.asarray(values[k]).round(5).tolist()
        # A newly introduced channel otherwise holds its first value back to F1 and
        # its last value to the end. Preserve the neighbouring blocking poses.
        curve = a.curves.get(k)
        keys = target["actors"][role]["keys"]
        guards = a.keys | t.anchors | ({t.n} if not t.loop else set())
        sides = (
            (curve is None or f < curve.start, max((q for q in guards if q < f), default=None)),
            (curve is None or f > curve.last, min((q for q in guards if q > f), default=None)),
        )
        for protect, anchor in sides:
            if protect and anchor:
                shape = np.asarray(values[k])
                old = curve(anchor) if curve else np.full_like(shape, 2 if k == "hip" else 0)
                keys.setdefault(str(anchor), {}).setdefault(k, np.asarray(old).tolist())


def lens_fit(t, beats, target, tripod=False):
    f = beats[0]["frame"]
    i = max(i for i, s in enumerate(t.shots) if s["frame"] <= f)
    desc = t.shots[i]
    if tripod:
        if len(desc["keys"]) != 1:
            raise ValueError(
                f"Shot at F{desc['frame']} has a moving lens. Start tripod fitting from one camera key."
            )
        f = desc["frame"]
    if "shots" not in target:
        target["shots"] = deepcopy(t.shots)
    base = series(desc["keys"], t.n, 8, "lens", desc.get("linear", False))(f)
    m, fov = t.camera[f - 1]
    base[6] = fov
    span = np.linalg.norm(base[:3] - base[3:6]) * math.tan(math.radians(fov * 0.5))

    def params(x):
        v = base.copy()
        v[3:6] += m[:3, :2] @ x[:2] * span * 0.46
        if len(x) > 2:
            v[6] = np.clip(fov * math.exp(0.28 * x[2]), 1, 118)
        return v

    points = np.asarray([t.pose(ref, b["frame"] - 1) for b in beats for ref in b["points"]])
    screen = np.asarray([uv for b in beats for uv in b["points"].values()])

    def residual(x):
        uv = project(*camera(params(x)), t.aspect, points)[:, :2]
        return np.r_[((uv - screen) * (t.aspect, 1)).ravel(), 0.009 * x]

    # A lone point cannot distinguish zoom from aim. Use the prior focal length.
    x = minimise(residual, 3 if np.linalg.norm(np.ptp(screen, axis=0)) > 0.03 else 2)
    target["shots"][i]["keys"][str(f)] = params(x).round(6).tolist()


def fit(path, out, kind):
    src = Path(path).resolve(strict=True)
    if src.is_dir():
        src = src / "motion.json"
    dest = Path(out).absolute()
    if dest.parent.resolve() != src.parent or dest.exists() or dest.suffix.lower() != ".json":
        raise ValueError(
            "Supply a fresh --out JSON beside the motion plan. Keep your previous pose."
        )
    data = load(src)
    t = Take(data)
    reference(src.parent, t)
    target = deepcopy(data)
    selected = [b for b in t.beats if b.get("points")]
    if not selected:
        raise ValueError("Measure important screen points in beats[].points first")
    before = judge(t)
    if kind == "tripod":
        for shot, last in zip(t.shots, [x["frame"] for x in t.shots[1:]] + [t.n + 1]):
            marks = [b for b in selected if shot["frame"] <= b["frame"] < last]
            if marks:
                lens_fit(t, marks, target, True)
    else:
        for b in selected:
            if kind == "body":
                for role in t.spec:
                    pose_fit(t, b, role, target)
            else:
                lens_fit(t, [b], target)
    candidate = Take(target)
    after = judge(candidate)

    def quality(report):
        return {
            (i["part"], i["kind"], f)
            for i in report["issues"]
            if i["level"] == "error" and i["kind"] != "screen"
            for a, b in i["frames"]
            for f in range(a, b + 1)
        }

    introduced = quality(after) - quality(before)
    a, b = 0.0, 0.0
    for beat in selected:
        f = beat["frame"]
        for ref, uv in beat["points"].items():
            start = mismatch(t, f, ref, uv)
            end = mismatch(candidate, f, ref, uv)
            a += start**2
            b += end**2
            print(f"F{f} {ref}   {start:.4f} -> {end:.4f} picture heights")
    if b >= a - 1e-9:
        raise ValueError("No net improvement. Recheck the side, depth, lens and starting pose.")
    if introduced:
        raise ValueError(
            f"Adjustment broke a constraint {sorted(introduced)[:3]}. Improve the starting pose or choose the other fit."
        )
    with dest.open("x", encoding="utf-8") as f:
        json.dump(target, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("Check this candidate in motion, especially arcs and adjacent exposures:", dest)
