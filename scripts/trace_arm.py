"""Recompose a relaxed arm in the directed shot when a whole-body fit distorts the sleeve."""

from copy import deepcopy
import math
import numpy as np

from retarget import angles, simplify, unit
from scene_cues import emit
from space import project
from take import Take


def visible(row, side, aspect):
    """Require a visible shoulder, elbow, wrist and spine. Do not straighten a folded elbow."""
    points = row.get("uv", {})
    names = [side + "_" + k for k in ("shoulder", "elbow", "wrist")] + ["neck", "hip"]
    if not all(k in points and k not in row.get("inferred", {}) for k in names):
        return None
    u, v, w, neck, hip = [np.asarray(points[k][:2]) * [aspect, -1.0] for k in names]
    arm = w - u
    n = np.linalg.norm
    length = n(arm)
    torso = n(neck - hip)
    if torso < 0.08 or not 0.68 <= length / torso <= 1.36:
        return False
    # A foreshortened or bent arm needs depth and a different silhouette.
    if length < 0.952 * (n(v - u) + n(w - v)) or min(n(w - v), n(v - u)) < 0.18 * length:
        return False
    if arm[1] > -0.785 * length or np.dot(arm, hip - neck) < 0.725 * length * torso:
        return False
    return unit(arm)


def observe(t, role, side, trace):
    first, last = trace["from"], trace["to"]
    rows = {}
    for f in range(first, last + 1):
        v = visible(trace["frames"].get(str(f), {}), side, t.aspect)
        if v is False:
            return {}
        if v is not None:
            rows[f] = v
    chain = {side + "_" + name for name in ("shoulder", "elbow", "wrist")}
    excluded = {
        int(f)
        for f, names in trace.get("declared_hidden", {}).items()
        if set(names) & chain and first <= int(f) <= last
    }
    n = last - first + 1
    if len(rows) < max(6, 0.5 * n, 0.68 * (n - len(excluded))):
        return {}
    seen = sorted(rows)
    gap = max(2, round(0.20 * t.fps))
    if max(seen[0] - first, last - seen[-1]) > gap:
        return {}
    for i, (a, b) in enumerate(zip(seen, seen[1:])):
        if b - a - 1 <= gap:
            continue
        # A short, deliberately masked passage can use the surrounding
        # curves. Require several observations on both sides. Never create
        # new measurements in the hidden range or infer an impact there.
        if (
            b - a - 1 > round(0.5 * t.fps)
            or i < 2
            or len(seen) - i - 1 < 3
            or not set(range(a + 1, b)) <= excluded
            or np.linalg.norm(rows[b] - rows[a]) > 0.23
        ):
            return {}
    # Reject a rapid accent or a large change in direction. No global smoothing.
    d = np.linalg.norm(np.diff(np.array(list(rows.values())), axis=0), axis=1)
    if max(d / np.diff(seen)) > 0.23 or max(d) > 0.38:
        return {}
    if len(rows) > 7 and max(d) > 0.07:
        same = np.flatnonzero((d < 1.0e-6) & (np.diff(seen) == 1))
        if np.any(np.diff(same) == 1):
            return {}
    # A quantized tip can repeat for one sample during a real move. Check
    # the rest of the chain before assuming the whole drawing was held.
    for i, j in zip(seen, seen[1:]):
        if j - i == 1:
            p, q = [trace["frames"][str(k)]["uv"] for k in (i, j)]
            if all(
                np.array_equal(p[k], q[k])
                for k in ("neck", "hip", side + "_shoulder", side + "_elbow", side + "_wrist")
            ):
                return {}
    return rows


def direction(chest, centre, lens, v, sign):
    """A perspective line and the lens centre define a plane through the shoulder."""
    view, _ = lens
    r = view[:3, :3]
    q = r.T @ (centre - view[:3, 3])
    if q[2] >= -0.1:
        return None
    normal = np.array([-v[1], v[0]])
    cross = r @ unit(np.r_[normal, np.dot(normal, q[:2]) / (-q[2])])
    # Choose a relaxed direction close to gravity in this plane. A slightly
    # forward swing keeps the hand on the acting side as the chest inclines.
    aim = unit(-0.32 * chest[:, 2] + 0.055 * chest[:, 1] - [0, 0, 0.68])
    aim = unit(aim - cross * np.dot(cross, aim))
    local = chest.T @ aim
    swing, spread = angles(local, sign)
    if abs(swing) > 32 or not -1.25 <= spread <= 43:
        return None
    return np.array([swing, max(1.0, spread), 0.0])


def propose(t, role, part, rows, a, b):
    sign = 1 if part == "right_arm" else -1
    from scene_cues import rest

    data = t.actors[role]
    fit = {}
    for f, v in rows.items():
        mid = t.poses[role][f - 1]["torso"]
        basis = mid[:3, :3]
        centre = mid[:3, 3] + basis[:, 0] * 1.5 * sign
        pose = direction(basis, centre, t.camera[f - 1], v, sign)
        if pose is None:
            return {}
        fit[f] = pose
    # A short stationary run can be noisy at the detector's pixel scale.
    # Never bridge a missing observation or smear a rapid movement.
    span = min(3, max(1, round(0.055 * t.fps)))
    width = min(max(2, round(0.085 * t.fps)), (b - a) // 4)
    result = {}
    for f, x in fit.items():
        neighbours = [
            (p, fit[p])
            for p in range(f - span, f + span + 1)
            if p in fit and all(r in fit for r in range(min(p, f), max(p, f) + 1))
        ]
        if len(neighbours) >= 3:
            values = np.array([y for p, y in neighbours])
            if np.max(np.ptp(values, axis=0)) < 8:
                weights = [span + 1 - abs(p - f) for p, y in neighbours]
                x = 0.25 * x + 0.75 * np.average(values, axis=0, weights=weights)
        # Ease into and out of the selected motion from unowned rest.
        # Never extend the changed interval into the neighbouring performance.
        for j in (a - 1, b + 1):
            if j < 1 or j > t.n or (a if j < a else j) in t.cuts:
                continue
            u = min(1.0, abs(f - j) / max(1, width))
            if u < 1:
                p = data.channels(j).get(part, rest(part))
                # A zero-slope endpoint over a short interval can put all
                # the travel into one middle frame. Share the change in speed.
                w = 0.5 * (u + u * u * (3.0 - 2.0 * u))
                x = p + (x - p) * w
        result[f] = x
    return result


def audit(t, role, part, a, b, rows):
    off = []
    for f, v in rows.items():
        m = t.poses[role][f - 1][part]
        front = m[:3, 3] + m[:3, 2]
        wrist = m[:3, 3] - m[:3, 2]
        s, e = project(*t.camera[f - 1], t.aspect, [front, wrist])
        d = (e - s)[:2] * [t.aspect, -1]
        if min(s[2], e[2]) <= 0 or np.linalg.norm(d) < 0.015:
            return None
        off.append(math.degrees(math.acos(np.clip(np.dot(unit(d), v), -1, 1))))
    # A third difference straddling the boundary needs three unchanged
    # neighbours. A cut is a discontinuity, so stop at each end of the shot.
    low = max(a - 3, max(f for f in t.cuts if f <= a))
    high = min(b + 3, min((f - 1 for f in t.cuts if f > b), default=t.n))
    samples = []
    for i in range(4 * (low - 1), 4 * (high - 1) + 1):
        body = t.sample(i * 0.25)[0][role][part]
        samples.append(body[:3, 3] - body[:3, 2])
    tip = np.asarray(samples)
    peak = np.linalg.norm(np.diff(tip, axis=0), axis=1) * t.fps * 4
    speed = np.linalg.norm(np.diff(tip[::4], axis=0), axis=1) * t.fps
    jerk = np.linalg.norm(np.diff(tip[::4], n=3, axis=0), axis=1)
    return dict(
        mean_degrees=round(float(np.mean(off)), 4),
        worst_degrees=round(float(max(off)), 4),
        peak_studs_s=round(float(max(speed)), 5),
        peak_subframe_studs_s=round(float(max(peak)), 5),
        peak_third_difference=round(float(max(jerk)), 6),
    )


def protected(movie, t, board, trace, role, part):
    actor = board["actors"][role]
    a, b = trace["from"], trace["to"]
    shift = part + "_shift"
    if (
        trace.get("arm_fit") == "solver"
        or shift not in trace["solver_offsets"]
        or trace["via"] != "human"
    ):
        return True
    names = {part, shift, part.split("_")[0] + "_elbow"}
    if names & {k for v in actor.get("keys", {}).values() for k in v}:
        return True
    if actor.get("cues") or actor.get("walk") or actor.get("lag") or actor.get("tangents"):
        return True
    if (
        movie.get("pins")
        or movie.get("exposures")
        or actor.get("pins")
        or actor.get("timing")
        or actor.get("bridges")
        or actor.get("capture")
    ):
        return True
    if sum(1 for tr in board["tracks"] if tr["who"] == role and set(tr["channels"]) & names) > 1:
        return True
    if any(k not in (part, shift) for k in trace["channels"]):
        return True
    if movie.get("contacts") or t.props or any(t.stepped[role]) or actor.get("flights"):
        return True
    if any(
        p.get("who") == role and a <= p["frame"] <= b and p.get("seen")
        for p in board.get("marks", [])
    ):
        return True
    if any(a <= int(f) <= b for f in movie.get("events", {})):
        return True
    if any(
        x.get("focus") or x.get("event") or x.get("ball")
        for x in board["beats"]
        if a <= x["frame"] <= b
    ):
        return True
    if any(
        rule.get("role") == role and rule.get("part") == part for rule in board.get("checks", [])
    ):
        return True
    return False


def outside(t, new, role, part, a, b):
    # Keys next to the boundary can change the cubic tangent outside a trace.
    for j in (a - 3, a - 2, b + 1, b + 2):
        if not 1 <= j < t.n:
            continue
        for q in (0.25, 0.5, 0.75):
            x, y = [take.sample(j - 1 + q)[0][role][part] for take in (t, new)]
            if not np.allclose(x, y, rtol=0, atol=2.0e-6):
                return False
    return True


def adapt(movie, t, board, used, traces):
    """Preserve the original geometry fit unless a sparse local candidate passes independent checks."""
    from scene_plan import inspect

    reports = []
    for trace in traces:
        role = trace["who"]
        for part in ("right_arm", "left_arm"):
            if part not in trace["channels"] or protected(movie, t, board, trace, role, part):
                continue
            a, b = trace["from"], trace["to"]
            rows = observe(t, role, part.split("_")[0], trace)
            if not rows:
                continue
            shift = part + "_shift"
            keys = movie["actors"][role]["keys"]
            changed = {f: set(keys.get(str(f), {})) & {part, shift} for f in range(a, b + 1)}
            if any(v - set(used.get(role, {}).get(f, [])) for f, v in changed.items()):
                continue
            if not any(part in v for v in changed.values()):
                continue
            before = audit(t, role, part, a, b, rows)
            if before is None:
                continue
            start = dict(
                who=role, part=part, first=a, last=b, before=before, observed=len(rows), kept=False
            )
            reports.append(start)
            if before["mean_degrees"] < 6 and before["peak_studs_s"] < 16:
                continue
            poses = propose(t, role, part, rows, a, b)
            if not poses:
                continue
            temp = deepcopy(movie)
            frames = temp["actors"][role]["keys"]
            for f, names in changed.items():
                if not names:
                    continue
                for k in names:
                    del frames[str(f)][k]
                if not frames[str(f)]:
                    del frames[str(f)]
            ticks = list(poses)
            boundaries = set()
            for f, g in zip(ticks, ticks[1:]):
                if g - f >= 3:
                    boundaries.update([f, g])
            keep = [
                ticks[i]
                for i in simplify(
                    ticks, list(poses.values()), np.array([1.0, 1.5, 1.0]), boundaries
                )
            ]
            for f in keep:
                frames.setdefault(str(f), {})[part] = emit(poses[f])
            temp["actors"][role]["keys"] = dict(sorted(frames.items(), key=lambda q: int(q[0])))
            try:
                new = Take(temp)
                after = audit(new, role, part, a, b, rows)
                if after is None:
                    continue
                start["after"] = after
                if (
                    after["mean_degrees"] > before["mean_degrees"] + 0.15
                    or after["worst_degrees"] > before["worst_degrees"] + 0.25
                ):
                    continue
                if after["peak_studs_s"] > max(before["peak_studs_s"] * 1.05, 4.0):
                    continue
                if after["peak_subframe_studs_s"] > max(
                    before["peak_subframe_studs_s"] * 1.05, 4.0
                ):
                    continue
                if after["peak_third_difference"] > max(
                    0.045, before["peak_third_difference"] * 1.05
                ):
                    continue
                if (
                    before["mean_degrees"] - after["mean_degrees"] < 2
                    and after["peak_studs_s"] > 0.65 * before["peak_studs_s"]
                ):
                    continue
                if inspect(new, board)["issues"]:
                    continue
            except ValueError:
                continue
            if any(
                not np.allclose(u[0], v[0], atol=2.0e-7, rtol=0) or abs(u[1] - v[1]) > 1.0e-6
                for u, v in zip(t.camera, new.camera)
            ):
                continue
            good = True
            for who, original in t.poses.items():
                for f, p in enumerate(original, 1):
                    for k, v in p.items():
                        if who == role and k == part and a <= f <= b:
                            continue
                        if not np.allclose(v, new.poses[who][f - 1][k], atol=1.0e-6, rtol=0):
                            good = False
            if not good:
                continue
            if not outside(t, new, role, part, a, b):
                continue
            movie, t = temp, new
            for f, names in changed.items():
                target = used[role]
                if names:
                    target[f] = [k for k in target[f] if k not in names]
                    if not target[f]:
                        del target[f]
            for f in keep:
                used[role].setdefault(f, []).append(part)
            start.update(kept=True, keys=keep)
    return movie, t, reports
