"""World-space commitments on native R6 blocks, independent of the delivery camera.

Times refer to inclusive, one-based drawings. Sample the actual curves at
quarter frames for a final result. A projected coincidence is insufficient.
"""

import numpy as np

KINDS = {"heading", "gap", "plant", "still"}
SHAPE = {
    "torso": (1.0, 0.5, 1.0),
    "head": (0.62, 0.6, 0.56),
    **{part: (0.5, 0.5, 1.0) for part in ("right_arm", "left_arm", "right_leg", "left_leg")},
}
FIELDS = {
    "heading": {"target", "limit"},
    "gap": {"target", "min", "max", "closing", "reopen"},
    "plant": {"limit", "height", "floor"},
    "still": {"limit", "degrees"},
}


def split(checks):
    if not isinstance(checks, list) or not all(
        isinstance(c, dict) and isinstance(c.get("kind"), str) for c in checks
    ):
        raise ValueError("Give each check a kind.")
    return [c for c in checks if c["kind"] in KINDS], [c for c in checks if c["kind"] not in KINDS]


def number(value, key, *, low=None, high=None):
    if (
        type(value) not in (float, int)
        or not np.isfinite(value)
        or (low is not None and value < low)
        or (high is not None and value > high)
    ):
        raise ValueError(f"Invalid {key} in world check")
    return float(value)


def horizontal(v):
    length = np.linalg.norm(v[..., :2], axis=-1, keepdims=True)
    return v[..., :2] / np.maximum(length, 1.0e-9), length[..., 0] > 1.0e-6


def gap(m, point, radius, part):
    """Signed sphere to oriented box distance. Negative means penetration."""
    local = np.einsum("nji,nj->ni", m[:, :3, :3], point - m[:, :3, 3])
    delta = abs(local) - SHAPE[part]
    return np.linalg.norm(np.maximum(delta, 0.0), axis=1) + np.minimum(delta.max(1), 0.0) - radius


def evaluate(checks, actors, targets, radii, *, first=1, divisions=4, partial=False):
    if type(divisions) is not int or divisions < 1:
        raise ValueError("Invalid sample rate")
    rules, _ = split(checks)
    if not rules:
        return []
    if not actors:
        raise ValueError("World checks require a staged actor")
    count = len(next(iter(actors.values()))["torso"])
    if count == 0 or (count - 1) % divisions:
        raise ValueError("Incomplete world sample grid")
    last = first + (count - 1) // divisions
    result = []
    for rule in rules:
        kind = rule["kind"]
        if set(rule) - {"kind", "role", "part", "from", "to"} - FIELDS[kind]:
            raise ValueError(f"Unknown field on {kind} check")
        a, b = rule.get("from"), rule.get("to")
        if type(a) is not int or type(b) is not int or a < 1 or b < a:
            raise ValueError("Give world checks an inclusive frame range")
        if partial and (a > last or b < first):
            continue
        clipped = a < first or b > last
        if clipped:
            if not partial:
                raise ValueError(f"Check F{a}–{b} outside F{first}–{last}")
            a, b = max(a, first), min(b, last)
        who = rule.get("role")
        part = rule.get("part", "torso" if kind in ("heading", "still") else None)
        if (
            not isinstance(who, str)
            or who not in actors
            or not isinstance(part, str)
            or part not in SHAPE
            or part not in actors[who]
        ):
            raise ValueError(f"Unknown actor or part in {kind} check")
        section = slice((a - first) * divisions, (b - first) * divisions + 1)
        m = np.asarray(actors[who][part], float)
        if m.shape != (count, 4, 4):
            raise ValueError("Missing body samples")
        m = m[section]
        r = m[:, :3, :3]
        if (
            not np.isfinite(m).all()
            or np.max(abs(np.linalg.det(r) - 1.0)) > 0.002
            or np.max(abs(r.transpose(0, 2, 1) @ r - np.eye(3))) > 0.002
        ):
            raise ValueError(f"Expected a rigid {who}.{part} at F{a}–{b}")
        t = rule.get("target")
        issues = []
        record = dict(
            role=who, part=part, kind=kind, first=a, last=b, samples=len(m), issues=issues
        )

        if clipped:
            record["partial"] = [rule["from"], rule["to"]]

        def check(name, values, limit, units, upper=True, origin=a):
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Missing {name} samples")
            k = int(np.argmax(values) if upper else np.argmin(values))
            frame = float(origin + k / divisions)
            worst = float(values[k])
            record[name] = {"value": round(worst, 6), "frame": frame}
            invalid = values > limit + 1.0e-6 if upper else values < limit - 1.0e-6
            if np.any(invalid):
                ticks = np.flatnonzero(invalid)
                message = f"{who}.{part} {name.replace('_', ' ')} {worst:.5f} {units} at F{frame:g}, expected {'at most' if upper else 'at least'} {limit:g}."
                issues.append(
                    dict(
                        message=message,
                        frame=frame,
                        first=float(origin + ticks[0] / divisions),
                        last=float(origin + ticks[-1] / divisions),
                    )
                )

        if kind == "heading":
            # A world direction is distinct from following an actor, lens or prop.
            if not isinstance(t, list) or len(t) not in (2, 3):
                raise ValueError("Heading target is a horizontal world direction [x, y].")
            vector = np.array([number(x, "heading target") for x in t])
            v, good = horizontal(vector)
            if not good or (len(t) == 3 and abs(vector[2]) > 1.0e-6):
                raise ValueError("Supply a nonzero horizontal direction")
            limit = number(rule.get("limit"), "heading limit", low=0, high=180)
            fwd, valid = horizontal(r[:, :, 1])
            if not valid.all():
                raise ValueError("Heading is undefined on a vertical forward axis")
            error = np.degrees(np.arccos(np.clip(fwd @ v, -1.0, 1.0)))
            check("heading", error, limit, "degrees")
        elif kind == "gap":
            if not isinstance(t, str) or t not in targets or t not in radii:
                raise ValueError(f"Use an existing spherical prop for the gap to {t}")
            points = np.asarray(targets[t], float)
            if points.shape != (count, 3):
                raise ValueError("Missing prop samples")
            radius = np.asarray(radii[t], float)
            if radius.ndim and radius.shape != (count,):
                raise ValueError("Expected a radius per sample")
            if radius.ndim:
                radius = radius[section]
            if not np.isfinite(radius).all() or np.min(radius) <= 0:
                raise ValueError("Invalid prop radius")
            values = gap(m, points[section], radius, part)
            record["target"] = t
            if not {"min", "max", "closing"} & set(rule):
                raise ValueError("A gap needs min, max or closing")
            if "min" in rule:
                check("minimum_gap", values, number(rule["min"], "min"), "studs", False)
            if "max" in rule:
                check("maximum_gap", values, number(rule["max"], "max"), "studs")
            if "min" in rule and "max" in rule and rule["min"] > rule["max"]:
                raise ValueError("Reversed gap range")
            if "closing" in rule:
                if rule["to"] == rule["from"]:
                    raise ValueError("Closing needs two different drawings")
                reduction = number(rule["closing"], "closing", low=0)
                # Check the promised change at the last tick, including a cut.
                if not clipped:
                    check(
                        "closed_by",
                        np.array([values[0] - values[-1]]),
                        reduction,
                        "studs",
                        False,
                        b,
                    )
                else:
                    record["deferred"] = ["closed_by"]
                if "reopen" in rule:
                    check(
                        "reopened_by",
                        values - np.minimum.accumulate(values),
                        number(rule["reopen"], "reopen", low=0),
                        "studs",
                    )
            elif "reopen" in rule:
                raise ValueError("Use reopen with closing")
        elif kind == "plant":
            if not part.endswith("_leg") or rule["from"] == rule["to"]:
                raise ValueError("A plant needs a leg over an interval")
            p = m[:, :3, 3] - r[:, :, 2]
            low = m[:, 2, 3] - abs(r[:, 2]) @ SHAPE[part]
            slip = np.linalg.norm(p[:, :2] - p[0, :2], axis=1)
            check("travel", slip, number(rule.get("limit"), "travel", low=0), "studs")
            check(
                "floor_error",
                abs(low - number(rule.get("floor", 0), "floor")),
                number(rule.get("height"), "height", low=0),
                "studs",
            )
        else:
            if rule["from"] == rule["to"]:
                raise ValueError("A hold needs at least two drawings")
            delta = np.linalg.norm(m[:, :3, 3] - m[0, :3, 3], axis=-1)
            # Relative angle via skew and trace remains stable near zero and pi.
            q = r @ r[0].T
            angle = np.degrees(
                np.arctan2(
                    np.linalg.norm(q - q.transpose(0, 2, 1), axis=(1, 2)) / np.sqrt(2),
                    np.trace(q, axis1=1, axis2=2) - 1,
                )
            )
            check("travel", delta, number(rule.get("limit"), "travel", low=0), "studs")
            check("turn", angle, number(rule.get("degrees"), "degrees", low=0, high=180), "degrees")
        result.append(record)
    return result


def failures(results):
    for row in results:
        for issue in row["issues"]:
            yield (row["role"], int(np.floor(issue["frame"])), issue["message"], True)


def sample(checks, first, last, read, *, partial=False):
    """Read only the relevant time windows. Never interpolate across a cut."""
    rules, _ = split(checks)
    if not rules:
        return []
    # Group disjoint intervals to keep one pass over the playback clock.
    spans = []
    for rule in rules:
        a, b = rule.get("from"), rule.get("to")
        if type(a) is not int or type(b) is not int or not 1 <= a <= b:
            raise ValueError("Give world checks an inclusive frame range")
        if partial and (b < first or a > last):
            continue
        if not first <= a <= b <= last:
            if not partial:
                raise ValueError(f"World check F{a}–{b} outside F{first}–{last}")
            a, b = max(a, first), min(b, last)
        spans.append((a, b, rule))
    windows = []
    for a, b, rule in sorted(spans, key=lambda p: p[:2]):
        if not windows or a > windows[-1][1]:
            windows.append([a, b, [rule]])
        else:
            windows[-1][1] = max(windows[-1][1], b)
            windows[-1][2].append(rule)
    reports = {}
    for start, stop, selection in windows:
        parts = set()
        spheres = set()
        for rule in selection:
            role = rule.get("role")
            part = rule.get("part", "torso" if rule["kind"] in ("heading", "still") else None)
            if not isinstance(role, str) or not isinstance(part, str) or part not in SHAPE:
                raise ValueError("World check needs an actor and a supported R6 part")
            parts.update(((role, part), (role, "torso")))
            if rule["kind"] == "gap":
                if not isinstance(rule.get("target"), str):
                    raise ValueError("Gap target must name a sphere")
                spheres.add(rule["target"])
        actors = {role: {} for role, k in parts}
        count = 4 * (stop - start) + 1
        points = {k: np.empty((count, 3)) for k in spheres}
        radii = {k: np.empty(count) for k in spheres}
        for role, k in parts:
            actors[role][k] = np.empty((count, 4, 4))
        for i in range(count):
            tick = start + i / 4
            try:
                bodies, objects = read(tick, parts, spheres)
                for role, k in parts:
                    actors[role][k][i] = bodies[role, k]
                for key in spheres:
                    points[key][i], radii[key][i] = objects[key]
            except KeyError as exc:
                raise ValueError(f"Missing actor, part or sphere {exc} at F{tick:g}") from exc
        rows = evaluate(selection, actors, points, radii, first=start, partial=partial)
        for entry, value in zip(selection, rows):
            reports[id(entry)] = value
    return [reports[id(r)] for r in rules if id(r) in reports]


def sizes(t):
    return {
        name: p["size"][0] * 0.5
        for name, p in t.props.items()
        if p.get("shape") == "sphere" and np.ptp(p["size"]) < 1e-6
    }


def planned(t):
    rules = t.data.get("checks", [])
    radii = sizes(t)

    def read(tick, parts, spheres):
        poses, props, _, _ = t.sample(tick - 1.0)
        return (
            {(r, k): poses[r][k] for r, k in parts},
            {label: (props[label][:3, 3], radii[label]) for label in spheres},
        )

    return sample(rules, 1, t.n, read)


def require(report):
    if any("partial" in row for row in report):
        raise ValueError("Review the complete interval before exporting.")
    bad = [entry[2] for entry in failures(report)]
    if bad:
        raise ValueError("World checks failed. " + " ".join(bad[:8]))
