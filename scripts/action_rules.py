"""World-space commitments on native R6 blocks, independent of the delivery camera.

Times refer to inclusive, one-based drawings. Sample the actual curves at
quarter frames for a final result. A projected coincidence is insufficient.
"""

import numpy as np

from rig_clearance import HALF as SHAPE, assembly, rigid
from motion_limits import pace, spin

FIELDS = {
    "assembly": {"against", "floor"},
    "align": {"target", "axes", "partner", "offset", "limit"},
    "pace": {"min", "travel", "turn", "window"},
    "mount": {"target", "at", "limit"},
    "spin": {"axis", "target", "min", "max", "tolerance", "wobble"},
    "heading": {"target", "limit"},
    "gap": {"target", "min", "max", "closing", "reopen"},
    "plant": {"limit", "height", "floor", "pivot"},
    "still": {"limit", "degrees"},
}


KINDS = set(FIELDS)
PROPS = {"spin", "mount"}
SPHERES = {"gap", "align"} | PROPS


def rivals(rule):
    against = rule.get("against", [])
    if (
        not isinstance(against, list)
        or not all(isinstance(x, str) and x for x in against)
        or len(set(against)) != len(against)
        or rule.get("role") in against
    ):
        raise ValueError("Use a list of distinct partners for against")
    return against


def actor_part(rule):
    kind = rule["kind"]
    if kind in PROPS:
        if "role" in rule or "part" in rule:
            raise ValueError("Name the spherical target without an actor or part")
        t = rule.get("target")
        if not isinstance(t, str) or not t:
            raise ValueError("Name the checked sphere")
        return t, "rotation" if kind == "spin" else "centre"
    if kind == "assembly" and "part" in rule:
        raise ValueError("An assembly check covers every block of the role")
    role = rule.get("role")
    part = rule.get("part", None if kind in ("plant", "gap", "align") else "torso")
    if not isinstance(role, str) or not isinstance(part, str) or part not in SHAPE:
        raise ValueError("World check needs an actor and a supported R6 part")
    return role, part


def paired(rule, part):
    other = rule.get("partner")
    if "partner" in rule and (
        part not in ("left_arm", "right_arm", "left_leg", "right_leg")
        or other != ("left_" if part.startswith("right") else "right_") + part.split("_")[1]
    ):
        raise ValueError("The partner must be the opposite arm or leg")
    return other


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
        if any(r["kind"] not in PROPS for r in rules):
            raise ValueError("World checks require a staged actor")
        count = len(targets.get(actor_part(rules[0])[0], []))
    else:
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
        who, part = actor_part(rule)
        t = rule.get("target")
        section = slice((a - first) * divisions, (b - first) * divisions + 1)

        def body(person, block):
            track = actors.get(person, {}).get(block)
            if track is None:
                raise ValueError(f"Unknown actor or part {person}.{block} in {kind} check")
            full = np.asarray(track, float)
            if full.shape != (count, 4, 4):
                raise ValueError(f"Missing {person}.{block} samples")
            return rigid(full[section], f"{person}.{block} at F{a}–{b}")

        if kind in SPHERES:
            if not isinstance(t, str) or t not in targets or t not in radii:
                raise ValueError(f"Use an existing spherical prop for {kind}")
            prop = np.asarray(targets[t], float)
            if (
                prop.shape not in ((count, 3), (count, 4, 4))
                or not np.isfinite(prop[section]).all()
            ):
                raise ValueError("Missing prop samples")
            radius = np.asarray(radii[t], float)
            if radius.ndim and radius.shape != (count,):
                raise ValueError("Expected a radius per sample")
            if radius.ndim:
                radius = radius[section]
            if not np.isfinite(radius).all() or np.min(radius) <= 0:
                raise ValueError("Invalid prop radius")
            positions = prop[section] if prop.ndim == 2 else prop[section, :3, 3]
        if kind == "spin":
            if prop.ndim != 3:
                raise ValueError("Spin requires evaluated spherical prop rotations")
            m = rigid(prop[section], f"{t} at F{a}–{b}")
        elif kind == "mount":
            m = positions
        else:
            m = body(who, part)
        if kind != "mount":
            r = m[:, :3, :3]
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
                subject = who if kind == "assembly" else f"{who}.{part}"
                message = f"{subject} {name.replace('_', ' ')} {worst:.5f} {units} at F{frame:g}, expected {'at most' if upper else 'at least'} {limit:g}."
                issues.append(
                    dict(
                        message=message,
                        frame=frame,
                        first=float(origin + ticks[0] / divisions),
                        last=float(origin + ticks[-1] / divisions),
                    )
                )

        if kind == "assembly":

            def six(person):
                return {k: body(person, k) for k in SHAPE}

            assembly(
                six(who),
                {x: six(x) for x in rivals(rule)},
                number(rule.get("floor", 0), "floor"),
                check,
            )
        elif kind == "mount":
            at = rule.get("at")
            if not isinstance(at, list) or len(at) != 3:
                raise ValueError("Give the fixed centre in three world coordinates")
            origin = [number(x, "at") for x in at]
            limit = number(rule.get("limit", 0.005), "limit", low=0, high=0.05)
            record.update(target=t, at=origin, limit=limit)
            check("mount_error", np.linalg.norm(positions - origin, axis=1), limit, "studs")
        elif kind == "spin":
            record["target"] = t
            spin(rule, r, divisions, check, record, number)
        elif kind == "pace":
            pace(rule, m, divisions, check, record, number)
        elif kind == "align":
            if part not in ("left_arm", "right_arm", "left_leg", "right_leg"):
                raise ValueError("Align the end of an arm or leg")
            axes = rule.get("axes")
            if (
                not isinstance(axes, str)
                or not axes
                or len(set(axes)) != len(axes)
                or set(axes) - set("xyz")
            ):
                raise ValueError("Choose alignment axes from x, y and z")
            which = ["xyz".index(letter) for letter in axes]
            point = m[:, :3, 3] - r[:, :, 2]
            partner = paired(rule, part)
            if partner:
                other = body(who, partner)
                point = 0.5 * (point + other[:, :3, 3] - other[:, :3, 2])
                record["partner"] = partner
            v = rule.get("offset", [0] * len(axes))
            if not isinstance(v, list) or len(v) != len(axes):
                raise ValueError("Give one world offset per alignment axis")
            offset = np.array([number(x, "offset") for x in v])
            error = np.linalg.norm((positions - point)[:, which] - offset, axis=1)
            record["target"] = t
            check(
                "alignment_" + axes,
                error,
                number(rule.get("limit"), "alignment limit", low=0),
                "studs",
            )
        elif kind == "heading":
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
            values = gap(m, positions, radius, part)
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
            pivot = rule.get("pivot", "centre")
            if pivot not in ("toe", "heel", "centre"):
                raise ValueError("Choose a toe, heel or centre pivot")
            if pivot != "centre":
                # Pin the middle of the named edge. A motionless edge high in
                # the air or a buried corner is never a successful pivot.
                p = p + r[:, :, 1] * (0.5 if pivot == "toe" else -0.5)
                check(
                    "pivot_height",
                    abs(p[:, 2] - number(rule.get("floor", 0), "floor")),
                    number(rule.get("height"), "height", low=0),
                    "studs",
                )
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
            role, part = actor_part(rule)
            kind = rule["kind"]
            if kind not in PROPS:
                parts.update(((role, part), (role, "torso")))
            if kind == "align" and paired(rule, part):
                parts.add((role, rule["partner"]))
            if kind == "assembly":
                parts.update((r, k) for r in [role, *rivals(rule)] for k in SHAPE)
            if kind in SPHERES:
                if not isinstance(rule.get("target"), str):
                    raise ValueError("Gap target must name a sphere")
                spheres.add(rule["target"])
        actors = {role: {} for role, k in parts}
        count = 4 * (stop - start) + 1
        spinning = {r["target"] for r in selection if r["kind"] == "spin"}
        points = {k: np.empty((count, 4, 4) if k in spinning else (count, 3)) for k in spheres}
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
                    data, radii[key][i] = objects[key]
                    matrix = np.asarray(data, float)
                    if matrix.shape == (4, 4) and key not in spinning:
                        matrix = matrix[:3, 3]
                    if matrix.shape != points[key].shape[1:]:
                        raise ValueError(f"Wrong shape for {key} samples at F{tick:g}")
                    points[key][i] = matrix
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
            {label: (props[label], radii[label]) for label in spheres},
        )

    return sample(rules, 1, t.n, read)


def require(report):
    if any("partial" in row for row in report):
        raise ValueError("Review the complete interval before exporting.")
    bad = [entry[2] for entry in failures(report)]
    if bad:
        raise ValueError("World checks failed. " + " ".join(bad[:8]))
