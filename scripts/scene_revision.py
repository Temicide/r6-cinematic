"""Apply a visual correction without replacing another actor or refitting good curves."""

from copy import deepcopy
import numpy as np

from body import CHANNELS, read_value
from direct_keys import fields, seq, text
from space import PARTS
from take import Take
from timing import integer, keyframe, span, number, vector


def sides(curve, f):
    """Sample each one-sided derivative so splitting a cubic leaves both neighbours intact."""
    if curve.linear:
        raise ValueError("Use existing linear keys for a linear channel")
    exact = np.flatnonzero(curve.t == f)
    if len(exact):
        i = exact[0]
        return curve.incoming[i], curve.outgoing[i]
    z = np.searchsorted(curve.t, f)
    if z == 0 or z == len(curve.t):
        v = np.zeros_like(curve.v[0])
    else:
        i = z - 1
        h = curve.t[z] - curve.t[i]
        u = (f - curve.t[i]) / h
        v = (
            (6 * u * (1 - u) / h) * (curve.v[z] - curve.v[i])
            + (1 - 4 * u + 3 * u * u) * curve.outgoing[i]
            + (3 * u * u - 2 * u) * curve.incoming[z]
        )
    return v, v


def scalar(v):
    a = np.asarray(v)
    return float(a.ravel()[0]) if a.size == 1 else a.tolist()


def fence(actor, curve, name, a, b):
    """Freeze the start and end of the trial, including tangents on the exterior."""
    for f in (a, b):
        actor["keys"].setdefault(str(f), {})[name] = scalar(curve(f))
    if curve.linear:
        return
    tangents = actor.setdefault("tangents", {}).setdefault(name, {})
    for f in {a, b, *[int(x) for x in curve.t if x < a or x > b]}:
        incoming, outgoing = sides(curve, f)
        tangents[str(f)] = {"in": scalar(incoming), "out": scalar(outgoing)}


def dependencies(channel):
    if channel == "look":
        return {"head"}
    for side in ("left", "right"):
        if channel.startswith(side + "_"):
            return {side + ("_arm" if "arm" in channel or "elbow" in channel else "_leg")}
    if channel in ("twist", "lean", "tilt"):
        return set(PARTS[:4])
    return set(PARTS)


def edits(source, instruction, windows):
    """Direction is written after watching. Keep performance, timing and opinion separate."""
    fields(instruction, "source watch visual changes", "scene direction")
    note = fields(
        instruction.get("visual"),
        "intent at_speed sequence uncertain anchors protect risk improvement",
        "visual observations",
    )
    for k in ("intent", "at_speed", "sequence", "uncertain", "risk", "improvement"):
        text(note.get(k), k)
    if source.loop:
        raise ValueError("Use a continuous non-looping scene")
    anchors = {integer(f, "anchor", 1, source.n) for f in seq(note.get("anchors"), "anchors")}
    if not anchors:
        raise ValueError("Protect at least one reliable anchor pose")
    for lock in seq(note.get("protect", []), "protected intervals"):
        fields(lock, "who parts from to", "protected interval")
        role = text(lock.get("who"), "protected actor")
        parts = seq(lock.get("parts"), "protected parts")
        if role not in source.actors or not parts or not all(k in PARTS for k in parts):
            raise ValueError("Use existing actors and blocks in protected intervals")
        span(lock, source.n, "protected interval")
    data = deepcopy(source.data)
    requests = seq(instruction.get("changes"), "changes")
    if not requests:
        raise ValueError("Choose a local repair after watching the scene")
    bounds = []
    applies = set()
    for req in requests:
        fields(req, "who channel from to keys tangents reason", "local change")
        name = text(req.get("who"), "actor")
        channel = text(req.get("channel"), "channel")
        text(req.get("reason"), "reason for this change")
        if name not in source.actors or channel not in source.actors[name].curves:
            raise ValueError(
                "Name an existing actor channel. Author new channels in the scene plan."
            )
        if (name, channel) in applies:
            raise ValueError("Group changes to one channel in a single reviewed interval")
        applies.add((name, channel))
        a, b = span(req, source.n, "reviewed interval")
        if b <= a or not any(lo <= a < b <= hi for lo, hi in windows):
            raise ValueError("Watch the complete edit interval including its two boundary poses")
        if any(a < cut <= b for cut in source.cuts):
            raise ValueError("Review each side of a shot cut separately")
        actor = data["actors"][name]
        curve = source.actors[name].curves[channel]
        if actor.get("lag", {}).get(channel, 0):
            raise ValueError("Edit delayed channels at the source. Keep their playback timing.")
        fence(actor, curve, channel, a, b)
        positions = req.get("keys", {})
        tangents = req.get("tangents", {})
        if (
            not isinstance(positions, dict)
            or not isinstance(tangents, dict)
            or not (positions or tangents)
        ):
            raise ValueError("Specify keyed values or in/out tangents")
        for k, v in positions.items():
            f = keyframe(k, source.n, name)
            if not a < f < b or f in anchors:
                raise ValueError("Preserve anchors and interval boundaries")
            if v is None:
                row = actor["keys"].get(k, {})
                if channel not in row:
                    raise ValueError("Remove an existing key only")
                del row[channel]
                if not row:
                    del actor["keys"][k]
                actor.get("tangents", {}).get(channel, {}).pop(k, None)
            else:
                read_value(channel, v, "visual edit")
                actor["keys"].setdefault(k, {})[channel] = v
        for k, pair in tangents.items():
            f = keyframe(k, source.n, name)
            if not a <= f <= b or curve.linear:
                raise ValueError("Use curved keys on the reviewed interval")
            fields(pair, "in out", "tangent")
            if (f == a and "in" in pair) or (f == b and "out" in pair):
                raise ValueError("Preserve the exterior tangent of a boundary")
            for side, v in pair.items():
                size = CHANNELS[channel]
                number(v, "tangent") if size == 1 else vector(v, size, "tangent")
            actor.setdefault("tangents", {}).setdefault(channel, {}).setdefault(k, {}).update(pair)
        bounds.append((name, channel, a, b))
    trial = Take(data)
    for who in source.actors:
        if not np.array_equal(source.sources[who], trial.sources[who]) or not np.array_equal(
            source.stepped[who], trial.stepped[who]
        ):
            raise ValueError("The edit changed a held exposure or the actor clock")
    return trial, bounds, anchors


def protected(before, after, roles, props, bounds, anchors, locks=()):
    """Check what was played across all quarter frames, including silent side effects."""
    errors = []
    changed = {}
    if set(before) != set(after):
        raise ValueError("A trial changed the recorded tracks")
    for key in before:
        if before[key].shape != after[key].shape or not np.isfinite(after[key]).all():
            raise ValueError("An evaluated channel is missing or non-finite")
        if not key.startswith("actor.") and not np.allclose(
            before[key], after[key], rtol=0, atol=5.0e-5
        ):
            name = "object" if key.startswith("prop.") else "camera or clock"
            errors.append(f"Changed protected {name} {key}")
    for role in roles:
        deltas = np.max(np.abs(before["actor." + role] - after["actor." + role]), axis=(-1, -2))
        t = np.arange(len(deltas)) / 4 + 1
        for j, part in enumerate(PARTS):
            allowed = np.zeros(len(t), bool)
            for who, channel, a, b in bounds:
                if who == role and part in dependencies(channel):
                    allowed |= (t > a) & (t < b)
            allowed &= ~np.isin(t, sorted(anchors))
            for lock in locks:
                if role == lock["who"] and part in lock["parts"]:
                    a, b = span(lock, int(t[-1]), "protected interval")
                    allowed &= (t < a) | (t > b)
            diff = deltas[:, j]
            moved = np.flatnonzero(diff > 5.0e-5)
            if len(moved):
                changed[role + "." + part] = [float(t[moved[0]]), float(t[moved[-1]])]
            fault = np.flatnonzero((diff > 5.0e-5) & ~allowed)
            if len(fault):
                errors.append(f"Protected {role}.{part} moved at F{t[fault[0]]:g}")
    if not changed:
        errors.append("No effective change on the sampled rig")
    return changed, errors
