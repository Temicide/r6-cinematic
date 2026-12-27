"""Validated, local R6 posing instructions authored after looking at actual playback."""

from copy import deepcopy
import numpy as np

from played_arc import LIMBS, SIDE, length
from reference_block import frame
from retarget import angles


def fields(d, keys, name):
    if not isinstance(d, dict) or not d or set(d) - set(keys.split()):
        raise ValueError(f"Use only {keys} in {name}")
    return d


def text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Write the {label}")
    return value.strip()


def seq(x, name):
    if not isinstance(x, list):
        raise ValueError(f"Expected a list for {name}")
    return x


def value(x, limit=1080):
    if type(x) not in (int, float) or not -limit <= x <= limit:
        raise ValueError(f"Expected a finite number within +/-{limit}")
    return float(x)


def vector(x, n=3, limit=1080):
    if len(seq(x, "vector")) != n:
        raise ValueError(f"Expected {n} values")
    return [value(i, limit) for i in x]


def row(d):
    fields(d, "lean tilt twist look hip move " + " ".join(LIMBS), "pose")
    out = {}
    for name, v in d.items():
        if name in LIMBS:
            fields(v, "seat direction roll", name)
            a = vector(v.get("direction"), 3, 100)
            if length(a) < 1.0e-5:
                raise ValueError("Provide a non-zero joint to tip direction")
            part = dict(direction=(np.asarray(a) / length(a)).tolist())
            if "seat" in v:
                part["seat"] = vector(v["seat"], 3, 3)
            if "roll" in v:
                part["roll"] = value(v["roll"])
            out[name] = part
        elif name == "look":
            out[name] = vector(v)
        elif name == "move":
            out[name] = vector(v, 2, 1000)
        else:
            out[name] = value(v, 30 if name == "hip" else 1080)
    return out


def validate(d, token, info, b):
    """Only authored frames may change. Never take a URL, Python or file path from a proposal."""
    fields(d, "source intent protect goals trials visual", "direction")
    if d.get("source") != token:
        raise ValueError("Study, story or playback source changed. Inspect it again before posing.")
    text(d.get("intent"), "performance and timing to retain")
    n = b.count
    protect = {frame(x, n, "anchor") for x in seq(d.get("protect", []), "protect")}
    protect.update(frame(f, n, "reference pin") for f in info.get("pins", []))
    protect.update(b.refs.cuts)
    protect.update(c - 1 for c in b.refs.cuts if c > 1)
    for f, k in info["frames"].items():
        if k["method"] == "marks" or k.get("corrected"):
            protect.add(int(f))
    for a, e in b.refs.sheets:
        protect.update(range(a + 1, e + 1))
    goals = {}
    for g in seq(d.get("goals", []), "goals"):
        fields(g, "part frame at weight", "goal")
        f = frame(g.get("frame"), n, "goal")
        part = g.get("part")
        if part not in (*LIMBS, "head", "hip", "neck"):
            raise ValueError("Use an actor-side limb, head, neck or hip for each goal")
        if (f, part) in goals:
            raise ValueError("Duplicate goal")
        point = np.array(vector(g.get("at"), 2, 1))
        if min(point) < 0:
            raise ValueError("Use the source image in [0,1] from its top left")
        aim = (point - 0.5) * np.array([b.refs.aspect, -1]) * np.asarray(info.get("canvas", [1, 1]))
        weight = value(g.get("weight", 1), 10)
        if weight <= 0:
            raise ValueError("Give each goal a positive weight")
        goals[f, part] = (aim, weight)
    if "visual" in d:
        from watch_motion import prepare

        anchors, trials = prepare(d, b, protect, goals)
        protect.update(anchors)
    else:
        trials = seq(d.get("trials"), "trials")
    if (not goals and "visual" not in d) or not 1 <= len(trials) <= 12:
        raise ValueError("Give visible goals and 1 to 12 alternatives")
    checked = []
    for t in trials:
        fields(t, "name reason keys", "trial")
        name = text(t.get("name"), "name")
        reason = text(t.get("reason"), "observed fault and repair")
        keys = t.get("keys")
        if not isinstance(keys, dict) or not keys:
            raise ValueError("Each trial needs edit keys")
        edits = {frame(f, n, "edit"): row(r) for f, r in keys.items()}
        if set(edits) & protect:
            raise ValueError(f"Protected pose, cut, exposure or corrected anchor in {name}")
        if goals and not any(f in edits for f, _ in goals):
            raise ValueError("Each proposed edit must cover an observed goal")
        checked.append((name, reason, edits))
    return protect, goals, checked


def apply(project, keys):
    """Keep the original control curves. Only add corrections at the requested ticks."""
    plan = deepcopy(project.plan)
    if project.classic:
        target = plan.setdefault("direct", {})
        for f, d in keys.items():
            target[f] = {**target.get(f, {}), **d}
        return plan
    from take import Take
    from polish_moves import put
    from space import rz

    actor = Take(project.plan).actors[project.role]
    if actor.stride:
        raise ValueError("Preserve the procedural stride")
    data = plan["actors"][project.role]
    curves = {}
    for f, d in sorted(keys.items()):
        old = actor.channels(f)
        new = dict(old)
        changed = set()
        for field, k in d.items():
            if field in LIMBS:
                continue
            new[field] = np.asarray(k, dtype=float) if isinstance(k, list) else k
            changed.add(field)
        body = actor.posed(f, new)[0]["torso"]
        facing = actor.stage[:3, :3] @ rz(new.get("face", 0))
        chest = body[:3, :3]
        hip = body[:3, 3] - 0.85 * chest[:, 2] - [0, 0, 0.15]
        for j, name in enumerate(LIMBS):
            if name not in d:
                continue
            if name in actor.fixed:
                raise ValueError("Keep fixed limbs intact")
            edit = d[name]
            before = old.get(name, np.zeros(3))
            base = chest if j < 2 else facing
            swing = angles(base.T @ edit["direction"], SIDE[j], before[:2])
            new[name] = np.r_[swing, edit.get("roll", before[2])]
            changed.add(name)
            if "seat" in edit:
                seat = (body[:3, 3] if j < 2 else hip) + base @ edit["seat"]
                placed = actor.posed(f, new)[0][name]
                shift = name + "_shift"
                new[shift] = old.get(shift, np.zeros(3)) + facing.T @ (
                    seat - placed[:3, 3] - placed[:3, 2]
                )
                changed.add(shift)
        for k in sorted(changed):
            default = {"hip": 2.0}.get(k, 0.0)
            if k not in actor.curves and default:
                raise ValueError("Set a baseline hip channel before changing pelvis height")
            curves.setdefault(k, {})[f] = np.asarray(new[k] - old.get(k, default), dtype=float)
    for k, delta in curves.items():
        put(data, actor, k, delta)
    return plan
