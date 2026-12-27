"""Translate an animator's description of a beat into a small, guarded curve edit."""

from copy import deepcopy

import numpy as np

from direct_keys import fields, seq, text, value
from played_arc import LIMBS
from reference_block import frame

BLOCKS = ("torso", "head", *LIMBS)


def interval(spec, n, bounds):
    a = frame(spec.get("from"), n, "start")
    e = frame(spec.get("to"), n, "end")
    if not bounds[0] <= a <= e <= bounds[1]:
        raise ValueError("Stay inside the reviewed interval")
    return a, e


def describe(note, b):
    """Require an explicit reading of motion independent of a target score."""
    fields(
        note,
        "watch from to reference problem expected anchors uncertain channels balance",
        "visual",
    )
    for field in ("watch", "reference", "problem", "expected"):
        text(note.get(field), field)
    a, e = interval(note, b.count, (1, b.count))
    if e < a + 2 or any(a < c <= e for c in b.refs.cuts):
        raise ValueError("Use one shot with a fixed pose at either end of the edit")
    parts = seq(note.get("channels"), "affected blocks")
    if not parts or any(p not in BLOCKS for p in parts) or len(parts) != len(set(parts)):
        raise ValueError("Name the distinct R6 blocks allowed to change in playback")
    if "balance" in note:
        text(note["balance"], "reason to preserve the free-flight mass centre")
        if len(parts) != 1 or parts[0] not in LIMBS[:2] or not np.all(b.refs.air[a - 1 : e]):
            raise ValueError("Only rebalance one free arm between two airborne poses")
    anchors = set()
    for pose in seq(note.get("anchors"), "anchors"):
        fields(pose, "frame reason", "anchor")
        key = frame(pose.get("frame"), b.count, "anchor")
        text(pose.get("reason"), "reason for keeping this pose")
        if key in anchors:
            raise ValueError("Describe each anchor once")
        anchors.add(key)
    if not {a, e} <= anchors:
        raise ValueError("Describe both trusted poses bounding the weak interval")
    # Record distrust. Do not hide a regression from the independent checks.
    for span in seq(note.get("uncertain"), "uncertain observations"):
        fields(span, "from to part reason", "uncertain observation")
        interval(span, b.count, (a, e))
        if span.get("part") not in (*BLOCKS, "hip", "neck", "camera"):
            raise ValueError("Identify the unreliable observation by its R6 block")
        text(span.get("reason"), "reason this observation may be misleading")
    return a, e, anchors


def timing(spec, b, keys, limits, fixed):
    """Re-space an existing swing without moving either bounding pose.

    The animator names the new position of an accent and which exposure to
    read there. Fade the time offset on both sides, sampling actual subframes.
    Keep the existing shoulder or hip attachment, twist and other limbs.
    """
    fields(spec, "part from to frame read pivot", "timing change")
    part = spec.get("part")
    if part not in LIMBS:
        raise ValueError("Local timing applies to one free limb")
    a, e = interval(spec, b.count, limits)
    focus = frame(spec.get("frame"), b.count, "accent")
    read = value(spec.get("read"), b.count)
    sub = b.grid
    shift = read - focus
    if not (a < focus < e and a < read < e and shift and (read * sub).is_integer()):
        raise ValueError("Place the accent inside the range on a sampled quarter-frame")
    if any(f in fixed for f in range(a + 1, e)) or np.any(b.refs.hold[a - 1 : e]):
        raise ValueError("Never retime through a protected pose or held exposure")
    j = LIMBS.index(part)
    if np.any(b.refs.support[a - 1 : e, j]):
        raise ValueError("Keep timing off the supporting limb")
    pivot = spec.get("pivot", "joint")
    if pivot not in ("joint", "center") or (pivot == "center" and j >= 2):
        raise ValueError("Use the joint or an arm block's center as pivot")
    last = (a - 1) * sub
    for f in range(a + 1, e):
        w = (f - a) / (focus - a) if f <= focus else (e - f) / (e - focus)
        pos = round(sub * (f - 1 + shift * w * w * (3 - 2 * w)))
        if pos <= last or pos >= (e - 1) * sub:
            raise ValueError("Do not reverse or repeat source time inside a swing")
        last = pos
        if pos == (f - 1) * sub:
            continue
        d = keys.setdefault(str(f), {})
        if part in d:
            raise ValueError("Avoid competing timing and pose edits on a block")
        direction = -b.world[pos, 2 + j, :3, 2]
        d[part] = dict(direction=direction.tolist())
        if pivot == "center":
            # In flight, rotating about the shoulder redistributes mass and
            # the ballistic solve moves every block. For a smaller accent,
            # split the swing between shoulder and wrist around the same centre.
            pose = b.p[f - 1]
            seat = pose[2 + j, :3, 3] - direction
            d[part]["seat"] = (pose[0, :3, :3].T @ (seat - pose[0, :3, 3])).tolist()


def prepare(d, b, pins, goals=None):
    note = d["visual"]
    a, e, anchors = describe(note, b)
    trial = seq(d.get("trials"), "visual trial")
    if len(trial) != 1:
        raise ValueError("Compare one visual revision with the retained take at a time")
    item = fields(trial[0], "name reason keys timing", "visual trial")
    keys = deepcopy(item.get("keys", {}))
    if not isinstance(keys, dict) or not all(
        isinstance(k, str) and isinstance(v, dict) for k, v in keys.items()
    ):
        raise ValueError("Write keys as frame numbers mapped to pose changes")
    protected = {frame(f, b.count, "protected frame") for f in seq(d.get("protect", []), "protect")}
    protected.update(anchors | set(b.refs.guard) | set(pins))
    for t in seq(item.get("timing", []), "timing"):
        timing(t, b, keys, (a, e), protected)
    if not keys:
        raise ValueError("Give a change in pose or timing")
    for f, changes in keys.items():
        if not a < frame(f, b.count, "visual edit") < e:
            raise ValueError("Only edit inside the reviewed beat")
        for k in changes:
            part = k if k in LIMBS else "head" if k == "look" else "torso"
            if part not in note["channels"]:
                raise ValueError("Restrict edits to the reviewed blocks")
    # A screen-space torso target need not veto an independently
    # observed arm correction. Every other block, including the torso,
    # must replay identically. Never retime across that target.
    if goals and len(note["channels"]) == 1 and note["channels"][0] in LIMBS[:2]:
        part = note["channels"][0]
        for f in getattr(b.refs, "torso_only", ()):
            if (
                f not in anchors
                and f not in pins
                and (f, part) in goals
                and part in item.get("keys", {}).get(str(f), {})
            ):
                protected.discard(f)
    return sorted(protected), [dict(name=item.get("name"), reason=item.get("reason"), keys=keys)]


def audit(a, b, note, details):
    delta = abs(a.world - b.world).max(axis=(2, 3))
    first = (int(note["from"]) - 1) * a.grid
    last = (int(note["to"]) - 1) * a.grid
    changed = np.flatnonzero(np.max(delta, axis=1) > 1.5e-4)
    details["block_delta"] = {name: float(np.max(delta[:, i])) for i, name in enumerate(BLOCKS)}
    problems = []
    if not len(changed):
        return ["Proposal did not change the played motion"]
    details["affected_range"] = [1 + int(i) / a.grid for i in (changed[0], changed[-1])]
    if changed[0] <= first or changed[-1] >= last:
        problems.append("Interpolation escaped the reviewed beat")
    if "balance" in note:
        return problems + flight_balance(a, b, note, details, first, last)
    for name, amount in details["block_delta"].items():
        if name not in note["channels"] and amount > 1.5e-4:
            problems.append(f"Changed an unaffected block in playback: {name}")
    return problems


def flight_balance(a, b, note, details, first, last):
    """A single arm can pull an airborne pelvis without editing a leg.

    Verify the exact rigid translation required to preserve the original
    mass-centre path. Check all intermediate samples and the *unmodified*
    relative trajectories. The timing, pins and normal QA still apply.
    """
    from played_arc import length, screen

    bad = []
    axis = BLOCKS.index(note["channels"][0])
    other = [j for j in range(6) if j != axis]
    delta = b.world - a.world
    mass = np.asarray(a.refs.mass)
    residual = np.average(delta[:, :, :3, 3], axis=1, weights=mass)
    moved = delta[:, 0, :3, 3]
    size = length(moved)
    relative = delta[:, other].copy()
    relative[:, :, :3, 3] -= moved[:, None, :]

    def project(t):
        pos = t.world[:, other][:, :, :3, 3]
        return screen(pos, t.all_lens, t.all_fov)[0]

    drift = length(project(b) - project(a))
    details["balance"] = dict(
        offset=float(size.max()),
        relative=float(abs(relative).max()),
        mass=float(length(residual).max()),
        projected=float(drift.max()),
    )
    if abs(relative).max() > 1.5e-4 or length(residual).max() > 1.5e-4:
        bad.append("Changed a second block or the trajectory of the jump")
    if size.max() > 0.20 or drift.max() > 0.025:
        bad.append("Excessive airborne compensation")
    if np.any((size > 1.5e-4) & (np.min(a.sole[:, 4:], axis=1) < 0.025)):
        bad.append("Air correction touches a grounded pose")
    # Never trade more hips or chest jitter for a cleaner wrist. Measure
    # the turn into and out of this window, including each bounding pose.
    region = slice(max(0, first - 2), last + 3)
    for order in (1, 2, 3):
        x, y = (length(np.diff(t.world[region, 0, :3, 3], n=order, axis=0)) for t in (a, b))
        if y.max() > x.max() + 0.001 or y.sum() > x.sum() + 0.002:
            bad.append("Rougher airborne root path")
            break
    observed = a.refs.measured
    target = a.refs.trunk.mean(1)
    prev, after = (length(t.trunk.mean(1) - target)[observed] for t in (a, b))
    if np.any(after > prev + 0.003) or after.sum() > prev.sum() + 0.001:
        bad.append("Lost the measured torso trajectory")
    return bad


def shape(project, plan, edits, direction):
    """Fit only the two inner handles of a centre-pivot correction.

    A shoulder rotation traces an arc between keys. Cancelling its shift
    at integer keys alone can still move the body in the airborne solve.
    Solve the original Hermite basis at quarters, then verify in Blender.
    """
    if project.classic or not direction.get("visual"):
        return plan
    intervals = set()
    for spec in direction["trials"][0].get("timing", []):
        if spec.get("pivot") != "center":
            continue
        part = spec["part"]
        lo, hi = int(spec["from"]), int(spec["to"])
        for f, d in edits.items():
            if lo < f < hi and part in d:
                intervals.update([(f - 1, part), (f, part)])
    if not intervals:
        return plan
    from take import Take
    from space import rz

    actor = project.role
    original = Take(project.plan).actors[actor]
    candidate = Take(plan).actors[actor]
    handles = plan["actors"][actor]["tangents"]
    u = np.arange(1.0, 4.0) / 4
    basis = (u * (1 - u))[:, None] * np.stack([1 - u, -u], axis=1)
    for tick, part in sorted(intervals):
        # Leave the lead-in and follow-through beyond this interval untouched.
        # A small change in the inner angular handles can remove a residual
        # that translations alone cannot fit. Never alter the authored keys.
        frames = tick + u
        base = [original.posed(t)[0][part][:3, 3] for t in frames]
        sample = [candidate.channels(t) for t in frames]
        faces = [candidate.stage[:3, :3] @ rz(d.get("face", 0)) for d in sample]

        def solve(turn):
            offset = []
            for i, t in enumerate(frames):
                channels = dict(sample[i])
                channels[part] = channels[part] + basis[i] @ turn
                now = candidate.posed(t, channels)[0][part][:3, 3]
                offset.append(faces[i].T @ (base[i] - now))
            shift = np.linalg.lstsq(basis, np.stack(offset), rcond=None)[0]
            residual = np.stack(offset) - basis @ shift
            return shift, residual.ravel()

        turn = np.zeros((2, 3))
        change, err = solve(turn)
        if np.max(abs(err)) > 0.0007:
            axes = np.eye(6).reshape(6, 2, 3)
            jac = np.stack([(solve(0.1 * probe)[1] - err) * 10 for probe in axes], 1)
            step = np.linalg.lstsq(
                np.vstack((jac, np.eye(6) * 0.00025)), np.r_[-err, np.zeros(6)], rcond=None
            )[0]
            step = step.reshape(2, 3)
            step *= min(1.0, 2.8 / max(0.001, np.max(abs(step))))
            delta, r = solve(step)
            if np.max(abs(r)) < np.max(abs(err)):
                change = delta
                for f, side, inc in [(tick, "out", step[0]), (tick + 1, "in", step[1])]:
                    entry = handles[part][str(f)]
                    entry[side] = (np.asarray(entry[side]) + inc).round(9).tolist()
        if np.max(abs(change)) > 0.48:
            raise ValueError("This centre correction would need an abrupt change of tangent")
        group = handles[part + "_shift"]
        for f, side, move in [(tick, "out", change[0]), (tick + 1, "in", change[1])]:
            entry = group[str(f)]
            entry[side] = (np.asarray(entry[side]) + move).round(9).tolist()
    return plan
