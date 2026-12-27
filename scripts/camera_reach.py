"""Fit visible wrist rays on the actual blocks. Select a continuous pair of arms per shot."""

from dataclasses import dataclass
import math

import numpy as np
from landmarks import CHAINS
from retarget import angles, close_angle, length, unit
from seating import (
    CHEST,
    HALF,
    HEAD,
    classic_pose,
    portable_pose,
    gap,
    penalty,
    place,
    projections,
    sole,
)

ARMS = ("right_arm", "left_arm")


@dataclass
class Option:
    cost: float
    draw: np.ndarray
    offset: np.ndarray
    block: tuple
    wrist: np.ndarray
    matrix: np.ndarray


def sightline(camera, aspect, uv):
    eye = camera[:3]
    back = unit(eye - camera[3:6])
    right = unit(np.cross([0, 0, 1.0], back))
    up = np.cross(back, right)
    bank = math.radians(camera[7])
    right, up = (
        math.cos(bank) * right + math.sin(bank) * up,
        math.cos(bank) * up - math.sin(bank) * right,
    )
    gain = 2 * math.tan(math.radians(camera[6] / 2))
    xy = (uv[0] - 0.5) * aspect * right + (0.5 - uv[1]) * up
    ray = unit(gain * xy - back)

    def delta(p):
        return (eye - p) + ray * ((p - eye) @ ray)

    return ray, delta


def headings(chest, ray, delta, sign, initial):
    p, t = chest
    joint = p + t @ [sign * 1.30, 0.07, 0.64]
    offset = delta(joint)
    lateral = length(offset)
    directions = [-initial[1][:, 2]]
    for size in (1.62, 2.05):
        extra = math.sqrt(max(0.0, size**2 - lateral**2))
        for side in (1.0, -1.0):
            axis = unit(offset + ray * extra * side)
            if length(axis) > 0.99 and max(axis @ d for d in directions) < 0.999:
                directions.append(axis)
    if lateral > 0.35:
        axis = unit(offset)
        if max(axis @ d for d in directions) < 0.998:
            directions.append(axis)
    yield from ((d, None) for d in directions)
    # A hand crossing in front of the shirt has a small clearance in depth.
    # Test the front shoulder edge explicitly. Planar elbows otherwise force
    # the arm through the torso or behind the back as the wrist changes side.
    depth = ray @ t[:, 1]
    if abs(depth) > 0.58:
        top = p + t @ [sign * 1.12, 0.88, 0.55]
        foot = top + delta(top)
        for forward in (0.96, 1.71):
            target = foot + ray * ((forward - t[:, 1] @ (foot - p)) / depth)
            to = target - top
            if length(to) > 0.22:
                yield unit(to), top


def lean_to(block, chest, others, axis, delta):
    p, m = block
    diff = delta(p - m[:, 2])
    current = p + diff * min(1.0, 0.58 / max(length(diff), 1e-6))
    for _ in range(3):
        g, n = projections(chest, CHEST, (current + 0.55 * m[:, 2], m), np.array([0.5, 0.5, 0.45]))
        j = np.argmax(g)
        if g[j] <= -0.02:
            break
        current -= n[j] * (g[j] + 0.025)
    return current + place((current, m), chest, others, True, axis, np.zeros(3))


def options(data, row, part, actor, aspect):
    blocks = data["body"]
    base, _, tip = CHAINS[part]
    observed = data["uv"]
    guide = data.get("guide_uv", {})
    hidden = tip not in observed and tip in guide
    if part not in row or base not in observed or not (tip in observed or hidden):
        return []
    chest = blocks["torso"]
    p, t = chest
    ray, delta = sightline(data["projection"], aspect, guide[tip] if hidden else observed[tip])
    initial = blocks[part]
    sign = 1 if part.startswith("right") else -1
    key = part + "_shift"
    others = [
        (blocks[k], HEAD if k == "head" else HALF)
        for k in ("head", "right_leg", "left_leg")
        if k in blocks
    ]
    out = []

    def add(block, draw, shift):
        centre, m = block
        end = centre - m[:, 2]
        q = delta(end)
        local = t.T @ (end - p)
        top = t.T @ (centre + m[:, 2] - p)
        x, y, z = local
        cross = np.clip((1.28 - sign * x) * 1.1, 0.0, 1.0)
        high = np.clip((z + 0.8) / 1.85, 0.0, 1.0)
        low = max(cross * 1.32 - 0.60, high * 0.88 - 1.10)
        if hidden:
            loss = 0.88 * (q @ q) + 1.35 * max(0.0, 0.67 - (end - p) @ ray) ** 2
        else:
            loss = 3.45 * (q @ q)
            loss += (2.2 if data["method"] == "2d" else 0.38) * max(0.0, low - y) ** 2
        loss += (0.13 if data["method"] == "2d" else 0.30) * (1 - m[:, 2] @ initial[1][:, 2])
        loss += 0.16 * length((top - [sign * 1.15, 0.0, 0.57]) * [1.0, 0.55, 1.0]) ** 2
        loss += 1.7 * penalty(block, chest, others, True)
        loss += 20 * min(0.0, sole(block)) ** 2
        loss += 0.18 * max(0.0, length(shift) - 0.65) ** 2 + 0.025 * shift @ shift
        out.append(Option(float(loss), draw, shift, block, local, t.T @ m))

    old = row.get(key, np.zeros(3))
    add(initial, row[part], old)
    for j, (d, shoulder) in enumerate(headings(chest, ray, delta, sign, initial)):
        if j == 0:
            test = [(row[part], (initial[0] - old, initial[1]))]
        else:
            axis = d if actor is None else t.T @ d
            a = angles(axis, sign)
            opposite = np.array([a[0] + 180, 180 - a[1]])
            guide = row[part][:2]
            variants = [close_angle(h, guide) for h in (a, opposite)]
            variants.sort(key=lambda h: length(h - guide))
            if abs(a[1]) < 42 and abs(guide[1]) < 50:
                variants = variants[:1]
            test = []
            for v in variants:
                draw = np.r_[v, 0.0]
                changed = {**row, part: draw, key: np.zeros(3)}
                parts = (
                    classic_pose(changed, {}) if actor is None else portable_pose(changed, actor)
                )
                center, rotation = parts[part]
                test.append((draw, (center + p - parts["torso"][0], rotation)))
        for draw, (center, rotation) in test:
            seed = center if shoulder is None else shoulder + d
            trial = lean_to((seed, rotation), chest, others, ray, delta)
            offset = trial - center
            if length(offset) > 1.47:
                continue
            add((trial, rotation), draw, offset)
    kept = []
    for opt in sorted(out, key=lambda a: a.cost):
        if kept and opt.cost > kept[0].cost + 6.5:
            break
        if all(
            length(opt.wrist - r.wrist) > 0.08 or length(opt.matrix - r.matrix) > 0.20 for r in kept
        ):
            kept.append(opt)
            if len(kept) == 9:
                break
    return kept


def coupled(a, b, paired=False):
    if a and b:
        for r in a:
            for left in b:
                d = gap(r.block, HALF, left.block)
                cost = r.cost + left.cost + 7.5 * max(0.0, -0.17 - d) ** 2
                if paired:
                    w = 2.5
                    delta = r.wrist - left.wrist
                    cost += w * (max(0.0, length(delta) - 1.1) ** 2 + 1.7 * max(0.0, d - 0.11) ** 2)
                    cost += 40.0 * max(0.0, -0.11 - d) ** 2
                    cost += 0.48 * max(0.0, 0.52 - r.matrix[:, 2] @ left.matrix[:, 2]) ** 2
                yield cost, (r, left)
    else:
        for r in a:
            yield r.cost, (r, None)
        for left in b:
            yield left.cost, (None, left)


def excursion(one, two, side):
    """Extra angular freedom only for a fast wrist measured relative to the player."""
    wrist = CHAINS[ARMS[side]][-1]
    values = []
    for row in (one, two):
        uv = row["uv"]
        if wrist not in uv or wrist in row.get("discounted", {}):
            return 0.0
        scale = np.array([row.get("aspect", 1.0), 1.0])
        size = max(0.055, length((uv["neck"] - uv["hip"]) * scale))
        values.append((uv[wrist] - uv["neck"]) * scale / size)
    return length(values[0] - values[1])


def pair_cost(prev, curr, dt, arms=False, readings=None):
    total = np.zeros((len(prev), len(curr)))

    # Penalise needless motion between otherwise comparable endpoint fits.
    # Use the rotation on the block, not a wrapped Euler component.
    def values(key, side):
        return (np.array([getattr(pair[side], key) for pair in group]) for group in (prev, curr))

    for side in (0, 1):
        if prev[0][side] is None or curr[0][side] is None:
            continue
        r, s = values("matrix", side)
        cosine = (np.einsum("aij,bij->ab", r, s) - 1) / 2
        turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        if arms:
            speed = 0 if readings is None else excursion(*readings, side) / dt
            ease = np.clip((speed - 0.36) / 0.85, 0.0, 1.0)
            total += (0.56 - 0.29 * ease) * (turn / 62) ** 2 + 2.2 * np.maximum(
                0.0, (turn - (36 + 16 * ease) * dt) / 39
            ) ** 2
        else:
            total += 0.19 * (turn / 72) ** 2 + 1.8 * np.maximum(0.0, (turn - 81 * dt) / 49) ** 2
            if readings and any(d.get("turning_stride") for d in readings):
                # Crossing the lens ray can give comparable image errors on
                # either side of the ankle. Penalize a sudden change of depth
                # while the observed foot remains in place.
                tip = ("right_ankle", "left_ankle")[side]
                if all(tip in d["uv"] for d in readings):
                    steps = []
                    for d in readings:
                        u = d["uv"]
                        steps.append((u[tip] - u["hip"]) / max(0.08, length(u["neck"] - u["hip"])))
                    pace = np.clip(length(steps[1] - steps[0]) / dt, 0.0, 1.0)
                    limit = (21.0 + 43.0 * pace) * dt
                    total += 5.6 * np.maximum(0.0, (turn - limit) / 37.0) ** 2
        for k, w in [("wrist", 0.20), ("offset", 0.13)]:
            x, y = values(k, side)
            total += w * np.sum((x[:, None] - y[None, :]) ** 2, axis=2)
    return total / min(3.0, dt)


def reversals(triple, observed, limbs):
    """A one-frame kick in depth is suspect if the observed hand kept travelling smoothly."""
    frames = [row[0] for row in triple]
    if frames[2] - frames[0] != 2 or limbs != ARMS:
        return 0.0
    groups = [row[2] for row in triple]
    cost = 0.0
    for side, k in enumerate(limbs):
        if any(pairs[0][side] is None for pairs in groups):
            continue
        marks = [observed[f]["uv"] for f in frames]
        tip = CHAINS[k][-1]
        size = max(0.03, length(marks[1]["hip"] - marks[1]["neck"]))
        if any(tip not in row for row in marks):
            continue
        accel = length(marks[0][tip] - 2 * marks[1][tip] + marks[2][tip]) / size
        if accel >= 0.56:
            continue
        quality = max(0.0, 1 - accel / 0.56)

        def series(q):
            return np.array([np.r_[pair[side].wrist, pair[side].matrix[:, 2]] for pair in q])

        a, b, c = map(series, groups)
        d = a[:, None, None, :] - 2 * b[None, :, None, :] + c[None, None, :, :]
        size = np.sum(d * d, axis=-1)
        cost = cost + quality * (0.23 * size + 0.68 * np.maximum(0.0, size - 0.36))
    return cost


def path(group, observed, limbs, fps):
    """Keep the previous two sets of choices so an isolated reversal can be priced."""
    if len(group) == 1:
        return [int(group[0][1].argmin())]
    links = []
    for i in range(1, len(group)):
        a, previous, prev = group[i - 1]
        f, scores, pairs = group[i]
        change = pair_cost(
            prev, pairs, max(0.72, 24 * (f - a) / fps), limbs == ARMS, (observed[a], observed[f])
        )
        if i == 1:
            cost = previous[:, None] + change + scores
        else:
            edges = (
                cost[:, :, None]
                + change[None, :, :]
                + reversals(group[i - 2 : i + 1], observed, limbs)
            )
            links.append(edges.argmin(0))
            cost = scores + edges.min(0)
    a, b = np.unravel_index(cost.argmin(), cost.shape)
    result = [b, a]
    for link in reversed(links):
        result.append(link[result[-1], result[-2]])
    return result[::-1]


def settle(group, samples, observed, fps, limbs=ARMS):
    """Shortest path over plausible pairs. Keep a measured hit if its fit warrants the speed."""
    if not group:
        return
    if any("exposed_until" in observed[f] for f, _, _ in group):
        # A run of repeated drawings gives no extra time for a change of
        # depth on the next exposure. Compare the shapes people will see.
        ordered = []
        physical = {}
        ends = {}
        inputs = []
        extra = 0
        for f, scores, pairs in group:
            if ordered and f <= ends[ordered[-1][0]]:
                continue
            inputs.append((f, scores, pairs))
            at = f - extra
            stop = observed[f].get("exposed_until", f)
            physical[at] = observed[f]
            ordered.append((at, scores, pairs))
            ends[at] = stop
            extra += stop - f
        best = path(ordered, physical, limbs, fps)
        group = inputs
    else:
        best = path(group, observed, limbs, fps)
    memory = {}
    for (f, _, pairs), idx in zip(group, best):
        for part, arm in zip(limbs, pairs[idx]):
            if arm is None:
                continue
            draw = arm.draw
            if part in memory:
                draw = close_angle(draw, memory[part])
            samples[f][part] = memory[part] = draw
            samples[f][part + "_shift"] = arm.offset
            observed[f]["body"][part] = arm.block


def reach(samples, observed, plan, classic=False, cuts=None):
    actor = None
    if not classic:
        from body import Actor

        actor = Actor("Probe", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])
    group = []
    fps = plan["fps"]
    if plan.get("clip") and plan.get("hold_camera"):
        for a, b in plan.get("holds", ()):
            if a in observed:
                observed[a]["exposed_until"] = b
    boundaries = iter(cuts or plan.get("cuts", []))
    boundary = next(boundaries, math.inf)
    for f, data in sorted(observed.items()):
        reset = f >= boundary
        while f >= boundary:
            boundary = next(boundaries, math.inf)
        usable = data.get("method") in ("2d", "3d") and not data.get("corrected")
        if not usable or reset or (group and f - group[-1][0] > max(2, 0.15 * fps)):
            settle(group, samples, observed, fps)
            group = []
        if not usable:
            continue
        a, b = [options(data, samples[f], p, actor, plan["aspect"]) for p in ARMS]
        if not a and not b:
            continue
        states = sorted(coupled(a, b, data.get("paired")), key=lambda q: q[0])[:32]
        scores, pairs = zip(*states)
        group.append((f, np.array(scores), pairs))
    settle(group, samples, observed, fps)


def branch(draw, prior):
    """Equivalent swing and spread can flip a square block around its long axis."""
    alt = np.array([draw[0] + 180, 180 - draw[1], draw[2]])
    return min((close_angle(v, prior) for v in (draw, alt)), key=lambda ang: length(ang - prior))


def normalize(samples, observed, plan, classic=False, cuts=None):
    """Rebase ambiguous rolls. Ease a brief missing wrist in torso space between its neighbours."""
    actor = None
    if not classic:
        from body import Actor

        actor = Actor("Probe", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])

    def pose(row):
        return classic_pose(row, {}) if classic else portable_pose(row, actor)

    prev = {}
    skipped = {
        f
        for a, b in plan.get("holds", [])
        if a in observed and "exposed_until" in observed[a]
        for f in range(a + 1, b + 1)
    }
    boundaries = iter(cuts or plan.get("cuts", []))
    boundary = next(boundaries, math.inf)
    for f, d in sorted(observed.items()):
        while f >= boundary:
            prev.clear()
            boundary = next(boundaries, math.inf)
        if f in skipped:
            continue
        if d.get("method") not in ("2d", "3d") or d.get("corrected"):
            prev.clear()
            continue
        row = samples[f]
        for part in ARMS:
            if part not in row:
                continue
            shift = part + "_shift"
            guide = CHAINS[part][1]
            if part in prev:
                a = prev[part]
                past = samples[a]
                orig = row[part]
                draw = branch(orig, past[part])
                if length(close_angle(orig, draw) - draw) > 0.01:
                    offset = row.get(shift, np.zeros(3))
                    before = pose(row)[part][0]
                    row[part] = draw
                    row[shift] = offset + before - pose(row)[part][0]
                row[part] = draw
                if 1 < f - a <= max(2, 0.76 * plan["fps"]):
                    # Preserve the observed endpoint centres and let the upper
                    # edges travel along the moving shirt through a short gap.
                    def local(data):
                        blocks = data["body"]
                        p, t = blocks["torso"]
                        return t.T @ (blocks[part][0] - p)

                    lo, hi = local(observed[a]), local(d)
                    for k in range(a + 1, f):
                        if k not in samples or part in samples[k]:
                            continue
                        sample = samples[k]
                        u = (k - a) / (f - a)
                        v = (1 - u) * past[part] + u * draw
                        g = (1 - u) * past[guide] + u * row[guide]
                        sample[part] = v
                        sample[guide] = g
                        sample[shift] = np.zeros(3)
                        blocks = pose(sample)
                        chest = blocks["torso"]
                        p, t = chest
                        center, rotation = blocks[part]
                        aim = p + t @ ((1 - u) * lo + u * hi)
                        others = [
                            (blocks[q], HEAD if q == "head" else HALF)
                            for q in ("head", "right_leg", "left_leg")
                            if q in blocks
                        ]
                        adjust = place((aim, rotation), chest, others, True, t[:, 1], np.zeros(3))
                        sample[shift] = aim - center + adjust
            prev[part] = f
