"""Leave room for the hidden leg when a pair of ankles overlap in the picture."""

import math
import numpy as np
from grounding import LEGS
from landmarks import CHAINS, projected
from seating import CHEST, HALF, classic_pose, portable_pose, projections, gap, sole
from retarget import close_angle, length


def interpolate(rows, ticks, part, fps):
    """Fill short gaps in the rig only. Never turn them into measured points."""
    key = part + "_shift"
    guide = CHAINS[part][1]
    visible = [f for f in ticks if part in rows[f]]
    if not visible:
        return
    for f in visible:
        rows[f].setdefault(key, np.zeros(3))
    for f in ticks:
        if part in rows[f]:
            continue
        i = np.searchsorted(visible, f)
        a, b = visible[max(0, i - 1)], visible[min(i, len(visible) - 1)]
        if max(b - a, abs(a - f), abs(b - f)) > max(3, fps * 0.50):
            continue
        u = (f - a) / (b - a) if a != b else 0
        for k in (part, key, guide):
            first, last = rows[a][k], rows[b][k]
            second = last if k == key else close_angle(last, first)
            rows[f][k] = (1 - u) * first + u * second


def candidates(right, left):
    """Horizontal separating translations which leave both sole heights unchanged."""
    g, n = projections(right, HALF, left, HALF)
    if g.max() > -0.155:
        return
    axes = np.vstack([n, -n])[:, :2]
    move = np.r_[-0.135 - g, -0.135 - g + 2 * abs(n @ (left[0] - right[0]))]
    choices = axes * move[:, None] / np.maximum(1e-6, (axes * axes).sum(1, keepdims=True))
    seen = []
    for i in np.argsort((choices**2).sum(1)):
        v = choices[i]
        if length(axes[i]) < 0.28 or length(v) > 1.50 or any(length(v - z) < 0.09 for z in seen):
            continue
        seen.append(v)
        yield np.r_[v, 0.0]
        if len(seen) >= 7:
            break


def offsets(blocks, data, last):
    chest = blocks["torso"]
    right, left = (blocks[k] for k in LEGS)
    seen = [CHAINS[p][-1] in data["uv"] for p in LEGS]
    _, back = projected(data["angle"][0])
    zero = np.zeros((2, 3))

    def cost(d):
        parts = [(p + v, m) for (p, m), v in zip((right, left), d)]
        sep = gap(parts[0], HALF, parts[1])
        loss = 50 * max(0.0, -0.16 - sep) ** 2
        loss += 0.41 * np.sum((d - last) ** 2)
        for (p, m), weight, v in zip(parts, seen, d):
            near = gap(chest, CHEST, (p, m))
            prox = gap(chest, CHEST, (p + 0.59 * m[:, 2], m), np.array([0.5, 0.5, 0.41]))
            loss += 450 * max(0.0, near + 0.023) ** 2 + 50 * max(0.0, prox - 0.02) ** 2
            loss += 0.23 * (v @ v) + (1.24 if weight else 0.17) * length(v - back * (back @ v)) ** 2
        return loss

    best = cost(zero)
    solution = zero
    for delta in candidates(right, left):
        for w in (0.5, 0.25, 0.75, 0.05, 0.95):
            trial = np.stack((-w * delta, (1 - w) * delta))
            loss = cost(trial)
            if loss < best:
                best = loss
                solution = trial
    return solution


def separate(samples, observed, plan, classic, cuts):
    if plan.get("plants") or plan.get("flights"):
        if not plan.get("automatic_travel"):
            return
        # Do not move a plant, its fade, takeoff, flight or landing.
        # A later free crossing can still need a separating translation.
        blocked = set()
        for phase in [*plan.get("plants", []), *plan.get("flights", [])]:
            margin = max(1, phase.get("blend", 1))
            blocked.update(range(phase["from"] - margin + 1, phase["to"] + margin))
        seq = []
        free = {**plan, "plants": [], "flights": []}
        for f in sorted(samples):
            if f in blocked or f in cuts or (seq and f != seq[-1] + 1):
                if len(seq) >= 3:
                    separate({i: samples[i] for i in seq}, observed, free, classic, [seq[0]])
                seq = []
            if f not in blocked:
                seq.append(f)
        if len(seq) >= 3:
            separate({i: samples[i] for i in seq}, observed, free, classic, [seq[0]])
        return
    if not classic:
        from body import Actor

        actor = Actor("Probe", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])
    for a, b in zip(cuts, [*cuts[1:], math.inf]):
        ticks = sorted(f for f in samples if a <= f < b)
        if not ticks or any(
            observed[f].get("method") not in ("2d", "3d") or observed[f].get("corrected")
            for f in ticks
        ):
            continue
        for part in LEGS:
            interpolate(samples, ticks, part, plan["fps"])
        last = np.zeros((2, 3))
        for f in ticks:
            row = samples[f]
            if not all(k in row for k in LEGS):
                continue
            blocks = classic_pose(row, {}) if classic else portable_pose(row, actor)
            if classic:
                # The native rig adjusts the entire root to its lowest sole.
                # A hidden ankle should never lift the measured chest.
                for part in LEGS:
                    lift = max(0.0, -sole(blocks[part]))
                    if lift:
                        delta = np.array([0.0, 0.0, lift])
                        row[part + "_shift"] = row.get(part + "_shift", np.zeros(3)) + delta
                        p, m = blocks[part]
                        blocks[part] = p + delta, m
            changes = offsets(blocks, observed[f], last)
            for part, delta in zip(LEGS, changes):
                key = part + "_shift"
                row[key] = row.get(key, np.zeros(3)) + delta
                p, m = blocks[part]
                observed[f]["body"][part] = p + delta, m
            last = changes
