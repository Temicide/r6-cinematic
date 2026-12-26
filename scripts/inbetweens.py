"""Repair contact failures introduced by interpolating measured offsets, before the first build."""

from copy import deepcopy
import numpy as np

from body import Actor
from landmarks import CHAINS, projected
from seating import CHEST, HALF, HEAD, gap, length, place, projections, sole


def issues(blocks, part):
    block = blocks[part]
    arm = part.endswith("_arm")
    body = blocks["torso"]
    separation = gap(body, CHEST, block)
    faults = {}
    if separation > 0.035:
        faults["joint"] = separation
    if arm and separation < -0.60:
        faults["buried"] = -separation - 0.60
    if sole(block) < -0.024:
        faults["floor"] = -sole(block)
    if arm:
        for p in ("head", "left_leg", "right_leg"):
            d = gap(blocks[p], HEAD if p == "head" else HALF, block)
            if d < -0.21:
                faults[p] = -d - 0.21
    return faults


def improve(blocks, part, back, faults):
    p, m = blocks[part]
    arm = part.endswith("_arm")
    others = [(blocks["head"], HEAD)]
    if arm:
        others.extend((blocks[q], HALF) for q in ("left_leg", "right_leg"))
    d = place(blocks[part], blocks["torso"], others, arm, back, np.zeros(3))
    # A short retraction toward the shoulder can be enough. Prefer it over
    # a longer move around a crossing limb if both leave a readable drawing.
    close = np.zeros(3)
    for _ in range(8):
        distances, normal = projections(blocks["torso"], CHEST, (p + close, m), HALF)
        i = int(np.argmax(distances))
        if distances[i] > -0.012:
            close -= normal[i] * (distances[i] + 0.015)
        close[2] = max(close[2], -sole(blocks[part]))
        if distances[i] <= -0.012:
            break

    def score(errors):
        return sum((100 if k in ("joint", "floor") else 1) * v for k, v in errors.items())

    best = score(faults)
    chosen = None
    for delta in (d, close, 0.75 * d, 0.5 * d, 0.35 * d):
        if not 0.0005 < length(delta) < 0.42:
            continue
        new = issues({**blocks, part: (p + delta, m)}, part)
        if new.keys() - faults.keys() or any(new[k] > faults[k] + 0.001 for k in new):
            continue
        cost = score(new) + 0.025 * length(delta)
        if cost < best:
            chosen, best = delta, cost
    return chosen


def evaluated(actor, tick):
    row, _ = actor.evaluate(tick)
    return {p: (m[:3, 3], m[:3, :3]) for p, m in row.items()}


def repair(data, n, fps, observations):
    """Keep a correction local. No edits to a supplied take, a locked shoe or a story cue."""
    fixed = set(data["feet"])
    ticks = sorted(observations)
    protect = set(data.get("pins", ()))
    # A correction to one held exposure changes the whole drawing.
    # Preserve its exact release as well as any explicit source accents.
    for first, last, _ in data.get("timing", ()):
        protect.update(range(first, min(last + 1, n) + 1))
    protect.update(f for f in observations if observations[f].get("method") == "marks")
    for lock in data.get("plants", []):
        fixed.add(lock["part"])
    changed = set()
    for _ in range(2):
        actor = Actor("Probe", data, n, False, [], fps)
        adjustments = {}
        for f in range(1, n + 1):
            channels = actor.channels(f)
            blocks = evaluated(actor, f)
            for part in CHAINS:
                if part in fixed or part not in channels or f in protect:
                    continue
                faults = issues(blocks, part)
                if not faults:
                    continue
                nearest = min(ticks, key=lambda t: abs(t - f))
                back = projected(observations[nearest]["angle"][0])[1]
                delta = improve(blocks, part, back, faults)
                if delta is not None:
                    adjustments[(f, part + "_shift")] = delta
        if not adjustments:
            break
        edit = deepcopy(data)
        # A new breakdown changes adjacent Hermite tangents. Put back an
        # explicit sample at every unkeyed protected frame on affected tracks.
        for name in {key for _, key in adjustments}:
            for f in protect:
                row = edit["keys"].setdefault(str(f), {})
                row.setdefault(name, np.round(actor.channels(f).get(name, np.zeros(3)), 7).tolist())
        for (f, name), delta in adjustments.items():
            for j in range(max(1, f - 1), min(n, f + 1) + 1):
                value = actor.channels(j).get(name, np.zeros(3))
                edit["keys"].setdefault(str(j), {})[name] = np.round(
                    value + adjustments.get((j, name), 0.0), 6
                ).tolist()
        # A numeric improvement at one tick must not create a new broken
        # joint on the next one, or move a protected beat.
        after = Actor("Probe", edit, n, False, [], fps)
        valid = True
        for f in range(1, n + 1):
            a = evaluated(actor, f)
            b = evaluated(after, f)
            for part in CHAINS:
                if part in fixed:
                    continue
                before = issues(a, part)
                now = issues(b, part)
                if (
                    any(v > before.get(k, 0.0) + 0.001 for k, v in now.items())
                    or f in protect
                    and length(a[part][0] - b[part][0]) > 0.0001
                ):
                    valid = False
                    break
            if not valid:
                break
        if not valid:
            break
        data["keys"] = dict(sorted(edit["keys"].items(), key=lambda pair: int(pair[0])))
        changed.update(f for f, _ in adjustments)
    return sorted(changed)
