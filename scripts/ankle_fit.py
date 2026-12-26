"""Match free ankle rays without letting both feet leave the stage."""

import math
import numpy as np
from camera_reach import Option, coupled, settle, sightline
from seating import CHEST, classic_pose, penalty, portable_pose, projections, sole
from retarget import angles, length, unit
from landmarks import CHAINS
from grounding import LEGS


def trials(d, s, actor, k, aspect):
    base, _, tip = CHAINS[k]
    if k not in s or base not in d["uv"] or tip not in d["uv"]:
        return []
    subj = d["body"]
    chest = subj["torso"]
    p, t = chest
    raw = subj[k]
    sign = 1 if k == "right_leg" else -1
    hip = (
        p
        - t[:, 2] * (0.825 if actor is None else 0.85)
        - [0.0, 0.0, 0.175 if actor is None else 0.15]
    )
    socket = hip + [0.5 * sign, 0, 0]
    ray, delta = sightline(d["projection"], aspect, d["uv"][tip])
    shift = k + "_shift"

    def pose(row):
        return classic_pose(row, {}) if actor is None else portable_pose(row, actor)

    def grade(draw, displacement, block):
        q, r = block
        ankle = q - r[:, 2]
        top = q + r[:, 2]
        error = delta(ankle)
        away = length(top - socket)
        loss = 2.25 * (error @ error) + 0.16 * length(displacement) ** 2
        loss += 1.2 * max(0.0, away - 0.6) ** 2
        loss += 0.20 * (1 - r[:, 2] @ raw[1][:, 2])
        if d["method"] == "2d":
            loss += 0.34 * max(0.0, (ankle - hip)[1] - 0.35) ** 2
        loss += 0.76 * penalty(block, chest, [], False)
        return Option(float(loss), draw, displacement, block, ankle - hip, r)

    initial = grade(s[k], s.get(shift, np.zeros(3)), raw)
    options = [initial]
    directions = [-raw[1][:, 2]]
    q = delta(socket)
    for size in (1.4, 1.97):
        h = math.sqrt(max(0.0, size**2 - q @ q))
        for depth in [0.0, -h, h]:
            aim = unit(q + depth * ray)
            if length(aim) > 0.999 and max(a @ aim for a in directions) < 0.998:
                directions.append(aim)
    for i, direction in enumerate(directions):
        draw = s[k] if i == 0 else np.r_[angles(direction, sign, s[k][:2]), 0.0]
        test = {**s, k: draw, shift: np.zeros(3)}
        test.pop(k.split("_")[0] + "_clearance", None)
        anchor = pose(test)
        center, m = anchor[k]
        center = center + p - anchor["torso"][0]
        proposed = delta(center - m[:, 2])
        proposed = proposed * min(1.0, 0.61 / max(1e-5, length(proposed)))
        for _ in range(3):
            proposed[2] = max(proposed[2], -sole((center, m)))
            top = center + proposed + 0.60 * m[:, 2]
            scores, axes = projections(chest, CHEST, (top, m), np.array([0.5, 0.5, 0.4]))
            j = scores.argmax()
            if scores[j] < -0.02:
                break
            proposed -= axes[j] * (scores[j] + 0.024)
        proposed[2] = max(proposed[2], -sole((center, m)))
        if length(proposed) > 0.87:
            continue
        trial = (center + proposed, m)
        options.append(grade(draw, proposed, trial))
    return options


def ankles(samples, observed, plan, classic=False, cuts=None):
    if plan.get("plants") or plan.get("flights"):
        return
    if not any(d.get("method") in ("2d", "3d") for d in observed.values()):
        return
    actor = None
    if not classic:
        from body import Actor

        actor = Actor("Probe", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])
    chain = []

    def flush():
        if chain:
            settle(chain, samples, observed, plan["fps"], LEGS)
            chain.clear()

    boundaries = iter(cuts or plan.get("cuts", []))
    boundary = next(boundaries, math.inf)
    for f, d in sorted(observed.items()):
        while f >= boundary:
            flush()
            boundary = next(boundaries, math.inf)
        ok = d.get("method") in ("2d", "3d") and not d.get("corrected")
        if not ok or (chain and f - chain[-1][0] > max(2, plan["fps"] * 0.16)):
            flush()
        if not ok:
            continue
        row = samples[f]
        a, b = [trials(d, row, actor, k, plan["aspect"]) for k in LEGS]
        if not a and not b:
            continue
        states = []
        for value, pair in coupled(a, b):
            blocks = [q.block if q is not None else d["body"].get(k) for k, q in zip(LEGS, pair)]
            if all(block is not None for block in blocks):
                height = min(sole(z) for z in blocks)
                if height > 0.065:
                    continue
                value += 50.0 * height**2
            states.append((value, pair))
        if not states:
            continue
        scores, pairs = zip(*sorted(states, key=lambda v: v[0])[:18])
        chain.append((f, np.array(scores), pairs))
    flush()
