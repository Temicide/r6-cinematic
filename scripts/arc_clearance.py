"""Bend one moving block around another without changing either end pose."""

from copy import deepcopy

import numpy as np

from body import Actor
from capture_rig import separate
from played_arc import HALVES, LIMBS, length
from polish_moves import put

PARTS = ("torso", "head", *LIMBS)
PAIRS = ((1, 2), (1, 3), (2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5))
U = np.arange(9) / 8


def samples(actor, f):
    return np.array([[m[p] for p in PARTS] for m, _ in (actor.evaluate(f + float(t)) for t in U)])


def distance(rows, a, b):
    p, q = (rows[:, j, :3, 3] for j in (a, b))
    u, v = (rows[:, j, :3, :3] for j in (a, b))
    return separate(p, u, HALVES[a], q, v, HALVES[b])(p, q)


def cost(rows, candidate, j):
    if length(candidate).max() > 0.24:
        return None
    trial = rows.copy()
    trial[:, j, :3, 3] += candidate
    for k in range(6):
        if k == j:
            continue
        prior = distance(rows, j, k)[0]
        d = distance(trial, j, k)[0]
        if k == 0:
            if np.any(d > np.maximum(0.006, prior + 0.001)) or np.any(
                d < np.minimum(-0.44, prior - 0.001)
            ):
                return None
        elif np.any(d < np.minimum(-0.164, prior - 0.001)):
            return None
    angle = trial[:, j, 2, :3]
    height = trial[:, j, 2, 3] - np.abs(angle) @ HALVES[j]
    if height.min() < -0.001:
        return None
    tip = trial[:, j, :3, 3] - trial[:, j, :3, 2]
    base = tip - candidate
    length0 = length(np.diff(base, axis=0))
    length1 = length(np.diff(tip, axis=0))
    # A rotating square end cap can have a stationary centre. Count a
    # small fraction of the turning edge's travel on a free block.
    edge = rows[:, j, :3, 0] * 0.5
    rolling = min(0.08, 0.10 * length(np.diff(edge, axis=0)).sum())
    if length1.sum() - length0.sum() > 0.18 + rolling or length1.max() > length0.max() + 0.1:
        return None
    return float(length(candidate).max() + 0.93 * (length1.sum() - length0.sum()))


def escape(rows, a, b, fixed):
    depths, normals = distance(rows, a, b)
    if depths.min() >= -0.18 or min(depths[0], depths[-1]) < -0.163:
        return
    k = int(depths.argmin())
    candidates = []
    for j, sign in [(a, -1.0), (b, 1.0)]:
        part = PARTS[j]
        if j < 2 or part in fixed:
            continue
        m = rows[:, j]
        if j > 3 and (m[:, 2, 3] - np.abs(m[:, 2, :3]) @ HALVES[j]).min() < 0.085:
            continue
        axes = [normals[k], np.mean(normals[depths < -0.16], axis=0)]
        if abs(normals[k, 2]) > 0.25:
            axes.append(normals[k] * [1.0, 1.0, 0.0])
        for axis in axes:
            if length(axis) < 0.25:
                continue
            direction = sign * axis / length(axis)
            for factor in (1.0, 1.18, 1.39, 1.7):
                shape = 4.0 * U * (1.0 - U)
                strength = (-0.142 - depths[k]) * factor / shape[k]
                delta = strength * direction
                if j >= 4:
                    delta[2] = 0.0
                bias = shape[:, None] * delta
                if length(delta) > 0.24:
                    break
                path = rows.copy()
                path[:, j, :3, 3] += bias
                if distance(path, a, b)[0].min() < -0.154:
                    continue
                value = cost(rows, bias, j)
                if value is not None:
                    candidates.append((value, j, delta))
                    break
    return min(candidates, key=lambda z: z[0])[1:] if candidates else None


def ease(data, n, fps, observed, cuts):
    """Free interpolated arcs only. Keep explicit locks and exposure changes intact."""
    if (
        not data.get("timing")
        or data.get("plants")
        or data.get("flights")
        or data.get("lag")
        or data.get("stride")
        or data.get("bridges")
        or data.get("capture")
        or data.get("pins")
        or data.get("tangents")
        or any(d.get("method") not in ("2d", "3d") or d.get("corrected") for d in observed.values())
    ):
        return []
    fixed = set(data.get("feet", {}))
    held = {f for a, b, _ in data["timing"] for f in range(a, b + 1)}
    actor = Actor("Probe", data, n, False, [], fps)
    if "face" in actor.curves or np.any(actor.at):
        return []
    changes = []
    for f in range(1, n):
        if f in held or f + 1 in cuts or f not in observed or f + 1 not in observed:
            continue
        rows = samples(actor, f)
        for a, b in PAIRS:
            proposal = escape(rows, a, b, fixed)
            if proposal is None:
                continue
            j, delta = proposal
            part = PARTS[j]
            key = part + "_shift"
            if key in data.get("linear", []):
                continue
            trial = deepcopy(data)
            put(trial, actor, key, {f: np.zeros(3), f + 1: np.zeros(3)})
            handles = trial["tangents"][key]
            for tick, end, v in ((f, "out", 4 * delta), (f + 1, "in", -4 * delta)):
                edge = handles[str(tick)]
                edge[end] = (edge[end] + v).round(9).tolist()
            candidate = Actor("Probe", trial, n, False, [], fps)
            expected = rows.copy()
            expected[:, j, :3, 3] += (4.0 * U * (1.0 - U))[:, None] * delta
            if not np.allclose(samples(candidate, f), expected, atol=2.0e-6, rtol=0.0):
                continue
            data["keys"] = trial["keys"]
            data["tangents"] = trial["tangents"]
            changes.append((part, f))
            actor = candidate
            break
    return changes
