"""A bounded chest turn for an unmarked two-hand reach in a cropped frontal drawing."""

import math

import numpy as np


def read(data):
    if (
        not data.get("lower_cropped")
        or data.get("method") != "2d"
        or data.get("corrected")
        or data.get("hint") not in (None, "auto")
        or abs(math.sin(math.radians(data["angle"][0]))) > 1e-6
    ):
        return None
    p = data["xyz"]
    required = ("neck", "hip", "right_shoulder", "left_shoulder", "right_wrist", "left_wrist")
    if not p.keys() >= set(required):
        return None
    neck, hip, rs, ls, rw, lw = map(lambda k: np.asarray(p[k]), required)
    height = np.linalg.norm(neck - hip)
    if height < 0.1 or rs[0] <= ls[0] or neck[2] - hip[2] < 0.65 * height:
        return None
    # Signed from the actor, independent of screen direction. A raised
    # hand going past a static one does not indicate a shared reach.
    width = np.linalg.norm(rs - ls) / height
    apart = np.linalg.norm(rw - lw) / height
    left, right = (ls[0] - lw[0]) / height, (rs[0] - rw[0]) / height
    both = min(abs(left), abs(right)) if left * right > 0 else 0.0
    return width, apart, 0.5 * (left + right), both


def turn(group, holds):
    from refine import spacing

    if not holds or len(group) < 6:
        return {}
    repeat = {i: first for first, last in holds for i in range(first + 1, last + 1)}
    ticks = sorted(i for i in group if i not in repeat)
    if (
        not any(f in repeat for f in group)
        or not 4 <= len(ticks) <= 45
        or any(b - a != 1 for a, b in zip(sorted(group), sorted(group)[1:]))
    ):
        return {}
    values = [read(group[f]) for f in ticks]
    if any(v is None for v in values):
        return {}
    width, apart, lateral, both = np.array(values).T
    close = (apart <= 0.6) & (both >= 0.45) & (width <= 0.88) & (width >= 0.24)
    if np.sum(close) < max(3, 0.50 * len(ticks)) or np.median(apart) > 0.52:
        return {}
    strength = np.clip((0.94 - apart) / 0.35, 0, 1) * np.clip(both / 0.45, 0, 1)
    raw = np.clip(lateral / 1.10, -1, 1) * strength
    u = spacing(np.arange(len(raw)), raw, np.ones(len(raw)), 0.25)
    value = 70.0
    seen = {f: float(np.clip(v, -1, 1) * value) for f, v in zip(ticks, u)}
    return {f: seen[repeat.get(f, f)] for f in group if repeat.get(f, f) in seen}


def restore(group, samples, observed, plan, feet, classic):
    from paired_fit import Drawings, fit

    clip = Drawings(group, samples, observed, plan, feet, classic)
    fallback = [
        "Kept separate arm guides. Recheck the shoulder seam and wrist distance in profile."
    ]
    if not clip.body or not all(all(k in samples[f] for k in clip.keys[2:4]) for f in clip.ticks):
        return fallback
    apart = np.array([read(d)[1] for d in clip.data])
    rays = np.array([clip.ray(key) for key in ("right_wrist", "left_wrist")])
    try:
        arms = fit(clip.body, clip.origins, rays, apart, plan["fps"])
    except np.linalg.LinAlgError:
        return fallback
    if not clip.update(samples, {2: arms[0], 3: arms[1]}):
        return fallback
    return [
        f"F{group[0]}–{group[-1]} fitted both blocks together through {len(clip.ticks)} distinct drawings. Check the two wrists on the depth view."
    ]
