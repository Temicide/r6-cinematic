"""Retry a partially observed single subject at a consistent, closer scale."""

import numpy as np

from landmarks import inside
from refine import spacing


def target(p):
    return 0.90 * p["hip"] + 0.10 * p["neck"]


def anchors(rows, order, box):
    """Return torso centres only for a single plausible connected track."""
    good = [f for f in order if f in rows]
    if (
        len(good) < max(6, 0.20 * len(order))
        or len(good) > 0.85 * len(order)
        or np.any(np.diff(order) != 1)
    ):
        return
    # A lone observation past a long gap can be a different player.
    # Resolve the tail starting at the last confirmed pair instead.
    if good[-1] - good[-2] >= 3:
        good.pop()
    if good[1] - good[0] >= 3:
        good.pop(0)
    if len(good) < 5:
        return
    scale = np.array([rows[good[0]][1], 1.0])
    height = np.array(
        [np.linalg.norm((rows[f][0]["neck"] - rows[f][0]["hip"]) * scale) for f in good]
    )
    size = np.median(height)
    side = np.asarray(box).reshape(2, 2)
    span = (side[1] - side[0]) * scale
    # In a wide frame the network rescales the subject to fit the full width.
    # A tall player can still occupy only a small part of the detector crop.
    maximum = 0.26 if span[0] > 1.5 * span[1] else 0.18
    if not 0.055 <= size <= maximum or max(span[0] / 0.75, span[1]) < 5.3 * size:
        return
    if np.ptp(np.percentile(height, [10, 90])) > 0.60 * size:
        return
    obs = np.array([target(rows[f][0]) * scale for f in good])
    gap = np.diff(good)
    if np.any(gap > 12) or np.any(
        np.linalg.norm(np.diff(obs, axis=0), axis=1) > size * np.minimum(2.35, 0.70 * gap)
    ):
        return
    if (
        np.max(np.ptp(obs, axis=0)) < size * 0.70
        and good[0] - order[0] < 5
        and order[-1] - good[-1] < 5
    ):
        return
    return good, obs, size, scale


def fill_intervals(net, paths, order, box, trial, boxes, weak, predict, size, scale):
    """Re-read a short, bracketed gap at a closer scale. Never synthesize observations."""
    known = [f for f in order if f in trial]
    if len(known) < max(6, 0.74 * len(order)):
        return
    search = {}
    centres = {}
    half = size * 3.9 * np.array([0.375, 0.50])
    for a, b in zip(known, known[1:]):
        if not 1 < b - a <= 8:
            continue
        start = target(trial[a][0]) * scale
        finish = target(trial[b][0]) * scale
        if np.linalg.norm(start - finish) > min(1.6, 0.42 * (b - a)) * size:
            continue
        for f in range(a + 1, b):
            c = start + (finish - start) * ((f - a) / (b - a))
            centres[f] = c
            search[f] = np.r_[(c - half) / scale, (c + half) / scale].tolist()
    if not search:
        return
    revised = {}
    for f, uv, aspect in predict(net, paths, sorted(search), search, revised):
        if not {"hip", "neck"} <= uv.keys() or not inside(uv["hip"], box):
            continue
        height = np.linalg.norm((uv["neck"] - uv["hip"]) * scale)
        if not 0.64 * size <= height <= 1.45 * size:
            continue
        if np.linalg.norm(target(uv) * scale - centres[f]) > 0.31 * size:
            continue
        trial[f] = uv, aspect
        boxes[f] = search[f]
        weak[f] = revised.get(f, {})


def follow(net, paths, order, box, rows, predict):
    """Track a moving crop, then compare with the independent wider reading."""
    route = anchors(rows, order, box)
    if route is None:
        return
    keys, observed, size, scale = route
    inside_keys = set(keys)
    half = size * 4.6 * np.array([0.375, 0.50])

    def window(center):
        return np.r_[(center - half) / scale, (center + half) / scale].tolist()

    weights = np.array([1 if f in inside_keys else 0.01 for f in order])
    start = np.array([np.interp(order, keys, z) for z in observed.T]).T
    estimated = spacing(np.asarray(order), start, weights, 2.0)
    boxes = {f: window(p) for f, p in zip(order, estimated)}
    trial = {}
    weak = {}

    def read(ticks):
        for f, uv, a in predict(net, paths, ticks, boxes, weak):
            if not {"hip", "neck"} <= uv.keys() or not inside(uv["hip"], box):
                continue
            neck = np.linalg.norm((uv["neck"] - uv["hip"]) * scale)
            if not max(0.055, 0.54 * size) <= neck <= 1.65 * size:
                continue
            trial[f] = uv, a

    first, last = keys[0], keys[-1]
    mid = [f for f in order if first - 4 <= f <= last + 4]
    read(mid)
    # Follow forward or backward from a measured pose. Never treat flow,
    # the position of a crop, or an extrapolated position as an observation.
    for step, end, tail in [
        (-1, first, list(reversed([f for f in order if f < first - 4]))),
        (1, last, [f for f in order if f > last + 4]),
    ]:
        if not tail:
            continue
        support = [f for f in range(end, end + step * 5, step) if f in trial]
        for i in range(0, len(tail), 2):
            if not support or step * (tail[i] - support[-1]) > 4:
                return
            f = support[-1]
            p = target(trial[f][0]) * scale
            delta = np.zeros(2)
            if len(support) > 1:
                prev = support[-2]
                d = (p - target(trial[prev][0]) * scale) / (f - prev)
                delta = d * min(0.70, 0.30 * size / max(np.linalg.norm(d), 1.0e-6))
            ticks = tail[i : i + 2]
            for t in ticks:
                boxes[t] = window(p + delta * (t - f))
            read(ticks)
            support.extend(f for f in ticks if f in trial)

    if size > 0.18:
        fill_intervals(net, paths, order, box, trial, boxes, weak, predict, size, scale)
    count = sum(f in rows for f in order)
    if len(trial) < max(0.84 * len(order), count + 0.10 * len(order)):
        return
    matched = [f for f in keys if f in trial]
    if len(matched) < 0.80 * len(keys):
        return
    error = np.array(
        [np.linalg.norm((target(trial[f][0]) - target(rows[f][0])) * scale) for f in matched]
    )
    if np.median(error) > 0.28 * size or np.quantile(error, 0.90) > 0.55 * size:
        return
    found = sorted(trial)
    centers = np.array([target(trial[f][0]) * scale for f in found])
    delta = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    if (delta > size * np.minimum(1.2, 0.72 * np.diff(found))).any():
        return
    return boxes, trial, weak
