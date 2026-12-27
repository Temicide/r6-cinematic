"""Re-read a split subject near an entrance or exit. Never invent the missing joints."""

import numpy as np
from landmarks import inside


def disputed(order, rows):
    if len(order) < 12:
        return
    clean = [f for f in order if f in rows]
    if len(clean) < 0.84 * len(order) or np.any(np.diff(order) != 1):
        return
    scale = np.array([rows[clean[0]][1], 1.0])
    uv = np.array([[rows[f][0][k] for k in ["hip", "neck"]] for f in clean]) * scale
    height = np.linalg.norm(uv[:, 0] - uv[:, 1], axis=1)
    size = np.median(height)
    if size < 0.066:
        return
    result = {}
    for seq in (np.arange(len(uv)), np.arange(len(uv))[::-1]):
        stretch = np.flatnonzero(height[seq] <= 1.60 * size)
        if not stretch.size:
            continue
        count = stretch[0]
        if count < 2 or count > min(16, 0.16 * len(clean)):
            continue
        m = seq[count]
        if abs(clean[m] - clean[seq[count - 1]]) != 1:
            continue
        if min(height[seq[:count]]) < 2.23 * size:
            continue
        if not np.all(abs(height[seq[count : count + 4]] / size - 1) < 0.32):
            continue
        shift = np.linalg.norm(uv[seq[:count]] - uv[m], axis=2)
        nearest = np.argmin(shift, axis=1)
        if (
            len(set(nearest)) > 1
            or max(shift.min(1)) > 0.63 * size
            or min(shift.max(1)) < 1.5 * size
        ):
            continue
        seen = nearest[0]
        reliable = seq[count : count + 4]
        arm = np.median(uv[reliable, 0] - uv[reliable, 1], axis=0)
        ext = seq[: count + 1]
        if count + 1 < len(seq) and abs(clean[m] - clean[seq[count + 1]]) == 1:
            ext = seq[: count + 2]
        for q in ext:
            hip = uv[q, seen] + seen * arm
            result[clean[q]] = hip, hip - arm, size, scale, seen
    return result


def recover(net, paths, order, box, rows, predict):
    bad = disputed(order, rows)
    if not bad:
        return
    search = {}
    for f, (hip, neck, size, scale, seen) in bad.items():
        center = 0.76 * hip + 0.24 * neck
        half = size * np.array([1.55, 2.05])
        search[f] = np.r_[(center - half) / scale, (center + half) / scale].tolist()
    weak = {}
    found = {}
    for f, uv, aspect in predict(net, paths, sorted(search), search, weak):
        hip, neck, size, scale, seen = bad[f]
        if not {"hip", "neck"} <= uv.keys() or not inside(uv["hip"], box):
            continue
        match = np.array([uv["hip"], uv["neck"]]) * scale
        error = np.linalg.norm(match - [hip, neck], axis=1)
        ratio = np.linalg.norm(match[0] - match[1]) / size
        if error[seen] > 0.34 * size or max(error) > 0.52 * size or not 0.63 < ratio < 1.4:
            continue
        found[f] = uv, aspect
    if len(found) != len(search):
        return
    return search, found, weak
