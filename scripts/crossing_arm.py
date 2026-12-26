"""Use a closer crop to check a possible arm borrowed from another player."""

import numpy as np
from landmarks import CHAINS, projected


def suspicious(rows, aspect):
    scale = np.array([aspect, 1.0])
    for f, d in rows.items():
        if d["method"] != "2d" or d.get("corrected"):
            continue
        p = d["uv"]
        h = np.linalg.norm((p["neck"] - p["hip"]) * scale)
        if h < 0.065:
            continue
        for part in ("right_arm", "left_arm"):
            root, mid, tip = CHAINS[part]
            if not {root, mid, tip} <= p.keys():
                continue
            # A long forearm or an elbow reversing direction in one drawing
            # is a reason to inspect the pixels. Neither can justify an edit.
            lower = np.linalg.norm((p[tip] - p[mid]) * scale) / h
            neighbors = []
            for g in (f - 1, f + 1):
                if g not in rows or rows[g]["angle"] != d["angle"]:
                    break
                a = rows[g]["uv"]
                if root not in a or mid not in a:
                    break
                neighbors.append((a[mid] - a[root]) * scale / h)
            if len(neighbors) != 2:
                continue
            elbow = (p[mid] - p[root]) * scale / h
            outlier = (
                np.linalg.norm(neighbors[0] - neighbors[1]) < 0.43
                and min(np.linalg.norm(elbow - q) for q in neighbors) > 0.94
            )
            if lower > 1.17 or outlier:
                yield f, part, h


def candidate(p, uv, hand, part, scale):
    root, mid, tip = CHAINS[part]
    if not {root, mid} <= uv.keys() or tip not in hand:
        return
    point, strength = hand[tip][:2]
    if strength < 4.4 or np.linalg.norm((p[root] - uv[root]) * scale) > 0.17:
        return
    if any(np.linalg.norm((p[k] - uv[k]) * scale) > 0.20 for k in ("neck", "hip") if k in uv):
        return
    q = np.array([uv[mid], point])
    arms = np.linalg.norm(np.diff(np.vstack([p[root], q]), axis=0) * scale, axis=1)
    if max(arms) > 0.97 or min(arms) < 0.09:
        return
    return q


def verify(net, paths, rows, aspect, predict):
    """Two distinct crops and a matching shoulder must corroborate a repair."""
    disputed = list(suspicious(rows, aspect))
    if not disputed:
        return
    sizes = {f: h for f, _, h in disputed}
    order = sorted(sizes)
    results = []
    for radius in (1.1, 1.45):
        rects = {}
        for f, h in sizes.items():
            p = rows[f]["uv"]
            mid = 0.72 * p["neck"] + 0.28 * p["hip"]
            extent = h * radius * np.array([0.81 / aspect, 1.0])
            rects[f] = np.r_[mid - extent, mid + extent]
        hands = {}
        pts = {f: p for f, p, _ in predict(net, paths, order, rects, hands)}
        results.append((pts, hands))
    for f, part, h in disputed:
        d = rows[f]
        p = d["uv"]
        root, mid, tip = CHAINS[part]
        scale = np.array([aspect, 1.0]) / h
        pairs = [candidate(p, q.get(f, {}), w.get(f, {}), part, scale) for q, w in results]
        if any(q is None for q in pairs) or tip not in results[1][0][f]:
            continue
        a, b = pairs
        if np.max(np.linalg.norm((a - b) * scale, axis=-1)) > 0.115:
            continue
        if np.linalg.norm((b[1] - p[tip]) * scale) < 0.92:
            continue
        # A real contact can be just one frame. Require independent evidence
        # of a dislocated elbow or an implausible pair of bone lengths as well.
        if np.linalg.norm((b[0] - p[mid]) * scale) < 0.19:
            continue
        u, _ = projected(d["angle"][0])
        for key, point in zip((mid, tip), b):
            d.setdefault("rechecked", {})[key] = p[key].round(7).tolist()
            p[key] = point.copy()
            d["xyz"][key] = u * point[0] * aspect - [0.0, 0.0, point[1]]
        d["views"] = max(3, d.get("views", 1))
