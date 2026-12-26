"""Short two-ended optical flow between measured drawings. Re-anchor at every supplied mark."""

import cv2
import numpy as np

from landmarks import drawing, projected, VIEW


def read_frame(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Unreadable source frame {path}")
    h, w = img.shape
    if max(h, w) > 900:
        scale = 900 / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def advance(before, after, points):
    """Estimate a local translation from round-trip features. Splitting or blank patches are unsafe."""
    if not points or before.shape != after.shape:
        return {}
    h, w = before.shape
    extent = np.array([w, h])
    radius = max(7, round(h * 0.042))
    features = []
    owner = []
    for key, p in points.items():
        x, y = np.rint(p * extent).astype(int)
        x0, y0 = max(0, x - radius), max(0, y - radius)
        patch = before[y0 : y + radius + 1, x0 : x + radius + 1]
        if patch.size < 36 or patch.std() < 3:
            continue
        corners = cv2.goodFeaturesToTrack(patch, 16, 0.02, max(2, radius // 5))
        if corners is None:
            continue
        for q in corners[:, 0]:
            features.append(q + [x0, y0])
            owner.append(key)
    if not features:
        return {}
    p = np.array(features, np.float32)
    settings = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.025),
    )
    q, valid, err = cv2.calcOpticalFlowPyrLK(before, after, p, None, **settings)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(after, before, q, None, **settings)
    safe = (
        (valid.ravel() > 0)
        & (ok.ravel() > 0)
        & (err.ravel() < 28)
        & (np.linalg.norm(back - p, axis=1) < 1.8)
    )
    out = {}
    for key, point in points.items():
        use = safe & np.array([tag == key for tag in owner])
        if use.sum() < 2:
            continue
        votes = q[use] - p[use]
        delta = np.median(votes, axis=0)
        good = np.linalg.norm(votes - delta, axis=1) <= max(1.7, radius * 0.14)
        if good.sum() < max(2, 0.55 * len(votes)):
            continue
        dest = point + np.median(votes[good], axis=0) / extent
        if np.all(np.isfinite(dest)) and np.all((dest >= 0) & (dest <= 1)):
            out[key] = dest
    return out


def follow(seq, images, points):
    result = {seq[0]: points}
    for a, b in zip(seq, seq[1:]):
        result[b] = advance(images[a], images[b], result[a])
    return result


def trace(paths, manual, cuts, ratios, fps):
    """Never transport a joint through a cut, occlusion, changed view or long unknown interval."""
    out, miss = {}, {}
    ticks = sorted(manual)
    for a, b in zip(ticks, ticks[1:]):
        if b == a + 1 or any(a < cut <= b for cut in cuts):
            continue
        left, right = manual[a], manual[b]
        if b - a > max(6, round(fps * 0.75)) or left["angle"] != right["angle"]:
            for f in range(a + 1, b):
                miss[f] = "re-anchor after view change or long gap"
            continue
        shared = sorted(left["uv"].keys() & right["uv"].keys())
        az = left["angle"][0]
        view = next(k for k, v in VIEW.items() if v == az)
        depth = projected(az)[1]
        seq = list(range(a, b + 1))
        images = {f: read_frame(paths[f]) for f in seq}
        forward = follow(seq, images, {k: left["uv"][k] for k in shared})
        backward = follow(seq[::-1], images, {k: right["uv"][k] for k in shared})
        for f in seq[1:-1]:
            u = (f - a) / (b - a)
            ratio = ratios[a]
            pts = {}
            for k in shared:
                p = forward[f].get(k)
                q = backward[f].get(k)
                if p is None or q is None or np.linalg.norm((p - q) * [ratio, 1]) > 0.045:
                    continue
                uv = p * (1 - u) + q * u
                distance = depth @ (left["xyz"][k] * (1 - u) + right["xyz"][k] * u)
                pts[k] = [float(uv[0]), float(uv[1]), float(distance)]
            if not {"neck", "hip"} <= pts.keys():
                miss[f] = "two-way tracking disagrees"
                continue
            try:
                reading = drawing(pts, ratio, view, f"tracked F{f}")
            except ValueError:
                miss[f] = "unresolved tracked torso"
                continue
            reading.update(method="track", rigid=left["rigid"] & right["rigid"])
            out[f] = reading
            ratios[f] = ratio
    return out, miss
