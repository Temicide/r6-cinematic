"""Find repeated subject drawings when a pan continues between exposures."""

import cv2
import numpy as np


def translation(a, b, uv):
    """Measure coherent translation on textured points around the actor.

    A small raw difference can be a compression change, a new fingertip
    pose or a dolly. Require matching structure across the visible body.
    """
    if a.shape != b.shape or not {"neck", "hip"} <= uv.keys():
        return None
    h, w = a.shape[:2]
    center = (uv["neck"] + uv["hip"]) * [w / 2, h / 2]
    size = float(np.linalg.norm((uv["neck"] - uv["hip"]) * [w, h]))
    if size < max(14, h * 0.105):
        return None
    x, y = np.maximum([0, 0], np.rint(center - 1.6 * size)).astype(int)
    r, s = np.minimum([w, h], np.rint(center + 1.6 * size)).astype(int)
    if min(r - x, s - y) < size:
        return None
    difference = cv2.absdiff(a, b)
    if difference.mean() < 1.75 and cv2.blur(difference, (5, 5)).max() <= 10:
        # The chroma planes can move by several values on a repeated cel.
        return "still"
    one, two = (cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in (a, b))
    area = np.zeros((h, w), np.uint8)
    area[y:s, x:r] = 255
    points = cv2.goodFeaturesToTrack(one, 128, 0.015, 5, mask=area)
    if points is None or len(points) < 14:
        return None
    after, found, loss = cv2.calcOpticalFlowPyrLK(
        one, two, points, None, winSize=(21, 21), maxLevel=2
    )
    if after is None:
        return None
    ok = (found.ravel() > 0) & (loss.ravel() < 22)
    if np.count_nonzero(ok) < 0.85 * len(points):
        return None
    motion = (after - points)[ok, 0]
    shift = np.median(motion, axis=0)
    near = np.linalg.norm(motion - shift, axis=-1) < 0.8
    if near.sum() < len(points) * 0.865 or np.median(loss.ravel()[ok][near]) > 3.8:
        return None
    if np.linalg.norm(shift) < 0.28:
        return None
    support = points[ok, 0][near]
    if np.ptp(support[:, 0]) < size * 0.48 or np.ptp(support[:, 1]) < size:
        return None
    aligned = cv2.warpAffine(one, np.c_[np.eye(2), shift], (w, h), borderMode=cv2.BORDER_REPLICATE)
    residual = cv2.absdiff(aligned, two)[y:s, x:r]
    if residual.mean() > 7.0 or np.mean(residual > 19) > 0.024:
        return None
    return "pan"


def zoom(a, b, uv):
    """Recover a held drawing on a separately moving layer of a push or pull."""
    if a.shape != b.shape or not {"neck", "hip"} <= uv.keys():
        return None
    h, w = a.shape[:2]
    size = float(np.linalg.norm((uv["neck"] - uv["hip"]) * [w, h]))
    if size < max(h * 0.15, 22):
        return None
    radius = int(round(max(5, size * 0.13)))
    margin = int(round(max(h * 0.13, size * 0.48)))
    a, b = (cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in (a, b))
    matches = []
    for k, pt in uv.items():
        if k in ("head", "nose"):
            continue
        x, y = np.rint(pt * [w, h]).astype(int)
        left_edge = max(0, x - radius)
        top_edge = max(0, y - radius)
        right = min(x + radius, w)
        bottom = min(y + radius, h)
        tile = a[top_edge:bottom, left_edge:right]
        if min(tile.shape) < radius or tile.std() < 4:
            continue
        left = max(0, left_edge - margin)
        top = max(0, top_edge - margin)
        scores = cv2.matchTemplate(
            b[top : bottom + margin, left : right + margin], tile, cv2.TM_CCOEFF_NORMED
        )
        _, peak, _, (i, j) = cv2.minMaxLoc(scores)
        matches.append(
            [
                x,
                y,
                x + i + left - left_edge,
                y + j + top - top_edge,
                peak,
                k.endswith(("wrist", "ankle")),
            ]
        )
    if len(matches) < 8:
        return None
    # Reject flat background matches and a changing hand on a held torso.
    m = np.array(matches)
    p, q = m[:, :2].copy(), m[:, 2:4].copy()
    aff, _ = cv2.estimateAffinePartial2D(p, q, method=cv2.LMEDS, refineIters=8)
    if aff is None or not np.all(np.isfinite(aff)):
        return None
    residual = np.linalg.norm(p @ aff[:, :2].T + aff[:, 2] - q, axis=1)
    good = (residual < 1.85) & (m[:, 4] > 0.83)
    gain = np.linalg.norm(aff[0, :2])
    # Include the limb tips and require distinctive features across the torso.
    if not 0.008 <= abs(gain - 1) <= 0.05 or abs(aff[0, 1]) > 0.035:
        return None
    if np.linalg.norm(np.median(q - p, axis=0)) < 2.0:
        return None
    if good.mean() < 0.86 or m[:, 4].mean() < 0.94:
        return None
    if (m[:, 5] * (~good)).any() or np.ptp(p[good, 1]) < size * 1.1:
        return None
    return "pan"


def repeated(paths, rows, edges, exact, thumbnail):
    """Only extend an established cadence. Never freeze continuous motion."""
    candidates = {}
    last = None
    boundary = set()
    for f in sorted(rows):
        row = rows[f]
        if row.get("method") not in ("2d", "3d") or row.get("corrected"):
            last = None
            continue
        current = thumbnail(paths[f])
        if f in edges or last is None or f - 1 not in rows:
            boundary.add(f)
        elif f in exact:
            candidates[f] = "exact"
        else:
            kind = translation(last, current, rows[f - 1]["uv"])
            if not kind:
                kind = zoom(last, current, rows[f - 1]["uv"])
            if kind:
                candidates[f] = kind
        last = current
    # Require a repeating pattern on twos or threes, separated by changes
    # in the drawing. A camera that pans smoothly every frame must fail.
    runs = []
    for tick, kind in candidates.items():
        if tick - 1 in candidates:
            continue
        end = tick
        while end + 1 in candidates:
            end += 1
        if end - tick > 1:
            continue
        kinds = [candidates[i] for i in range(tick, end + 1)]
        group = (tick - 1, end, kinds)
        if not runs or runs[-1][-1][1] + 1 != tick - 1 or tick - 1 in boundary:
            runs.append([])
        runs[-1].append(group)
    result = []
    for group in runs:
        if len(group) < 3:
            continue
        for a, b, kinds in group:
            if "exact" in kinds:
                continue
            result.append((a, b, "pan" in kinds))
    return result


def same_player(a, b, pose, other):
    """Two sustained holds may be divided by a codec refresh or a caption change."""
    if a.shape != b.shape:
        return False
    ref = pose.get("uv", {})
    now = other.get("uv", {})
    if pose.get("corrected") or other.get("corrected"):
        return False
    required = {"neck", "hip"}
    visible = ref.keys() & now.keys()
    if not required <= visible or len(visible) < 6:
        return False
    h, w = a.shape[:2]
    axes = np.array([w / h, 1.0])
    # Never ignore a shifted hand or foot even when it intersects the caption.
    if any(np.linalg.norm((np.asarray(ref[k]) - now[k]) * axes) > 0.022 for k in visible):
        return False
    diff = cv2.absdiff(a, b)
    change = np.max(diff, axis=2)
    mask = change > 26
    if np.any(mask):
        y, x = np.nonzero(mask)
        if y.min() < 0.72 * h or np.ptp(x) < 0.61 * w or np.ptp(y) > 0.19 * h:
            return False
        # A single moving shoe or prop should not be treated as a line of text.
        spread = np.histogram(x, bins=10, range=(0, w))[0]
        if np.sum(spread > 3) < 7:
            return False
        if (
            np.mean((np.minimum(a, b).max(2)[mask] < 115) & (np.maximum(a, b).min(2)[mask] > 158))
            < 0.035
        ):
            return False
        diff = diff[: max(0, int(y.min()) - 3)]
    return bool(diff.size and diff.mean() < 1.9 and cv2.blur(diff, (5, 5)).max() <= 11)


def merge_runs(runs, paths, rows, boundaries, pan, thumbnail):
    """Preserve an intentional long hold across compression changes, never a cut or a pin."""
    result = []
    for a, z in runs:
        if result and a not in boundaries and a not in pan:
            start, stop = result[-1]
            if (
                start not in pan
                and stop == a - 1
                and z - a >= 1
                and stop - start >= 2
                and same_player(thumbnail(paths[start]), thumbnail(paths[a]), rows[start], rows[a])
                and same_player(thumbnail(paths[start]), thumbnail(paths[z]), rows[start], rows[z])
            ):
                result[-1] = (start, z)
                continue
        result.append((a, z))
    return result
