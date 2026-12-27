"""Follow reviewed rectangles within one shot. A crop alone cannot authorize a pose or a contact."""

from pathlib import Path
import math
import cv2
import numpy as np


def picture(file, edge=544):
    a = cv2.imread(str(Path(file)), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("Cannot read a source picture")
    h, w = a.shape[:2]
    if min(h, w) < 12:
        raise ValueError("Choose readable source frames")
    if max(h, w) > edge:
        s = edge / max(h, w)
        a = cv2.resize(
            a, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA
        )
    return a


def region(image, rect):
    h, w = image.shape[:2]
    x, y, u, v = np.rint(np.clip(rect, 0, 1) * np.array([w, h, w, h])).astype(int)
    return image[y:v, x:u]


def shape(rect):
    a, b = np.asarray(rect).reshape(2, 2)
    return (a + b) * 0.5, b - a


def corners(c, e):
    return np.r_[c - 0.5 * e, c + 0.5 * e]


def overlap(a, b):
    x, y = np.asarray(a).reshape(2, 2)
    p, q = np.asarray(b).reshape(2, 2)
    intersection = np.prod(np.maximum(0, np.minimum(y, q) - np.maximum(x, p)))
    return float(intersection / max(1.0e-8, min(np.prod(q - p), np.prod(y - x))))


def texture(img):
    return cv2.resize(img, (24, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def likeness(sample, anchor):
    # Leave brightness free to change, preserve colour and internal boundaries.
    value = texture(sample)
    delta = value - anchor
    error = np.mean(np.abs(delta - 0.56 * np.mean(delta, axis=(0, 1))))
    a = value - value.mean(axis=(0, 1))
    b = anchor - anchor.mean(axis=(0, 1))
    corr = np.mean(a * b) / math.sqrt(max(1.0, float(np.mean(a * a) * np.mean(b * b))))
    return 0.54 * float(max(0, corr)) + 0.46 * math.exp(-float(error) / 49.0)


def flow(left, right, rect):
    h, w = left.shape
    mask = np.zeros_like(left)
    region(mask, rect)[:] = 255
    pts = cv2.goodFeaturesToTrack(left, 88, 0.012, minDistance=4, mask=mask, blockSize=5)
    if pts is None or len(pts) < 4:
        return None
    opt = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.025),
    )
    end, a, err = cv2.calcOpticalFlowPyrLK(left, right, pts, None, **opt)
    rev, b, _ = cv2.calcOpticalFlowPyrLK(right, left, end, None, **opt)
    pts, end, rev = [q.reshape(-1, 2) for q in (pts, end, rev)]
    valid = (
        (a.ravel() > 0)
        & (b.ravel() > 0)
        & (err.ravel() < 39)
        & (np.linalg.norm(pts - rev, axis=1) < 1.35)
    )
    if valid.sum() < 4:
        return None
    c, e = shape(rect)
    src = pts[valid]
    dst = end[valid]
    span = np.array([w, h])
    inner = np.abs((src / span - c) / e) < [0.38, 0.43]
    trim = inner.all(1)
    if trim.sum() >= 7:
        src = src[trim]
        dst = dst[trim]
    mat, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.6, maxIters=200
    )
    if mat is None or inliers.sum() < 4 or not np.isfinite(mat).all():
        return None
    k = np.linalg.norm(mat[:, 0])
    if not 0.77 <= k <= 1.29:
        return None
    centre = (mat[:, :2] @ (span * c) + mat[:, 2]) / span
    # Keep a stable crop under foreshortening. Use scale only with a spatial baseline.
    spread = np.ptp(src[inliers.ravel() > 0], axis=0) / np.maximum(e * span, 1)
    zoom = np.clip(k, 0.94, 1.065) if np.max(spread) > 0.43 else 1.0
    confidence = float(inliers.mean() * min(1.0, len(src) / 12))
    return centre, e * zoom, confidence


def search(image, centre, extent, reference, pad):
    h, w = image.shape[:2]
    res = np.array([w, h])
    left, top = np.rint(np.clip(centre - extent * (0.5 + pad), 0.0, 1.0) * res).astype(int)
    right, end = np.rint(np.clip(centre + extent * (0.5 + pad), 0.0, 1.0) * res).astype(int)
    patch = image[top:end, left:right]
    width, height = np.rint(res * extent).astype(int)
    if width < 7 or height < 7 or right - left < width or end - top < height:
        return None
    template = cv2.resize(reference, (width, height), interpolation=cv2.INTER_LINEAR)
    if np.max(template.std(axis=(0, 1))) < 6:
        return None
    fit = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(fit).all():
        return None
    # When two appearances match, keep local motion as a tie breaker.
    # The unmodified peak and separation still determine how reliable the match is.
    cy, cx = np.ogrid[: fit.shape[0], : fit.shape[1]]
    diff = np.array([left + width * 0.5, top + height * 0.5]) - centre * res
    shift = np.hypot((cx + diff[0]) / width, (cy + diff[1]) / height)
    _, _, _, xy = cv2.minMaxLoc(fit - 0.21 * np.minimum(1.0, shift))
    peak = float(fit[xy[1], xy[0]])
    if peak < 0.40:
        return None
    pos = (np.asarray(xy) + [left + 0.5 * width, top + 0.5 * height]) / res
    # Two similar competitors during a crossing are evidence of uncertainty.
    x, y = xy
    fit[
        max(0, y - height // 3) : y + height // 3 + 1, max(0, x - width // 3) : x + width // 3 + 1
    ] = -1.0
    return pos, peak, float(peak - fit.max())


def propagate(paths, first, end, box, fps):
    step = 1 if end > first else -1
    if first == end:
        return {}
    original = picture(paths[first])
    last = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    ref = region(original, box)
    if min(ref.shape[:2]) < 7:
        return {}
    base = texture(ref)
    c, e = shape(box)
    origin = e.copy()
    velocity = np.zeros(2)
    scale = np.array(last.shape[::-1])
    misses = 0
    result = {}
    for f in range(first + step, end + step, step):
        image = picture(paths[f])
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if grey.shape != last.shape:
            raise ValueError("Keep a single frame size per shot")
        guessed = c + velocity
        moved = flow(last, grey, corners(c, e)) if not misses else None
        candidates = []
        if moved:
            centre, sz, conf = moved
            sz = np.clip(sz, 0.6 * origin, 1.65 * origin)
            candidates.append((centre, sz, 0.42 * conf, 1.0))
        pad = min(1.1, 0.46 + 0.24 * misses + max(0, 24 / fps - 1) * 0.18)
        found = search(image, guessed, e, ref, pad)
        if found:
            centre, score, separation = found
            candidates.append((centre, e, 0.48 * score, separation))
        best = None
        for centre, sz, match, separation in candidates:
            rect = corners(centre, sz)
            change = np.linalg.norm((centre - guessed) * scale) / (
                np.linalg.norm(sz * scale) + 0.01
            )
            crop = region(image, rect)
            if min(crop.shape[:2]) < 7 or np.prod(
                np.maximum(0, np.minimum(1, rect[2:]) - np.maximum(0, rect[:2]))
            ) < 0.72 * np.prod(sz):
                continue
            sim = likeness(crop, base)
            conf = 0.69 * sim + 0.55 * match - 0.33 * min(1.0, change)
            if (
                sim < 0.325
                or (separation < 0.042 and change > 0.18)
                or (misses and (sim < 0.62 or separation < 0.1))
            ):
                continue
            if best is None or best[0] < conf:
                best = (conf, centre, sz)
        if best is None or best[0] < 0.44:
            misses += 1
            if misses > min(8, max(2, round(0.19 * fps))):
                break
            c = guessed
        else:
            misses = 0
            conf, centre, sz = best
            velocity = 0.64 * (centre - c) + 0.36 * velocity
            c, e = centre, sz
            rect = np.clip(corners(c, e), 0.0, 1.0)
            result[f] = (rect, float(min(0.96, conf)), abs(f - first))
        last = grey
    return result


def follow(paths, anchors, fps, blocked=(), *, conflicts=None):
    """Never cross a cut or a declared absence. Reconcile the two sides of every anchor gap."""
    if not paths or not anchors or not set(anchors) <= set(paths):
        raise ValueError("Anchor each intended track inside this shot")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Use the clip frame rate")
    blocked = set(blocked) & set(paths)
    if blocked & set(anchors):
        raise ValueError("A hidden actor cannot seed a measured crop")
    slots = sorted(paths)
    if slots != list(range(slots[0], slots[-1] + 1)):
        raise ValueError("Use consecutive source frames for tracking")
    known = {f: np.asarray(rect, dtype=float) for f, rect in anchors.items()}
    for rect in known.values():
        if (
            rect.shape != (4,)
            or not np.isfinite(rect).all()
            or min(rect) < 0
            or max(rect) > 1
            or min(rect[2:] - rect[:2]) <= 0
        ):
            raise ValueError("Invalid source crop")
    seen = {f: dict(box=rect.tolist(), quality=1.0, basis="anchor") for f, rect in known.items()}
    missing = {f: "occluded" for f in blocked if f in paths}
    stops = sorted(set(known) | blocked | {slots[0] - 1, slots[-1] + 1})
    for left, right in zip(stops, stops[1:]):
        if left + 1 >= right:
            continue
        one = propagate(paths, left, right - 1, known[left], fps) if left in known else {}
        two = propagate(paths, right, left + 1, known[right], fps) if right in known else {}
        for f in range(left + 1, right):
            a, b = one.get(f), two.get(f)
            if a is None and b is None:
                missing[f] = "no reliable crop"
                continue
            if a is not None and b is not None:
                p, ep = shape(a[0])
                q, eq = shape(b[0])
                if (
                    np.linalg.norm((p - q) / np.maximum(ep, eq)) > 0.38
                    or overlap(a[0], b[0]) < 0.48
                ):
                    if conflicts is not None:
                        conflicts[f] = (a, b)
                    missing[f] = "directions disagree"
                    continue
                weights = np.array([s[1] / s[2] for s in (a, b)])
                box = np.average([a[0], b[0]], axis=0, weights=weights)
                confidence = min(0.97, 0.5 * (a[1] + b[1]) + 0.12)
                basis = "both directions"
            else:
                box, confidence, _ = a if a is not None else b
                basis = "forward" if a is not None else "backward"
                if confidence < 0.48:
                    missing[f] = "weak one-way crop"
                    continue
            seen[f] = dict(
                box=np.asarray(box).round(7).tolist(), quality=round(confidence, 4), basis=basis
            )
    return dict(sorted(seen.items())), dict(sorted(missing.items()))


def reconcile(people, missed, conflicts):
    """After a crossing a backward pass may have followed the other named actor.

    Only retain a disputed side when another unambiguous two-way track accounts
    for the competing crop and there is continuity to this actor's own anchor.
    Never decide by velocity or colour alone.
    """
    recovered = []
    for name, choices in conflicts.items():
        claimed = people[name]
        for direction in (1, -1):
            reliable = set()
            for f in sorted(choices, reverse=direction < 0):
                candidate, rival = choices[f][::direction]
                box, score, _ = candidate
                if score < 0.68:
                    continue
                previous = claimed.get(f - direction)
                if f - direction not in reliable and (
                    not previous or previous["basis"] not in ("anchor", "both directions")
                ):
                    continue
                other = [track[f] for k, track in people.items() if k != name and f in track]
                if any(overlap(box, v["box"]) > 0.38 for v in other):
                    continue
                if not any(
                    v["basis"] in ("anchor", "both directions")
                    and v["quality"] > 0.72
                    and overlap(rival[0], v["box"]) > 0.75
                    for v in other
                ):
                    continue
                reliable.add(f)
                recovered.append(
                    (
                        name,
                        f,
                        dict(
                            box=box.round(7).tolist(),
                            quality=round(min(0.74, score), 4),
                            basis="separate actor",
                        ),
                    )
                )
    for name, f, row in recovered:
        people[name][f] = row
        missed[name].pop(f, None)
    for name, rows in people.items():
        people[name] = dict(sorted(rows.items()))

    # A one-way pass cannot re-establish identity beyond a meeting. Require a
    # later mark or independent tracking from the other side of the meeting.
    remove = []
    for name, rows in people.items():
        for way in ("forward", "backward"):
            locked = False
            for f in sorted(rows, reverse=way == "backward"):
                v = rows[f]
                if v["basis"] != way:
                    locked = False
                    continue
                if any(
                    k != name and f in q and overlap(v["box"], q[f]["box"]) > 0.46
                    for k, q in people.items()
                ):
                    locked = True
                elif locked:
                    remove.append((name, f))
    for name, f in remove:
        del people[name][f]
        missed[name][f] = "identity needs another anchor after overlap"
