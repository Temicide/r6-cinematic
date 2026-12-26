"""Local, optional estimation on a single R6 figure. The output is evidence for blocking."""

import math
from pathlib import Path
import cv2
import numpy as np

from landmarks import CHAINS, VIEW, angles, inside, projected

NAMES = (
    "hip",
    "neck",
    "head",
    "right_shoulder",
    "right_wrist",
    "left_shoulder",
    "left_wrist",
    "right_hip",
    "right_ankle",
    "left_hip",
    "left_ankle",
)
MODEL = Path(__file__).resolve().parents[1] / "assets" / "estimator.onnx"
SIZE = 96


def load(path=MODEL):
    if not path.is_file():
        raise ValueError("Missing bundled R6 estimator. Supply --marks or choose --detector human.")
    return cv2.dnn.readNetFromONNX(str(path))


def square(image, box, view, scale=1.0, roll=0.0):
    height, width = image.shape[:2]
    a, b = np.array(box, dtype=float).reshape(2, 2) * [width, height]
    span = max(b - a) * scale
    if span < 16:
        raise ValueError("Choose a larger actor region.")
    angle = math.radians(roll)
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, -s], [s, c]])
    corner = (a + b) * 0.5 - turn @ np.full(2, span * 0.5)
    affine = np.column_stack((turn * span / SIZE, corner))
    inp = cv2.warpAffine(
        image,
        affine,
        (SIZE, SIZE),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    clue = np.zeros(2)
    if view != "auto":
        clue = projected(VIEW[view])[1][:2]
    data = np.empty((1, 5, SIZE, SIZE), np.float32)
    data[0, :3] = inp.transpose(2, 0, 1) / 127.5 - 1
    data[0, 3:] = clue[:, None, None]
    return data, (corner, turn, span, width, height)


def predict(net, image, box, view, scale=1.0, roll=0.0):
    data, region = square(image, box, view, scale, roll)
    net.setInput(data)
    maps, bearing = net.forward(["drawings", "view"])
    return decode(maps[0], bearing[0], region)


def variations(image, roi, view, moves):
    width, height = roi[2:] - roi[:2]
    records = [
        square(image, roi + np.tile([dx * width, dy * height], 2), view, scale, roll)
        for dx, dy, scale, roll in moves
    ]
    return np.concatenate([data for data, _ in records]), [region for _, region in records]


def multiple(net, batch, regions):
    """Evaluate alternate crops together. Some OpenCV backends accept only one."""
    try:
        net.setInput(batch)
        maps, bearing = net.forward(["drawings", "view"])
        if len(maps) == len(bearing) == len(regions):
            return [decode(m, b, r) for m, b, r in zip(maps, bearing, regions)]
    except cv2.error:
        pass
    results = []
    for i, region in enumerate(regions):
        net.setInput(batch[i : i + 1])
        m, b = net.forward(["drawings", "view"])
        results.append(decode(m[0], b[0], region))
    return results


def decode(maps, bearing, region):
    corner, turn, span, width, height = region
    logits, depth = np.split(maps, 2, axis=0)
    prob = np.exp(logits - logits.max(axis=(1, 2), keepdims=True))
    prob /= prob.sum(axis=(1, 2), keepdims=True)
    top = prob.max(axis=(1, 2))
    grid = (np.arange(prob.shape[-1]) + 0.5) / prob.shape[-1]
    xx, yy = np.meshgrid(grid, grid)
    pos = np.stack([(prob * v).sum(axis=(1, 2)) for v in (xx, yy)], axis=1)
    # Sub-pixel estimates keep a slow hold from jumping by a full heat-map cell.
    uv = (corner + pos @ turn.T * span) / [width, height]
    z = (prob * depth).sum(axis=(1, 2))
    variance = (prob * (xx**2 + yy**2)).sum(axis=(1, 2)) - (pos**2).sum(axis=1)
    return uv, z, np.sqrt(np.maximum(0, variance)) * span / height, top, bearing


def crop(image, box):
    """Isolate a distant actor on a plain backing. Retain the original coordinates."""
    h, w = image.shape[:2]
    a, b = np.rint(np.asarray(box).reshape(2, 2) * [w, h]).astype(int)
    region = image[a[1] : b[1], a[0] : b[0]]
    if min(region.shape[:2]) < 30:
        return box
    # Stable background on at least half of the perimeter. Thin grid lines
    # and shadows should not count as another person.
    border = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
    paper = np.median(border, axis=0)
    if np.mean(np.max(np.abs(border - paper), axis=1) < 34) < 0.55:
        return box
    mask = (np.max(np.abs(region.astype("f") - paper), axis=2) > 54).astype("uint8")
    k = max(2, round(min(region.shape[:2]) * 0.008))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), "uint8"))
    mask = cv2.dilate(mask, np.ones((3 * k, 3 * k), "uint8"))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = sorted(stats[1:], key=lambda item: -item[4])
    if not candidates or candidates[0][4] < 0.012 * mask.size:
        return box
    x, y, r, s, area = map(int, candidates[0])
    if len(candidates) > 1 and candidates[1][4] > 0.36 * area:
        return box
    if max(r, s) > 0.80 * max(b - a) or r > 2.3 * s:
        return box
    side = max(r, s) * 1.24
    middle = a + np.array([x + 0.5 * r, y + 0.49 * s])
    return np.ravel((middle + np.array([[-0.5], [0.5]]) * side) / [w, h]).tolist()


def observe(net, path, box, view):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return reading(net, image, box, view, crop(image, box))


def reading(net, image, box, view, region, roll=0.0, fixed=None, evidence=None):
    h, w = image.shape[:2]
    aspect = w / h
    uv, z, sd, peak, pose = (
        predict(net, image, region, view, roll=roll) if evidence is None else evidence
    )
    back = pose[:3]
    norm = np.linalg.norm(back)
    if pose[3] < 1.35 or norm < 0.52:
        return None, "no confident single R6 view"
    yaw, pitch = angles(back)
    if view != "auto" and abs((yaw - VIEW[view] + 180) % 360 - 180) > 60:
        return None, "estimated facing disagrees with view"
    if fixed is not None:
        yaw, pitch = fixed
    flat, level = projected(yaw)
    elev = math.radians(pitch)
    eye = math.cos(elev) * level + np.array([0.0, 0.0, math.sin(elev)])
    up = np.cross(eye, flat)
    if not all(inside(q, box) for q in uv[:2]):
        return None, "torso outside actor region"
    offset = (uv - uv[0]) * [aspect, -1]
    spine = np.linalg.norm(offset[1])
    if spine < 0.055 or max(sd[:2]) > spine * 0.59 or min(peak[:2]) < 0.066:
        return None, "unresolved R6 torso"
    # Relative depth is in half-torso lengths. Scale the whole picture once.
    unit = spine / max(0.52, math.sqrt(max(0, 1.0 - min(0.98, float(z[1] - z[0]) ** 2))))
    if evidence is not None:
        # An arm or shin can span more pixels than a foreshortened trunk.
        # Obtain a scale from all rigid lengths, bounded by the spine estimate.
        scales = [unit, unit]
        for a, b in ((3, 4), (5, 6), (7, 8), (9, 10)):
            if max(sd[a], sd[b]) > spine * 0.6 or abs(z[b] - z[a]) > 0.86:
                continue
            scales.append(np.linalg.norm(offset[a] - offset[b]) / np.sqrt(1 - (z[b] - z[a]) ** 2))
        unit = float(np.clip(np.median(scales), 0.72 * unit, 1.35 * unit))
    visible = {
        j
        for j, q in enumerate(uv)
        if inside(q, [0, 0, 1, 1]) and sd[j] < spine * 0.62 and peak[j] > 0.046
    }
    if evidence is not None:
        # A truncated sleeve that reaches the image border cannot establish
        # the location of its hidden end cap. Keep the measured shoulder.
        for i in (4, 6, 8, 10):
            u, v = uv[i]
            if min(u * aspect, (1 - u) * aspect, v, 1 - v) < 0.28 * sd[i]:
                visible.discard(i)
    points = {k: uv[i] for i, k in enumerate(NAMES) if i in visible}
    if not {"hip", "neck"} <= points.keys():
        return None, "uncertain torso"
    if not any({a, c} <= points.keys() for a, b, c in CHAINS.values()):
        return None, "no resolved limb"
    xyz = {
        k: flat * offset[i, 0] + up * offset[i, 1] + eye * float(z[i] - z[0]) * unit
        for i, k in enumerate(NAMES)
        if i in visible
    }
    inferred = {}
    if evidence is not None:
        for i in range(3, len(NAMES)):
            if i in visible or peak[i] < 0.035 or sd[i] > 1.18 * unit:
                continue
            # An endpoint may leave the frame during a swing. Retain the low
            # confidence direction as a guide for the animator. Keep it out of
            # the observed pixels, visibility checks and focus events.
            if inside(uv[i], [-0.2, -0.2, 1.2, 1.2]):
                inferred[NAMES[i]] = (
                    flat * offset[i, 0] + up * offset[i, 1] + eye * float(z[i] - z[0]) * unit
                )
    return dict(
        inferred=inferred,
        uv=points,
        xyz=xyz,
        angle=(yaw, pitch),
        rigid=set(CHAINS),
        method="r6",
        roll=roll,
        score=float(np.mean(np.log(np.maximum(0.0001, peak))))
        - float(np.median(sd))
        + 0.03 * len(points),
        uncertainty={k: round(float(sd[i]), 5) for i, k in enumerate(NAMES)},
    ), None


def tilt(data, aspect):
    """Clockwise angle of the spine as displayed in the original image."""
    dx, dy = data["uv"]["neck"] - data["uv"]["hip"]
    return math.degrees(math.atan2(aspect * dx, -dy))


def distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def turn_path(choices, aspect, fps):
    """Choose a coherent roll for the sequence instead of guessing the best face in each image."""

    def cost(a, b, dt):
        turn = distance(tilt(a, aspect), tilt(b, aspect))
        # A candidate that swaps crown and ankles in a single drawing is unlikely.
        angle = max(0.0, turn * fps / (24 * dt) - 30.0)
        drift = distance(a["roll"], b["roll"])
        return 0.0007 * angle**2 + 0.04 * drift / 45

    ticks = sorted(choices)
    previous = []
    scores = {}
    parents = {}
    for i, f in enumerate(ticks):
        current = choices[f]
        previous_scores = scores
        scores = {}
        for j, d in enumerate(current):
            transition, k = min(
                (
                    (previous_scores[k] + cost(prev, d, f - ticks[i - 1]), k)
                    for k, prev in enumerate(previous)
                ),
                default=(0.0, 0),
            )
            scores[j] = transition - d["score"] + (0.06 if d["roll"] else 0.0)
            parents[f, j] = k
        previous = current
    chosen = {}
    k = min(scores, key=scores.get)
    for f in reversed(ticks):
        chosen[f] = choices[f][k]
        k = parents[f, k]
    return chosen


def recover_turn(net, paths, part, guessed, box, view, fps, aspect):
    """Retry a possible somersault in rotated crops. Commit only a continuous, supported inversion."""
    valid = [guessed[f] for f in part if f in guessed]
    if len(part) < 6 or len(valid) < len(part) * 0.48:
        return {}
    if view == "auto":
        face = np.array([projected(d["angle"][0])[1][:2] for d in valid])
        m = np.median(face, axis=0)
        if abs(m[0]) < 0.65:
            return {}
        view = "right" if m[0] > 0 else "left"
    if view not in ("right", "left"):
        return {}
    stable = [
        q for q in valid if distance(q["angle"][0], VIEW[view]) < 44 and abs(tilt(q, aspect)) < 50
    ]
    if len(stable) < 3 or (
        len(valid) == len(part) and all(abs(tilt(d, aspect)) < 50 for d in valid)
    ):
        return {}
    angle = tuple(np.median([d["angle"] for d in stable], axis=0))
    choices = {}
    for f in part:
        image = cv2.imread(str(paths[f]))
        region = crop(image, box)
        readings = []
        for roll in range(0, 360, 45):
            d, _ = reading(net, image, box, view, region, roll, fixed=angle)
            if d and "head" in d["uv"] and d["score"] > -2.3:
                readings.append(d)
        if readings:
            choices[f] = readings
    if len(choices) < len(valid):
        return {}
    best = turn_path(choices, aspect, fps)
    ticks = sorted(best)
    a = np.degrees(np.unwrap(np.radians([tilt(best[f], aspect) for f in ticks])))
    # Reject a single upside-down hallucination and a through-cut identity change.
    if np.ptp(a) < 280 or np.max(np.abs(np.diff(a)) / np.diff(ticks)) * fps / 24 > 58:
        return {}
    for d in best.values():
        d["turn"] = True
    return best


def quality(rows, count):
    """Rank a whole shot together. Framewise switching makes two different poses flicker."""
    if not rows:
        return -math.inf
    scores = [d.get("score", 0.0) for d in rows.values()]
    return float(np.median(scores)) - 1.4 * (1 - len(rows) / count)


def directions(rows):
    """Retry only quadrants supported by a cluster of independent, unhinted readings."""
    if len(rows) < 3:
        return []
    a = np.radians([d["angle"][0] for d in rows.values()])
    avg = np.mean(np.exp(1j * a))
    if abs(avg) < 0.72:
        return []
    yaw = np.degrees(np.angle(avg))
    return [s for s, deg in VIEW.items() if distance(yaw, deg) < 58]


def observe_shot(nets, paths, ticks, box, view, fps, ratio):
    def attempt(net, which, hint):
        rows, errors = {}, {}
        for f in ticks:
            d, reason = observe(net, paths[f], box, hint)
            if d is None:
                errors[f] = reason
            else:
                d["detector"] = which
                d["hint"] = hint
                rows[f] = d
        return rows, errors

    net = nets["r6"]
    best, errors = attempt(net, "r6", view)
    score = quality(best, len(ticks))
    # Retain the base model for the calibrated, colour-coded rig. Ambiguous
    # foreshortened or clothed figures get an independent reading.
    if score < -1.22:
        if "uniform" not in nets:
            nets["uniform"] = load(MODEL.with_name("uniform.onnx"))
        net = nets["uniform"]
        trial, missed = attempt(net, "uniform", view)
        rank = quality(trial, len(ticks))
        if rank > score + 0.035 or len(trial) > len(best) and rank > score:
            best, errors, score = trial, missed, rank
        if (
            view == "auto"
            and len(trial) >= len(ticks) * 0.46
            and quality(trial, len(trial)) > -1.88
        ):
            for hint in directions(trial):
                candidate, rejected = attempt(net, "uniform", hint)
                rank = quality(candidate, len(ticks))
                if rank > score + 0.05:
                    best, errors, score = candidate, rejected, rank
    if best:
        first = next(iter(best.values()))
        tracker = first["detector"]
        redo = recover_turn(nets[tracker], paths, ticks, best, box, first["hint"], fps, ratio)
        if tracker == "r6" and not redo:
            from stride_reader import resample

            best = resample(nets, paths, ticks, best, box, first["hint"], ratio)
        if tracker == "uniform" and not redo:
            best, errors = consensus(
                nets[tracker], paths, ticks, best, errors, box, first["hint"], ratio, fps
            )
        for f, d in redo.items():
            d["detector"] = tracker
            d["hint"] = first["hint"]
            best[f] = d
            errors.pop(f, None)
    return best, errors


# Every perturbation maps back to the same, unrotated frame. No neighbouring
# pose is substituted for an occluded wrist. Small changes in framing should
# preserve the actor even when a hat or sleeve dominates the first reading.
VARIANTS = (
    (0, 0, 1, 0),
    (0, 0, 1, 12),
    (0, 0, 1, -12),
    (0, 0, 1, 22),
    (0, 0, 1, -22),
    (-0.05, 0.02, 0.93, 0),
    (-0.05, 0.02, 0.93, 35),
    (-0.05, 0.02, 0.93, -35),
    (-0.04, 0.03, 1.10, 12),
    (-0.04, 0.03, 1.10, -12),
    (0.02, 0.03, 0.98, 22),
    (0.02, 0.03, 0.98, -22),
)


def aggregate(net, image, box, view):
    roi = np.array(crop(image, box))
    guesses = multiple(net, *variations(image, roi, view, VARIANTS))
    valid = []
    for result in guesses:
        bearing = result[-1]
        valid.append(
            bearing[3] > 1.35
            and np.linalg.norm(bearing[:3]) > 0.52
            and (view == "auto" or distance(angles(bearing[:3])[0], VIEW[view]) <= 60)
        )
    if not any(valid):
        return None
    return guesses, valid


def consensus(net, paths, ticks, best, errors, box, view, aspect, fps):
    from pose_sequence import choose

    data = {}
    for f in ticks:
        image = cv2.imread(str(paths[f]))
        value = aggregate(net, image, box, view)
        if value is not None:
            data[f] = value
    if not data or len(data) < 0.8 * len(best):
        return best, errors
    frames = sorted(data)
    valid = np.array([data[f][1] for f in frames])
    arrays = [np.array([[row[i] for row in data[f][0]] for f in frames]) for i in (0, 2, 3)]
    picks = choose(frames, (*arrays, valid), aspect, fps)
    raw = {f: data[f][0][i] for f, i in zip(frames, picks)}
    yaw, pitch = angles(np.median([v[-1][:3] for v in raw.values()], axis=0))
    if view != "auto" and distance(yaw, VIEW[view]) > 60:
        return best, errors
    rows = {}
    rejected = {}
    for f in ticks:
        if f not in raw:
            rejected[f] = errors.get(f, "inconsistent figure across crops")
            continue
        image = cv2.imread(str(paths[f]))
        value = raw[f]
        d, reason = reading(net, image, box, view, box, fixed=(yaw, pitch), evidence=value)
        if d is None:
            rejected[f] = reason
            continue
        d.update(detector="uniform", hint=view, views=len(VARIANTS))
        rows[f] = d
    for f, idx in zip(frames, picks):
        if f in rows:
            rows[f]["roll"] = VARIANTS[idx][-1]
    if len(rows) < len(best):
        return best, errors
    return rows, rejected
