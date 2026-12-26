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


def predict(net, image, box, view, scale=1.0, roll=0.0):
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
    net.setInput(data)
    maps, bearing = net.forward(["drawings", "view"])
    logits, depth = np.split(maps[0], 2, axis=0)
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
    return uv, z, np.sqrt(np.maximum(0, variance)) * span / height, top, bearing[0]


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


def reading(net, image, box, view, region, roll=0.0, fixed=None):
    h, w = image.shape[:2]
    aspect = w / h
    uv, z, sd, peak, pose = predict(net, image, region, view, roll=roll)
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
    visible = {
        j
        for j, q in enumerate(uv)
        if inside(q, [0, 0, 1, 1]) and sd[j] < spine * 0.62 and peak[j] > 0.046
    }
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
    return dict(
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
