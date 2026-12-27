"""Locate candidates in the actual shot before a more expensive joint read."""

import cv2
import numpy as np


class People:
    def __init__(self, file):
        import onnxruntime as ort

        params = ort.SessionOptions()
        params.intra_op_num_threads = 3
        params.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(file), params, providers=["CPUExecutionProvider"])
        self.key = self.model.get_inputs()[0].name
        points = []
        for cell in [8, 16, 32]:
            y, x = np.indices((640 // cell, 640 // cell))
            points.append(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, cell)]))
        self.layout = np.vstack(points).astype(np.float32)

    def output(self, image):
        h, w = image.shape[:2]
        zoom = 640 / max(h, w)
        rows, cols = round(zoom * h), round(zoom * w)
        canvas = np.full((640, 640, 3), 114, np.float32)
        canvas[:rows, :cols] = cv2.resize(image, (cols, rows))[:, :, ::-1]
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
        raw = self.model.run(None, {self.key: blob})[0][0]
        if raw.shape != (8400, 85) or not np.isfinite(raw).all():
            raise ValueError("Expected finite COCO person proposals")
        return raw, zoom, w, h

    def __call__(self, image):
        return self.rectangles(*self.output(image), 0)

    def rectangles(self, raw, zoom, w, h, category):
        prob = raw[:, 4] * raw[:, 5 + category]
        keep = prob >= 0.11
        cells = self.layout[keep]
        centers = (raw[keep, :2] + cells[:, :2]) * cells[:, 2:] / zoom
        size = np.exp(np.clip(raw[keep, 2:4], -6, 6)) * cells[:, 2:] / zoom
        boxes = np.column_stack([centers - size * 0.5, size])
        scores = prob[keep]
        if not len(scores):
            return []
        selected = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.1, 0.56)
        out = []
        for index in np.asarray(selected).ravel()[:40]:
            x, y, w1, h1 = boxes[index]
            rect = np.clip(np.array([x / w, y / h, (x + w1) / w, (y + h1) / h]), 0, 1)
            if rect[3] - rect[1] < (0.10 if category == 0 else 0.015) or rect[2] - rect[0] < (
                0.02 if category == 0 else 0.009
            ):
                continue
            out.append((rect, float(scores[index])))
        return out


def signal(image, rect):
    """Coarse colour distribution. Nothing persists beyond the current shot."""
    p, q, u, v = rect
    h, w = image.shape[:2]
    x, r = np.rint(np.array([p * 0.78 + u * 0.22, u * 0.78 + p * 0.22]) * w).astype(int)
    y, s = np.rint(np.array([q * 0.80 + v * 0.20, q * 0.39 + v * 0.61]) * h).astype(int)
    if x >= r or y >= s:
        return np.zeros(80)
    cells = cv2.resize(image[y:s, x:r], (12, 18), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cells, cv2.COLOR_BGR2HSV)
    code = (hsv[:, :, 0].astype(int) // 18) * 8 + (hsv[:, :, 1] // 128) * 4 + hsv[:, :, 2] // 64
    return np.sqrt(np.bincount(code.ravel(), minlength=80) / code.size)


def candidates(image, detections, box):
    aspect = image.shape[1] / image.shape[0]
    scale = np.array([aspect, 1.0])
    out = []
    for rect, q in detections:
        lo, hi = np.array(rect).reshape(2, 2)
        middle = (lo + hi) * 0.5
        size = (hi - lo) * scale
        if size[1] < 0.16 or size[0] < 0.027 or not (size[0] <= 1.9 * size[1]):
            continue
        inside = np.maximum(0, np.minimum(hi, box[2:]) - np.maximum(lo, box[:2]))
        if np.prod(inside) < 0.39 * np.prod(hi - lo):
            continue
        out.append((middle * scale, size, q, signal(image, rect)))
    return out


def route(detections, rows, order, aspect, box):
    """Search the whole shot, including missed detections, with colour, scale and velocity."""
    if len(order) < 4 or len(order) > 5000:
        return
    known = [f for f in order if f in rows]
    scale = np.array([aspect, 1.0])
    pivot = (np.asarray(box[:2]) + box[2:]) * scale * 0.5
    step = np.asarray(box[2:]) - box[:2]
    chain = []
    for i, f in enumerate(order):
        states = []
        for p, size, prob, color in detections[f]:
            h = size[1]
            radius = np.linalg.norm((p - pivot) / (step * scale))
            gain = 0.4 + 0.5 * prob + 0.83 * min(h, 0.94) - 0.24 * min(radius, 1)
            vote = 0
            if f in rows:
                uv, _ = rows[f]
                target = (uv["hip"] * 0.58 + uv["neck"] * 0.42) * scale
                unit = np.linalg.norm((uv["hip"] - uv["neck"]) * scale)
                delta = np.abs(p - target)
                # A raised arm can shift the box centre considerably.
                vote = (
                    np.linalg.norm(delta / np.maximum(size * 0.5, h * 0.19)) < 0.78
                    and 0.12 * h < unit < 0.65 * h
                )
                gain += 2.8 if vote else -1.25
            best = 0.0
            parent = None
            velocity = np.zeros(2)
            for gap in range(1, min(i, 5) + 1):
                for old in chain[i - gap]:
                    before, origin, extent, texture, motion, _, _ = old
                    ratio = np.abs(np.log(h / extent[1]))
                    width = max(h, extent[1])
                    vel = (p - origin) / gap
                    speed = np.linalg.norm(vel) / width
                    if speed > 0.39 or ratio > 0.64:
                        continue
                    turn = np.linalg.norm(vel - motion) / width
                    changed = max(0.0, 1.0 - np.dot(texture, color))
                    cost = (
                        0.52 * (gap - 1)
                        + 0.85 * ratio
                        + 0.92 * speed
                        + 1.44 * turn
                        + 1.16 * changed
                    )
                    if before - cost > best:
                        best, parent = before - cost, old
                        velocity = vel * 0.78 + motion * 0.22
            states.append((best + gain, p, size, color, velocity, parent, (f, vote)))
        chain.append(states)
    state = max((a for ls in chain for a in ls), key=lambda a: a[0], default=None)
    path = {}
    votes = 0
    while state is not None:
        _, p, size, _, _, state, (f, vote) = state
        path[f] = np.r_[p, size]
        votes += int(vote)
    ff = sorted(path)
    if len(ff) < max(0.68 * len(order), 4) or votes < len(known) * 0.56:
        return
    # With almost no reliable torso evidence, the highest-scoring player
    # could be a bystander. Require isolation or clear foreground dominance.
    if len(known) < 2:
        disputed = 0
        for f in ff:
            p = path[f]
            if any(
                q > 0.43 and dim[1] > 0.70 * p[3] and np.linalg.norm(at - p[:2]) > 0.32 * p[3]
                for at, dim, q, _ in detections[f]
            ):
                disputed += 1
        if disputed > 0.23 * len(ff):
            return
    if ff[0] - order[0] > 4 or order[-1] - ff[-1] > 4:
        return
    coeff = np.stack([np.interp(order, ff, line) for line in np.stack([path[f] for f in ff]).T], 1)
    result = {}
    for i, (f, row) in enumerate(zip(order, coeff)):
        centre = row[:2]
        w, h = row[2:]
        nearby = coeff[max(0, i - 3) : i + 4]
        avg = np.median(nearby[:, 3])
        # Keep a stable amount of context even when a knee or hand leaves the frame.
        h = max(h, avg * 0.93)
        width = max(0.76 * h, min(1.30 * h, w * 1.12))
        radius = np.array([width, h * 1.08]) * 0.5
        result[f] = np.r_[(centre - radius) / scale, (centre + radius) / scale].tolist()
    return result


def locate(paths, order, box, rows, detector):
    detections = {}
    for f in order:
        image = cv2.imread(str(paths[f]))
        if image is None:
            return
        aspect = image.shape[1] / image.shape[0]
        detections[f] = candidates(image, detector(image), box)
    return route(detections, rows, order, aspect, box)


def follow(net, paths, order, box, rows, predict, detector):
    """Only the pose reader can supply a joint. Reject a path inconsistent with its seeds."""
    if len(order) < 6 or np.any(np.diff(order) != 1):
        return
    known = [f for f in order if f in rows]
    if len(known) >= 0.87 * len(order):
        return
    windows = locate(paths, order, box, rows, detector)
    if windows is None:
        return
    weak = {}
    found = {}
    votes = []
    for f, uv, aspect in predict(net, paths, order, windows, weak):
        if not {"hip", "neck"} <= uv.keys():
            continue
        scale = np.array([aspect, 1.0])
        neck, hip = uv["neck"], uv["hip"]
        if not np.all((hip >= box[:2]) & (hip <= box[2:])):
            continue
        a, b = np.asarray(windows[f]).reshape(2, 2) * scale
        p = (0.55 * hip + 0.45 * neck) * scale
        h = np.linalg.norm((neck - hip) * scale)
        if not max(0.055, 0.135 * (b[1] - a[1])) <= h <= 0.68 * (b[1] - a[1]):
            continue
        if np.linalg.norm(((a + b) * 0.5 - p) / (b - a)) > 0.37:
            continue
        found[f] = uv, aspect
        if f in rows:
            old = rows[f][0]
            votes.append(np.linalg.norm((old["hip"] - hip) * scale) / h)
    if len(found) < max(0.78 * len(order), len(known) + 0.10 * len(order)):
        return
    if known and (
        len(votes) < 0.70 * len(known)
        or np.median(votes) > 0.45
        or np.mean(np.array(votes) < 0.67) < 0.68
    ):
        return
    for (i, (left, a)), (j, (right, _)) in zip(found.items(), list(found.items())[1:]):

        def torso(p):
            return 0.64 * p["hip"] + 0.36 * p["neck"]

        height = np.linalg.norm((left["neck"] - left["hip"]) * [a, 1])
        diff = np.linalg.norm((torso(right) - torso(left)) * [a, 1])
        if diff > max(0.08, height) * min(2.0, 1.18 * (j - i)):
            return
    return windows, found, weak
