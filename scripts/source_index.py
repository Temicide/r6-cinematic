"""On-device evidence for the director. No model download, face identity or cross-cut tracking."""

import math
from pathlib import Path
import cv2
import numpy as np
from source_follow import picture, region, overlap

# Class order from the COCO head in https://github.com/Megvii-BaseDetection/YOLOX
CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    24: "backpack",
    25: "umbrella",
    26: "bag",
    28: "suitcase",
    29: "disc",
    32: "ball",
    34: "bat",
    36: "skateboard",
    37: "surfboard",
    38: "racket",
    39: "bottle",
    41: "cup",
    56: "chair",
    67: "phone",
    73: "book",
}


def item(kind, box, support, score=None):
    return dict(
        kind=kind,
        box=np.round(np.asarray(box, dtype=float), 6).tolist(),
        basis=support,
        score=None if score is None else round(float(score), 4),
    )


def cascade(name):
    root = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if not root:
        return None
    path = Path(root) / name
    if not path.is_file():
        return None
    tool = cv2.CascadeClassifier(str(path))
    return None if tool.empty() else tool


class Readers:
    def __init__(self, enabled):
        self.notes = []
        self.people = self.face = self.eye = None
        if enabled:
            from install_rtmw import PEOPLE, available

            weight = available(PEOPLE)
            if weight:
                from person_path import People

                try:
                    self.people = People(weight)
                except (ValueError, RuntimeError, OSError, ImportError):
                    self.notes.append("Local person proposals unavailable.")
            self.face = cascade("haarcascade_frontalface_default.xml")
            self.eye = cascade("haarcascade_eye.xml")
        if not self.people:
            self.notes.append(
                "Use the pictures for actors and props. No local person locator in this pass."
            )
        if not self.face:
            self.notes.append("Read close-ups and expressions visually.")

    def __call__(self, image):
        boxes = []
        if self.people:
            raw, zoom, w, h = self.people.output(image)
            for category, kind in CLASSES.items():
                # Small holes in detections are allowed. A weak proposal does not
                # become a role or supply a missing torso.
                for rect, score in self.people.rectangles(raw, zoom, w, h, category):
                    if score < (0.37 if not category else 0.34):
                        continue
                    boxes.append(item(kind, rect, "local object detector", score))
        h, w = image.shape[:2]
        size = np.array([w, h, w, h])
        if self.face:
            grey = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            side = max(26, round(min(w, h) * 0.16))
            for x, y, a, b in self.face.detectMultiScale(grey, 1.13, 6, minSize=(side, side)):
                boxes.append(item("face", [x, y, x + a, y + b] / size, "local face rectangle"))
            if self.eye and not boxes:
                side = max(32, round(min(w, h) * 0.27))
                for x, y, a, b in self.eye.detectMultiScale(grey, 1.13, 8, minSize=(side, side)):
                    boxes.append(item("eye", [x, y, x + a, y + b] / size, "possible close detail"))
        return sorted(boxes, key=lambda a: -(a["score"] or 0.7))[:18]


def layout(image):
    """Detect a framed insert conservatively. A static border could also be scenery or UI."""
    h, w = image.shape[:2]
    mono = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(mono, 58, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        x, y, a, b = cv2.boundingRect(c)
        if (
            a < 0.2 * w
            or b < 0.18 * h
            or a * b > 0.64 * w * h
            or min(x, y, w - x - a, h - y - b) < 3
        ):
            continue
        if abs(cv2.contourArea(c)) < a * b * 0.92:
            continue
        approx = cv2.approxPolyDP(c, 0.013 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        if np.std(mono[y + 2 : y + b - 2, x + 2 : x + a - 2]) < 8:
            continue
        rect = np.array([x / w, y / h, (x + a) / w, (y + b) / h])
        if not any(overlap(rect, q) > 0.9 for q in candidates):
            candidates.append(rect)
    return [item("inset", q, "closed picture border") for q in candidates[:4]]


def foreground(image):
    """Separate contrasting regions on a plain stage. Never label these regions as people."""
    h, w = image.shape[:2]
    if min(h, w) < 48:
        return []
    frame = cv2.GaussianBlur(image, (5, 5), 0)
    rim = np.concatenate(
        [
            frame[:3].reshape(-1, 3),
            frame[-3:].reshape(-1, 3),
            frame[:, :3].reshape(-1, 3),
            frame[:, -3:].reshape(-1, 3),
        ]
    )
    ground = np.median(rim, axis=0)
    if np.mean(np.abs(rim - ground).max(1) < 28) < 0.53:
        return []
    mask = (np.abs(frame - ground).max(2) > 49).astype(np.uint8)
    r = max(1, round(min(h, w) * 0.007))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, brush), cv2.MORPH_CLOSE, brush)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for x, y, a, b, area in sorted(stats[1:], key=lambda z: -z[4]):
        if area / h / w < 0.036 or area / a / b < 0.24 or b / h < 0.30 or a / w < 0.068:
            continue
        if a > 0.98 * w and b > 0.98 * h:
            continue
        rect = [x / w, y / h, (x + a) / w, (y + b) / h]
        found.append(item("foreground", rect, "contrasting region"))
    return found[:6]


def round_detail(image):
    """Flag large isolated disks for visual inspection. Do not infer a ball name or ownership."""
    h, w = image.shape[:2]
    edges = cv2.Canny(cv2.GaussianBlur(image, (5, 5), 0), 42, 126)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        x, y, a, b = cv2.boundingRect(c)
        if min(a, b) < 0.31 * min(w, h) or max(a / b, b / a) > 1.18:
            continue
        if min(x, y, w - x - a, h - y - b) < 1:
            continue
        area = cv2.contourArea(c)
        if (
            0.67 < area / (a * b) < 0.86
            and 4 * np.pi * area / max(1, cv2.arcLength(c, True)) ** 2 > 0.68
        ):
            return item(
                "round detail", [x / w, y / h, (x + a) / w, (y + b) / h], "closed round contour"
            )


def camera(previous, now, exclude=()):
    """Robust image motion with coverage checks. A planar warp cannot identify a 3D camera."""
    h, w = previous.shape
    mask = np.full((h, w), 255, np.uint8)
    for rect in exclude:
        region(mask, rect)[:] = 0
    p = cv2.goodFeaturesToTrack(
        previous, 155, 0.009, max(3, min(h, w) // 35), mask=mask, blockSize=5
    )
    if p is None or len(p) < 10:
        return None
    cfg = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.02),
    )
    q, a, err = cv2.calcOpticalFlowPyrLK(previous, now, p, None, **cfg)
    back, b, _ = cv2.calcOpticalFlowPyrLK(now, previous, q, None, **cfg)
    valid = (
        (a * b).ravel().astype(bool)
        & (err.ravel() < 27)
        & (np.linalg.norm(p - back, axis=2).ravel() < 1.5)
    )
    p, q = p[valid, 0], q[valid, 0]
    if len(p) < 9:
        return None
    mat, inlier = cv2.estimateAffinePartial2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=1.75, maxIters=240
    )
    if mat is None or not np.isfinite(mat).all():
        return None
    good = inlier.ravel().astype(bool)
    inliers = int(good.sum())
    if inliers < 9 or good.mean() < 0.55:
        return None
    norm = p[good] / np.array([w, h])
    cells = set(map(tuple, np.floor(norm * [4, 3]).astype(int)))
    outside = np.max(np.abs(norm - 0.5), axis=1) > 0.32
    if len(cells) < 5 or outside.sum() < 4 or np.min(np.ptp(norm, axis=0)) < 0.35:
        return None
    s = float(np.linalg.norm(mat[:, 0]))
    angle = math.degrees(math.atan2(mat[1, 0], mat[0, 0]))
    centre = np.array([w / 2, h / 2])
    shift = (mat[:, :2] @ centre + mat[:, 2] - centre) / (2 * centre)
    if not 0.76 < s < 1.31 or abs(angle) > 23 or np.max(abs(shift)) > 0.39:
        return None
    return dict(
        shift=shift.round(6).tolist(),
        scale=round(s, 6),
        roll=round(angle, 4),
        inliers=inliers,
        cells=len(cells),
        fit=round(float(good.mean()), 4),
        affine=mat.round(7).tolist(),
        pixels=[w, h],
    )


def change(prev, now, bg):
    raw = cv2.absdiff(now, prev)
    active = raw
    if bg:
        h, w = prev.shape
        m = np.array(bg["affine"])
        aligned = cv2.warpAffine(prev, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        inside = cv2.warpAffine(np.ones_like(prev), m, (w, h), flags=cv2.INTER_NEAREST) > 0
        left = cv2.absdiff(now, aligned)[inside]
        if left.size and float(left.mean()) <= float(raw.mean()):
            active = left
    return dict(
        change=round(float(raw.mean()), 4),
        moving=round(float(np.mean(raw > 12)), 5),
        residual=round(float(active.mean()), 4),
        repeat=bool(raw.mean() <= 1.05 and np.mean(raw > 10) < 0.0018),
    )


def scan(paths, cuts, readers, every, tracked):
    last = grey = None
    result = {}
    for f, p in paths.items():
        image = picture(p)
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if last is not None and last.shape != grey.shape:
            raise ValueError("Clip dimensions changed during the analysis")
        update = f in cuts or f + 1 in cuts or f == len(paths) or (f - 1) % every == 0
        boxes = []
        if update:
            boxes = readers(image)
            boxes.extend(layout(image))
            boxes.extend(foreground(image))
            disk = round_detail(image)
            if disk and not any(
                v["kind"] == "ball" and overlap(v["box"], disk["box"]) > 0.6 for v in boxes
            ):
                boxes.append(disk)
        height, width = grey.shape
        info = dict(
            frame=f,
            pixels=[width, height],
            read=bool(update),
            proposals=boxes,
            tracks=tracked.get(f, {}),
            background=None,
        )
        if last is not None and f not in cuts:
            exclude = [v["box"] for v in result[f - 1]["tracks"].values()]
            exclude.extend(
                v["box"] for v in result[f - 1]["proposals"] if v["kind"] in ("person", "face")
            )
            flow = camera(last, grey, exclude)
            info["background"] = flow
            info.update(change(last, grey, flow))
        result[f] = info
        last = grey
    return result


def trajectories(rows, cuts, fps):
    """Box kinematics in image heights. Missing background is different from a locked camera."""

    def coords(value):
        return np.round(value, 7).tolist()

    cuts = set(cuts)
    for f, info in rows.items():
        px = np.asarray(info["pixels"])
        step = np.asarray(px) / px[1]
        info["seconds"] = round((f - 1) / fps, 8)
        prev = {} if f in cuts else rows[f - 1]["tracks"]
        bg = info["background"]
        for who, v in info["tracks"].items():
            xy, uv = np.reshape(v["box"], (2, 2))
            c = (xy + uv) * 0.5
            v.update(centre=coords(c), extent=coords(uv - xy))
            a = prev.get(who)
            if not a or a.get("crowded") or v.get("crowded") or a["kind"] != v["kind"]:
                continue
            start = np.asarray(a["centre"])
            vel = fps * (c - start) * step
            v["velocity"] = coords(vel)
            if "velocity" in a:
                v["acceleration"] = coords(fps * (vel - a["velocity"]))
            if bg:
                m = np.asarray(bg["affine"])
                uncarried = (c * px - m @ np.r_[start * px, 1.0]) / px[1]
                v["residual_velocity"] = coords(fps * uncarried)
                if "residual_velocity" in a:
                    v["residual_acceleration"] = coords(
                        fps * (fps * uncarried - m[:, :2] @ a["residual_velocity"])
                    )


def background_runs(items):
    """Compose consecutive measured transforms. Leave holes where parallax or lack of detail wins."""
    result = []
    current = None
    for row in items:
        bg = row["background"]
        if not bg:
            current = None
            continue
        f = row["frame"]
        if current is not None and (
            row["frame"] - current["first"] >= 2000 or not 0.05 < current["scale"] < 20
        ):
            current = None
        if current is None:
            current = {"first": f - 1, "last": f}
            result.append(current)
            transform = np.eye(3)
        px = np.asarray(bg["pixels"])
        transform = np.vstack((bg["affine"], [0, 0, 1])) @ transform
        centre = px * 0.5
        offset = (transform[:2] @ np.r_[centre, 1] - centre) / px
        current.update(
            last=f,
            shift=offset.round(6).tolist(),
            scale=round(float(np.linalg.norm(transform[:2, 0])), 6),
            roll=round(math.degrees(math.atan2(transform[1, 0], transform[0, 0])), 4),
        )
    return result


def insert_edges(change, palette, cuts, fps):
    """Check the weaker edge of a short insert against both adjacent motion rates."""
    if not cuts:
        return []
    count = len(change)
    # Only the original, stronger boundaries can support a second edge.
    # Do not propagate a chain of guesses along a pan or a series of accents.
    starts = np.asarray(sorted(cuts))
    more = []
    for i in range(4, count - 3):
        if change[i] < 14 or palette[i] < 0.18:
            continue
        f = i + 1
        k = int(np.searchsorted(starts, f))
        neighbours = starts[max(0, k - 1) : k + 1]
        if not 3 <= min(abs(f - neighbours)) <= max(4, round(0.75 * fps)):
            continue
        # Exclude the transition itself. The entering and exiting shots
        # can have substantially different speeds on the same background.
        before, after = change[i - 3 : i], change[i + 1 : i + 4]
        if change[i] < 1.85 * max(max(before), max(after)):
            continue
        slope = (sum(before) + sum(after)) / 6
        hue = (sum(palette[i - 3 : i]) + sum(palette[i + 1 : i + 4])) / 6
        if change[i] < 2.8 * (0.75 + slope) or palette[i] < 2.1 * (0.02 + hue):
            continue
        if palette[i] <= max(max(palette[i - 2 : i]), max(palette[i + 1 : i + 3])):
            continue
        more.append(f)
    return more
