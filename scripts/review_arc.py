"""Draw the actual evaluated Blender boxes beside the matched frame in the reference."""

import cv2
import numpy as np

from played_arc import HALVES, SIGNS, screen

COLORS = [
    (202, 141, 59),
    (85, 197, 248),
    (77, 103, 226),
    (179, 183, 55),
    (53, 119, 206),
    (137, 157, 47),
]
FACES = [np.flatnonzero(SIGNS[:, j] == v)[[0, 1, 3, 2]] for j in range(3) for v in (-1, 1)]


def blocks(img, q, distance):
    """Draw projected corners from far to near for camera and profile views."""
    faces = [(distance[j, k].mean(), j, h) for j in range(6) for h, k in enumerate(FACES)]
    for _, j, h in sorted(faces, reverse=True):
        poly = q[j, FACES[h]]
        col = tuple(
            (np.array(COLORS[j]) * [0.67, 0.73, 0.85, 0.88, 0.68, 1.0][h]).astype(int).tolist()
        )
        cv2.fillConvexPoly(img, poly, col, cv2.LINE_AA)
        cv2.polylines(img, [poly], True, (55, 48, 41), 1, cv2.LINE_AA)


def picture(b, i, width, height, annotate=True):
    img = np.full((height, width, 3), (34, 30, 26), np.uint8)
    p = b.p[i]
    pts = (SIGNS[None] * HALVES[:, None]) @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3]

    def px(x):
        return np.rint(x * [height, -height] + [width * 0.5, height * 0.5]).astype(np.int32)

    try:
        q, d = screen(pts.reshape(1, -1, 3), b.lens[i : i + 1], b.fov[i : i + 1])
    except ValueError:
        return img
    q = px(q.reshape(6, 8, 2))
    distance = d.reshape(6, 8)
    blocks(img, q, distance)
    if not annotate:
        return img
    for j in np.flatnonzero(b.refs.seen[i]):
        dst = px(b.refs.target[i, j])
        tip = px(b.xy[i, j])
        cv2.line(img, tip, dst, (249, 237, 104), 1, cv2.LINE_AA)
        cv2.circle(img, dst, 3, (247, 249, 245), 1, cv2.LINE_AA)
    return img


def compare(folder, log, a, b, report):
    ids = set()
    for q in report["trials"]:
        ids.update(range(q["frames"][0], q["frames"][1] + 1))
    if not ids:
        ids = {1, (a.count + 1) // 2, a.count}
    chosen = sorted(ids)
    if len(chosen) > 10:
        chosen = [chosen[k] for k in np.linspace(0, len(chosen) - 1, 10, dtype=int)]
    aspect = a.refs.aspect
    h = min(440, max(116, int(348 / aspect)))
    w = max(70, int(h * aspect))
    if w > 1400:
        return []
    lines = []
    for f in chosen:
        path = folder / "ref" / f"{f:04d}.jpg"
        if not path.is_file() or path.is_symlink():
            continue
        src = cv2.imread(str(path))
        if src is None:
            continue
        sh, sw = src.shape[:2]
        scale = min(w / sw, h / sh)
        dw, dh = min(w, max(1, round(sw * scale))), min(h, max(1, round(sh * scale)))
        old = np.zeros((h, w, 3), np.uint8)
        x, y = (w - dw) // 2, (h - dh) // 2
        old[y : y + dh, x : x + dw] = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA)
        line = np.vstack(
            [
                np.full((26, w * 3, 3), (34, 30, 26), np.uint8),
                np.hstack([old, picture(a, f - 1, w, h), picture(b, f - 1, w, h)]),
            ]
        )
        for k, name in enumerate([f"F{f} reference", "Before", "Kept"]):
            cv2.putText(
                line, name, (w * k + 6, 18), 0, min(0.5, w / 280), (238, 235, 227), 1, cv2.LINE_AA
            )
        lines.append(line)
    if not lines:
        return []
    if not cv2.imwrite(str(log / "comparison.jpg"), np.vstack(lines), [1, 93]):
        raise ValueError("Could not save comparison")
    return chosen
