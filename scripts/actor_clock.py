"""Detect a held drawing independently of another moving actor or object."""

from collections import deque
import cv2
import numpy as np
from landmarks import CHAINS


def masks(points, h, w):
    uv = {k: np.asarray(v) * [w, h] for k, v in points.items()}
    if not {"hip", "neck"} <= uv.keys():
        return None
    height = np.linalg.norm(uv["hip"] - uv["neck"])
    if height < max(24, 0.1 * h):
        return None
    body = np.zeros((h, w), np.uint8)
    joints = np.zeros_like(body)
    radius = max(3, round(0.118 * height))
    # Include the extremities even when they lead the rest of the figure.
    # Movement near a hand matters more than the mean over a large still torso.
    for k, v in uv.items():
        if (
            k in ("neck", "hip", "head")
            or k.endswith(("_wrist", "_knee", "_ankle", "_elbow"))
            or k == "nose"
            and "head" not in uv
        ):
            cv2.circle(joints, tuple(np.rint(v).astype(int)), radius, 255, -1)
    for names in (("hip", "neck"), *CHAINS.values()):
        points = [np.rint(uv[k]).astype(int) for k in names if k in uv]
        for start, stop in zip(points, points[1:]):
            if np.linalg.norm(start - stop) > 1.9 * height:
                continue
            width = max(5, round((0.68 if "neck" in names else 0.22) * height))
            cv2.line(body, start, stop, 255, width)
    return body != 0, joints != 0


def caption(a, b, delta):
    """Ignore a newly overlaid row of stroked glyphs only on a still picture."""
    h, w = delta.shape
    if h < 96 or w < 116:
        return delta
    floor = int(0.87 * h)
    if delta[:floor].max() > 14 or delta[:floor].mean() > 0.42:
        return delta
    ink = delta > 20
    y, x = np.where(ink)
    if len(y) < 64 or np.ptp(x) < 0.31 * w or np.ptp(y) > 0.075 * h:
        return delta
    # A moving hand close to the picture edge is not a subtitle. Demand
    # both polarities, many separate bright strokes and wide distribution.
    for image in (a, b):
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if np.mean(g[ink] < 80) < 0.075 or np.mean(g[ink] > 188) < 0.10:
            continue
        light = ((g > 186) & ink).astype(np.uint8)
        count, _, shape, _ = cv2.connectedComponentsWithStats(light, 8)
        if count < 10:
            continue
        small = shape[1:][(shape[1:, 4] >= 2) & (shape[1:, 2] < w * 0.10)]
        if len(small) < 9 or len(set((small[:, 0] * 16 // w).tolist())) < 5:
            continue
        size = min(4, max(2, round(0.02 * h)))
        neighborhood = np.ones((2 * size + 1,) * 2, np.uint8)
        glyph = (cv2.dilate((g > 186).astype(np.uint8), neighborhood) != 0) & (
            cv2.dilate((g < 83).astype(np.uint8), neighborhood) != 0
        )
        if not glyph[ink].all():
            continue
        clean = delta.copy()
        clean[floor:][glyph[floor:]] = 0
        return clean
    return delta


def still(a, b, left, right, *, inside=False):
    if a.shape != b.shape:
        return False
    ref, now = left.get("uv", {}), right.get("uv", {})
    common = ref.keys() & now.keys()
    if len(common) < 6 or not {"hip", "neck"} <= common:
        return False
    h, w = a.shape[:2]
    # Decline a poorly observed subject or an obvious change in pose.
    extent = np.array([w / h, 1.0])
    if np.linalg.norm((np.array(ref["neck"]) - now["neck"]) * extent) > 0.045:
        return False
    for k in common:
        if (
            k.endswith(("_wrist", "_ankle"))
            and np.linalg.norm((np.array(ref[k]) - now[k]) * extent) > 0.06
        ):
            return False
    delta = cv2.absdiff(a, b).max(2)
    if delta.mean() > 10:
        return False
    delta = caption(a, b, delta)
    soft = cv2.blur(delta, (4, 4))
    for uv in (ref, now):
        parts = masks(uv, h, w)
        if parts is None:
            return False
        body, joints = parts
        if not joints.any() or not body.any():
            return False
        # Allow a moving background to graze a silhouette, never a visible
        # change centred on a wrist, foot, elbow or head.
        if soft[joints].max() > 9 or delta[joints].mean() > 0.72:
            return False
        if inside:
            body = cv2.erode(body.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
            if not body.any():
                return False
        diff = delta[body]
        if diff.mean() > 0.62 or np.mean(diff > 14) > 0.0015 or soft[body].max() > 33:
            return False
        if a[body].std() < 10:
            return False
    return True


def spans(ticks):
    groups = []
    for f in sorted(ticks):
        if not groups or groups[-1][1] != f - 1:
            groups.append((f - 1, f))
        else:
            groups[-1] = (groups[-1][0], f)
    return groups


def extend(paths, rows, edges, runs, pans, thumbnail):
    """Only extend a local pattern with clear releases. Keep the global clock intact."""
    confirmed = {f for a, b in runs for f in range(a + 1, b + 1)}
    protected = {f for a, b in runs if a in pans for f in range(a, b + 1)}
    added = set()
    previous = None
    segments = []
    active = []
    for f in sorted(rows):
        d = rows[f]
        if d.get("method") not in ("2d", "3d") or d.get("corrected") or not d.get("uv"):
            previous = None
            continue
        img = thumbnail(paths[f])
        if (
            previous is None
            or f - 1 not in rows
            or f in edges
            or f in protected
            or f - 1 in protected
        ):
            active = []
            segments.append(active)
        else:
            if f in confirmed or still(previous, img, rows[f - 1], d):
                active.append(f)
        previous = img
    for segment in segments:
        # A long static background is insufficient. Require a repeat pattern
        # on separate drawings and avoid extrapolation into new footage.
        groups = spans(segment)
        recent = deque()
        for start, end in groups:
            if end - start > 5:
                # Bridge a codec boundary between two established holds.
                # A real release or a moving camera must stay separate.
                cells = set(range(start + 1, end + 1))
                missing = cells - confirmed
                if (
                    end - start <= 24
                    and len(missing) == 1
                    and start + 1 in confirmed
                    and end in confirmed
                ):
                    origin = thumbnail(paths[start])
                    if all(
                        still(origin, thumbnail(paths[j]), rows[start], rows[j], inside=True)
                        for j in range(start + 1, end + 1)
                    ):
                        added.update(missing)
                continue
            recent.append((start, end))
            while recent and end - recent[0][0] > 22:
                recent.popleft()
            if len(recent) < 3:
                continue
            for a, b in recent:
                cells = set(range(a + 1, b + 1))
                if cells <= confirmed | added:
                    continue
                # Avoid accumulating several tiny movements into a false hold.
                origin = thumbnail(paths[a])
                if all(
                    still(origin, thumbnail(paths[j]), rows[a], rows[j], inside=True)
                    for j in range(a + 1, b + 1)
                ):
                    added.update(cells - confirmed)
    return spans(confirmed | added), sorted(added)
