"""Advisory screen-space motion between two human-confirmed points in one shot."""

from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np

from space import project


def follow(frames, seed):
    """Track a local patch in one direction. Reject weak or lost features."""
    size = np.array(frames[0].shape[::-1])
    win = max(15, min(61, int(size[1] * 0.054) * 2 + 1))
    x = np.asarray([np.asarray(seed) * size], dtype=np.float32)
    points = [x[0]]
    for left, right in zip(frames, frames[1:]):
        if left.shape != right.shape:
            return
        x, found, residual = cv2.calcOpticalFlowPyrLK(
            left,
            right,
            x,
            None,
            winSize=(win, win),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.012),
            minEigThreshold=0.0002,
        )
        if (
            not found[0, 0]
            or residual[0, 0] > 28
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x >= size).any()
        ):
            return
        points.append(x[0])
    return np.array(points) / size


def trace(t, source):
    """Never cross a cut or accept one-way flow. Estimates never replace authored points."""
    if not source or t.data["source"].get("use", "match") != "match":
        return
    root, study = source
    points = defaultdict(dict)
    for beat in t.beats:
        if "panel" in beat:
            continue
        for ref, uv in beat.get("points", {}).items():
            points[ref][beat["frame"]] = (uv, beat.get("tolerance", 0.06))
    if not any(len(v) > 1 for v in points.values()):
        return
    boundaries = t.cuts | set(study.get("cuts", []))

    @lru_cache(maxsize=12)
    def image(f):
        raw = cv2.imread(str(root / "ref" / f"{f:04d}.jpg"), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Cannot read reference image {f}")
        scale = min(1, 864 / max(raw.shape))
        return (
            cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else raw
        )

    result = {"samples": [], "skipped": [], "peaks": []}
    for ref, marks in points.items():
        ticks = sorted(marks)
        for a, b in zip(ticks, ticks[1:]):
            if b - a < 2:
                continue

            def skip(reason):
                result["skipped"].append({"part": ref, "from": a, "to": b, "reason": reason})

            if any(a < cut <= b for cut in boundaries):
                skip("cut")
                continue
            if b - a > min(72, t.fps * 2):
                skip("add a closer observation")
                continue
            frames = [image(f) for f in range(a, b + 1)]
            ahead = follow(frames, marks[a][0])
            back = follow(frames[::-1], marks[b][0])
            if ahead is None or back is None:
                skip("lost detail")
                continue
            back = back[::-1]
            drift = np.linalg.norm((ahead - back) * (t.aspect, 1), axis=1)
            if drift.max() > 0.035:
                skip("directions disagree")
                continue
            limit = max(min(marks[a][1], marks[b][1]), float(drift.max()) * 1.5, 0.012)
            segment = []
            for f in range(a + 1, b):
                i = f - a
                u = i / (b - a)
                uv = ahead[i] * (1 - u) + back[i] * u
                actual = project(*t.camera[f - 1], t.aspect, t.pose(ref, f - 1))
                if actual[2] <= 0.1:
                    continue
                distance = float(np.linalg.norm((uv - actual[:2]) * (t.aspect, 1)))
                segment.append(
                    dict(
                        frame=f,
                        part=ref,
                        target=uv.round(6).tolist(),
                        actual=actual[:2].round(6).tolist(),
                        errorInFrameHeights=round(distance, 6),
                        limit=round(limit, 6),
                        disagreement=round(float(drift[i]), 6),
                    )
                )
            if segment:
                result["samples"].extend(segment)
                result["peaks"].append(max(segment, key=lambda x: x["errorInFrameHeights"]))
    result["peaks"].sort(key=lambda x: x["errorInFrameHeights"], reverse=True)
    return result
