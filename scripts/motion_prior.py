"""Pose sequences to R6 guides. Preserve every observed pixel, correction and contact label."""

from pathlib import Path

import numpy as np

from temporal_local import Temporal, probability
from view_hints import basis

MODEL = Path(__file__).resolve().parents[1] / "assets" / "motion.onnx"
SHA = "1d0971d58ab7295d31fc02af8a2ef0dadd85d87714a88446f4a14136eddbd2b1"
NAMES = "hip neck head right_shoulder right_elbow right_wrist left_shoulder left_elbow left_wrist right_hip right_knee right_ankle left_hip left_knee left_ankle".split()
PARTS = ("right_arm", "left_arm", "right_leg", "left_leg")
TIPS = (5, 8, 11, 14)


def windows(group, aspect, holds):
    """One person, one shot. Explicit visibility and no extrapolation across cuts."""
    ticks = sorted(group)
    n = ticks[-1] - ticks[0] + 1
    if n < 5 or n > len(group) * 1.5:
        return
    scale = np.array([aspect, -1.0])
    pixels = np.zeros((n, 15, 3), np.float32)
    hips = np.zeros((n, 2), np.float32)
    hints = np.zeros((n, 2), np.float32)
    seen = np.zeros(n, bool)
    repeated = np.zeros((n, 1), np.float32)
    for f in ticks:
        d = group[f]
        i = f - ticks[0]
        uv = d["uv"]
        hips[i] = np.asarray(uv["hip"])[:2] * scale
        for j, name in enumerate(NAMES):
            if name in uv and name not in d.get("discounted", {}):
                pixels[i, j, :2] = np.asarray(uv[name])[:2] * scale - hips[i]
                pixels[i, j, 2] = 1.0
        yaw = np.radians(float(d["angle"][0]))
        hints[i] = [np.sin(yaw), np.cos(yaw)]
        seen[i] = True
    first = ticks[0]
    for a, b in holds:
        if b > first and a < first + n:
            repeated[max(0, a + 1 - first) : min(b + 1 - first, n)] = 1.0
    if not np.all(seen):
        for values in (hips, hints):
            for col in values.T:
                col[~seen] = np.interp(np.flatnonzero(~seen), np.flatnonzero(seen), col[seen])
    size = np.linalg.norm(pixels[seen, 1, :2], axis=-1)
    height = float(np.median(size))
    if height < 0.035 or np.percentile(size, 10) < height * 0.48:
        return
    pixels[:, :, :2] = np.clip(pixels[:, :, :2] / height, -5, 5)
    delta = np.diff(hips, axis=0, prepend=hips[:1])
    delta = np.clip(delta / height, -1.0, 1.0)
    x = np.concatenate([pixels.reshape(n, -1), delta, hints, repeated], axis=1)
    frames = np.clip(np.arange(n)[:, None] + np.arange(-16, 17), 0, n - 1)
    window = x[frames].copy()
    window[:, 0, 45:47] = 0
    window[:, 0, 49] = 0
    pad = frames[:, 1:] == frames[:, :-1]
    window[:, 1:, 49][pad] = 1.0
    window[:, 1:, 45:47][pad] = 0.0
    return window, height, pixels


class Motion(Temporal):
    def __init__(self, file=MODEL):
        super().__init__(file, SHA, (33, 50), 87)
        self.records = {}
        self.inferred = 0
        self.frames = 0

    def assist(self, group, aspect, holds):
        if not group or any(d["method"] != "2d" for d in group.values()):
            return group
        data = windows(group, aspect, holds)
        if data is None:
            return group
        x, height, pixels = data
        raw = self.run(x)[:, 16]
        xyz = raw[:, :45].reshape(-1, 15, 3).copy()
        xyz[:, :, :2] += pixels[:, :, :2]
        direction = raw[:, 45:75].reshape(-1, 10, 3)
        direction /= np.maximum(1.0e-6, np.linalg.norm(direction, axis=-1, keepdims=True))
        reliable = probability(raw[:, 83:87])
        error = probability(raw[:, 79:83])
        result = dict(group)
        start = min(group)
        for f, d in group.items():
            if d.get("corrected") or d.get("rigid"):
                continue
            i = f - start
            frame = basis(*d["angle"][:2], d.get("bank", 0.0))
            ankle = probability(raw[i, 75:77])
            # Model outputs are suggestions only. Screen evidence is never
            # replaced. Do not invent visibility, plant times or a ball hit.
            s = {**d, "inferred": dict(d.get("inferred", {}))}
            pts = d["xyz"]
            hip = pts["hip"]
            rotation = direction[i] @ frame
            guides = {}
            for k, tip in enumerate(TIPS):
                name = NAMES[tip]
                if reliable[i, k] < 0.60:
                    continue
                hidden = name not in pts or name in d.get("discounted", {})
                if hidden:
                    near = pixels[max(i - 6, 0) : i + 7, tip, 2]
                    if reliable[i, k] < 0.74 or near.sum() < 2:
                        continue
                    for z in [tip - 1, tip]:
                        target = NAMES[z]
                        if target in pts:
                            continue
                        ray = xyz[i, z] @ frame * height
                        if np.linalg.norm(ray) > 3.5 * height:
                            continue
                        s["inferred"][target] = hip + ray
                        self.inferred += 1
                if hidden or error[i, k] < 0.42:
                    weight = 0.72 if hidden else (0.36 if k < 2 else 0.23)
                    guides[PARTS[k]] = (rotation[k + 4], rotation[k], weight)
            # Only add estimated depth. Lateral and vertical coordinates
            # remain calibrated to the original observations.
            fresh = pts.copy()
            for j, name in enumerate(NAMES):
                if j == 0 or name not in pts:
                    continue
                depth = xyz[i, j, 2] * height
                correction = depth - np.dot(pts[name] - hip, frame[2])
                fresh[name] = (
                    pts[name] + frame[2] * np.clip(correction, -height * 1.5, height * 1.5) * 0.36
                )
            s["xyz"] = fresh
            self.records[str(f)] = dict(
                inferred={
                    k: np.round(v, 7).tolist()
                    for k, v in s["inferred"].items()
                    if k not in d.get("inferred", {})
                },
                weights={k: v[2] for k, v in guides.items()},
                right_support=round(float(ankle[0]), 5),
                left_support=round(float(ankle[1]), 5),
            )
            s["guides"] = guides
            result[f] = s
            self.frames += 1
        return result
