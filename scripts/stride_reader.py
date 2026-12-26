"""A second view of fast passing poses on a full-rate profile shot."""

import cv2
import numpy as np

from landmarks import VIEW, angles
from screen_pose import MODEL, crop, distance, load, multiple, reading, tilt, variations

PERTURBATIONS = (
    (0, 0, 1),
    (0.04, -0.03, 1.08),
    (-0.04, 0.03, 0.96),
    (-0.012, -0.024, 0.92),
    (0.02, 0.035, 1.16),
)


def alternating(rows, ticks, aspect):
    """Look for opposite legs trading places, without imposing a hand or a lead."""
    if len(ticks) < 10 or ticks[-1] - ticks[0] + 1 != len(ticks) or set(rows) != set(ticks):
        return False
    group = [rows[f] for f in ticks]
    if any(q.get("turn") or abs(tilt(q, aspect)) > 46 for q in group):
        return False
    view = np.radians([q["angle"][0] for q in group])
    bearing = np.mean(np.exp(1j * view))
    if abs(bearing.imag) < 0.60 or abs(bearing) < 0.90:
        return False
    size = np.array(
        [np.linalg.norm((q["uv"]["neck"] - q["uv"]["hip"]) * [aspect, 1.0]) for q in group]
    )
    if np.percentile(size, 90) > 1.35 * np.percentile(size, 10):
        return False
    scale = np.median(size)
    if not np.isfinite(scale) or scale < 1e-6:
        return False
    span = []
    for q in group:
        p = q["uv"]
        if "left_ankle" in p and "right_ankle" in p:
            span.append((p["left_ankle"][0] - p["right_ankle"][0]) * aspect / scale)
    if (
        len(span) < len(ticks) * 0.62
        or min(span) > -0.12
        or max(span) < 0.12
        or np.ptp(span) < 1.12
    ):
        return False
    # The short arm may remain behind the chest for a full pass.
    centred = np.array(span) - 0.5 * (min(span) + max(span))
    swings = np.sign(centred[abs(centred) > 0.23])
    return np.count_nonzero(np.diff(swings)) >= 2


def frame_evidence(nets, image, box, view):
    """Read small variations of the same square. All coordinates return to the original crop."""
    roi = np.array(crop(image, box))
    trials = variations(image, roi, view, [(*move, 0) for move in PERTURBATIONS])

    def average(net):
        items = multiple(net, *trials)
        good = [m for m in items if m[4][3] > 1.35 and np.linalg.norm(m[4][:3]) > 0.52]
        if len(good) < 3:
            return None
        return [np.mean(values, axis=0) for values in zip(*good)]

    first = average(nets["r6"])
    other = average(nets["stride"])
    if first is None or other is None:
        return None
    # A narrow wrist pass does not establish which leg leads. Combine
    # the two ankle estimates separately, trusting the tighter heatmap.
    for k in (8, 10):
        weight = 1 / (1 + (0.94 * other[2][k] / max(1e-6, first[2][k])) ** 3)
        for channel in range(4):
            other[channel][k] = weight * other[channel][k] + (1 - weight) * first[channel][k]
    return other


def resample(nets, paths, ticks, best, box, view, aspect):
    if not alternating(best, ticks, aspect):
        return best
    if "stride" not in nets:
        nets["stride"] = load(MODEL.with_name("stride.onnx"))
    estimates = {}
    shape = None
    for f in ticks:
        image = cv2.imread(str(paths[f]))
        if image is None or (shape is not None and image.shape != shape):
            return best
        shape = image.shape
        data = frame_evidence(nets, image, box, view)
        if data is None:
            return best
        estimates[f] = data
    # Keep the pelvis and leading shoulder in a common reference frame
    # while the chest counter-rotates. A large orbit needs the regular reader.
    eye = angles(np.median([e[4][:3] for e in estimates.values()], axis=0))
    if view != "auto" and distance(eye[0], VIEW[view]) > 54:
        return best
    if np.median([distance(q["angle"][0], eye[0]) for q in best.values()]) > 22:
        return best
    if np.percentile([distance(angles(e[4][:3])[0], eye[0]) for e in estimates.values()], 90) > 28:
        return best
    revised = {}
    for f in ticks:
        d, _ = reading(None, image, box, view, box, evidence=estimates[f], fixed=eye)
        if d is None:
            return best
        d.update(detector="stride", hint=view, views=2 * len(PERTURBATIONS))
        revised[f] = d
    return revised
