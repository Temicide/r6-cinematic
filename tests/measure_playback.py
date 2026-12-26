"""Score the evaluated six blocks in their delivery camera against independent labels."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refine import landmarks
from space import project, point, sole
from take import Take, load

NAMES = ("neck", "hip", "right_wrist", "left_wrist", "right_ankle", "left_ankle")


def distance(v):
    return np.linalg.norm(v, axis=-1)


def stats(values):
    clean = np.asarray(values)
    clean = clean[np.isfinite(clean)]
    if not clean.size:
        return dict(count=0, mean=None, p90=None)
    return dict(
        count=int(clean.size), mean=float(clean.mean()), p90=float(np.percentile(clean, 90))
    )


def project_take(take, role):
    result = []
    for frame, (eye, lens) in zip(take.poses[role], take.camera):
        body = {k: (p[:3, 3], p[:3, :3]) for k, p in frame.items()}
        pose = landmarks(body)
        image = project(eye, lens, take.aspect, np.array([pose[k] for k in NAMES]))
        if not np.isfinite(image).all() or (image[:, 2] <= 0).any():
            raise ValueError("Cannot compare a joint behind the camera")
        result.append(image[:, :2] * [take.aspect, 1])
    return np.array(result)


def annotations(take, data):
    w, h = data["picture"]
    rows = data["points"]
    if w <= 0 or h <= 0 or abs(w / h - take.aspect) > 0.001:
        raise ValueError("Label the same crop and aspect as the delivery camera")
    if len(rows) != take.n or data["fps"] != take.fps:
        raise ValueError("Label and take clocks differ")
    out = np.full((take.n, len(NAMES), 2), np.nan)
    for i, row in enumerate(rows):
        for key, p in row.items():
            if key not in NAMES or np.shape(p) != (2,) or not np.isfinite(p).all():
                raise ValueError(f"Check frame {i + 1}, {key}")
            if any(v < 0 or v > m for v, m in zip(p, (w, h))):
                raise ValueError("Omit joints outside the frame")
            out[i, NAMES.index(key)] = np.asarray(p) / h
    return out


def rolling_contact(frames, side, first, last):
    """Range of the fixed print under heel-to-toe roll, and height above the floor."""
    if side not in ("right", "left") or not 1 <= first < last <= len(frames):
        raise ValueError("A stance needs a side and an inclusive interval of at least two ticks")
    positions = []
    heights = []
    for row in frames[first - 1 : last]:
        foot = row[side + "_leg"]
        edge = 0.5 if foot[2, 1] < 0 else -0.5
        positions.append(point(foot, (0, edge, -1)) - [0, edge, 0])
        heights.append(sole(foot))
    return dict(
        side=side,
        first=first,
        last=last,
        rangeStuds=float(distance(np.ptp(positions, axis=0))),
        floorStuds=float(np.max(np.abs(heights))),
    )


def score(take, data, role="Lead"):
    """Image errors use percent of picture height. Never fill an invisible reference point."""
    gt = annotations(take, data)
    pred = project_take(take, role)
    body = take.poses[role]
    error = 100 * (pred - gt)
    gap = distance(error)
    out = dict(frames=take.n, fps=take.fps)
    for name, i in (("wrist", 2), ("ankle", 4)):
        pair = gt[:, i : i + 2]
        actual = pred[:, i : i + 2]
        visible = distance(pair[:, 0] - pair[:, 1]) >= 0.10
        normal = gap[:, i : i + 2].sum(axis=1)
        opposite = 100 * distance(actual - pair[:, ::-1]).sum(axis=1)
        suspects = visible & (opposite + 10 < normal)
        out[name] = stats(gap[:, i : i + 2])
        out[name]["clearPairs"] = int(visible.sum())
        out[name]["likelySwaps"] = (np.flatnonzero(suspects) + 1).tolist()
    edges = np.array([i + 2 not in take.cuts for i in range(take.n - 1)], bool)
    delta = np.diff(error[:, 2:], axis=0)
    delta[~edges] = np.nan
    out["arcStep"] = stats(distance(delta))
    out["arcJitter"] = stats(distance(np.diff(delta, axis=0)))
    out["torsoCenter"] = stats(distance(error[:, :2].mean(axis=1)))

    def angle(p):
        v = p[:, 0] - p[:, 1]
        return np.where(distance(v) > 1e-6, np.arctan2(v[:, 1], v[:, 0]), np.nan)

    turn = np.angle(np.exp(1j * (angle(pred) - angle(gt))))
    out["torsoDegrees"] = stats(abs(np.degrees(turn)))
    out["stance"] = [rolling_contact(body, *r) for r in data.get("stances", [])]
    heights = [min(sole(f[k]) for k in ("right_leg", "left_leg")) for f in body]
    out["airborne"] = (np.flatnonzero(np.asarray(heights) > 0.08) + 1).tolist()
    if "repeats" in data:
        # Compare the pose after removing translation, independently of a moving camera.
        relative = []
        for frame in body:
            q = np.stack([frame[k] for k in sorted(frame)])
            q[:, :3, 3] -= frame["torso"][:3, 3]
            relative.append(q)
        fixed = np.max(abs(np.diff(relative, axis=0)), axis=(1, 2, 3)) < 0.0001
        actual = set((np.flatnonzero(fixed & edges) + 2).tolist())
        expected = set(data["repeats"])
        if any(f <= 1 or f > take.n or f in take.cuts for f in expected):
            raise ValueError("Repeated ticks must follow another drawing in the same shot")
        out["holds"] = dict(
            expected=len(expected),
            matched=len(expected & actual),
            extra=sorted(actual - expected),
            missing=sorted(expected - actual),
        )
    if "strike" in data:
        key, tick, first, last = data["strike"]
        j = NAMES.index(key)
        if not 1 <= first <= tick <= last <= take.n or not np.isfinite(gt[tick - 1, j]).all():
            raise ValueError("The strike needs a labeled point inside its search window")
        nearest = first + int(np.argmin(distance(pred[first - 1 : last, j] - gt[tick - 1, j])))
        out["strike"] = dict(expected=tick, closest=nearest, error=float(gap[tick - 1, j]))
    if "background" in data:
        if len(data["background"]) != len(edges) or len(take.cuts) > 1:
            raise ValueError("Supply one background displacement per interval of a single shot")
        background = np.array([[np.nan, np.nan] if p is None else p for p in data["background"]])
        if background.shape != (len(edges), 2):
            raise ValueError("A background displacement needs dx and dy in picture heights")
        pivot = np.median([q["torso"][:3, 3] for q in body], axis=0)
        observed = np.array(
            [project(c, lens, take.aspect, pivot)[:2] for c, lens in take.camera]
        ) * [
            take.aspect,
            1,
        ]
        out["cameraResidual"] = stats(100 * distance(np.diff(observed, axis=0) - background))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path, help="The candidate folder containing motion.json")
    parser.add_argument(
        "labels", type=Path, help="Independent visible landmarks and timing annotations"
    )
    parser.add_argument("--role", default="Lead")
    opts = parser.parse_args()
    actual = Take(load(opts.take / "motion.json"))
    result = score(actual, load(opts.labels), opts.role)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
