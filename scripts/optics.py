"""Cut-aware review of the actual camera, independent of the actor or prop."""

import json
from pathlib import Path

import numpy as np


def locked_errors(shots, cameras, fovs, first=1, samples=1):
    """Compare against the first pose of a declared hold, so slow creep cannot accumulate."""
    c = np.asarray(cameras)
    v = np.asarray(fovs)
    last = first + (len(c) - 1) // samples
    errors = []
    for index, shot in enumerate(shots):
        holds = shot.get("locks", [])
        if not isinstance(holds, list):
            raise ValueError("locks is a list of inclusive frame pairs")
        for pair in holds:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(f) is not int for f in pair)
            ):
                raise ValueError("Use [start, end] for a camera lock")
            a, b = pair
            home = shot.get("first", shot.get("frame"))
            other = shots[index + 1] if index + 1 < len(shots) else None
            end = shot.get("last", other.get("first", other.get("frame")) - 1 if other else last)
            if not home <= a < b <= end:
                raise ValueError(f"Camera lock {a}-{b} must be inside one shot")
            if a > last or b < first:
                continue
            begin = (max(first, a) - first) * samples
            stop = (min(last, b) - first) * samples + 1
            move = np.linalg.norm(c[begin:stop, :3, 3] - c[begin, :3, 3], axis=1)
            turn = np.linalg.norm(c[begin:stop, :3, :3] - c[begin, :3, :3], axis=(1, 2))
            lens = np.abs(v[begin:stop] - v[begin])
            if move.max() > 0.0001 or turn.max() > 0.0001 or lens.max() > 0.001:
                errors.append(
                    (
                        a,
                        f"Camera moves during the {a}-{b} hold. Drift {move.max():.4f} studs, rotation {np.degrees(2 * np.arcsin(min(1, turn.max() / np.sqrt(8)))):.3f}°, vertical FOV {lens.max():.3f}°.",
                    )
                )
    return errors


def trace(cameras, fovs, cuts, first=1):
    """Reproject fixed features at two distances, never across a cut. Speeds in image heights."""
    c = np.asarray(cameras, float)
    fov = np.asarray(fovs, float)
    if (
        len(c) != len(fov)
        or len(c) == 0
        or not (np.isfinite(c).all() and np.isfinite(fov).all())
        or not ((fov > 0) & (fov < 180)).all()
    ):
        raise ValueError("Each camera sample needs a pose and vertical FOV in degrees")
    n = len(c)
    starts = sorted({0, n} | {f - first for f in cuts if first < f < first + n})
    scale = 2 * np.tan(np.deg2rad(fov) * 0.5)
    rate = np.zeros(n)
    expansion = np.zeros(n)
    issues, shots = [], []
    marks = np.array([[-0.48, -0.28], [0.48, -0.28], [0, 0], [-0.48, 0.28], [0.48, 0.28]])
    for lo, hi in zip(starts, starts[1:]):
        a, z = first + lo, first + hi - 1
        before = c[lo : hi - 1]
        after = c[lo + 1 : hi]
        # A fixed grid on planes five and eighteen studs from the previous lens.
        rays = np.zeros((len(before), 5, 3))
        rays[:, :, :2] = marks * scale[lo : hi - 1, None, None]
        rays[:, :, 2] = -1
        direction = rays @ before[:, :3, :3].transpose(0, 2, 1)
        motion = (before[:, :3, 3] - after[:, :3, 3])[:, None, :]
        flows = []
        for depth in (5.0, 18.0):
            p = (depth * direction + motion) @ after[:, :3, :3]
            uv = p[:, :, :2] / (np.maximum(-p[:, :, 2:3], 0.01) * scale[lo + 1 : hi, None, None])
            flows.append(uv - marks)
        flow = np.concatenate(flows, axis=1).reshape(len(before), 20)
        speed = np.linalg.norm(flow, axis=1) / np.sqrt(10)
        zoom = np.log(scale[lo : hi - 1] / scale[lo + 1 : hi])
        rate[lo + 1 : hi] = speed
        expansion[lo + 1 : hi] = zoom
        # Warnings point to drawings to inspect. A deliberate whip or shake is allowed.
        if len(speed) > 1:
            dot = (flow[1:] * flow[:-1]).sum(axis=1)
            flip = (dot < -7 * speed[1:] * speed[:-1]) & (np.minimum(speed[1:], speed[:-1]) > 0.014)
            pulse = (zoom[1:] * zoom[:-1] < 0) & (np.minimum(abs(zoom[1:]), abs(zoom[:-1])) > 0.018)
            for mask, code, message in [
                (
                    flip,
                    "reversal",
                    "The picture snaps back in one frame. Inspect overshoot in the mount and aim curves.",
                ),
                (
                    pulse,
                    "zoom",
                    "Focal length reverses sharply. Check for a one-frame punch or an automatic reframe.",
                ),
            ]:
                for j in np.flatnonzero(mask)[:4]:
                    issues.append((code, int(a + j), int(a + j + 2), message))
        if len(speed) > 2:
            neighbours = np.minimum(speed[:-2], speed[2:])
            stalled = (neighbours > 0.011) & (speed[1:-1] < neighbours * 0.10)
            for j in np.flatnonzero(stalled)[:4]:
                issues.append(
                    (
                        "stall",
                        int(a + j),
                        int(a + j + 3),
                        "The camera pauses for one tick in a move. Check for an exposure step or flat handles.",
                    )
                )
        peak = int(np.argmax(rate[lo:hi])) + lo
        shots.append(
            dict(
                first=a,
                last=z,
                peakAt=first + peak,
                peak=round(float(rate[peak]), 5),
                verticalFov=[round(float(fov[lo]), 3), round(float(fov[hi - 1]), 3)],
                travel=round(float(np.linalg.norm(motion[:, 0, :], axis=1).sum()), 5),
            )
        )
    return shots, issues, rate, expansion


def sheet(folder, data, first, fps):
    """Save per-frame speed and apparent lens change with a visual cut boundary."""
    import cv2

    shots, issues, rate, zoom = data
    p = Path(folder)
    (p / "camera.json").write_text(
        json.dumps(
            dict(
                first=first,
                fps=fps,
                shots=shots,
                observations=issues,
                heightsPerFrame=rate.round(6).tolist(),
                logZoom=zoom.round(6).tolist(),
            ),
            indent=2,
        )
        + "\n"
    )
    sheet = np.full((292, 1200, 3), (31, 24, 19), np.uint8)

    def title(t, x, y, color=(225, 223, 213)):
        cv2.putText(sheet, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    title("Camera   /   fixed points at 5 and 18 studs", 18, 23)
    title(f"{fps:g} fps     |     cuts in amber     |     zoom in above zero", 750, 23)

    def x(j):
        return int(145 + 1020 * j / max(1, len(rate) - 1))

    for a in range(0, len(rate), max(1, int(round(len(rate) / 15)))):
        title(str(first + a), x(a) - 3, 281)
    for name, signal, baseline, height, color in [
        ("Image speed", rate, 156, 99, (220, 207, 104)),
        ("Lens change", zoom, 212, 44, (160, 223, 153)),
    ]:
        top = max(0.001, float(np.abs(signal).max()))
        title(name, 18, baseline - 21, color)
        title(f"max {top:.3f}", 18, baseline - 4)
        cv2.line(sheet, (145, baseline), (1165, baseline), (75, 64, 57), 1)
        for s in shots:
            lo, hi = s["first"] - first, s["last"] - first
            v = np.array(
                [(x(i), int(baseline - height * signal[i] / top)) for i in range(lo, hi + 1)],
                np.int32,
            )
            cv2.polylines(sheet, [v], False, color, 2, cv2.LINE_AA)
    for s in shots:
        a = x(s["first"] - first)
        cv2.line(sheet, (a, 41), (a, 260), (58, 168, 251), 1)
    if not cv2.imwrite(str(p / "camera.png"), sheet):
        raise OSError("Could not write camera review")
