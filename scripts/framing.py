"""Camera composition in the actual output aspect. Keep framing changes constant within a shot."""

import math

import numpy as np

from space import PARTS, SIZES, corners, point, project
from timing import number


def bounds(t, ref, i, raw=False):
    group = t.raw if raw else t.poses
    props = t.world if raw else t.objects
    if ref in t.props:
        m = props[ref][i]
        p = t.props[ref]
        if p.get("shape") == "sphere":
            # Sample the ellipsoid. A rotating sphere should not change the lens.
            u = np.linspace(0, 2 * math.pi, 28, endpoint=False)
            v = np.linspace(-math.pi / 2, math.pi / 2, 17)
            a, b = np.meshgrid(u, v)
            sample = np.stack(
                (np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)), axis=2
            ).reshape(-1, 3)
            return point(m) + (sample * (np.asarray(p["size"]) * 0.5)) @ m[:3, :3].T
        return corners(m, p["size"])
    if ref in t.spec:
        return np.vstack([bounds(t, ref + "." + p, i, raw) for p in PARTS])
    role, p = t.part(ref)
    m = group[role][i][p]
    # The previews always use the stock cast, also for legacy style labels.
    return corners(m, SIZES[p])


def required(t, ref, i, margin, raw=False):
    cam, view = t.camera[i]
    xyz = bounds(t, ref, i, raw)
    uv = project(cam, view, t.aspect, xyz)
    if np.min(uv[:, 2]) <= 0.05:
        return math.inf
    return float(np.abs(uv[:, :2] - 0.5).max() / (0.5 - margin))


def fit(t, raw=False):
    """One focal-length ratio per shot. Preserve authored easing and protect cut boundaries."""
    for index, shot in enumerate(t.shots):
        targets = shot.get("fit", [])
        margin = number(shot.get("margin", 0.045), "shot margin")
        if not 0 <= margin < 0.4:
            raise ValueError("Use a shot margin from 0 to .4 of the picture")
        if not isinstance(targets, list):
            raise ValueError("fit is a list of roles, parts or prop names")
        if not targets:
            continue
        lo = shot["frame"] - 1
        hi = t.shots[index + 1]["frame"] - 1 if index + 1 < len(t.shots) else t.n
        ratio = max(required(t, ref, i, margin, raw) for ref in targets for i in range(lo, hi))
        if ratio < 1.000001:
            continue
        for i in range(lo, hi):
            cam, fov = t.camera[i]
            view = math.degrees(2 * math.atan(math.tan(math.radians(fov / 2)) * ratio))
            if view > 120:
                raise ValueError(f"F{i + 1} cannot fit {targets}. Move or aim the camera.")
            t.camera[i] = cam, view
        t.fitted[lo + 1] = round(t.fitted.get(lo + 1, 1) * ratio, 5)


def preview_space(t):
    """Position one preview set around the entire performance. Never rotate the motion or lens."""
    centres = np.array([point(row["torso"]) for rows in t.poses.values() for row in rows])
    xy = (centres[:, :2].min(axis=0) + centres[:, :2].max(axis=0)) * 0.5
    # The origin keeps nearby shots on consistent grid lines. Recenter distant action.
    centre = np.where(abs(xy) > 2, xy, 0)
    ground = min(a.at[2] for a in t.actors.values())
    eye = np.array([m[:2, 3] for m, _ in t.camera])
    backs = np.array([m[:2, 2] for m, _ in t.camera])
    v = backs.mean(axis=0)
    if np.linalg.norm(v) < 0.12:
        v = backs[0]
    yaw = 90 * round(math.atan2(-v[0], v[1]) / (math.pi / 2))
    repeat = []
    # For a side-tracking gameplay cycle, close the set at the controller distance.
    # The loop's next camera is one traversal past its first camera.
    if t.loop and t.mode == "clip" and len(t.actors) == 1 and len(t.cuts) == 1:
        r = next(iter(t.actors))
        path = np.array([m[:2, 3] for m in t.roots[r]])
        delta = t.origins[r][-1][:2, 3] - path[0]
        length = np.linalg.norm(delta)
        if length > 1.4 and np.max(np.abs(eye - eye[0] - path + path[0])) < 0.02:
            normal = np.array((-delta[1], delta[0])) / length
            side = float(normal @ v)
            if abs(side) > 0.35:
                axis = math.copysign(1.0, side) * delta / length
                yaw = math.degrees(math.atan2(axis[1], axis[0]))
                repeat = [
                    math.copysign(length, side),
                    length / max(1, round(length / 4.5)),
                ]
    direction = np.array((-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))))
    # The plinth projects 2.8 studs forward of the back wall. Allow space for props,
    # the body, reverse angles and the interpolation between adjacent cameras.
    limit = min(
        np.min((eye - centre) @ direction) - 0.5,
        np.min((centres[:, :2] - centre) @ direction) - 3.6,
    )
    for name, rows in t.objects.items():
        size = np.linalg.norm(t.props[name]["size"]) * 0.5
        limit = min(limit, np.min((np.asarray(rows)[:, :2, 3] - centre) @ direction) - size)
    return [round(float(n), 6) for n in (*centre, ground, yaw, max(0, -7.9 - limit), *repeat)]
