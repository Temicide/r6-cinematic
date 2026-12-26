"""Small source-space corrections. Preserve the rest of a measured performance."""

import numpy as np

from landmarks import CHAINS, JOINTS, vector
from view_hints import basis


def parse(marks, count, paths, manual):
    from reference_block import frame

    changes = marks.get("fixes", {})
    if not isinstance(changes, dict):
        raise ValueError("fixes needs an object of frame numbers and measured joint positions")
    output = {}
    for key, data in changes.items():
        f = frame(key, count, "fix")
        if f not in paths or f in manual:
            raise ValueError(f"F{f} needs a source picture and no replacement pose in frames")
        if not isinstance(data, dict) or not data or set(data) - (JOINTS - {"nose"}):
            raise ValueError(
                f"F{f} fixes needs named points such as right_wrist, hip or left_ankle"
            )
        output[f] = {}
        for joint, value in data.items():
            q = vector(value, {2, 3}, f"F{f} {joint}")
            if np.min(q[:2]) < 0 or np.max(q[:2]) > 1:
                raise ValueError(f"F{f} correct only visible points in the picture")
            if len(q) == 3 and abs(q[2]) > 4:
                raise ValueError(f"F{f} depth is relative to the hip in picture heights")
            output[f][joint] = q
    return output


def apply(rows, changes, ratios):
    for f, changes_at_tick in changes.items():
        if f not in rows:
            raise ValueError(f"F{f} has no detected pose to correct. Add a full drawing to frames.")
        row = rows[f]
        w = ratios[f]
        triad = basis(*row["angle"], row.get("bank", 0.0))
        uv, xyz = row["uv"], row["xyz"]
        # R6 and planar marks are in picture heights. Optical joint
        # readers can supply a skeleton in metres, so take local scale
        # from the projection of the torso in the current camera.
        span = np.linalg.norm((uv["neck"] - uv["hip"]) * [w, 1])
        projected = np.linalg.norm(triad[:2] @ (xyz["neck"] - xyz["hip"]))
        if span < 0.015 or projected < 1e-6:
            raise ValueError(f"F{f} has no reliable torso scale. Replace it in frames.")
        scale = projected / span
        origin = xyz["hip"].copy()
        pixel = uv["hip"].copy()
        inferred = row.get("inferred", {})
        previous = {}
        for name in sorted(changes_at_tick):
            point = changes_at_tick[name]
            v = xyz.get(name, inferred.get(name))
            previous[name] = uv[name].round(7).tolist() if name in uv else None
            if len(point) == 3:
                depth = point[2] * scale
                if name == "hip" and abs(depth) > 1e-8:
                    raise ValueError(f"F{f} hip is the zero for depth")
            elif v is not None:
                depth = triad[2] @ (v - origin)
            else:
                # A newly visible endpoint of a foreshortened limb often
                # needs explicit depth. Start it on its nearest guide plane.
                start = next((chain[0] for chain in CHAINS.values() if name in chain[1:]), "hip")
                depth = triad[2] @ (xyz.get(start, origin) - origin)
            # A perspective projection from a 3D tracker need not match
            # the orthographic guide plane. Move an observed joint by its
            # measured pixel delta so re-entering it is exactly a no-op.
            if name in uv and name in xyz:
                x, y = (point[:2] - uv[name]) * [w, -1] * scale
                xyz[name] = v + triad.T @ [x, y, depth - triad[2] @ (v - origin)]
            else:
                x, y = (point[:2] - pixel) * [w, -1] * scale
                xyz[name] = origin + triad.T @ [x, y, depth]
            uv[name] = point[:2].copy()
            inferred.pop(name, None)
            for meta in ("confidence", "uncertainty"):
                row.get(meta, {}).pop(name, None)
        if (
            np.linalg.norm(xyz["neck"] - xyz["hip"]) < 0.015 * scale
            or np.linalg.norm((uv["neck"] - uv["hip"]) * [w, 1]) < 0.015
        ):
            raise ValueError(f"F{f} keep hip and neck distinct")
        for part, (socket, mid, tip) in CHAINS.items():
            if not set(changes_at_tick).intersection((socket, mid, tip)):
                continue
            if mid in changes_at_tick:
                row["rigid"].discard(part)
            if tip in changes_at_tick and socket not in xyz and socket not in inferred:
                raise ValueError(f"F{f} also give {socket} to position {tip}")
            if (
                {socket, tip} <= xyz.keys()
                and np.linalg.norm(xyz[socket] - xyz[tip]) < 0.02 * scale
                and part in row["rigid"]
            ):
                raise ValueError(f"F{f} set depth for the foreshortened {part}")
        row["corrected"] = previous
