"""Stage an obscured hand from arm and torso motion without treating it as visible."""

import numpy as np

from landmarks import CHAINS, projected

ARMS = [chain for name, chain in CHAINS.items() if name.endswith("_arm")]


def guide(row, joint, elbow, wrist, target, aspect):
    """Project a low-confidence proposal to the far side of the chest."""
    uv, xyz = row["uv"], row["xyz"]
    horizontal, back = projected(row["angle"][0])
    height = np.linalg.norm(xyz["neck"] - xyz["hip"])
    if abs(back[1]) < 0.74 or wrist in uv or joint not in xyz or elbow not in xyz:
        return
    upper = xyz[elbow] - xyz[joint]
    if not 0.21 * height < np.linalg.norm(upper) < 1.28 * height:
        return
    end = xyz[elbow] + upper * 0.68
    ray = (target - uv[elbow]) * [aspect, 1]
    if 0.12 * height < np.linalg.norm(ray) < 1.15 * height:
        proposal = xyz[elbow] + horizontal * ray[0] - np.array([0.0, 0.0, ray[1]])
        end = 0.80 * proposal + 0.20 * end
    rel = (end - xyz["hip"]) / height
    if not -0.4 <= rel[2] <= 1.46 or abs(rel @ horizontal) > 0.82:
        return
    row.setdefault("inferred", {})[wrist] = end - 0.50 * height * back
    row.setdefault("guide_uv", {})[wrist] = np.array([end @ horizontal / aspect, -end[2]])


def isolated(rows, readings, chain, a, b, aspect):
    """A weak, folded wrist that jumps out and back inside a short occlusion.

    Preserve a clear peak, a sustained drawing and any observation next to a
    cut, missing torso or missing elbow. Keep discounted pixels for review.
    """
    _, elbow, tip = chain
    left, right = a - 1, b + 1
    if b - a > 2:
        return
    for f in range(left, right + 1):
        if f not in rows or tip not in readings.get(f, {}) or elbow not in rows[f]["uv"]:
            return
        if abs(projected(rows[f]["angle"][0])[1][1]) < 0.74:
            return
    scale = np.array([aspect, 1])
    start, end = (rows[f] for f in (left, right))
    if start["angle"] != end["angle"]:
        return
    prev, nxt = (readings[f][tip][0] - rows[f]["uv"]["neck"] for f in (left, right))
    for f in range(a, b + 1):
        row = rows[f]
        uv = row["uv"]
        if readings[f][tip][1] > 6.70 or row["angle"] != start["angle"]:
            return
        height = np.linalg.norm((uv["neck"] - uv["hip"]) * scale)
        if np.linalg.norm((uv[tip] - uv[elbow]) * scale) > 0.16 * height:
            return
        if np.linalg.norm((uv[tip] - uv["neck"] - 0.5 * (prev + nxt)) * scale) < 0.78 * height:
            return
    for f in range(a, b + 1):
        d = rows[f]
        u = (f - left) / (right - left)
        horizontal, back = projected(d["angle"][0])
        height = np.linalg.norm(d["xyz"]["hip"] - d["xyz"]["neck"])
        offset = (1 - u) * prev + u * nxt
        p = (1 - u) * (start["xyz"][elbow] - start["xyz"]["neck"]) + u * (
            end["xyz"][elbow] - end["xyz"]["neck"]
        )
        neck = d["xyz"]["neck"]
        target = neck + horizontal * offset[0] * aspect - [0.0, 0.0, offset[1]]
        for k in (tip, elbow):
            d.setdefault("discounted", {})[k] = d["uv"].pop(k).tolist()
            d["xyz"].pop(k)
        d.setdefault("inferred", {}).update({elbow: neck + p, tip: target - back * 0.55 * height})
        d.setdefault("guide_uv", {})[tip] = d["uv"]["neck"] + offset


def align(rows, readings, aspect):
    """Reject one low peak contradicted by both neighbouring wrists and the hand region."""
    scale = np.array([aspect, 1.0])
    for _, _, tip in ARMS:
        recent = None
        for f, d in sorted(rows.items()):
            if tip in d.get("rechecked", {}):
                continue
            if recent == f - 1 or any(
                t not in rows or tip not in rows[t]["uv"] for t in (f - 1, f, f + 1)
            ):
                continue
            sample = readings.get(f, {}).get(tip)
            if sample is None or len(sample) != 4:
                continue
            _, peak, hand, hand_peak = sample
            if peak >= 6.5 or hand_peak <= 3.8:
                continue
            before, after = rows[f - 1], rows[f + 1]
            if d["angle"] != before["angle"] or d["angle"] != after["angle"]:
                continue
            uv = d["uv"]
            height = np.linalg.norm((uv["neck"] - uv["hip"]) * scale)
            center = (
                before["uv"][tip] - before["uv"]["neck"] + after["uv"][tip] - after["uv"]["neck"]
            ) * 0.5 + uv["neck"]
            residual = np.linalg.norm((center - uv[tip]) * scale)
            if (
                residual <= 0.42 * height
                or np.linalg.norm((center - hand) * scale) >= 0.38 * height
            ):
                continue
            horizontal, _ = projected(d["angle"][0])
            shift = (center - uv[tip]) * scale
            d.setdefault("filtered", {})[tip] = uv[tip].tolist()
            d["xyz"][tip] += horizontal * shift[0] - [0.0, 0.0, shift[1]]
            uv[tip] = center
            recent = f


def recover(rows, readings, aspect):
    """Use only consecutive samples from the same shot. No bridging cuts or sparse stills."""
    align(rows, readings, aspect)
    for chain in ARMS:
        tip = chain[-1]
        visible = {f for f, row in rows.items() if tip in row["uv"]}
        for a in sorted(visible):
            if a - 1 in visible:
                continue
            b = a
            while b + 1 in visible:
                b += 1
            isolated(rows, readings, chain, a, b, aspect)
        for f, row in rows.items():
            if f not in visible and tip in readings.get(f, {}):
                guide(row, *chain, readings[f][tip][0], aspect)
