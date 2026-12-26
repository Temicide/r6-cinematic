"""Small spatial corrections on a first reference pass. Never applied to authored motion.

Evaluate the six rigid boxes at each observation. Preserve directions, keep at least the top
of a moving block in contact, and avoid driving it through the head to satisfy an image point.
"""

import numpy as np
from landmarks import CHAINS, projected
from retarget import length, spin

Z = np.array([0.0, 0.0, 1.0])
CHEST = np.array([1.0, 0.5, 1.0])
HEAD = np.array([0.62, 0.6, 0.56])
HALF = np.array([0.5, 0.5, 1.0])


def pose(center, rotation):
    return np.asarray(center, dtype=float), rotation


def projections(one, half, two, size):
    """For each separating axis, signed clearance and the shorter way out."""
    p, u = one
    q, v = two
    cross = np.cross(u.T[:, None, :], v.T[None, :, :]).reshape(9, 3)
    norms = np.linalg.norm(cross, axis=1)
    use = norms > 1.0e-6
    axes = np.vstack((u.T, v.T, cross[use] / norms[use, None]))
    dot = axes @ (q - p)
    reach = np.abs(axes @ u) @ half + np.abs(axes @ v) @ size
    return np.abs(dot) - reach, np.where(dot[:, None] >= 0, axes, -axes)


def gap(one, half, two, size=HALF):
    return float(np.max(projections(one, half, two, size)[0]))


def sole(block):
    p, r = block
    return float(p[2] - np.abs(r[2]) @ HALF)


def matrix(angles, sign):
    return spin(0, angles[0]) @ spin(1, -sign * angles[1]) @ spin(2, -sign * angles[2])


def classic_pose(row, feet):
    """Mirror rig.solve for the measured guide rows, without a Blender process per observation."""
    hip = np.r_[row.get("move", [0.0, 0.0]), row["hip"]]
    t = spin(0, -row["lean"]) @ spin(1, -row["tilt"]) @ spin(2, row["twist"])
    centre = hip + 0.175 * Z + 0.825 * t[:, 2]
    turn, up, tilt = row.get("look", (0, 0, 0))
    head = spin(2, turn) @ spin(0, up) @ spin(1, -tilt)
    result = {"torso": pose(centre, t), "head": pose(centre + t[:, 2] + 0.5 * head[:, 2], head)}
    for part, (_, guide, _) in CHAINS.items():
        if part in feet:
            spec = feet[part]
            if isinstance(spec, dict):
                turn = spin(1, spec["out"] * (-1 if part.startswith("right") else 1))
                block = pose(np.r_[spec["at"], 0.0] + turn[:, 2], turn)
                block[0][2] -= sole(block)
                result[part] = block
            else:
                result[part] = pose([*spec, 1], np.eye(3))
            continue
        if part not in row:
            continue
        arm = part.endswith("_arm")
        sign = 1 if part.startswith("right") else -1
        g = row[guide]
        orient = matrix(row[part], sign)
        upper = -matrix([*g[:2], 0.0], sign)[:, 2]
        axis = -orient[:, 2]
        joint = (
            centre + t @ [1.5 * sign, 0.0, 1.0] if arm else hip + np.array([0.5 * sign, 0.0, 0.0])
        )
        middle = joint + g[2] * upper + (1 - g[2]) * max(0.0, upper @ axis) * axis
        # Closest valid attachment used by the Blender FK helper.
        factors = np.r_[(-0.85 if arm else -1.0), np.arange(9) / 16.0 - 0.25]
        near = np.r_[(0.0 if arm else 0.1), np.full(9, 0.42)]
        sample = (middle - centre + factors[:, None] * axis) @ t
        shift = np.clip(sample, -CHEST, CHEST) - sample
        distance = np.linalg.norm(shift, axis=1)
        best = np.argmin(np.maximum(0.0, distance - near))
        k = max(0.0, 1.0 - near[best] / max(1e-9, distance[best]))
        result[part] = pose(middle + t @ shift[best] * k + row.get(part + "_shift", 0.0), orient)
    return result


def portable_pose(row, actor):
    blocks, _ = actor.posed(1, row)
    return {k: pose(m[:3, 3].copy(), m[:3, :3]) for k, m in blocks.items()}


def penalty(block, body, others, arm):
    near = gap(body, CHEST, block)
    p, m = block
    proximal = gap(body, CHEST, (p + 0.55 * m[:, 2], m), np.array([0.5, 0.5, 0.45]))
    # The block can sink into the shirt a little. A deep intersection or a
    # disconnected shoulder costs much more than a small source offset.
    score = 90 * max(near + 0.016, 0.0) ** 2 + 40 * max(proximal - 0.025, 0.0) ** 2
    score += 12 * max(-near - (0.32 if arm else 0.55), 0.0) ** 2
    for other, half in others:
        score += 8 * max(-gap(other, half, block) - 0.14, 0.0) ** 2
    if not arm:
        score += 200 * max(-sole(block), 0.0) ** 2
    return score


def place(block, body, others, arm, back, prior):
    centre, axis = block
    start = penalty(block, body, others, arm)
    if start < 0.0001:
        return np.zeros(3)
    # Try both lateral and depth displacements. Moving in depth usually
    # preserves a clearer drawing than pulling the wrist back along its arc.
    candidates = [np.zeros(3)]
    for target, half in others + [(body, CHEST)]:
        distances, normals = projections(target, half, block, HALF)
        depth = 0.27 if target is body else 0.11
        if distances.max() >= -depth:
            continue
        for j in np.argsort(distances)[::-1][:4]:
            delta = normals[j] * (-depth - distances[j])
            if length(delta) < 0.8:
                candidates.append(delta)
        candidates.extend([back * v for v in (0.18, -0.18, 0.36, -0.36)])
    best = np.zeros(3)
    score = start
    for delta in candidates:
        delta = delta.copy()
        for _ in range(4):
            current = centre + delta
            dist, normal = projections(
                body, CHEST, (current + 0.55 * axis[:, 2], axis), np.array([0.5, 0.5, 0.45])
            )
            j = np.argmax(dist)
            if dist[j] > -0.018:
                delta -= normal[j] * (dist[j] + 0.025)
            if not arm:
                delta[2] = max(delta[2], -sole(block))
            if dist[j] <= -0.018:
                break
        if length(delta) > (0.58 if arm else 0.28):
            continue
        value = penalty((centre + delta, axis), body, others, arm)
        in_picture = delta - back * (back @ delta)
        value += (
            0.23 * (in_picture @ in_picture)
            + 0.06 * (delta @ delta)
            + 0.1 * length(delta - prior) ** 2
        )
        if value + 1e-5 < score:
            best = delta
            score = value
    return best


def constrain(samples, observations, feet, classic, cuts):
    if not classic:
        from body import Actor

        actor = Actor("Rig", {"keys": {"1": {"hip": 2.0}}, "feet": feet}, 2, False, [])
    affected = set()
    prior = {}
    for f, data in sorted(samples.items()):
        if f in cuts:
            prior = {}
        # During a free stance use the sole plane to set hip elevation for the
        # whole character. Moving a leg up alone can detach it from the pelvis.
        if not feet:
            data.pop("up", None)
            data.pop("right_clearance", None)
            data.pop("left_clearance", None)
        blocks = classic_pose(data, feet) if classic else portable_pose(data, actor)
        legs = [s for s in ("right_leg", "left_leg") if s in data]
        if legs:
            floor = min(sole(blocks[leg]) for leg in legs)
            if len(legs) == 1:
                floor = min(0.0, floor)
            data["hip"] -= floor
            for p, _ in blocks.values():
                p[2] -= floor
        if not feet:
            if classic:
                data["up"] = 0.0
            else:
                data.update(right_clearance=0.0, left_clearance=0.0)
        back = projected(observations[f]["angle"][0])[1]
        ready = [s for s in feet if s in blocks]
        for part in ("right_leg", "left_leg", "right_arm", "left_arm"):
            if part not in data:
                continue
            others = [(blocks["head"], HEAD)] + [(blocks[k], HALF) for k in ready]
            delta = place(
                blocks[part],
                blocks["torso"],
                others,
                part.endswith("_arm"),
                back,
                prior.get(part, np.zeros(3)),
            )
            prior[part] = delta
            if length(delta) > 0.0001:
                affected.add(part)
                blocks[part][0][:] += delta
                data[part + "_shift"] = delta
            ready.append(part)
        observations[f]["torso"] = blocks["torso"][0].copy()
        observations[f]["body"] = blocks
    for row in samples.values():
        for part in affected:
            if part in row:
                row.setdefault(part + "_shift", np.zeros(3))
    return affected
