"""Assess a native six-block body in 3D even when a cut hides an offending limb.

Distances are studs. Crossings use the separating axis test. For burial, measure
the portion of the distal half *inside* the trunk. Shoulder seating uses a small
neighbourhood of the other half, never a wrist touching the shirt.
"""

from itertools import combinations
import numpy as np

HALF = {
    "torso": (1.0, 0.5, 1.0),
    "head": (0.62, 0.6, 0.56),
    **{part: (0.5, 0.5, 1.0) for part in ("right_arm", "left_arm", "right_leg", "left_leg")},
}
PARTS = tuple(HALF)
LIMBS = PARTS[2:]
# Equal-volume midpoint samples, 512 per half. Only evaluate boxes which can meet.
GRID = np.stack(np.meshgrid(*([((np.arange(8) + 0.5) / 8 - 0.5)] * 3)), axis=-1).reshape(-1, 3)


def gap(a, ha, b, hb):
    """Positive separation or negative penetration along the least-overlap axis."""
    u, v = a[:, :3, :3], b[:, :3, :3]
    x, y = u.swapaxes(1, 2), v.swapaxes(1, 2)
    axes = np.cross(x[:, :, None, :], y[:, None, :, :]).reshape(len(x), 9, 3)
    length = np.linalg.norm(axes, axis=2, keepdims=True)
    cross = np.divide(axes, length, out=np.zeros_like(axes), where=length > 1.0e-6)
    directions = np.concatenate([x, y, cross], axis=1)
    diff = a[:, :3, 3] - b[:, :3, 3]
    distance = abs(np.einsum("nki,ni->nk", directions, diff))
    distance -= abs(directions @ u) @ ha
    distance -= abs(directions @ v) @ hb
    distance[:, 6:][length[:, :, 0] <= 1.0e-6] = -np.inf
    return distance.max(axis=1)


def fraction(limb, other, half, *, near=False):
    """Fraction of a half limb inside an oriented block or its seating band."""
    result = np.empty(len(limb))
    z = 0.5 if near else -0.5
    for start in range(0, len(limb), 128):
        q = slice(start, start + 128)
        block, b = limb[q], other[q]
        inv = b[:, :3, :3].swapaxes(1, 2)
        relative = inv @ block[:, :3, :3]
        diff = np.einsum("nij,nj->ni", inv, block[:, :3, 3] - b[:, :3, 3])
        points = (GRID + [0, 0, z]) @ relative.swapaxes(1, 2) + diff[:, None, :]
        d = abs(points) - half
        if near:
            # A corner graze has almost no neighbouring volume. Contact on a
            # face or across a tilted shoulder has a larger supporting patch.
            result[q] = (np.sum(np.maximum(d, 0.0) ** 2, axis=2) <= 0.18**2).mean(1)
        else:
            result[q] = (d < -0.04).all(axis=2).mean(1)
    return result


def units(rows):
    for part in PARTS:
        m = rows[part]
        low = m[:, 2, 3] - abs(m[:, 2, :3]) @ HALF[part]
        yield part, "low", low
        if part != "torso":
            yield part, "gap", gap(m, HALF[part], rows["torso"], HALF["torso"])
        if part in LIMBS:
            yield part, "buried", fraction(m, rows["torso"], HALF["torso"])
            yield part, "seated", fraction(m, rows["torso"], HALF["torso"], near=True)
    for p, q in combinations(PARTS[1:], 2):
        yield p + "/" + q, "inside", -gap(rows[p], HALF[p], rows[q], HALF[q])


def paired(rows, other):
    for p in PARTS:
        for q in PARTS:
            a, b = rows[p], other[q]
            yield p + "/" + q, "cross", -gap(a, HALF[p], b, HALF[q])


def upper_gap(part, torso):
    """Distance to the half that actually connects to the shoulder or hip."""
    near = part.copy()
    near[:, :3, 3] += 0.5 * part[:, :3, 2]
    return gap(near, (0.5, 0.5, 0.5), torso, HALF["torso"])


def rigid(m, label):
    m = np.asarray(m, float)
    if m.ndim != 3 or m.shape[1:] != (4, 4) or not len(m) or not np.isfinite(m).all():
        raise ValueError(f"Missing or invalid {label} transform")
    r = m[:, :3, :3]
    if (
        np.max(abs(m[:, 3] - [0.0, 0.0, 0.0, 1.0])) > 2.0e-4
        or np.max(abs(np.linalg.det(r) - 1.0)) > 0.002
        or np.max(abs(r.swapaxes(1, 2) @ r - np.eye(3))) > 0.002
    ):
        raise ValueError(f"Expected a rigid {label}")
    return m


def assembly(body, others, floor, check):
    """Hard limits for a declared native-size staging interval.

    The body and all named partners are evaluated even behind the camera.
    Side and overhead review remain necessary for corner contact and tangency.
    """
    for part, measure, values in units(body):
        if measure == "low":
            check(part + "_floor_depth", floor - values, 0.055, "studs")
        elif measure == "gap":
            check(part + "_separation", values, 0.065, "studs")
            if part in LIMBS:
                near = upper_gap(body[part], body["torso"])
                check(part + "_upper_gap", near, 0.075, "studs")
        elif measure == "buried":
            check(part + "_burial", 100 * values, 30.0, "percent of the lower half")
        elif measure == "seated":
            check(
                part + "_attachment",
                100 * values,
                0.40,
                "percent of the upper half near the torso",
                False,
            )
        elif measure == "inside":
            check(part + "_overlap", values, 0.20, "studs")
    for who, mats in others.items():
        for part, _, z in paired(body, mats):
            p, q = part.split("/")
            check(p + "_against_" + who + "." + q, z, 0.16, "studs")
