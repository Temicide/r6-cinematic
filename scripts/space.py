"""Rigid transforms in actor space. +X right, +Y forward, +Z up, one unit per stud."""

import math

import numpy as np

PARTS = ("torso", "head", "right_arm", "left_arm", "right_leg", "left_leg")
LABEL = dict(zip(PARTS, ("Torso", "Head", "Right Arm", "Left Arm", "Right Leg", "Left Leg")))
LEGS = PARTS[4:]
ARMS = PARTS[2:4]
SIZES = {
    name: np.array(
        (2.0, 1.0, 2.0)
        if name == "torso"
        else (1.24, 1.20, 1.12)
        if name == "head"
        else (1.0, 1.0, 2.0)
    )
    for name in PARTS
}
SIGN = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
EYE = np.eye(3)
Z = np.array((0.0, 0.0, 1.0))
TO_RBX = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError("An aim direction has zero length")
    return v / length


def rx(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


def ry(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


def rz(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def xyz(v):
    return rz(v[2]) @ ry(v[1]) @ rx(v[0])


def grip_angles(rotation):
    """Invert xyz for a rigid catch. Keep one well-defined angle at a pole."""
    r = rotation
    c = math.hypot(r[0, 0], r[1, 0])
    tilt = math.atan2(-r[2, 0], c)
    if c < 1e-10:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = 0.0
    else:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    return [math.degrees(v) for v in (pitch, tilt, yaw)]


def revolution(axis, turns):
    """Signed turns about a fixed unit axis in the stage, independent of the wrist."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    a = 2 * math.pi * turns
    return EYE + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def frame(p=(0, 0, 0), r=EYE):
    a = np.eye(4)
    a[:3, 3] = p
    a[:3, :3] = r
    return a


def inverse(a):
    r = a[:3, :3].T
    return frame(-r @ a[:3, 3], r)


def point(a, offset=(0, 0, 0)):
    return a[:3, 3] + a[:3, :3] @ offset


def corners(a, size):
    return a[:3, 3] + (SIGN * (np.asarray(size) / 2)) @ a[:3, :3].T


def sole(a):
    return a[2, 3] - np.abs(a[2, :3]) @ (0.5, 0.5, 1.0)


def gap(a, sa, b, sb):
    """Largest separating-axis distance of two oriented boxes. Negative means overlap."""
    u, v = a[:3, :3], b[:3, :3]
    cross = np.cross(u.T[:, None, :], v.T[None, :, :]).reshape(9, 3)
    norm = np.linalg.norm(cross, axis=1)
    valid = norm > 1e-6
    axes = np.vstack((u.T, v.T, cross[valid] / norm[valid, None]))
    return float(
        np.max(
            np.abs(axes @ (a[:3, 3] - b[:3, 3]))
            - np.abs(axes @ u) @ (sa * 0.5)
            - np.abs(axes @ v) @ (sb * 0.5)
        )
    )


def surface(a, size, p):
    d = np.abs(a[:3, :3].T @ (p - a[:3, 3])) - size / 2
    return float(np.linalg.norm(np.maximum(0, d)) + min(0.0, max(d)))


def camera(values):
    """A local -Z lens. Columns are right, up, back in Blender, matching its camera."""
    e, g = values[:3], values[3:6]
    back = unit(e - g)
    axis = Z if abs(back[2]) < 0.999999 else np.array((0.0, 1.0, 0.0))
    right = unit(np.cross(axis, back))
    up = np.cross(back, right)
    return frame(e, np.column_stack([right, up, back]) @ rz(values[7])), float(values[6])


def project(cam, fov, aspect, points):
    q = (np.asarray(points) - cam[:3, 3]) @ cam[:3, :3]
    depth = -q[..., 2]
    scale = 2 * np.maximum(0.0001, depth) * math.tan(math.radians(fov) / 2)
    return np.stack([0.5 + q[..., 0] / (aspect * scale), 0.5 - q[..., 1] / scale, depth], axis=-1)


def roblox(a, lens=False):
    # A Roblox camera already uses -Z forward. A block's two local bases need conversion.
    return frame(TO_RBX @ a[:3, 3], TO_RBX @ a[:3, :3] @ (EYE if lens else TO_RBX.T))


def unroblox(a, lens=False):
    return frame(TO_RBX.T @ a[:3, 3], TO_RBX.T @ a[:3, :3] @ (EYE if lens else TO_RBX))


def axis_turn(a, b):
    # The skew term preserves sub-degree turns when input matrices have been serialized
    # at Blender / Roblox precision. acos(trace) alone can create a phantom camera move.
    r = a[:3, :3].T @ b[:3, :3]
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return r, v, math.atan2(float(np.linalg.norm(v)), float(np.trace(r)) - 1)


def angle(a, b):
    return math.degrees(axis_turn(a, b)[2])


def mix(a, b, t):
    if t <= 0:
        return a.copy()
    if t >= 1:
        return b.copy()
    # Rodrigues interpolation handles the shortest arc, including a near half-turn.
    r, v, turn = axis_turn(a, b)
    m = EYE
    if turn > 1.0e-7:
        if turn > 3 and np.linalg.norm(v) < 1e-6:
            v = np.linalg.eigh((r + r.T) / 2)[1][:, -1]
        x, y, z = unit(v)
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        m = EYE + math.sin(turn * t) * k + (1 - math.cos(turn * t)) * (k @ k)
    return frame(a[:3, 3] * (1 - t) + b[:3, 3] * t, a[:3, :3] @ m)


def pack(a):
    return np.concatenate((a[:3, 3], a[:3, :3].reshape(-1))).round(7).tolist()


def unpack(values):
    return frame(values[:3], np.asarray(values[3:]).reshape(3, 3))


# Stock six-part Rig Builder pivots. Part0.CFrame * C0 * Transform = Part1.CFrame * C1.
RIGHT = np.array(((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
UP = np.array(((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
JOINTS = {
    "torso": (frame(r=UP), frame(r=UP)),
    "head": (frame((0, 1, 0), UP), frame((0, -0.5, 0), UP)),
}
for side, sign, rot in (("right", 1, RIGHT), ("left", -1, RIGHT.T)):
    JOINTS[side + "_arm"] = (frame((sign, 0.5, 0), rot), frame((-0.5 * sign, 0.5, 0), rot))
    JOINTS[side + "_leg"] = (frame((sign, -1, 0), rot), frame((0.5 * sign, 1, 0), rot))


def relative(parts, origin):
    """Cinematic world tracks to in-place joint motion with controller travel removed."""
    base = inverse(origin)
    placed = {p: roblox(base @ v) for p, v in parts.items()}
    return {
        p: inverse(c0) @ (np.eye(4) if p == "torso" else inverse(placed["torso"])) @ placed[p] @ c1
        for p, (c0, c1) in JOINTS.items()
    }


def reconstruct(joints, origin):
    placed = {}
    for p, (c0, c1) in JOINTS.items():
        base = np.eye(4) if p == "torso" else placed["torso"]
        placed[p] = base @ c0 @ joints[p] @ inverse(c1)
    return {p: origin @ unroblox(v) for p, v in placed.items()}
