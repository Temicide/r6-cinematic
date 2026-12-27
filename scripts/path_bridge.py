"""Avoid swapping depth or swing branches when a limb passes behind the body."""

import numpy as np
from capture_support import smooth, norm, intervals
from capture_rig import PARTS, HALF


def between(a, b, t):
    """Shortest rigid interpolation between two 3D directions with roll."""
    if t <= 0:
        return a.copy()
    if t >= 1:
        return b.copy()
    r = a.T @ b
    angle = np.arccos(np.clip(0.5 * (np.trace(r) - 1.0), -1.0, 1.0))
    if angle < 1.0e-7:
        return a.copy()
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if norm(axis) < 1.0e-6:
        axis = np.linalg.eigh(0.5 * (r + r.T))[1][:, -1]
    x, y, z = axis / norm(axis)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return a @ (np.eye(3) + np.sin(t * angle) * k + (1 - np.cos(t * angle)) * (k @ k))


def align(blocks, mid, observed, plan, load):
    fps = plan["fps"]
    n = len(mid)
    locked = np.zeros(n, bool)
    for a, b in plan.get("holds", ()):
        locked[a - 1 : b] = True
    for i in plan.get("pins", ()):
        locked[i - 1] = True
    locked[[0, -1]] = True
    for j, (p, r) in enumerate(blocks):
        name = PARTS[j].replace("arm", "wrist").replace("leg", "ankle")
        visible = np.zeros(n, bool)
        uv = np.zeros((n, 2))
        for f, d in observed.items():
            if name in d["uv"] and name not in d.get("discounted", {}):
                visible[f - 1] = True
                uv[f - 1] = d["uv"][name] * [plan["aspect"], 1]
        free = ~(locked | (load[:, j] >= 0.999))
        # Only bridge short occlusions bracketed by reliable endpoints.
        tip = p - r[:, :, 2] - mid
        for a, e in intervals(~visible):
            if not a or e == n or e - a > round(0.21 * fps) or not free[a:e].all():
                continue
            if norm(tip[e] - tip[a - 1]) > min(3.1, 1.0 + 26 * (e - a + 1) / fps):
                continue
            u = np.arange(1, e - a + 1)[:, None] / (e - a + 1)
            chord = tip[a - 1] + u * (tip[e] - tip[a - 1])
            if norm(chord - tip[a:e]).max() < 0.22:
                continue
            tip[a:e] = chord
            for i, w in enumerate(u[:, 0]):
                r[a + i] = between(r[a - 1], r[e], w)
        # Avoid blunting extreme drawings merely because the hand changes course.
        turn = np.zeros(n)
        turn[1:-1] = norm(np.diff(uv, 2, axis=0)) * (visible[:-2] & visible[1:-1] & visible[2:])
        amount = np.clip(1.06 - 16 * turn, 0.08, 1.0) * free
        width = 1.25 / fps if fps < 20 else 0.026
        smoothed = smooth(r, width, fps)
        candidate = (1.0 - amount[:, None, None]) * r + amount[:, None, None] * smoothed
        u, s, v = np.linalg.svd(candidate)
        turn = u @ v
        ok = (s[:, 2] > 0.17) & (np.linalg.det(turn) > 0.999) & free
        r[ok] = turn[ok]
        tip += amount[:, None] * (smooth(tip, width, fps) - tip)
        p[:] = tip + mid + r[:, :, 2]
        p[:, 2] = np.maximum(p[:, 2], np.abs(r[:, 2]) @ HALF)


def ramp(hit, radius):
    """Limit neighbouring changes to an eased ramp. Never increase the input weights."""
    base = hit.copy()
    for k in range(1, radius + 1):
        x = k / radius
        lift = x * x * (3.0 - 2 * x)
        hit[k:] = np.minimum(hit[k:], base[:-k] + lift)
        hit[:-k] = np.minimum(hit[:-k], base[k:] + lift)
