"""Give editable Blender channels the same in-betweens as the game sampling grid."""

from collections import defaultdict

import numpy as np

# The horizontal handles sit at thirds, so time is linear in the Bezier parameter.
U = np.array([0.25, 0.5, 0.75])
V = 1 - U
BASIS = np.column_stack((V**3, 3 * U * V**2, 3 * U**2 * V, U**3))
CONTROL = np.linalg.pinv(BASIS[:, 1:3])


def handles(f, y, tolerance):
    """Fit two handles. Split only a bend that needs an extra breakdown."""
    a, p, m, q, b = y
    u, v = CONTROL @ (y[1:4] - a * V**3 - b * U**3)
    if np.max(abs(BASIS @ [a, u, v, b] - y[1:4])) <= tolerance:
        return [(f, f + 1, u, v)]
    # Keep equal slopes at the inserted half frame. Each half then passes
    # through its quarter drawing. A real reversal has a flat tangent.
    d = (q - p) / 3 if (q - m) * (m - p) > 0 else 0
    return [
        (f, f + 0.5, (8 * p - a - m) / 3 - m + d, m - d),
        (f + 0.5, f + 1, m + d, (8 * q - m - b) / 3 - m - d),
    ]


class Guide:
    """Quarter-frame targets in local bone space. Retain the keyed quaternion sign."""

    def __init__(self):
        self.rows = defaultdict(dict)

    def put(self, path, frame, values):
        self.rows[path][frame] = np.asarray(values)

    def transform(self, prefix, f, matrices, start):
        rotations = [m.to_quaternion() for m in matrices]
        for q in rotations:
            if q.dot(start) < 0:
                q.negate()
        self.put(prefix + "rotation_quaternion", f, [tuple(q) for q in rotations])
        self.put(prefix + "location", f, [tuple(m.translation) for m in matrices])

    def apply(self, curves):
        for c in curves:
            rows = self.rows.get(c.data_path)
            if not rows:
                continue
            keys = c.keyframe_points
            values = {k.co.x: k.co.y for k in keys}
            spans = []
            tol = 4e-6 if c.data_path.endswith("quaternion") else 2e-5
            for f, samples in rows.items():
                if f not in values or f + 1 not in values:
                    continue
                y = np.array([values[f], *samples[:, c.array_index], values[f + 1]])
                if np.ptp(y) < 2e-7:
                    continue
                parts = handles(f, y, tol)
                if len(parts) == 2:
                    keys.insert(f + 0.5, float(y[2]), options={"FAST"})
                spans.extend(parts)
            if not spans:
                continue
            c.update()
            points = {k.co.x: k for k in keys}
            for first, last, right, left in spans:
                a, b = points[first], points[last]
                # Blender can recompute a free outgoing handle when the
                # incoming handle is still automatic after an exposed drawing.
                # Freeze the unused side before assigning the measured slope.
                if a.handle_left_type.startswith("AUTO"):
                    a.handle_left_type = "FREE"
                if b.handle_right_type.startswith("AUTO"):
                    b.handle_right_type = "FREE"
                a.interpolation = "BEZIER"
                a.handle_right_type = b.handle_left_type = "FREE"
                dt = (last - first) / 3
                a.handle_right = (first + dt, right)
                b.handle_left = (last - dt, left)
            c.update()
