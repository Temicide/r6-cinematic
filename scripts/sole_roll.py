"""One stock leg rolling over a floor print, in stage or world space."""

import math

import numpy as np


def pitch(d):
    """Angle for a two-stud leg swinging one end through a half-stud pivot."""
    u = abs(d)
    if u >= 2.25:
        raise ValueError(
            "The foot cannot reach. Reduce speed, shorten stance or use a faster cycle"
        )
    return math.copysign(
        math.degrees(math.asin((u - 0.5) / math.hypot(2, 0.5)) + math.atan(0.25)), d
    )


def tilted(standing, hip):
    """Roll the leg about the heel until the pelvis passes it, then over the toe.

    standing maps the leg centre in its upright position to world space.
    The same target works on a rotated stage, with a yawed or raised foot.
    """
    d = float((standing[:3, 3] - hip) @ standing[:3, 1])
    theta = math.radians(pitch(d))
    c, s = math.cos(theta), math.sin(theta)
    r = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    edge = np.array([0.0, math.copysign(0.5, -d), -1.0])
    m = standing.copy()
    m[:3, :3] = standing[:3, :3] @ r
    m[:3, 3] += standing[:3, :3] @ (edge - r @ edge)
    return m


def slip(block, standing):
    """Check both ends of the active edge, also detecting twist and side tilt."""
    angle = float(standing[:3, 2] @ block[:3, 1])
    y = math.copysign(0.5, -angle)
    return max(float(np.linalg.norm((block - standing) @ [x, y, -1.0, 1.0])) for x in (-0.5, 0.5))
