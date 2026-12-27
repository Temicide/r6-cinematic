"""Detect a torso assembled from different actors in a busy frame."""

import numpy as np


def inconsistent(order, rows):
    """Retain fast whole-body motion. Look for a split across hip and neck."""
    good = [f for f in order if f in rows]
    if len(good) < max(10, 0.80 * len(order)):
        return False
    q = np.array([[rows[f][0][k] for k in ("hip", "neck")] for f in good])
    q = q * [rows[good[0]][1], 1.0]
    length = np.linalg.norm(q[:, 0] - q[:, 1], axis=1)
    unit = max(0.06, np.median(length))
    jumps = np.linalg.norm(np.diff(q, axis=0), axis=2)
    sudden = (jumps.max(1) > 1.22 * unit) & (jumps.min(1) < 0.42 * unit) & (np.diff(good) == 1)
    stretched = length > 2.06 * unit
    # Require repeated impossible length changes with just one end moving.
    # A lean, a turn or a camera move alone should never switch performers.
    return (
        np.count_nonzero(stretched) >= 2
        and np.count_nonzero(sudden & (stretched[:-1] | stretched[1:])) >= 3
    )


def consistent(order, rows, recovery):
    """Require agreement with separated segments of the original, stable evidence."""
    if not recovery:
        return False
    boxes, found, weak = recovery
    if inconsistent(order, found):
        return False
    match = []
    for i, f in enumerate(order):
        if f not in found or f not in rows:
            continue
        uv, aspect = found[f]
        scale = np.array([aspect, 1.0])
        size = np.linalg.norm((uv["hip"] - uv["neck"]) * scale)
        errors = [np.linalg.norm((uv[k] - rows[f][0][k]) * scale) for k in ("hip", "neck")]
        if max(errors) < 0.44 * size:
            match.append(i)
    return (
        len(match) >= max(5, 0.22 * len(order))
        and np.ptp(match) >= 0.55 * (len(order) - 1)
        and (match[0] < 0.16 * len(order) or match[-1] > 0.84 * len(order))
    )
