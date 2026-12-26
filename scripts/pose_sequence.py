"""Pick a continuous sequence of *whole* R6 pose hypotheses in one shot."""

import numpy as np


def choose(ticks, observations, aspect, fps):
    """A second-order path through competing crops, with a robust speed and acceleration cost.

    The actor's image translation is common to all candidates for a frame.
    Subtract that translation before testing the limb motion. A quick strike
    costs less than several consecutive reversals. No observation is averaged
    with a different frame or a different person's pose.
    """
    q, sd, peak, valid = observations
    n, k = q.shape[:2]
    xy = q * [aspect, 1.0]
    spine = xy[:, :, 1] - xy[:, :, 0]
    span = max(0.055, np.median(np.linalg.norm(spine, axis=2)))
    rel = (xy - np.median(xy[:, :, :2, :], axis=(1, 2), keepdims=True)) / span
    # Agreement between crops is more useful than a single high logit.
    votes = np.zeros_like(sd)
    for j in range(k):
        d = rel - rel[:, j : j + 1]
        votes += np.exp(-0.5 * np.sum(d**2, axis=-1) / 0.21**2) * valid[:, j, None, None]
    votes /= np.maximum(1, valid.sum(1))[:, None, None]
    w = np.array([0.8, 0.8, 0.7, 1.1, 1.1, 1.1, 1.1, 0.75, 1, 0.75, 1])
    cost = (
        -np.log(votes + 0.12)
        + 0.4 * np.log(np.maximum(0.06, sd / span))
        - 0.16 * np.log(peak + 0.02)
    )
    one = np.where(valid, (cost * w).sum(-1), np.inf)
    if n == 1:
        return [one[0].argmin()]
    prev = one[0]
    last = None
    links = []
    for i in range(1, n):
        dt = ticks[i] - ticks[i - 1]
        v = (rel[i, None] - rel[i - 1, :, None]) / dt * np.clip(fps / 24, 0.5, 2)
        change = 0.36 * (np.log1p(np.sum(v**2, axis=-1) / 0.27**2) * w).sum(-1)
        if i == 1:
            prev = prev[:, None] + change + one[i]
        else:
            dv = (v[None] - last[:, :, None]) * 2 / (ticks[i] - ticks[i - 2])
            accel = 0.42 * (np.log1p(np.sum(dv**2, axis=-1) / 0.18**2) * w).sum(-1)
            possible = prev[:, :, None] + accel
            links.append(possible.argmin(0))
            prev = possible.min(0) + change + one[i]
        last = v
    a, b = np.unravel_index(prev.argmin(), prev.shape)
    path = [b, a]
    for ptr in reversed(links):
        a, b = ptr[a, b], a
        path.append(a)
    return list(reversed(path))
