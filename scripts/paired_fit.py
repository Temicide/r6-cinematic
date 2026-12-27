"""Keep the two wrists working as one when the chest turns into a paired reach."""

import numpy as np

from capture_rig import separate, HALF, HEAD, CHEST, dot
from capture_support import norm, unit
from turn_wrist import change


def shoulder(chest, block, sign):
    mid, basis = chest
    c, r = block
    anchor = mid + basis @ [sign, 0.0, 0.50]
    local = np.einsum("...ji,...j->...i", r, anchor - c)
    return local - np.clip(local, [-0.5, -0.5, 0.08], [0.5, 0.5, 1.0]), norm(
        local - [0.0, 0.0, 1.0]
    )


def gap(left, right, s1=HALF, s2=HALF):
    c, r = left
    d, q = right
    a, b = np.broadcast_arrays(c, d)
    u, v = np.broadcast_arrays(r, q)
    x, y = (j.reshape(-1, 3) for j in (a, b))
    sep = separate(x, u.reshape(-1, 3, 3), s1, y, v.reshape(-1, 3, 3), s2)
    return sep(x, y)[0].reshape(a.shape[:-1] + (1,))


def portrait(origin, head, direction, allowance):
    """Measure how far a foreground sleeve intrudes on the head in the chosen view.

    Form a plane through the lens, offset on the head by a fraction of a stud
    toward the action. A projected arm can cover the head without touching it.
    The penalty fades out when the sleeve goes behind the head.
    """
    center = head - origin
    view = unit(center)
    depth = norm(center)
    along = unit(direction - dot(direction, view)[:, None] * view)
    normal = unit(along - allowance / np.maximum(depth, 0.1)[:, None] * view)

    def cost(c, r):
        margin = dot(c - origin, normal)
        reach = np.abs(np.einsum("...nji,nj->...ni", r, normal)) @ HALF
        near = np.clip((depth + 0.65 - dot(c - origin, view)) / 0.65, 0.0, 1.0)
        return (near * np.minimum(margin - reach, 0.0))[..., None]

    return cost


def fit(body, origin, rays, apart, fps):
    mid, chest = body[0]
    count = len(mid)
    # Only an action below the face needs this space. Do not move an
    # intentional gesture in front of the eyes just to reveal the head.
    down = np.broadcast_to([0.0, 0.0, -1.0], origin.shape)
    center = body[1][0] - origin
    eye = unit(center)
    below = unit(down - dot(down, eye)[:, None] * eye)
    mask = [
        np.clip((norm(center) * dot(ray, below) - 0.44) / 0.37, 0.0, 1.0)[:, None] for ray in rays
    ]
    face = portrait(origin, body[1][0], down, 0.31)

    def moved(x):
        return [
            (c + y[..., :3], change(y[..., 3:]) @ m)
            for (c, m), y in zip(body[2:4], np.split(x, 2, axis=-1))
        ]

    def local(v):
        return np.einsum("...ni,nij->...nj", v, chest)

    def plus(x):
        return np.maximum(0.0, x)

    def minus(x):
        return np.minimum(0.0, x)

    together = np.clip((0.9 - apart) / 0.43, 0.0, 1.0)[..., None]

    def sample(x, s):
        arms = moved(x)
        terms = [1.15 * x]
        path = [0.50 * x]
        tips = []
        for j, (c, r) in enumerate(arms):
            sign = 1.0 if j == 0 else -1.0
            axis = r[..., 2]
            gt = body[2 + j]
            tip = c - axis
            tips.append(tip)
            v = tip - origin
            delta = v - dot(v, rays[j])[..., None] * rays[j]
            offset = tip - (gt[0] - gt[1][..., 2])
            miss, end = shoulder(body[0], (c, r), sign)
            seam = gap(body[0], (c, r), CHEST)
            upper = gap(body[0], (c + 0.5 * axis, r), CHEST, [0.50, 0.50, 0.50])
            lower = gap(body[0], (c - 0.5 * axis, r), CHEST, [0.50, 0.50, 0.50])
            sole = c[..., 2] - np.abs(r[..., 2, :]) @ HALF
            top = local(c + axis - mid)
            terms.extend(
                [
                    18.0 * mask[j] * face(c, r),
                    7.2 * delta,
                    1.02 * offset,
                    0.87 * (top - [1.16 * sign, 0.0, 0.58]),
                    3.6 * miss,
                    10.0 * plus(end[..., None] - 0.92),
                    18.0 * plus(norm(miss)[..., None] - 0.245),
                    s * (plus(seam + 0.049) + minus(seam + 0.33)),
                    0.96 * s * plus(upper + 0.054),
                    0.54 * s * minus(lower + 0.175),
                    s * minus(sole[..., None] - 0.02),
                    s * minus(gap(body[1], (c, r), HEAD) + 0.08),
                    s * minus(gap(body[4], (c, r)) + 0.105),
                    s * minus(gap(body[5], (c, r)) + 0.105),
                ]
            )
            path.extend([0.83 * offset, 0.63 * local(tip - mid), 0.60 * local(axis)])
        vector = local(tips[0] - tips[1])
        width = norm(vector)[..., None]
        dist = gap(*arms)
        parallel = local(arms[0][1][..., 2] - arms[1][1][..., 2])
        terms.extend(
            [
                s * minus(dist + 0.078),
                together * 8.9 * plus(dist - 0.047),
                together * 5.5 * plus(width - 1.095),
                together * 2.4 * minus(vector[..., :1] - 0.66),
                together * 1.7 * vector[..., 1:],
                together * 1.42 * parallel,
            ]
        )
        path.append(1.33 * vector)
        return np.concatenate(terms, -1), np.concatenate(path, -1)

    return moved(solve(sample, count, 12, fps))


def solve(sample, count, n, fps, *, grounded=False):
    """Damp the next step when small changes switch the contacting corner.

    A loaded leg is non-smooth near a flat foot. Limit each exposure's
    step independently so one tilted block cannot stall the whole path.
    """
    velocity = np.diff(np.eye(count), axis=0)
    accel = np.diff(velocity, axis=0)
    speed = np.clip(fps / 25.0, 0.5, 1.35)
    cost = 1.9 * speed**2 * (velocity.T @ velocity) + 2.3 * speed**4 * (accel.T @ accel)

    def energy(y, t):
        return (y * y).sum((1, 2)) + ((cost @ t) * t).sum((1, 2))

    eps = 1.0e-5
    steps = np.concatenate([np.zeros((1, n)), np.eye(n)])[:, None] * eps
    alpha = np.array([1.0, 0.57, 0.25, 0.11, 0.045])[:, None, None]
    state = np.zeros((count, n))
    damping = 1.0
    for iteration in range(45 if grounded else 32):
        strength = 72.0 * min(1.0, (iteration + 3.0) / 13.0) ** 2
        y, t = sample(state + steps, strength)
        now = energy(y[:1], t[:1])[0]
        base = ((y[1:] - y[0]) / eps).transpose(1, 0, 2)
        time = ((t[1:] - t[0]) / eps).transpose(1, 0, 2)
        g = base @ y[0, :, :, None] + time @ (cost @ t[0])[:, :, None]
        h = (time[:, None] @ time.transpose(0, 2, 1)[None]) * cost[:, :, None, None]
        ix = np.arange(count)
        h[ix, ix] += base @ base.transpose(0, 2, 1) + damping * np.eye(n)
        system = h.transpose(0, 2, 1, 3).reshape(count * n, -1)
        dx = np.linalg.solve(system, -g.ravel()).reshape(count, n)
        if grounded:
            dx *= np.minimum(1.0, 0.34 / np.maximum(norm(dx), 1.0e-7))[:, None]
        else:
            dx *= min(1.0, 0.56 / max(norm(dx).max(), 1.0e-7))
        choices = state + alpha * dx
        costs = energy(*sample(choices, strength))
        best = np.argmin(costs)
        if costs[best] >= now:
            damping = min(13000.0 if grounded else 360.0, damping * 5.0)
            if damping > (5000.0 if grounded else 280) and iteration > 14:
                break
        else:
            state = choices[best]
            if grounded:
                factor = (0.54, 0.86, 1.3, 2.5, 4.0)[best]
                damping = np.clip(damping * factor, 2.0, 1200.0)
            else:
                damping = max(0.02, damping * 0.58)
    return state


def admissible(before, changes, max_shift=1.20):
    """Require the new blocks to fit the same body without introducing a clash."""
    after = before.copy()
    for j, (c, r) in changes.items():
        if not (np.isfinite(c).all() and np.isfinite(r).all()):
            return False
        if np.any(norm(c - before[j][0]) > max_shift):
            return False
        after[j] = c, r
    for j in changes:
        c, r = after[j]
        if np.any(c[:, 2] - abs(r[:, 2, :]) @ HALF < -0.005):
            return False
        join = gap(after[0], after[j], CHEST)
        if join.max() > 0.014 or join.min() < -0.49:
            return False
        if j in (2, 3):
            miss, end = shoulder(after[0], after[j], 1.0 if j == 2 else -1.0)
            if np.any((norm(miss) > 0.46) | ((norm(miss) > 0.25) & (end > 1.08))):
                return False
        for k in range(1, 6):
            if j == k:
                continue
            half = HEAD if k == 1 else HALF
            new = gap(after[k], after[j], half)
            if new.min() < -0.165 and np.any(
                new < np.minimum(-0.165, gap(before[k], before[j], half) - 0.001)
            ):
                return False
    return True


def endpoints(samples, ticks, keys):
    """Match rig.play at either end of an incomplete channel, for clearance checks only.

    A hidden first wrist has no ray. The first key still controls the
    actual block until the next key. Never fill a gap between two readings.
    """
    from landmarks import CHAINS

    rows = {t: samples[t].copy() for t in ticks}
    for part in keys:
        observed = [t for t in ticks if part in samples[t]]
        if not observed:
            continue
        for f in ticks:
            if observed[0] <= f <= observed[-1]:
                continue
            q = samples[observed[0] if f < observed[0] else observed[-1]]
            for key in (part, part + "_shift", CHAINS[part][1]):
                if key in q:
                    rows[f][key] = q[key]
    return rows


class Drawings:
    """Apply a physical edit to exposed poses on either native rig. Keep the camera fixed."""

    def __init__(self, group, samples, observed, plan, feet, classic):
        from played_arc import LIMBS
        from seating import classic_pose, portable_pose

        self.keys = ("torso", "head", *LIMBS)
        self.classic = classic
        if classic:
            self.pose = lambda row: classic_pose(row, feet)
        else:
            from body import Actor

            actor = Actor("Fit", {"keys": {"1": {"hip": 2.0}}, "feet": feet}, 2, False, [])
            self.pose = lambda row: portable_pose(row, actor)
        repeated = {f for a, b in plan.get("holds", ()) for f in range(a + 1, b + 1)}
        self.ticks = [f for f in group if f not in repeated]
        self.data = [observed[f] for f in self.ticks]
        self.aspect = plan["aspect"]
        self.origins = np.array([d["projection"][:3] for d in self.data])
        preview = endpoints(samples, self.ticks, self.keys[2:]) if classic else samples
        src = [self.pose(preview[f]) for f in self.ticks]
        self.body = []
        if self.ticks and all(set(self.keys) <= q.keys() for q in src):
            self.body = [
                tuple(np.stack([q[k][j] for q in src]) for j in range(2)) for k in self.keys
            ]

    def ray(self, key):
        from camera_reach import sightline

        return np.array(
            [sightline(d["projection"], self.aspect, d["uv"][key])[0] for d in self.data]
        )

    def update(self, samples, changes, *, max_shift=1.20):
        from recorded_motion import limb

        if not admissible(self.body, changes, max_shift):
            return False
        rows = {}
        for i, f in enumerate(self.ticks):
            row = samples[f].copy()
            for j, (c, r) in changes.items():
                part = self.keys[j]
                local = r[i] if self.classic or j >= 4 else self.body[0][1][i].T @ r[i]
                row[part] = limb(local, 1 if j in (2, 4) else -1, row[part])
                row[part + "_shift"] = np.zeros(3)
                # Offset is applied before the floor constraint. Use the
                # unconstrained centre and then check the actual result.
                raw = row
                if not self.classic and j >= 4:
                    raw = row.copy()
                    raw.pop(part.split("_")[0] + "_clearance", None)
                row[part + "_shift"] = c[i] - self.pose(raw)[part][0]
                if self.classic and norm(row[part + "_shift"]) > 1.35:
                    # Keep the desired rigid block and use a shorter guide
                    # offset on a sharply folded shoulder.
                    from landmarks import CHAINS

                    guide = CHAINS[part][1]
                    trial = dict(row)
                    trial[guide] = np.r_[row[part][:2], 1.0]
                    trial[part + "_shift"] = np.zeros(3)
                    trial[part + "_shift"] = c[i] - self.pose(trial)[part][0]
                    if norm(trial[part + "_shift"]) < norm(row[part + "_shift"]):
                        row = trial
                actual, rot = self.pose(row)[part]
                if (
                    norm(row[part + "_shift"]) > 1.65
                    or norm(actual - c[i]) > 1.0e-4
                    or not np.allclose(rot, r[i], rtol=0.0, atol=1.0e-4)
                ):
                    return False
            rows[f] = row
        samples.update(rows)
        for j, p in changes.items():
            self.body[j] = p
        return True
