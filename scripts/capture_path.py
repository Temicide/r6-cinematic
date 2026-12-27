"""Keep the motion clear between recorded drawings. Preserve all delivery keys."""

from itertools import combinations

import numpy as np

from capture_rig import separate
from capture_support import norm
from played_arc import LIMBS, HALVES

PARTS = ("torso", "head", *LIMBS)


class ContactPath:
    """Loaded tips, including palms, on a measured performance's interval clock."""

    def __init__(self, spec, n):
        if type(spec) is not dict or set(spec) != {"floor", "contacts", "seated"}:
            raise ValueError("Use floor, contacts and seated for an articulated recording")
        self.ground = spec["floor"]
        if (
            type(self.ground) is not bool
            or type(spec["contacts"]) is not list
            or type(spec["seated"]) is not list
        ):
            raise ValueError("Use a Boolean ground flag and lists of supports")
        self.fixed = np.zeros((n - 1, 6), bool)
        self.pin = np.zeros((n - 1, 6, 2))
        self.seated = np.zeros(n - 1, bool)
        self.cache = None

        def bounds(q):
            if not isinstance(q, dict) or not {"from", "to"} <= q.keys():
                raise ValueError("Expected an inclusive contact range")
            a, b = q["from"], q["to"]
            if type(a) is not int or type(b) is not int or not 1 <= a <= b <= n:
                raise ValueError("Support range outside the recording")
            return slice(a - 1, b - 1)

        if not self.ground and (spec["contacts"] or spec["seated"]):
            raise ValueError("A free take cannot have ground contacts")
        for q in spec["seated"]:
            self.seated[bounds(q)] = True
        for q in spec["contacts"]:
            where = bounds(q)
            if q.get("part") not in LIMBS or set(q) != {"from", "to", "part", "at"}:
                raise ValueError("Use a limb and a horizontal contact point")
            j = PARTS.index(q["part"])
            at = np.asarray(q["at"], dtype=float)
            if at.shape != (2,) or not np.isfinite(at).all() or self.fixed[where, j].any():
                raise ValueError("Invalid or overlapping contact point")
            self.fixed[where, j] = True
            self.pin[where, j] = at

    def shifts(self, poses, indices, stage=None):
        """Project translations, retaining rotations and locked prints.

        Input is a batch of actual intervening rigid matrices. A crossing at
        the ends is a pose problem. Never hide it by changing a drawing here.
        """
        stage = np.eye(4) if stage is None else stage
        z0 = stage[2, 3]
        orig = poses[:, :, :3, 3]
        turn = poses[:, :, :3, :3]
        centres = orig.copy()
        fixed = self.fixed[indices]
        pins = self.pin[indices] @ stage[:2, :2].T + stage[:2, 3]
        bottom = np.sum(np.abs(turn[:, :, 2, :]) * HALVES, axis=-1) + z0
        if self.ground:
            rise = (bottom[:, :2] - centres[:, :2, 2]).max(axis=1)
            rise = np.where(self.seated[indices], rise, np.maximum(0.0, rise))
            centres[:, :, 2] += rise[:, None]
            centres[:, :, :2] = np.where(
                fixed[:, :, None], pins + turn[:, :, :2, 2], centres[:, :, :2]
            )
            centres[:, :, 2] = np.where(fixed, bottom, np.maximum(centres[:, :, 2], bottom))

        def test(j, k):
            return separate(
                centres[:, j], turn[:, j], HALVES[j], centres[:, k], turn[:, k], HALVES[k]
            )

        peers = [(j, k, test(j, k)) for j, k in combinations(range(1, 6), 2)]
        chest = [(j, test(0, j)) for j in range(2, 6)]
        # A planted foot sweeps a curved path at its hip as it rolls.
        # The straight chord of the chest can cut through that hip halfway.
        # For a single support, let the body follow a small arc around it.
        # The load, keyed silhouettes and exact foot orientation stay fixed.
        if len(orig) % 3 == 0 and self.ground:
            single = (fixed.sum(1) == 1) & ~self.seated[indices]
            for j, query in chest:
                if j < 4:
                    continue
                gap, d = query(centres[:, 0], centres[:, j])
                hits = np.flatnonzero((gap < -0.608) & fixed[:, j] & single)
                for group in np.unique(hits // 3):
                    rows = slice(group * 3, group * 3 + 3)
                    arc = np.array([0.75, 1.0, 0.75])
                    cost = (-0.594 - gap[rows]) / arc
                    # Fit one curved displacement to all three separating
                    # planes. During a roll the closest face can change.
                    delta = np.zeros(3)
                    axes = -d[rows]
                    for _ in range(6):
                        need = cost - axes @ delta
                        k = need.argmax()
                        if need[k] < 0.0001:
                            break
                        delta += axes[k] * need[k]
                    if norm(delta) > 0.165:
                        continue
                    step = arc[:, None, None] * delta
                    trial = centres[rows] + step * (~fixed[rows])[..., None]
                    trial[:, :, 2] = np.maximum(trial[:, :, 2], bottom[rows])
                    if norm(trial - orig[rows]).max() < 0.635:
                        centres[rows] = trial
        if self.ground:
            meet_support(centres, bottom, fixed, self.seated[indices], chest)
        load = fixed.copy()
        load[:, :2] = True
        # A low finger or toe can be a consequence of the crossing repair.
        # Re-project the floor at each iteration. Stop when the sample is clear.
        for _ in range(12):
            moved = False
            for j, k, query in peers:
                a, b = centres[:, j], centres[:, k]
                gap, d = query(a, b)
                hit = (gap < -0.174) & ~(load[:, j] & load[:, k])
                if not hit.any():
                    continue
                moved = True
                ratio = np.where(load[:, j], 0.0, np.where(load[:, k], 1.0, 0.5))
                delta = d[hit] * (-0.172 - gap[hit, None])
                a[hit] -= ratio[hit, None] * delta
                b[hit] += (1 - ratio[hit, None]) * delta
            for j, query in chest:
                a, b = centres[:, 0], centres[:, j]
                gap, d = query(a, b)
                # A compressed thigh in a contact pose can overlap the lower
                # chest intentionally. Correct crossings between free limbs here.
                hit = ((gap > 0.021) | (gap < -0.575)) & ~load[:, j]
                if not hit.any():
                    continue
                moved = True
                b[hit] -= d[hit] * (gap[hit, None] - np.clip(gap[hit, None], -0.568, 0.016))
            if not moved:
                break
            if self.ground:
                centres[:, :, 2] = np.maximum(centres[:, :, 2], bottom)
        conflicts = np.zeros_like(fixed)
        for j, k, query in peers:
            hit = query(centres[:, j], centres[:, k])[0] < -0.179
            conflicts[:, j] |= hit
            conflicts[:, k] |= hit
        for j, query in chest:
            g = query(centres[:, 0], centres[:, j])[0]
            conflicts[:, j] |= (g < -0.61) | (g > 0.034)
        if (conflicts & ~load).any():
            recover(centres, turn, orig, bottom if self.ground else None, load, conflicts)
        fair_arc(centres, turn, orig, bottom if self.ground else None, load)
        delta = centres - orig
        if not np.isfinite(delta).all() or np.max(norm(delta)) > 0.65:
            raise ValueError(
                "The recorded contact no longer fits its keys. Review the support and adjacent poses."
            )
        return delta

    def at(self, actor, frame, u):
        """Share a single calculation across Blender, the review and export."""
        sub = round(u * 4)
        if not 1 <= sub <= 3 or abs(u * 4 - sub) > 1.0e-6:
            return actor.evaluate(frame + 1 + u)[0]
        if self.cache is None:
            count = len(self.fixed)
            values = np.empty((count * 3, 6, 4, 4))
            for i in range(count * 3):
                row = actor.evaluate(i // 3 + 1 + (i % 3 + 1) * 0.25)[0]
                for j, part in enumerate(PARTS):
                    values[i, j] = row[part]
            # Bound geometry scratch space even if the take is long.
            for start in range(0, len(values), 480):
                batch = values[start : start + 480]
                offset = self.shifts(batch, np.arange(start, start + len(batch)) // 3, actor.stage)
                batch[:, :, :3, 3] += offset
            self.cache = values
        return dict(zip(PARTS, self.cache[frame * 3 + sub - 1].copy()))


def recover(c, turn, original, floor, load, conflicts):
    """When local separation alternates between two obstacles, test both at once.

    Only free limbs and failed samples are eligible. Reject a larger
    correction if it would displace a protected contact or detach the limb.
    """
    from capture_rig import signed

    rays = np.arange(80)
    theta = 2.3999632297 * rays
    h = 1 - (2 * rays + 1) / len(rays)
    extent = np.sqrt(1 - h**2)
    axes = np.vstack(
        (np.eye(3), -np.eye(3), np.c_[extent * np.cos(theta), extent * np.sin(theta), h])
    )
    delta = (
        axes[:, None]
        * np.array([0.016, 0.035, 0.065, 0.094, 0.139, 0.21, 0.31, 0.42, 0.54, 0.63])[None, :, None]
    ).reshape(-1, 3)
    for i, j in zip(*np.nonzero(conflicts & ~load)):
        x = c[i, j]
        start = original[i, j]
        parts = c[i]
        rot = turn[i]
        # Include the current solution and the unaltered interpolation.
        options = np.vstack((x, start, x + delta, start + delta))
        if floor is not None:
            options[:, 2] = np.maximum(options[:, 2], floor[i, j])

        def gap(k):
            return signed(parts[k], rot[k], HALVES[k], options, rot[j], HALVES[j])

        body = gap(0)
        peer = np.min([gap(k) for k in range(1, 6) if k != j], axis=0)
        errors = (
            4.0 * np.maximum(body - 0.018, 0.0) ** 2
            + np.maximum(-0.589 - body, 0.0) ** 2
            + 3.0 * np.maximum(-0.17 - peer, 0.0) ** 2
        )
        move = norm(options - start)
        price = 2600.0 * errors + move**2 + 0.25 * norm(options - x) ** 2
        price[(move > 0.64) | (body > 0.035) | (peer < -0.180) | (body < -0.611)] = np.inf
        k = price.argmin()
        if np.isfinite(price[k]) and errors[k] < errors[0]:
            x[:] = options[k]


def fair_arc(c, u, raw, floor, fixed):
    """Find a smooth triplet of translations when heading around a rigid obstacle.

    The exact sampled rotations and both surrounding drawings stay intact.
    A minimum correction at one instant can throw the next correction to
    the opposite side of a contact. Compare entire paths before accepting.
    """
    from capture_rig import signed

    if len(raw) % 3:
        return
    offset = (c - raw).reshape(-1, 3, 6, 3)
    risk = norm(offset).max(axis=1)
    starts = np.argwhere((risk > 0.14) & ~fixed[::3])
    if len(starts) == 0:
        return
    rays = np.arange(148)
    theta = 2.3999632297 * rays
    h = 1 - (2 * rays + 1) / len(rays)
    r = np.sqrt(1 - h * h)
    axes = np.vstack((np.eye(3), -np.eye(3), np.c_[r * np.cos(theta), r * np.sin(theta), h]))
    extra = (
        axes[:, None]
        * np.array([0.04, 0.075, 0.105, 0.14, 0.18, 0.235, 0.30, 0.37, 0.45, 0.52, 0.58, 0.64])[
            None, :, None
        ]
    ).reshape(-1, 3)
    for a, j in starts:
        prev = np.zeros((1, 3))
        fee = np.zeros(1)
        trace = []
        old = offset[a, :, j]
        curve = np.vstack((np.zeros(3), old, np.zeros(3)))
        tween = 0.5 * (curve[:-2] + curve[2:])
        for t in range(3):
            i = a * 3 + t
            x = raw[i, j]
            change = np.vstack((old[t], np.zeros(3), tween[t], old, old * 0.7, old * 0.5, extra))
            options = x + change
            if floor is not None:
                options[:, 2] = np.maximum(options[:, 2], floor[i, j])

            def gap(k):
                return signed(c[i, k], u[i, k], HALVES[k], options, u[i, j], HALVES[j])

            body = gap(0)
            peer = np.min([gap(k) for k in range(1, 6) if k != j], axis=0)
            delta = options - x
            length = norm(delta)
            allow = (
                (peer >= min(-0.179, peer[0] - 1.0e-8))
                & (body <= max(0.034, body[0] + 1.0e-8))
                & (body > -0.608)
                & (length < 0.644)
            )
            if not allow[0]:
                break
            order = np.flatnonzero(allow)
            score = 0.1 * length**2 + 0.21 * norm(delta - tween[t]) ** 2
            score += (
                8 * np.maximum(-0.173 - peer, 0) ** 2
                + 6 * np.maximum(-0.576 - body, 0) ** 2
                + 8 * np.maximum(body - 0.014, 0) ** 2
            )
            best = order[np.argsort(score[order])]
            _, cells = np.unique(np.rint(delta[best] * 13), axis=0, return_index=True)
            keep = np.unique(np.r_[0, best[:36], best[np.sort(cells)[:106]]])
            candidates = delta[keep]
            speed = norm(candidates[:, None] - prev)
            cost = fee[None] + speed**2 + 5 * np.maximum(0.0, speed - 0.09) ** 2
            fee = score[keep] + cost.min(1)
            back = cost.argmin(1)
            trace.append((candidates, back))
            prev = candidates
        else:
            last = norm(prev)
            k = (fee + last**2 + 5 * np.maximum(last - 0.09, 0) ** 2).argmin()
            trial = np.empty_like(old)
            for t in (2, 1, 0):
                candidate, back = trace[t]
                trial[t] = candidate[k]
                k = back[k]

            def metric(points):
                speed = np.diff(np.vstack((np.zeros(3), points, np.zeros(3))), axis=0)
                return norm(speed).max() + 0.44 * norm(np.diff(speed, axis=0)).max()

            if metric(trial) + 0.002 < metric(old):
                c[3 * a : 3 * a + 3, j] = raw[3 * a : 3 * a + 3, j] + trial


def meet_support(centres, bottom, fixed, seated, chest):
    """Lift or lower a double-supported body around a rolling hip.

    A sole rotated up to the ankle may leave the chest above it in
    between keys. Move only the free parts along one short smooth arc.
    The chord is unchanged at both keys. Keep all planted tips exact.
    """
    if len(fixed) % 3:
        return
    support = fixed[:, 4:] & ~seated[:, None]
    risk = np.zeros(len(fixed), bool)
    planes = []
    for j, query in chest:
        if j < 4:
            continue
        g, d = query(centres[:, 0], centres[:, j])
        active = support[:, j - 4]
        risk |= active & ((g > 0.030) | (g < -0.605))
        planes.append((active, g, d))
    arc = np.array([0.75, 1.0, 0.75])
    for group in np.unique(np.flatnonzero(risk) // 3):
        rows = slice(group * 3, group * 3 + 3)
        if fixed[rows, 2:4].any():
            continue
        error = []
        normal = []
        for active, g, d in planes:
            enabled = active[rows]
            if not enabled.any():
                continue
            # The positive axis points from torso to thigh. Move the
            # torso toward the thigh to close a seam or away to open it.
            for sign, limit in ((1.0, 0.018), (-1.0, 0.584)):
                error.extend(((sign * g[rows] - limit) / arc)[enabled])
                normal.extend(sign * d[rows][enabled])
        direction = np.asarray(normal)
        need = np.asarray(error)
        delta = np.zeros(3)
        for _ in range(10):
            miss = need - direction @ delta
            k = miss.argmax()
            if miss[k] < 1.0e-5:
                break
            delta += miss[k] * direction[k]
        if norm(delta) > 0.105 or np.max(need - direction @ delta) > 0.003:
            continue
        moved = centres[rows] + arc[:, None, None] * delta * (~fixed[rows])[..., None]
        if np.min(moved[:, :2, 2] - bottom[rows, :2]) < -0.0001:
            continue
        moved[:, :, 2] = np.maximum(moved[:, :, 2], bottom[rows])
        centres[rows] = moved
