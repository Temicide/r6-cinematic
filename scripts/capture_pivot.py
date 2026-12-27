"""Adjust loaded limbs around fixed prints. Keep the actor's original momentum."""

import numpy as np

from capture_support import norm, intervals, smooth
from played_arc import HALVES

CHEST, HEAD, HALF = HALVES[:3]


def pivots():
    """Short-arc changes of direction without inventing a twist."""
    angle = np.repeat(np.deg2rad([4, 8, 12, 17, 23, 29, 36, 44, 53, 63]), 16)
    phi = np.tile(np.arange(16) * np.pi / 8, 10)
    line = np.c_[np.cos(phi), np.sin(phi), np.zeros(len(phi))]
    z = np.array([0.0, 0.0, 1.0])
    skew = line[:, :, None] * z - z[None, :, None] * line[:, None, :]
    turn = (
        np.eye(3)
        + np.sin(angle)[:, None, None] * skew
        + (1.0 - np.cos(angle))[:, None, None] * (skew @ skew)
    )
    return np.concatenate((np.eye(3)[None], turn))


def align(mid, chest, crown, head, blocks, locked, fps, tolerance=0.045):
    """Roll a compressed block about the loaded end.

    Test nearby angles, then trace the whole local interval before changing any
    keys. Avoid jumping from one side of a shoulder or a thigh to the other.
    """
    from capture_rig import separate, proper

    variations = pivots()
    for j in (0, 1, 2, 3):
        c, r = blocks[j]
        old = r.copy()
        original = c.copy()
        gap = separate(mid, chest, CHEST, c, r, HALF)(mid, c)[0]
        # In a supported roll the folded leg needs its original range.
        # Leave room for the passing thigh and for the hand taking weight.
        depth_limit = np.full(len(mid), 0.59)
        if j < 2:
            near = locked[:, 2:].any(1)
            width = max(1, round(fps * 0.16))
            for shift in range(1, width + 1):
                near[shift:] |= locked[:-shift, 2:].any(1)
                near[:-shift] |= locked[shift:, 2:].any(1)
            depth_limit[~near] = 0.454
        bad = (gap < -depth_limit) | (gap > tolerance)
        other = [(a, b, HALF) for k, (a, b) in enumerate(blocks) if k != j] + [(crown, head, HEAD)]
        for a, b, size in other:
            bad |= separate(a, b, size, c, r, HALF)(a, c)[0] < -0.149
        bad &= locked[:, j]
        if not bad.any():
            continue
        active = bad.copy()
        for k in range(1, max(4, round(0.18 * fps))):
            active[k:] |= bad[:-k]
            active[:-k] |= bad[k:]
        active &= locked[:, j]

        # Evaluate candidates in batches to limit memory for a long dance.
        def assess(frames):
            count = len(frames)
            orientations = r[frames, None] @ variations
            rot = orientations.reshape(-1, 3, 3)
            loc = (c[frames, None, :] + orientations[:, :, :, 2] - r[frames, None, :, 2]).reshape(
                -1, 3
            )
            loc[:, 2] = abs(rot[:, 2]) @ HALF

            def distance(a, b, size):
                u = np.repeat(b[frames], len(variations), 0)
                x = np.repeat(a[frames], len(variations), 0)
                return separate(x, u, size, loc, rot, HALF)(x, loc)[0].reshape(count, -1)

            principal = distance(mid, chest, CHEST)
            depth = np.maximum(-(depth_limit[frames, None] - 0.11) - principal, 0.0)
            separation = np.maximum(principal + 0.014, 0.0)
            overlap = np.zeros_like(principal)
            for a, b, size in other:
                overlap += np.maximum(-0.122 - distance(a, b, size), 0.0)
            # Keep the upper end near the correct edge of the chest.
            side = 1 if j % 2 == 0 else -1
            edge = [0.52 * side, 0.0, -0.90] if j < 2 else [1.16 * side, 0.0, 0.72]
            seam = mid[frames] + chest[frames] @ edge
            upper = loc.reshape(count, -1, 3) + orientations[:, :, :, 2]
            dy = orientations[:, :, :, 2] - r[frames, None, :, 2]
            cost = (
                2.0 * norm(dy) ** 2
                + 0.27 * norm(upper - seam[:, None]) ** 2
                + 34.0 * depth**2
                + 1400.0 * np.maximum(depth - 0.085, 0.0) ** 2
                + 6000.0 * separation**2
                + 1300.0 * overlap**2
            )
            # Retain the original as an option even when it ranks far below
            # a promising but unreachable change.
            keep = np.argpartition(cost, 51, axis=1)[:, :51]
            keep = np.column_stack([np.zeros(count, dtype=int), keep])
            ix = np.arange(count)[:, None]
            return (
                cost[ix, keep],
                dy[ix, keep],
                orientations[ix, keep],
                loc.reshape(count, -1, 3)[ix, keep],
            )

        for lo, hi in intervals(active):
            prev = np.zeros((1, 3))
            cost = np.zeros(1)
            trace = []

            def resistance(delta):
                # Resist an added angular snap around the same print.
                # Keep rapid rotations that already belong to the source.
                magnitude = norm(delta) * (fps / 24.0)
                return 18.0 * magnitude**2 + 340.0 * np.maximum(magnitude - 0.19, 0.0) ** 2

            for start in range(lo, hi, 48):
                data = assess(np.arange(start, min(hi, start + 48)))
                for price, offset, ori, centre in zip(*data):
                    edges = cost[None, :] + resistance(offset[:, None] - prev)
                    if not trace and lo == 0:
                        edges[:] = 0.0
                    back = edges.argmin(1)
                    cost = price + edges.min(1)
                    trace.append((back, ori, centre))
                    prev = offset
            if hi < len(c):
                cost += resistance(prev)
            k = cost.argmin()
            for i in reversed(range(lo, hi)):
                back, ori, centre = trace[i - lo]
                r[i] = ori[k]
                c[i] = centre[k]
                k = back[k]

        # Filter the small change, never the mocap. Keep the sole on its
        # measured print, and only adopt a smoothed pivot if it still fits.
        offsets = smooth(r - old, 0.055, fps)
        fitted = separate(mid, chest, CHEST, c, r, HALF)(mid, c)[0]
        for t in (1.0, 0.55, 0.26):
            trial = proper((1.0 - t) * r + t * (old + offsets))
            point = original + trial[:, :, 2] - old[:, :, 2]
            point[:, 2] = abs(trial[:, 2]) @ HALF
            offset = separate(mid, chest, CHEST, point, trial, HALF)(mid, point)[0]
            allow = (
                (offset > np.minimum(fitted - 0.005, -depth_limit - 0.002))
                & (offset < 0.01)
                & active
            )
            for a, b, size in other:
                allow &= separate(a, b, size, point, trial, HALF)(a, point)[0] > -0.154
            r[allow] = trial[allow]
            c[allow] = point[allow]
            active[allow] = False


def relocate(stage, mid, chest, crown, head, blocks, locks, locked, desired):
    """Find one reachable plant for a compressed stance after pivoting.

    The same offset must work for every pose sharing that support. A smaller
    penetration on one drawing cannot justify a foot sliding in the next.
    """
    from capture_rig import separate, signed, PARTS

    def move(j, a, e, pin, note):
        c, r = blocks[j]
        others = [(x, v, HALF) for k, (x, v) in enumerate(blocks) if k != j] + [(crown, head, HEAD)]

        def track(x, u, size):
            args = x[a:e], u[a:e], size, c[a:e], r[a:e], HALF
            return separate(*args)(args[0], args[3])[0]

        torso = track(mid, chest, CHEST)
        peer = np.min([track(*part) for part in others], axis=0)
        if peer.min() > -0.198 and torso.min() > -0.605 and torso.max() < 0.044:
            return
        limit = 0.83 if j < 2 else 0.65
        index = np.arange(24) * np.pi / 12
        rays = np.stack((np.cos(index), np.sin(index)), axis=-1)
        ref = np.array(note.get("measured", note["at"]))
        start = pin.copy()
        centre = np.zeros(2)
        for radius in (limit, 0.09):
            grid = np.vstack(
                (
                    np.zeros(2),
                    centre,
                    centre
                    + (rays[:, None] * np.linspace(radius / 8, radius, 8)[None, :, None]).reshape(
                        -1, 2
                    ),
                )
            )
            grid = grid[norm(grid) < limit + 0.001]
            shift = np.c_[grid, np.zeros(len(grid))]
            worst = np.zeros(len(grid))
            mean = np.zeros(len(grid))
            for f in range(a, e):

                def value(x, u, d):
                    return signed(x[f], u[f], d, c[f] + shift, r[f], HALF)

                g = value(mid, chest, CHEST)
                limit_gap = 6.0 * np.maximum(g + 0.015, 0.0)
                depth = np.maximum(-0.553 - g, 0.0)
                overlap = np.maximum(
                    -0.145 - np.min([value(*entry) for entry in others], axis=0), 0.0
                )
                cost = limit_gap**2 + depth**2 + 2.2 * overlap**2
                worst = np.maximum(worst, cost)
                mean += cost / (e - a)
            price = (
                1400 * worst
                + 380 * mean
                + 1.2 * norm(grid) ** 2
                + 0.25 * norm(start + grid - ref) ** 2
            )
            k = price.argmin()
            if worst[k] > worst[0] * 0.86:
                return
            centre = grid[k]

        if norm(centre) < 0.005:
            return
        pin += centre
        pad = max(1, round(stage.fps * 0.145))
        low = max(0, a - pad)
        high = min(e + pad, len(mid))
        # Do not spill across another contact on this limb.
        before = np.flatnonzero(locked[low:a, j])
        after = np.flatnonzero(locked[e:high, j])
        if len(before):
            low += int(before[-1]) + 1
        if len(after):
            high = e + int(after[0])
        weight = np.r_[
            np.linspace(0.0, 1.0, a - low + 2)[1:-1],
            np.ones(e - a),
            np.linspace(1.0, 0.0, high - e + 2)[1:-1],
        ]
        delta = (weight**2 * (3 - 2 * weight))[:, None] * centre
        c[low:high, :2] += delta
        desired[j][low:high, :2] += delta
        stage.adjustments.append(
            dict(
                part=PARTS[j],
                start=a + 1,
                end=e,
                reason="compressed support",
                shift=centre.round(5).tolist(),
            )
        )

    for event in locks:
        move(*event)


def reseat(centres, turns, fixed, grounded):
    """Try a slight turn before letting a trapped block cut through another.

    Only visit a failed pose. A loaded limb can turn about its fixed print,
    while a passing limb can also shift. Keep the smallest change that fits.
    """
    from capture_rig import separate

    def query(x, u, half, p, rot):
        a = np.broadcast_to(x, p.shape)
        r = np.broadcast_to(u, rot.shape)
        return separate(a, r, half, p, rot, HALF)

    count = len(centres)
    variants = pivots()[:81]
    # Rolling a rectangular profile can be enough to clear the temple
    # without changing the tip of a raised hand.
    angles = np.radians([0, -5, 5, -11, 11, -17, 17])
    roll = np.array(
        [[[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]] for t in angles]
    )
    candidates = (variants[:, None] @ roll).reshape(-1, 3, 3)

    def project(i, j):
        x, r = centres[i, j], turns[i, j]
        locked = fixed[i, j]
        v = r @ candidates
        p = x + v[:, :, 2] - r[:, 2]
        if not locked:
            p = np.concatenate((p, np.broadcast_to(x, p.shape), 2 * x - p))
            v = np.tile(v, (3, 1, 1))
        floor = np.abs(v[:, 2]) @ HALF

        def separation(k):
            origin = centres[i, k]
            gap = query(origin, turns[i, k], HALVES[k], p, v)
            return lambda: gap(origin, p)

        chest = separation(0)
        others = [separation(k) for k in range(1, 6) if k != j]
        if locked:
            p[:, 2] = floor
        else:
            for _ in range(8):
                if grounded:
                    p[:, 2] = np.maximum(p[:, 2], floor)
                for near in others:
                    g, d = near()
                    p += np.maximum(0.0, -0.155 - g)[:, None] * d
                g, d = chest()
                p += (np.clip(g, -0.565, 0.004) - g)[:, None] * d
            if grounded:
                p[:, 2] = np.maximum(p[:, 2], floor)

        g = chest()[0]
        peer = np.min([near()[0] for near in others], axis=0)
        good = (g < 0.036) & (g > -0.606) & (peer > -0.196)
        if not good.any():
            return
        before, after = max(0, i - 1), min(count - 1, i + 1)
        target = 0.5 * (centres[before, j] + centres[after, j])
        turn = 0.5 * (turns[before, j] + turns[after, j])
        size = norm(p - x)
        shift = norm((p - v[:, :, 2]) - (x - r[:, 2]))
        angular = np.sum((v - r) ** 2, axis=(1, 2))
        cost = size**2 + 0.75 * shift**2 + 0.52 * angular
        cost += 1.45 * norm(p - target) ** 2 + 0.9 * np.sum((v - turn) ** 2, axis=(1, 2))
        cost += 9.0 * (np.maximum(g + 0.014, 0) ** 2 + np.maximum(-peer - 0.165, 0) ** 2)
        cost[(~good) | (size > 0.58) | (shift > 0.62)] = np.inf
        k = cost.argmin()
        if np.isfinite(cost[k]):
            x[:] = p[k]
            r[:] = v[k]

    for locked in (False, True):
        for j in range(2, 6):

            def dist(k):
                p, v = centres[:, j], turns[:, j]
                x, u = centres[:, k], turns[:, k]
                return separate(x, u, HALVES[k], p, v, HALF)(x, p)[0]

            body = dist(0)
            peer = np.min([dist(k) for k in range(1, 6) if k != j], axis=0)
            bad = (body > 0.058) | (body < -0.613) | (peer < -0.202)
            for i in np.flatnonzero((fixed[:, j] == locked) & bad):
                project(i, j)
