"""Keep folded limbs from taking a shortcut through the torso during rolls."""

import numpy as np
from capture_support import intervals, norm, smooth
from capture_pivot import pivots
from capture_rig import HALF, CHEST, HEAD, separate


def bridge(stage, mid, chest, crown, head, blocks, locked):
    """Join closely spaced prints when a slow weight transfer splits a support."""
    protected = locked.copy()
    for j in (0, 1):
        c, r = blocks[j]
        for a, e in intervals(~locked[:, j]):
            if not a or e == len(c) or e - a > max(1, round(0.15 * stage.fps)):
                continue
            pins = [c[i, :2] - r[i, :2, 2] for i in (a - 1, e)]
            if norm(pins[1] - pins[0]) > 0.58 or stage.target[a:e, j, 2].max() > 0.21:
                continue
            u = np.arange(1, e - a + 1) / (e + 1 - a)
            z = (1.0 - u[:, None, None]) * r[a - 1] + u[:, None, None] * r[e]
            left, scales, right = np.linalg.svd(z)
            if scales.min() < 0.72:
                continue
            candidate = left @ right
            point = candidate[:, :, 2].copy()
            point[:, :2] += (1.0 - u[:, None]) * pins[0] + u[:, None] * pins[1]
            point[:, 2] = abs(candidate[:, 2]) @ HALF + stage.target[a:e, j, 2]

            def gap(x, v, size):
                o = (x[a:e], v[a:e], size, point, candidate, HALF)
                return separate(*o)(o[0], point)[0]

            torso = gap(mid, chest, CHEST)
            others = [(x, v, HALF) for k, (x, v) in enumerate(blocks) if k != j] + [
                (crown, head, HEAD)
            ]
            if (
                torso.min() < -0.601
                or torso.max() > 0.02
                or any(gap(*q).min() < -0.187 for q in others)
            ):
                continue
            c[a:e] = point
            r[a:e] = candidate
            protected[a:e, j] = True
    return protected


def reroute(mid, chest, crown, head, blocks, locked, desired, grounded, fps):
    """A second search changes direction and position together for folded crossings.

    Always keep a protected support and evaluate both sides of a transition.
    A measured fast motion is not a defect by itself. Trigger on a fast change
    introduced by the initial fit and keep only routes with a smaller hitch.
    """
    n = len(mid)
    for j in (0, 1, 2, 3):
        c, r = blocks[j]
        raw = desired[j]
        diff = np.diff(c - raw, axis=0)
        unstable = (norm(diff) > 0.43 * 24 / fps) | (
            (norm(diff) > 0.26 * 24 / fps) & (norm(np.diff(c, axis=0)) > 0.68 * 24 / fps)
        )

        def distance(x, v, size):
            return separate(x, v, size, c, r, HALF)(x, c)[0]

        # A slowly crossing leg can be trapped between a loaded palm and
        # the side of the torso. Direct the same search to these drawings.
        body = distance(mid, chest, CHEST)
        blocked = (body > 0.048) | (body < -0.615) | (distance(crown, head, HEAD) < -0.204)
        for k, (x, v) in enumerate(blocks):
            if k != j:
                blocked |= distance(x, v, HALF) < -0.205
        blocked &= ~locked[:, j]
        unstable |= blocked[:-1] | blocked[1:]
        active = np.zeros(n, bool)
        for i in np.flatnonzero(unstable):
            a = max(i - round(0.30 * fps), 0)
            b = min(i + 2 + round(0.30 * fps), n)
            active[a:b] = True
        active &= ~locked[:, j]
        if not active.any():
            continue
        desired_tip = raw - r[:, :, 2]
        side = 1.0 if j % 2 == 0 else -1.0
        seam = mid + chest @ ([side * 1.21, 0.0, 0.78] if j > 1 else [side * 0.54, 0.0, -0.88])
        target = smooth(raw, 0.086, fps)
        baseline = r[:, :, 2].copy()
        options = pivots()
        peers = [(x, v, HALF) for k, (x, v) in enumerate(blocks) if k != j] + [(crown, head, HEAD)]

        def sample(i):
            prop = r[i] @ options
            dirs = prop[:, :, 2]

            anchor = seam[i]
            cloud = [anchor - (1.0 - u) * dirs for u in [0.0, 0.30, 0.55]]
            cloud += [raw[i] + (dirs - r[i, :, 2]) * w for w in [-1.0, 0.0, 1.0]]
            cloud += [c[i] + (dirs - r[i, :, 2]) * w for w in [-1.0, 0.0, 1.0]]
            cloud += [
                target[i] + vec + np.zeros_like(dirs)
                for vec in (
                    [0.44, 0, 0],
                    [-0.44, 0, 0],
                    [0, 0.44, 0],
                    [0, -0.44, 0],
                    [0, 0, 0.48],
                    [0, 0, -0.45],
                )
            ]
            # Compressed ground poses often put the measured end inside
            # the torso. Retain routes around the shoulder and both faces.
            if severe:
                for dy, dz in ((0.0, 0.0), (0.81, 0.0), (-0.81, 0.0), (0.0, -0.78), (0.0, 0.78)):
                    cloud.append(mid[i] + chest[i] @ [side * 1.50, dy, dz] + np.zeros_like(dirs))
                cloud.extend(
                    [c[max(a - 1, 0)] + np.zeros_like(dirs), c[min(e, n - 1)] + np.zeros_like(dirs)]
                )
            p = np.concatenate(cloud)
            orient = np.tile(prop, (len(cloud), 1, 1))

            def paired(x, v, size):
                x0 = np.broadcast_to(x[i], p.shape)
                r0 = np.broadcast_to(v[i], orient.shape)
                fun = separate(x0, r0, size, p, orient, HALF)
                return lambda: fun(x0, p)

            main = paired(mid, chest, CHEST)
            gaps = [paired(*peer) for peer in peers]
            floor = abs(orient[:, 2]) @ HALF
            for step in range(6):
                if grounded:
                    p[:, 2] = np.maximum(p[:, 2], floor)
                for distance in gaps:
                    q, d = distance()
                    p += np.maximum(-0.112 - q, 0)[:, None] * d
                v, d = main()
                p += d * (np.clip(v, -0.406, -0.029) - v)[:, None]
            if grounded:
                p[:, 2] = np.maximum(p[:, 2], floor)
            p[0] = c[i]
            g = main()[0]
            err = 4.0 * np.maximum(g + 0.012, 0) + np.maximum(-0.514 - g, 0)
            for distance in gaps:
                err += 2.0 * np.maximum(-0.149 - distance()[0], 0)
            dz = orient[:, :, 2]
            arm = dz + p
            point = p - dz
            price = (
                0.38 * norm(arm - seam[i]) ** 2
                + 0.36 * norm(point - desired_tip[i]) ** 2
                + 0.11 * norm(p - c[i]) ** 2
                + 0.55 * norm(dz - r[i, :, 2]) ** 2
                + 0.18 * (g + 0.19) ** 2
                + (2800.0 if severe else 180.0) * err**2
            )
            order = np.argsort(price)
            grid = np.rint(np.c_[p[order] * 5, dz[order] * 4])
            _, idx = np.unique(grid, axis=0, return_index=True)
            kept = np.r_[0, order[np.sort(idx)[:142]]]
            if severe:
                # Keep a few possibilities in each part of space so the
                # best local drawing cannot force a mid-interval crossing.
                cells = np.rint((p[order] - mid[i]) * 2.2)
                _, first = np.unique(cells, axis=0, return_index=True)
                kept = np.unique(np.r_[kept, order[np.sort(first)[:118]]])
            return price[kept], p[kept], orient[kept]

        def edge(p, q, u, v, dt, dz):
            dc = norm((p[:, None] - q) - dt)
            dr = norm((u[:, None] - v) - dz)
            t = fps / 24
            hard = 0.0
            if severe:
                hard = 140.0 * np.maximum(0.0, norm(p[:, None] - q) - 0.54 / t) ** 2
            return hard + t * t * (
                4.6 * dc**2
                + 6.8 * dr**2
                + 34.0 * np.maximum(0.0, dc - 0.24 / t) ** 2
                + 23.0 * np.maximum(0.0, dr - 0.19 / t) ** 2
            )

        def quality(a, e):
            head0 = max(0, a - 2)
            tail = min(n, e + 2)
            tips = c[head0:tail] - r[head0:tail, :, 2]
            jerk = norm(np.diff(tips, 2, axis=0))
            excess = norm(np.diff(tips - desired_tip[head0:tail], axis=0))
            reach = norm(tips - desired_tip[head0:tail])
            turn = norm(np.diff(r[head0:tail, :, 2], axis=0))
            return 1.2 * jerk.max() + 0.95 * excess.max() + 0.35 * turn.max() + 0.18 * reach.mean()

        for a, e in intervals(active):
            if not unstable[max(a - 1, 0) : e].any():
                continue
            if min(n, e + 2) - max(a - 2, 0) < 3:
                continue
            before = c[a:e].copy(), r[a:e].copy()
            original = quality(a, e)
            path = c[max(a - 1, 0) : min(e + 1, n)]
            repair = blocked[a:e].any()
            severe = repair or norm(np.diff(path, axis=0)).max() > 1.12 * 24 / fps
            prev = c[[max(a - 1, 0)]]
            turn = r[[max(a - 1, 0)], :, 2]
            total = np.zeros(1)
            stack = []
            for i in range(a, e):
                score, p, orient = sample(i)
                tick = max(i - 1, 0)
                costs = total[None] + edge(
                    p,
                    prev,
                    orient[:, :, 2],
                    turn,
                    target[i] - target[tick],
                    baseline[i] - baseline[tick],
                )
                if i == 0:
                    costs[:] = 0
                back = costs.argmin(1)
                total = costs.min(1) + score
                stack.append((p, orient, back))
                prev = p
                turn = orient[:, :, 2]
            if e < n:
                total += edge(
                    c[[e]],
                    prev,
                    r[[e], :, 2],
                    turn,
                    target[e] - target[e - 1],
                    baseline[e] - baseline[e - 1],
                )[0]
            k = total.argmin()
            for i in reversed(range(a, e)):
                p, ori, back = stack[i - a]
                c[i] = p[k]
                r[i] = ori[k]
                k = back[k]

            def clearance(x, v, size):
                args = (x[a:e], v[a:e], size, c[a:e], r[a:e], HALF)
                return separate(*args)(args[0], args[3])[0]

            gap = clearance(mid, chest, CHEST)
            if (
                quality(a, e) > (1.35 * original + 0.4 if repair else 0.98 * original)
                or gap.max() > 0.034
                or gap.min() < -0.604
                or any(clearance(*q).min() < -0.197 for q in peers)
            ):
                c[a:e], r[a:e] = before
