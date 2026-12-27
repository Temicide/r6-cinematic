"""Repair a sudden sleeve reversal when the measured wrist is moving smoothly."""

import numpy as np
from capture_rig import separate, HALF, HEAD, CHEST, dot
from capture_support import norm, intervals


def change(x):
    a, b, c = np.moveaxis(x, -1, 0)
    z = 0.0 * a
    ref = np.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(*a.shape, 3, 3)
    length = norm(x)[..., None, None]
    return (
        np.eye(3)
        + np.sinc(length / np.pi) * ref
        + 0.5 * np.sinc(length / (2 * np.pi)) ** 2 * (ref @ ref)
    )


def solve(source, j, origin, ray, side, hanging, fps, *, reseat=False):
    # One rigid rotation and translation per sample. The two neighbours
    # at either end stay fixed to preserve position and velocity.
    mid, chest = source[0]
    speed = np.clip(fps / 50.0, 0.45, 1.45)
    weight = (240.0 if reseat else 23.0) * speed**4
    aim, clearance = (11.0, 0.33) if reseat else (3.2, 0.365)
    n = len(mid)
    c0, r0 = source[j]
    measured = norm(ray) > 0.5

    def sample(delta):
        return c0 + delta[..., :3], change(delta[..., 3:]) @ r0

    def residual(delta):
        count = len(delta)
        c, r = sample(delta)
        end = c - r[:, :, :, 2]
        top = c + r[:, :, :, 2]

        def gap(i, half, offset=0.0):
            x, u = source[i]
            a = np.tile(x, (count, 1))
            b = (c + offset * r[:, :, :, 2]).reshape(-1, 3) if offset else c.reshape(-1, 3)
            extent = np.array([0.5, 0.5, 0.5]) if offset else HALF
            out = separate(a, np.tile(u, (count, 1, 1)), half, b, r.reshape(-1, 3, 3), extent)(
                a, b
            )[0]
            return out.reshape(count, n, 1)

        seam = gap(0, CHEST)
        held = top - mid
        local = np.einsum("bnj,nji->bni", held, chest)
        draw = np.einsum("bnj,nji->bni", end - mid, chest)
        v = end - origin
        miss = (v - ray * dot(v, ray)[:, :, None]) * measured[:, None]
        height = c[:, :, 2] - np.abs(r[:, :, 2]) @ HALF
        penalties = [
            aim * miss,
            0.2 * delta,
            0.59 * (local - [side * 1.32, 0.18, 0.74]),
            0.56 * np.minimum(side * draw[:, :, :1] - 0.70, 0.0),
            1.0 * np.minimum(side * local[:, :, :1] - 0.9, 0.0),
            1.16 * np.minimum(local[:, :, 2:] - 0.60, 0.0),
            contact * (np.minimum(seam + clearance, 0.0) + np.maximum(seam + 0.04, 0.0)),
            contact * np.minimum(height[:, :, None] - 0.035, 0.0),
        ]
        if reseat:
            # A meeting at the cuff alone leaves the upper arm suspended.
            # Allow shoulder overlap but protect the distal half.
            upper = gap(0, CHEST, 0.5)
            lower = gap(0, CHEST, -0.5)
            penalties.append(0.72 * contact * np.maximum(upper + 0.10, 0.0))
            penalties.append(0.53 * contact * np.minimum(lower + 0.24, 0.0))
        elbow = local - [side * 1.32, 0.12, 0.73]
        if reseat:
            penalties.append(0.28 * contact * np.maximum(norm(elbow)[:, :, None] - 0.80, 0.0))
        evidence = hanging[None, :, None]
        # A low elbow below its own shoulder supports a hanging sleeve.
        # Do not apply this prior near a raised hand or a horizontal hit.
        penalties.append(4.3 * np.sign(elbow) * np.maximum(np.abs(elbow) - [0.36, 0.47, 0.40], 0.0))
        penalties.append(2.2 * evidence * np.minimum(0.0, r[:, :, 2:3, 2] - 0.91))
        penalties.append(0.83 * evidence * (draw[:, :, :2] - [side * 1.42, 0.05]))
        penalties.append(0.91 * np.minimum(0.0, side * draw[:, :, :1] - 0.82))
        penalties.append(2.0 * np.maximum(norm(elbow)[:, :, None] - 0.66, 0.0))
        for i in range(1, 6):
            if i != j:
                penalties.append(
                    contact * np.minimum(gap(i, HEAD if i == 1 else HALF) + 0.043, 0.0)
                )
        raw = np.concatenate(penalties, -1)
        points = np.concatenate([end, 0.74 * local, 0.84 * r.reshape(count, n, 9)], -1)
        return raw, points

    eye = np.eye(n)
    first = np.diff(eye, axis=0)
    second = np.diff(first, axis=0)
    motion = 0.29 * speed**2 * first.T @ first + weight * second.T @ second

    def energy(y, t):
        return np.sum(y * y, (1, 2)) + np.sum((motion @ t) * t, (1, 2))

    eps = 1.0e-5
    options = np.concatenate([np.zeros((1, 6)), np.eye(6)])[:, None] * eps
    alpha = np.array([1.0, 0.58, 0.29, 0.115, 0.037])[:, None, None]
    state = np.zeros((n, 6))
    damping = 1.1
    # Damped least squares over the local region. Evaluate the six
    # derivatives in a batch, then join adjacent frames with the spacing
    # and acceleration terms. Increase collision weights progressively
    # so a sleeve trapped on the wrong side can leave that local minimum.
    for k in range(40):
        contact = (92.0 if reseat else 22.0) * min(1.0, (k + 1.0) / 16) ** 3
        y, t = residual(state + options)
        now = energy(y[:1], t[:1])[0]
        local = (y[1:] - y[0]) / eps
        temporal = (t[1:] - t[0]) / eps
        lo = local.transpose(1, 0, 2)
        tm = temporal.transpose(1, 0, 2)
        g = lo @ y[0, :, :, None] + tm @ (motion @ t[0])[:, :, None]
        h = (tm[:, None] @ tm.transpose(0, 2, 1)[None]) * motion[:, :, None, None]
        ii = np.arange(n)
        h[ii, ii] += lo @ lo.transpose(0, 2, 1) + damping * np.eye(6)
        s = slice(2, -2)
        matrix = h[s, s].transpose(0, 2, 1, 3).reshape(6 * (n - 4), -1)
        dx = np.zeros_like(state)
        dx[s] = np.linalg.solve(matrix, -g[s].ravel()).reshape(-1, 6)
        dx *= min(1.0, 0.45 / max(norm(dx).max(), 1.0e-7))
        choices = state + alpha * dx
        losses = energy(*residual(choices))
        i = np.argmin(losses)
        if losses[i] >= now:
            damping *= 5.0
            if damping > 55:
                break
        else:
            state = choices[i]
            if k >= 15 and now - losses[i] < 1.0e-6 * now:
                break
            damping = max(0.04, damping * 0.64)
    return sample(state)


def measure(parts, j, origin, rays, side):
    mid, chest = parts[0]
    c, u = parts[j]
    end = c - u[:, :, 2]
    v = end - origin
    distance = norm(v - rays * dot(v, rays)[:, None])
    seat = np.einsum("nji,nj->ni", chest, c + u[:, :, 2] - mid)
    offset = norm(seat - [1.3 * side, 0.0, 0.70])
    return np.array(
        [
            distance.mean(),
            distance.max(),
            norm(np.diff(end, axis=0)).max(),
            norm(np.diff(end, n=2, axis=0)).max(),
            offset.max(),
        ]
    )


def valid(parts, j):
    # Check both cuff and shoulder between drawings as well as on the keys.
    from path_bridge import between

    def dense(pair):
        x, r = pair
        a = np.arange(0, len(x) - 1, 0.25)
        lo = a.astype(int)
        w = a - lo
        return (
            x[lo] + (x[lo + 1] - x[lo]) * w[:, None],
            np.stack([between(r[k], r[k + 1], u) for k, u in zip(lo, w)]),
        )

    c, r = dense(parts[j])
    if np.min(c[:, 2] - np.abs(r[:, 2]) @ HALF) < -0.015:
        return False
    for i in range(6):
        if i == j:
            continue
        x, v = dense(parts[i])
        size = (CHEST, HEAD, HALF)[min(i, 2)]
        gap = separate(x, v, size, c, r, HALF)(x, c)[0]
        if i == 0:
            if gap.min() < -0.55 or gap.max() > 0.02:
                return False
        elif gap.min() < -0.158:
            return False
    return True


def stretches(mid, arm, uv, fps, locked):
    """Look for a sudden change of depth while the shoulder-to-wrist path is quiet."""
    from print_roll import angles

    c, r = arm
    n = len(mid)
    wrist = c - r[:, :, 2]
    v = norm(np.diff(wrist - mid, axis=0)) * fps
    spin = np.degrees(angles(r)) * fps
    seen = np.isfinite(uv).all((1, 2))
    arm = uv[:, 0] - uv[:, 1]
    bend = uv[:, 2] - uv[:, 1]
    distance = norm(np.diff(uv[:, 0] - 0.5 * (uv[:, 3] + uv[:, 4]), axis=0)) * fps
    active = (v > 32.0) & (spin > 720.0) & (distance < 5.0)
    folded = norm(bend - 0.5 * arm)
    hang = np.clip((arm[:, 1] - 0.62) / 0.36, 0.0, 1.0) * np.clip(
        (0.72 - abs(arm[:, 0])) / 0.4, 0.0, 1.0
    )
    hang *= np.clip((0.45 - folded) / 0.21, 0.0, 1.0)
    last = 0
    for a, b in intervals(active):
        peak = a + int(np.argmax(v[a:b]))
        if peak < 4 or peak >= n - 5 or not seen[peak - 3 : peak + 4].all():
            continue
        if distance[peak - 2 : peak + 3].max() > 6.0 or np.mean(arm[peak - 2 : peak + 3, 1]) < 0.65:
            continue
        # Leave a new accent alone. Stop once the sleeve follows the low
        # wrist again, without trying to smooth the rest of the shot.
        lo = max(0, peak - round(0.18 * fps) - 1)
        hi = min(n, peak + round(0.88 * fps) + 4, lo + 72)
        for i in range(peak + 2, hi - 2):
            if (
                not seen[i]
                or locked[i]
                or arm[i, 1] < 0.57
                or distance[i - 1] > 12.0
                or np.median(distance[i - 2 : i + 1]) > 6.5
            ):
                hi = i
                break
            if i >= peak + round(0.12 * fps) and np.min(r[i : i + 3, 2, 2]) > 0.87:
                hi = i + 3
                break
        if (
            lo < last
            or peak - lo < 4
            or hi - peak < 6
            or np.any(locked[lo:hi])
            or not seen[lo:hi].all()
        ):
            continue
        last = hi
        yield slice(lo, hi), hang[lo:hi]


def fix(mid, chest, crown, head, blocks, observed, plan):
    from camera_reach import sightline
    from arc_return import preserve

    n = len(mid)
    rate = plan["fps"]
    if (
        plan.get("continuous_turn") != "independent"
        or not plan.get("fit_travel")
        or plan.get("flights")
        or not 20 <= rate <= 75
        or n < 12
        or plan.get("advancing")
    ):
        return []
    parts = [(mid, chest), (crown, head), *blocks]
    keep = preserve(n, observed, plan)
    result = []
    for side, name in enumerate(("right_", "left_")):
        uv = np.full((n, 5, 2), np.nan)
        names = [name + "wrist", name + "shoulder", name + "elbow", "neck", "hip"]
        for f, row in observed.items():
            if (
                row.get("corrected")
                or names[0] in row.get("discounted", {})
                or "arm" in row.get("identity_review", ())
            ):
                continue
            uv[f - 1] = np.array([row["uv"].get(k, [np.nan] * 2) for k in names]) * [
                plan["aspect"],
                1.0,
            ]
        seen = np.isfinite(uv).all((1, 2))
        if seen.sum() < 0.5 * n:
            continue
        size = np.median(norm(uv[seen, 3] - uv[seen, 4]))
        if size < 0.065:
            continue
        j = 4 + side
        sign = 1 - 2 * side
        for s, hang in stretches(mid, parts[j], uv / size, rate, keep[:, side]):
            origin = observed[s.start + 1]["projection"][:3]
            rays = []
            for k in range(s.start, s.stop):
                row = observed[k + 1]
                rays.append(
                    sightline(np.asarray(row["projection"]), plan["aspect"], row["uv"][names[0]])[0]
                )
            rays = np.asarray(rays)
            group = [(x[s], r[s]) for x, r in parts]
            before = measure(group, j, origin, rays, sign)
            if before[1] < 0.54:
                continue
            try:
                trial = solve(group, j, origin, rays, sign, hang, rate)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not all(np.isfinite(arr).all() for arr in trial):
                continue
            group[j] = trial
            after = measure(group, j, origin, rays, sign)
            if (
                after[0] >= before[0]
                or after[1] > 0.81 * before[1]
                or after[2] > 0.8 * before[2]
                or after[3] > 0.72 * before[3]
                or after[4] > max(0.95, before[4] + 0.02)
                or not valid(group, j)
            ):
                continue
            c, r = parts[j]
            inner = slice(s.start + 2, s.stop - 2)
            c[inner], r[inner] = [a[2:-2] for a in trial]
            result.append((name + "arm", inner.start + 1, inner.stop))
    return result
