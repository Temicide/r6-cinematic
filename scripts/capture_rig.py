"""Fit six rigid blocks to a humanoid recording while preserving support and timing."""

import numpy as np
from capture_support import norm, smooth, unit
from played_arc import HALVES

CHEST, HEAD, HALF = HALVES[:3]
Z = np.array([0.0, 0.0, 1.0])

PARTS = ("right_leg", "left_leg", "right_arm", "left_arm")
CHAINS = ((9, 10, 11), (12, 13, 14), (3, 4, 5), (6, 7, 8))


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def frame(right, up):
    z = unit(up)
    y = unit(np.cross(z, right))
    if np.any(norm(y) < 0.99):
        raise ValueError("Cannot establish a stable torso facing. Check shoulder mapping.")
    return np.stack([np.cross(y, z), y, z], -1)


def proper(rotation):
    u, s, v = np.linalg.svd(rotation)
    if np.any(s[:, 2] < 0.001):
        raise ValueError("Ambiguous head turn. Use a higher sample rate.")
    q = u @ v
    if np.any(np.linalg.det(q) < 0.999):
        raise ValueError("Invalid head basis")
    return q


def swing(z, rest, fps):
    """Transport roll through horizontal reaches. A pole must not flip a sleeve."""
    side = rest[:, :, 0]
    base = rest[:, :, 2]
    # Parallel transport the local right vector along the short rotation.
    k = np.maximum(1 + dot(z, base), 1.0e-6)
    ref = unit(side - (dot(z, side) / k)[:, None] * (z + base))
    right = ref[0].copy()
    if k[0] < 0.03:
        right = unit(side[0] - z[0] * (z[0] @ side[0]))
    result = np.empty_like(z)
    result[0] = right
    for j in range(1, len(z)):
        prev, up = z[j - 1], z[j]
        v = prev + up
        if v @ v < 1.0e-6:
            right = ref[j]
        else:
            right = right - v * (2 * (up @ right) / (v @ v))
        # Gradually remove transported roll when the direction is well
        # defined. Fade at the antipode, including inverted hand supports.
        if k[j] > 0.085:
            axis = np.cross(up, right)
            theta = np.arctan2(ref[j] @ axis, ref[j] @ right)
            ease = min(1.0, 13 / fps) * min(1.0, (k[j] - 0.085) * 2.4)
            drift = np.clip(theta * ease, -3.75 / fps, 3.75 / fps)
            right = np.cos(drift) * right + np.sin(drift) * axis
        result[j] = right
    return frame(result, z)


def separate(a, rot, size, b, turn, span):
    """Signed separation of oriented boxes. Cache axes when iterating on centres."""
    u = rot.swapaxes(1, 2)
    v = turn.swapaxes(1, 2)
    cross = np.cross(u[:, :, None], v[:, None, :]).reshape(len(a), 9, 3)
    axes = np.concatenate([u, v, unit(cross)], axis=1)
    active = norm(axes) > 0.999
    radius = np.abs(axes @ rot) @ size + np.abs(axes @ turn) @ span
    radius[~active] = 1.0e6
    ix = np.arange(len(a))

    def test(a, b):
        distance = dot(axes, (b - a)[:, None])
        gap = np.abs(distance) - radius
        j = np.argmax(gap, axis=1)
        normal = axes[ix, j] * np.where(distance[ix, j, None] >= 0, 1.0, -1.0)
        return gap[ix, j], normal

    return test


def clearance(c, r, half):
    return c[:, 2] - np.abs(r[:, 2]) @ half


def guide(stage, chest, j, grounded, hip, mid):
    """Bend a single rigid block toward the acting end without scaling it."""
    p = stage.points
    a, b, c = CHAINS[j]
    arm = j >= 2
    sign = 1 if j % 2 == 0 else -1
    upper = p[:, b] - p[:, a]
    lower = p[:, c] - p[:, b]
    line = upper + lower
    ratio = norm(line) / np.maximum(norm(upper) + norm(lower), 1.0e-5)
    weight = (0.53 if arm else 0.27) * (1.0 - 0.5 * ratio)
    direct = unit(line)
    bent = unit(lower)
    # A folded arm can be close to the shoulder. The forearm supplies a
    # stable silhouette in that interval.
    d = unit((1 - weight[:, None]) * direct + weight[:, None] * bent)
    d = unit(smooth(d, 0.017, stage.fps))
    if np.min(norm(d)) < 0.99:
        raise ValueError("Degenerate limb direction")
    rest = (
        chest
        if arm
        else frame(stage.pelvis, np.broadcast_to(Z, d.shape))
        if np.min(norm(stage.pelvis[:, :2])) > 0.999
        else chest
    )
    turn = swing(-d, rest, stage.fps)
    z = turn[:, :, 2]
    if arm:
        # The official box pivots around an edge. A small fraction of the
        # upper ray offsets it toward the measured elbow on a folded reach.
        joint = mid + chest @ [sign, 0, 0.62]
        basic = joint + turn @ [0.49 * sign, 0, -0.48]
        folded = joint + chest @ [0.28 * sign, 0, 0.16] + 0.67 * unit(upper) - 0.31 * z
        wanted = joint + chest @ [0.18 * sign, 0, 0.22] + line * (2.0 / stage.arm_span[j - 2]) + z
        mix = np.clip(0.72 * (1 - ratio) + 0.12, 0.12, 0.68)[:, None]
        centre = basic + mix * (folded - basic) + 0.24 * (wanted - basic)
    else:
        base = hip + 0.515 * sign * stage.pelvis
        centre = base + 0.50 * unit(upper) - 0.50 * z
    if grounded:
        target = stage.target[:, j]
        anchor = target + z
        anchor[:, 2] = np.abs(turn[:, 2]) @ HALF + target[:, 2]
        lock = stage.weight[:, j, None]
        if not arm:
            # Partial reach over a rolling foot. Carry level comes from the
            # source at the first free and last free frames too.
            lock = np.maximum(lock, 0.78 * np.clip(1.0 - target[:, 2:3] / 0.53, 0.0, 1.0))
            if len(stage.weight):
                flight = 0.55 * (1.0 - np.max(stage.weight[:, :2], axis=1))
                centre[:, 2] += flight * (anchor[:, 2] - centre[:, 2])
        if arm:
            # Wider R6 shoulders. Reposition a whole print together and ease
            # into that offset through the measured transition.
            for note in stage.support:
                if note["part"] != PARTS[j]:
                    continue
                a, e = note["from"] - 1, note["to"]
                delta = np.median((centre - anchor)[a:e, :2], axis=0)
                delta *= min(1.0, 1.3 / max(0.001, norm(delta)))
                pad = max(1, round(0.085 * stage.fps))
                idx = slice(max(0, a - pad), min(len(centre), e + pad))
                anchor[idx, :2] += delta
        centre += lock * (anchor - centre)
        if not arm:
            # Do not let the heel cut through the intended lift on a short shuffle.
            low = (target[:, 2] <= 0.1) & (stage.weight[:, j] < 0.999)
            centre[low, 2] = np.maximum(centre[low, 2], anchor[low, 2])
    return centre, turn


def shoulder_line(stage):
    """Resolve an isolated shoulder jump during a continuous turn.

    The pelvis and head must both contradict the apparent snap. Keep the
    original measurements for review, including real head leads and spins.
    """
    up = unit(stage.points[:, 1] - stage.points[:, 0])
    side = stage.shoulders
    right = unit(np.cross(np.cross(up, side), up))
    pole = np.cross(np.cross(up, stage.pelvis), up)
    base = unit(pole)
    ratio = 24.0 / stage.fps
    if len(side) < 5:
        return side

    def angle(v):
        return np.arccos(np.clip(dot(v[:-1], v[1:]), -1.0, 1.0))

    a = angle(right)
    relative = np.unwrap(np.arctan2(dot(right, np.cross(up, base)), dot(right, base)))
    h = stage.head
    head = np.arccos(np.clip(0.5 * ((h[1:] * h[:-1]).sum((1, 2)) - 1.0), -1.0, 1.0))
    body = angle(base)
    valid = norm(pole) > 0.42
    jumps = (a > np.radians(76) * ratio) & (abs(np.diff(relative)) > np.radians(58) * ratio)
    jumps &= valid[:-1] & valid[1:] & (np.maximum(head, body) + np.radians(26) * ratio < a)
    if not jumps.any():
        return side
    answer = right.copy()
    radius = max(2, round(stage.fps * 0.113))
    for i in np.flatnonzero(jumps):
        x, y = max(0, i - radius), min(len(side) - 1, i + 1 + radius)
        if not valid[x : y + 1].all() or not x < i < i + 1 < y:
            continue
        path = np.linspace(relative[x], relative[y], y - x + 1)
        if np.max(abs(path)) > np.radians(85):
            continue
        ans = base[x : y + 1] * np.cos(path[:, None]) + np.cross(
            up[x : y + 1], base[x : y + 1]
        ) * np.sin(path[:, None])
        if angle(ans).max() < 0.82 * a[i]:
            answer[x : y + 1] = ans
    return answer


def fit(stage, classic=False, grounded=True):
    p = stage.points
    n = len(p)
    if n > 2000:
        raise ValueError("Fit in segments up to 2,000 delivery frames to bound working memory")
    stage.adjustments.clear()
    shoulders = shoulder_line(stage)
    from capture_support import intervals

    repaired = (
        norm(
            unit(np.cross(p[:, 1] - p[:, 0], shoulders))
            - unit(np.cross(p[:, 1] - p[:, 0], stage.shoulders))
        )
        > 0.001
    )
    for a, e in intervals(repaired):
        stage.adjustments.append(
            dict(part="torso", start=a + 1, end=e, reason="inconsistent shoulder turn")
        )
    chest = frame(shoulders, p[:, 1] - p[:, 0])
    from capture_gaze import neck_basis

    head = neck_basis(stage, chest)
    hip = p[:, 0].copy()
    lift = 0.175 if classic else 0.15
    mid = hip + (1.0 - lift) * chest[:, :, 2] + lift * Z
    crown = mid + chest[:, :, 2] + 0.5 * head[:, :, 2]
    if grounded:
        floor = np.maximum(
            0.0, -np.minimum(clearance(mid, chest, CHEST), clearance(crown, head, HEAD))
        )
        amount = np.maximum(floor, smooth(floor, 0.045, stage.fps))
        # A human spine is shorter than the R6 torso. In a hand balance
        # lift from the supporting palm, keeping takeoff and landing on time.
        balance = np.zeros(len(p))
        for j in (2, 3):
            near, arm = guide(stage, chest, j, False, hip, mid)
            need = np.abs(arm[:, 2]) @ HALF - near[:, 2]
            weight = stage.weight[:, j] * np.clip((p[:, 0, 2] - p[:, 1, 2] + 0.1) * 4, 0, 1)
            balance = np.maximum(balance, np.clip(need, 0, 1.48) * weight)
        unload = 1.0 - np.max(stage.weight[:, :2], axis=1) ** 4
        amount = np.maximum(
            amount, np.maximum(balance * 0.98, smooth(balance, 0.077, stage.fps)) * unload
        )
        # Seat the lower edge of the rigid torso on a measured ground sit.
        # Avoid driving the head below the floor or altering an active vault.
        excess = np.minimum(clearance(mid, chest, CHEST), clearance(crown, head, HEAD))
        # The same interpolation must raise a partly buried chest. Never
        # cancel a required lift when the seated weight reaches one.
        amount -= stage.seated * (amount + excess)
        for x in (hip, mid, crown):
            x[:, 2] += amount
    blocks = [guide(stage, chest, j, grounded, hip, mid) for j in range(4)]
    settle(stage, mid, chest, crown, head, blocks, grounded)
    motion = dict(torso=(mid, chest), head=(crown, head), **dict(zip(PARTS, blocks)))
    return {
        i + 1: {"parts": {part: (c[i], r[i]) for part, (c, r) in motion.items()}} for i in range(n)
    }


def settle(stage, mid, chest, crown, head, blocks, grounded):
    """Project joints onto the torso and separate crossings. Keep good intervals fixed."""
    wanted = [p.copy() for p, _ in blocks]
    chest_gap = [separate(mid, chest, CHEST, c, r, HALF) for c, r in blocks]
    head_gap = [separate(crown, head, HEAD, c, r, HALF) for c, r in blocks]
    pairs = [
        (i, j, separate(a, u, HALF, b, v, HALF))
        for i, (a, u) in enumerate(blocks)
        for j, (b, v) in enumerate(blocks)
        if i < j
    ]
    weights = stage.weight
    locked = weights >= 0.999
    locks = []
    for note in stage.support:
        j = PARTS.index(note["part"])
        a, e = note["from"] - 1, note["to"]
        c, r = blocks[j]
        pins = c[a:e, :2] - r[a:e, :2, 2]
        if j >= 2:
            pin = printing(
                j,
                a,
                e,
                mid,
                chest,
                crown,
                head,
                blocks,
                stage,
                np.array(note.get("measured", note["at"])),
            )
            correction = pin - np.median(pins, axis=0)
            fade = max(1, round(stage.fps * 0.12))
            f0, f1 = max(0, a - fade), min(len(mid), e + fade)
            distance = np.maximum(0, np.maximum(a - np.arange(f0, f1), np.arange(f0, f1) - e + 1))
            u = 1.0 - distance / (fade + 1)
            c[f0:f1, :2] += correction * (u * u * (3 - 2 * u))[:, None]
            c[a:e, :2] = pin + r[a:e, :2, 2]
            wanted[j][f0:f1] = c[f0:f1]
        else:
            pin = np.median(pins, axis=0)
            # A grounded, extended leg is two studs plus the pelvis
            # clearance. Adjust the whole print once on a low floor sit,
            # instead of hiding the proximal half inside the torso.
            if np.mean(stage.seated[a:e]) > 0.60 and np.mean(abs(r[a:e, 2, 2])) < 0.55:
                hips = (
                    stage.points[a:e, 0, :2] + (0.52 if j == 0 else -0.52) * stage.pelvis[a:e, :2]
                )
                reach = np.median(pin - hips, axis=0)
                if norm(reach) > 0.58:
                    shift = unit(reach) * np.clip(2.25 - norm(reach), 0.0, 0.86)
                    pin += shift
                    c[a:e, :2] = pin + r[a:e, :2, 2]
                    wanted[j][a:e] = c[a:e]
        locks.append((j, a, e, pin, note))

    def floor(j, c, r):
        if grounded:
            dz = -clearance(c, r, HALF)
            c[:, 2] += np.where(locked[:, j], dz, np.maximum(dz, 0.0))

    for step in range(30):
        if step < 26:
            for i, j, gap in pairs:
                a, b = blocks[i][0], blocks[j][0]
                g, d = gap(a, b)
                move = d * np.minimum(0.21, 0.78 * np.maximum(-0.092 - g, 0))[:, None]
                wa = (1.0 - 0.98 * weights[:, i]) * (1.0 if i >= 2 else 0.46)
                wb = (1.0 - 0.98 * weights[:, j]) * (1.0 if j >= 2 else 0.46)
                ratio = (wa / (wa + wb))[:, None]
                a -= ratio * move
                b += (1.0 - ratio) * move
        for j, (c, r) in enumerate(blocks):
            lock = weights[:, j, None]
            if step < 26:
                g, d = head_gap[j](crown, c)
                c += d * (0.65 * np.maximum(-0.1 - g, 0))[:, None] * (1.0 - 0.95 * lock)
                c += (wanted[j] - c) * (0.012 + 0.023 * lock)
                if step in (3, 6, 9, 12, 15, 18):
                    correction = c - wanted[j]
                    c += (smooth(correction, 0.032, stage.fps) - correction) * (0.8 * (1.0 - lock))
            floor(j, c, r)
            g, d = chest_gap[j](mid, c)
            depth = -0.32 if j >= 2 else -0.46
            if j >= 2:
                active = locked[:, j]
                # Move any newly planted hand horizontally if the long
                # block sinks into the torso on the first frame.
                horiz = d[:, :2].copy()
                if step < 24:
                    c[active, :2] += horiz[active] * np.maximum(depth - g[active, None], 0) * 0.75
            c -= d * (
                np.maximum(g + 0.003, 0.0)[:, None]
                + np.minimum(g - depth, 0.0)[:, None] * (1 - lock) * 0.70
            )
            floor(j, c, r)

        for j, a, e, pin, note in locks:
            c, r = blocks[j]
            # One root position per plant, choose it jointly so the shoes
            # can get past each other without sliding the soles.
            deltas = c[a:e, :2] - r[a:e, :2, 2] - pin
            size = norm(deltas)
            direction = (deltas * (size[:, None] ** 2)).sum(0) / max(1.0e-8, (size**2).sum())
            if j < 2:
                pin += direction * 0.85
            c[a:e, :2] = pin + r[a:e, :2, 2]
    if grounded:
        from capture_pivot import align, relocate

        # A palm and a planted leg can compete for the same space.
        # Check both again after choosing a single offset for each print.
        for _ in range(2):
            align(mid, chest, crown, head, blocks, locked, stage.fps)
            relocate(stage, mid, chest, crown, head, blocks, locks, locked, wanted)
    from capture_route import bridge, reroute

    fixed = bridge(stage, mid, chest, crown, head, blocks, locked) if grounded else locked
    place_free(mid, chest, crown, head, blocks, fixed, wanted, grounded, stage.fps)
    reroute(mid, chest, crown, head, blocks, fixed, wanted, grounded, stage.fps)
    finish_free(mid, chest, crown, head, blocks, fixed, grounded)
    for j, a, e, pin, note in locks:
        note.setdefault("measured", note["at"])
        note["at"] = pin.round(6).tolist()


def finish_free(mid, chest, crown, head, blocks, fixed, grounded):
    """Test final attachment after all four limbs have taken their routes."""
    from capture_path import recover

    from played_arc import LIMBS

    order = [PARTS.index(k) for k in LIMBS]
    all_parts = [(mid, chest), (crown, head)] + [blocks[j] for j in order]
    centres = np.stack([x for x, v in all_parts], 1)
    turn = np.stack([v for x, v in all_parts], 1)
    mask = np.column_stack([np.ones((len(mid), 2), bool), fixed[:, order]])
    conflict = np.zeros_like(mask)
    for j in range(2, 6):
        g = separate(mid, chest, CHEST, *all_parts[j], HALF)(mid, centres[:, j])[0]
        conflict[:, j] |= (g > 0.040) | (g < -0.61)
        for k in range(1, j):
            hit = (
                separate(*all_parts[k], HALVES[k], *all_parts[j], HALF)(
                    centres[:, k], centres[:, j]
                )[0]
                < -0.198
            )
            conflict[:, j] |= hit
            conflict[:, k] |= hit
    if (conflict & ~mask).any():
        bottom = np.sum(np.abs(turn[:, :, 2, :]) * HALVES, axis=-1) if grounded else None
        recover(centres, turn, centres.copy(), bottom, mask, conflict)
    if conflict.any():
        from capture_pivot import reseat

        reseat(centres, turn, mask, grounded)
        for j, k in enumerate(order):
            blocks[k][0][:] = centres[:, j + 2]
            blocks[k][1][:] = turn[:, j + 2]


def anchor_candidates(aim, extent=1.65):
    # A common horizontal offset for every pose in one support interval.
    xy = np.linspace(-extent, extent, 29)
    dx, dy = np.meshgrid(xy, xy)
    points = np.c_[dx.ravel(), dy.ravel()]
    return points[norm(points) <= extent] + aim


def signed(a, u, left, b, v, right):
    """One pose of the stationary part, many candidates of its neighbour."""
    x = np.cross(u.T[:, None], v.T[None, :]).reshape(9, 3)
    directions = np.vstack([u.T, v.T, unit(x)])
    directions = directions[norm(directions) > 0.999]
    sizes = np.abs(directions @ u) @ left + np.abs(directions @ v) @ right
    return (np.abs((b - a) @ directions.T) - sizes).max(1)


def printing(j, a, e, mid, chest, crown, head, blocks, stage, reference):
    """Pick a single palm on the floor using every pose in a hand balance."""
    c, r = blocks[j]
    points = anchor_candidates(reference)
    best = None
    # While a body rolls over its support the upper end must be free to
    # travel around the planted tip. On a slower balance keep it seated.
    side = 1 if j == 2 else -1
    shoulder = mid + chest @ [1.18 * side, 0, 0.76]
    travel = norm(np.ptp(mid[a:e], axis=0))
    slow_balance = travel < 1.55
    for span in (None, 0.16, 0.025):
        if span is not None:
            points = anchor_candidates(best, span)
        cost = 0.46 * norm(points - reference) ** 2
        wrong = np.zeros(len(points))
        max_reach = np.zeros(len(points))
        for i in range(a, e):
            panel = np.c_[points + r[i, :2, 2], np.full(len(points), np.abs(r[i, 2]) @ HALF)]

            def gap(k, rot, size):
                return signed(k[i], rot[i], size, panel, r[i], HALF)

            g = gap(mid, chest, CHEST)
            err = np.maximum(np.maximum(3.0 * (g + 0.035), -0.34 - g), 0.0)
            err += np.maximum(-0.095 - gap(crown, head, HEAD), 0.0)
            for k in [0, 1]:
                err += 0.6 * np.maximum(-0.13 - gap(*blocks[k], HALF), 0.0)
            if j == 3 and stage.weight[i, 2] > 0.999:
                err += 1.3 * np.maximum(-0.14 - gap(*blocks[2], HALF), 0.0)
            # Keep the limb on the side of its approach. The nearest separating
            # axis by itself can put a hand through the body and out the far side.
            free = c[i, :2] - r[i, :2, 2]
            approach = unit(free - reference)
            bad = np.minimum((points - reference) @ approach - 0.18, 0.0)
            bad2 = np.minimum(
                (panel - mid[i]) @ (chest[i, :, 0] * (1 if j == 2 else -1)) - 0.53, 0.0
            )
            cost += (24.0 * bad**2 + 46 * bad2**2) / (e - a)
            seam = norm(panel + r[i, :, 2] - shoulder[i])
            max_reach = np.maximum(max_reach, seam)
            cost += 4.6 * seam**2 / (e - a) if slow_balance else 0.0
            wrong = np.maximum(wrong, err)
            cost += 0.18 * norm(panel - c[i]) ** 2 / (e - a) + 0.42 * (g + 0.12) ** 2 / (e - a)
        score = (
            cost
            + 300.0 * wrong**2
            + (36 * np.maximum(max_reach - 1.26, 0) ** 2 if slow_balance else 0.0)
        )
        best = points[np.argmin(score)]
    return best


def place_free(mid, chest, crown, head, blocks, locked, desired, grounded, fps):
    """When the nearest separating axis switches, choose one continuous way around.

    A limb can cross the thigh even if it is firmly attached at the other end.
    Evaluate possible rigid centres near the original motion, then choose a
    continuous path through the affected drawings. Do not modify a loaded print.
    """
    from capture_support import intervals

    n = len(mid)
    phase = np.arange(64)
    h = 1 - (2 * phase + 1) / len(phase)
    r = np.sqrt(1 - h**2)
    theta = phase * 2.399963229728653
    unit_sphere = np.vstack(
        [np.eye(3), -np.eye(3), np.stack([r * np.cos(theta), r * np.sin(theta), h], axis=1)]
    )
    search = (
        unit_sphere[:, None]
        * np.array([0.07, 0.15, 0.26, 0.41, 0.59, 0.78, 1.04, 1.34])[None, :, None]
    ).reshape(-1, 3)
    for j in (2, 3, 0, 1):
        c, rot = blocks[j]
        raw = desired[j]
        peers = [(x, v, HALF) for k, (x, v) in enumerate(blocks) if k != j] + [(crown, head, HEAD)]
        fixed = locked[:, j]
        depth = 0.45 if j >= 2 else 0.55
        body = separate(mid, chest, CHEST, c, rot, HALF)(mid, c)[0]
        trouble = (body > 0.017) | (body < -(depth + 0.05))
        for x, v, half in peers:
            trouble |= separate(x, v, half, c, rot, HALF)(x, c)[0] < -0.15
        # Protect intentional fast trajectories, focus on the acceleration
        # introduced by the corrections, and sudden reversals.
        deviation = c - raw
        trouble[1:-1] |= (norm(np.diff(deviation, 2, axis=0)) > 0.28 * (24.0 / fps)) | (
            (norm(np.diff(c, 2, axis=0)) > 0.52 * (24.0 / fps))
            & (norm(np.diff(c, axis=0)[1:]) > 0.39)
        )
        mask = trouble & ~fixed
        if not np.any(mask):
            continue
        active = mask.copy()
        for k in range(1, max(3, round(0.105 * fps) + 1)):
            active[k:] |= mask[:-k]
            active[:-k] |= mask[k:]
        active &= ~fixed
        guide = smooth(c, 0.065, fps)
        observed = smooth(raw, 0.043, fps)

        def candidates(i):
            p = np.vstack(
                [
                    c[i],
                    raw[i],
                    guide[i],
                    c[i] + search,
                    guide[i] + search,
                    raw[i] + search,
                    observed[i] + search[::2],
                ]
            )
            if grounded:
                p[:, 2] = np.maximum(p[:, 2], np.abs(rot[i, 2]) @ HALF)
            g = signed(mid[i], chest[i], CHEST, p, rot[i], HALF)
            bad = np.maximum(g + 0.028, 0.0) * 3.2 + np.maximum(-depth - g, 0.0)
            for x, v, half in peers:
                bad += np.maximum(-0.112 - signed(x[i], v[i], half, p, rot[i], HALF), 0.0)
            # Preserve the intended side and the observed body-relative curve.
            penalty = (
                norm(p - c[i]) ** 2 * 0.14
                + norm(p - raw[i]) ** 2 * 0.37
                + norm(p - guide[i]) ** 2 * 0.46
                + 0.2 * (g + 0.16) ** 2
                + 270.0 * bad**2
            )
            keep = np.argpartition(penalty, 98)[:98]
            return p[keep], penalty[keep]

        for a, e in intervals(active):
            prev = c[[max(a - 1, 0)]]
            cost = np.zeros(1)
            stack = []
            for i in range(a, e):
                p, penalty = candidates(i)
                q = p[:, None, :] - prev
                wish = observed[i] - observed[max(i - 1, 0)]
                speed = norm(q - wish)
                changes = (
                    cost[None, :]
                    + 8.5 * speed**2
                    + 29.0 * np.maximum(0.0, speed - 0.27 * 24 / fps) ** 2
                )
                if i == 0:
                    changes[:] = 0.0
                back = np.argmin(changes, axis=1)
                cost = penalty + changes.min(1)
                stack.append((p, back))
                prev = p
            if e < n:
                speed = norm(prev - c[e] + observed[e] - observed[e - 1])
                cost += 8.5 * speed**2 + 29.0 * np.maximum(0.0, speed - 0.27 * 24 / fps) ** 2
            k = int(np.argmin(cost))
            for i in reversed(range(a, e)):
                p, back = stack[i - a]
                c[i] = p[k]
                k = back[k]
