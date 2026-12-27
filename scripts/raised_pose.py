"""Shape the rigid support, raised leg and hands together for sustained lifts."""

import numpy as np
from capture_rig import frame, dot, HALF, HEAD, CHEST, clearance, separate, swing
from capture_support import unit, norm, smooth, intervals
from path_bridge import between
from camera_reach import sightline
from high_step import weight


def guide(mid, chest, blocks, observed, plan, hold, lifts):
    printed(mid, chest, blocks, observed, plan, hold)
    place(blocks, mid, chest, observed, plan, hold, lifts)
    hold_target(mid, chest, blocks, plan, lifts)


def printed(mid, chest, blocks, observed, plan, hold):
    keys = ("right_ankle", "left_ankle")
    rate = plan["fps"]
    n = len(mid)
    offset = np.arange(n)
    for j, (c, r) in enumerate(blocks[:2]):
        anchor = mid - chest[:, :, 2] + (0.5 - j) * chest[:, :, 0]
        tip = c - r[:, :, 2]
        for a, b in intervals(hold[:, j] > 0.99):
            if b - a < 2:
                continue
            path = []
            for k in range(a, b):
                obs = observed[k + 1]
                cam = obs["projection"]
                name = keys[j]
                if name not in obs["uv"] or name in obs.get("discounted", {}):
                    continue
                ray = sightline(cam, plan["aspect"], obs["uv"][name])[0]
                if ray[2] >= -0.065:
                    continue
                t = cam[:3] + (0.17 - cam[2]) / ray[2] * ray
                path.append(t)

            if not path:
                continue
            target = np.median(path, axis=0)
            origin = np.median(anchor[a:b], axis=0)
            dist = np.clip(target - origin, -0.62, 0.62)
            at = origin + 0.78 * dist

            at[2] = 0.17
            fade = max(2, round(0.22 * rate))
            w = np.clip(1 - np.maximum(a - offset, offset - b + 1) / fade, 0.0, 1.0)
            w[hold[:, j] > 0.99] = 0.0
            w[a:b] = 1.0
            w = w * w * (3.0 - 2 * w)
            ix = np.flatnonzero(w)
            axis = unit(anchor[ix] - at)
            target = frame(chest[ix, :, 0], axis)
            for k, q in zip(ix, target):
                r[k] = between(r[k], q, w[k])
                tip[k] += w[k] * (at - tip[k])
        c[:] = tip + r[:, :, 2]
        c[:, 2] -= np.minimum(clearance(c, r, HALF), 0.0)


def place(blocks, mid, chest, observed, plan, hold, lifts):
    fps = plan["fps"]
    for j, lo, hi, a, b, lift, seen in lifts:
        s = slice(lo, hi)
        t = np.arange(lo, hi)
        body = chest[s]
        if np.quantile(abs(body[:, 2, 1]), 0.85) > 0.82:
            raise ValueError("No stable horizontal swing.")
        hip = mid[s] - body[:, :, 2] + (0.5 - j) * body[:, :, 0]
        forward = unit(body[:, :, 1] * [1.0, 1.0, 0.0])
        right = np.cross(forward, [0.0, 0.0, 1.0])
        raised = lift.copy()
        for i, k in intervals(~seen[s]):
            u = lo + i
            v = lo + k
            if v >= hi or u <= lo or min(lift[u - 1], lift[v]) < 0.64:
                continue
            plateau = np.percentile(lift[max(lo, u - round(0.22 * fps)) : v + 1], 76)
            raised[u:v] = np.maximum(raised[u:v], plateau)
        h = smooth(raised, 0.048, fps)[s]
        goal = np.clip(1.52 * h, 0.05, 2.12)
        center, angle = blocks[j]
        before = center[s] - angle[s, :, 2]
        dz = np.clip(hip[:, 2] - goal, 0.01, 2.0)
        stride = np.sqrt(np.maximum(0.00, 4.0 - dz**2))
        # The human ankle can tuck almost under the pelvis. In R6 show
        # the height and direction using the whole leg.
        point = hip + stride[:, None] * forward
        point[:, 2] = goal
        x = np.clip(dot(before - hip, right), -0.45, 0.45)
        point += right * x[:, None]
        # Pick the intersection on the forward side of the hip.
        marks = ("right_ankle", "left_ankle")
        found = {
            f - 1: sightline(np.asarray(d["projection"]), plan["aspect"], d["uv"][marks[j]])[0]
            for f, d in observed.items()
            if marks[j] in d["uv"] and marks[j] not in d.get("discounted", {})
        }
        keys = sorted(found)
        if len(keys) < 2:
            raise ValueError("Too few measured points.")
        eye = np.array(observed[1]["projection"][:3])
        ray = unit(
            np.array([np.interp(t, keys, c) for c in np.stack([found[k] for k in keys]).T]).T
        )
        at = eye + ray * dot(hip - eye, ray)[:, None]
        at[:, 2] = np.maximum(at[:, 2], goal * 0.85)
        width = norm(at - hip)
        rest = np.sqrt(np.maximum(0.0, 4.0 - width**2))
        sign = np.sign(dot(ray, forward))
        if abs(sign.mean()) < 0.97:
            raise ValueError("Lift crosses the viewing plane.")
        reach = at + ray * (sign * rest)[:, None]
        reach = hip + smooth(reach - hip, 0.043, fps)
        point += 0.95 * (reach - point)
        # On a plateau where the lifted leg is hidden behind the hips,
        # the ankle ray cannot be observed. Maintain the elevation from
        # the visible knee and carry the action in the forward swing.
        hidden = ~seen[s]
        if hidden.sum() >= 0.14 * fps:
            highest = np.clip(0.98 * np.percentile(hip[:, 2], 76), 1.8, 2.17)
            rise = np.interp(
                t,
                [
                    a - round(0.05 * fps),
                    a + round(0.14 * fps),
                    max(a + round(0.15 * fps), b - round(0.13 * fps)),
                    b + round(0.04 * fps),
                ],
                [0.0, 1.0, 1.0, 0.0],
            )
            if b == len(hold):
                rise = np.interp(t, [a - 1, a + round(0.14 * fps)], [0.0, 1.0])
            point[:, 2] += rise * np.maximum(0.0, highest - point[:, 2])
        target = frame(body[:, :, 0], hip - point)
        weight = np.minimum((t - lo) / (a - lo + 1.0), (hi - 1 - t) / (hi - b + 1.0))
        weight = np.clip(weight, 0.0, 1.0)
        if b == len(hold):
            weight[t >= a] = 1.0
        if not a:
            weight[t < b] = 1.0
        w = weight**2 * (3 - 2 * weight)
        for f, v, new in zip(t, w, target):
            angle[f] = between(angle[f], new, v)
        offset = before + w[:, None] * (point - before)
        center[s] = offset + angle[s, :, 2]
        center[s, 2] -= np.minimum(clearance(center[s], angle[s], HALF), 0.0)


def hold_target(mid, chest, blocks, plan, lifts):
    fps = plan["fps"]
    for j, lo, hi, a, b, lift, seen in lifts:
        tick = np.arange(lo, hi)
        q = slice(lo, hi)
        c, r = blocks[j]
        center = mid[q]
        body = chest[q]
        knee = c[q] - 0.38 * r[q, :, 2]
        local = np.einsum("nji,nj->ni", body, knee - center)
        w = weight(tick, lo, hi, a, b, len(mid))
        w = w * w * (3.0 - 2 * w)
        for sign, (pos, u) in zip((1, -1), blocks[2:]):
            lateral = sign * 0.52 + np.clip(0.6 * local[:, 0], -0.2, 0.2)
            forward = np.clip(local[:, 1], 1.23, 1.65)
            level = np.clip(local[:, 2] + 0.70, -0.86, -0.17)

            goal = np.stack([lateral, forward, level], 1)
            dest = center + np.einsum("nij,nj->ni", body, goal)
            shoulder = center + body @ [sign * 1.59, 0.0, 0.59]
            axis = unit(shoulder - dest)
            target = swing(axis, body, fps)
            old = pos[q] - u[q, :, 2]
            for k, x, new in zip(tick, w, target):
                u[k] = between(u[k], new, x)
            pos[q] = old + (dest - old) * w[:, None] + u[q, :, 2]


def steady(mid, chest, crown, head, blocks, hold, fps):
    """Only tame sharp local changes in the recognised slow lift. Never move a print."""
    before = [c.copy() for c, r in blocks]

    for j, (c, r) in enumerate(blocks):
        tip = c - r[:, :, 2] - mid
        peak = norm(np.diff(tip, axis=0))
        ratio = fps / 50.0
        unsettled = (peak * ratio > 0.24) | (
            np.sum(np.diff(r, axis=0) ** 2, axis=(1, 2)) * ratio**2 > 0.05
        )
        w = smooth(np.maximum(np.r_[0, unsettled], np.r_[unsettled, 0]).astype(float), 0.05, fps)
        w = np.clip(w * 4.2, 0, 1.0)
        lock = hold[:, j]
        if j < 2:
            # The actor is bearing weight on this end. Adjust on the free side only.
            w *= 1.0 - lock
        target = smooth(r, 0.048, fps)
        u, s, v = np.linalg.svd(target)
        turn = u @ v
        bad = (s[:, -1] < 0.25) | (np.linalg.det(turn) < 0.999)
        w[bad] = 0.0
        good = w > 0
        for t in np.nonzero(good)[0]:
            r[t] = between(r[t], turn[t], w[t])
        tip += w[:, None] * (smooth(tip, 0.052, fps) - tip)
        c[:] = tip + mid + r[:, :, 2]
    guard = []
    for j, (c, r) in enumerate(blocks):
        guard.append(
            [separate(mid, chest, CHEST, c, r, HALF), separate(crown, head, HEAD, c, r, HALF)]
        )
    pairs = [
        (i, j, separate(*blocks[i], HALF, *blocks[j], HALF))
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    for _ in range(18):
        for j, (c, r) in enumerate(blocks):
            g, u = guard[j][0](mid, c)
            c += u * ((np.clip(g, -0.46, -0.016) - g) * (1 - hold[:, j]))[:, None]
            g, u = guard[j][1](crown, c)
            c += u * np.maximum(-0.13 - g, 0.0)[:, None]
            c[:, 2] += np.maximum(0, -clearance(c, r, HALF))
        for i, j, plane in pairs:
            a, b = blocks[i][0], blocks[j][0]
            g, d = plane(a, b)
            delta = d * np.maximum(-0.136 - g, 0.0)[:, None]
            wa = (1.0 - hold[:, i]) * (0.51 if i < 2 else 1.0)
            wb = (1.0 - hold[:, j]) * (0.51 if j < 2 else 1.0)
            a -= delta * (wa / np.maximum(0.01, wa + wb))[:, None]
            b += delta * (wb / np.maximum(0.01, wa + wb))[:, None]
        for j, (c, r) in enumerate(blocks):
            c[:, 2] += np.maximum(0, -clearance(c, r, HALF))
            k = hold[:, j] > 0.99
            c[k] = before[j][k]
