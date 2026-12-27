"""Keep toes planted while pulling each projected end toward observed ankles."""

import numpy as np
from camera_reach import sightline
from capture_support import norm, smooth
from capture_rig import dot, frame, separate, clearance, CHEST, HEAD, HALF, PARTS


def cap(v, d):
    return v * np.minimum(1.0, d / np.maximum(norm(v), 1.0e-7))[:, None]


def fit(mid, chest, crown, head, blocks, observed, plan, support):
    fps = plan["fps"]
    n = len(mid)
    before = [(p.copy(), u.copy()) for p, u in blocks[:2]]
    data = []
    for j, (c, r) in enumerate(blocks[:2]):
        mark = ("right_ankle", "left_ankle")[j]
        sole = clearance(c, r, HALF)
        tip = c - r[:, :, 2]
        ray = np.zeros_like(c)
        origin = np.zeros_like(c)
        weight = np.zeros(n)
        for f, d in observed.items():
            if mark not in d["uv"] or mark in d.get("discounted", {}):
                continue
            path, dist = sightline(np.asarray(d["projection"]), plan["aspect"], d["uv"][mark])
            ray[f - 1] = path
            origin[f - 1] = d["projection"][:3]
            weight[f - 1] = min(1.0, 0.71 / max(0.005, norm(dist(tip[f - 1]))))
        contact = np.zeros(n, bool)
        anchors = []
        for s in support:
            if s["part"] != PARTS[j]:
                continue
            a, e = s["from"] - 1, s["to"]
            contact[a:e] = True
            anchors.append((a, e, np.median(tip[a:e, :2], axis=0)))
        data.append((sole, tip, ray, origin, weight, contact, anchors))
    # Pull toward the camera ray while keeping neighbouring toes and
    # shins separated. Reserve the last iterations for physical limits.
    for it in range(60):
        for j, (c, r) in enumerate(blocks[:2]):
            p, u = before[j]
            sole, tip, ray, origin, weight, contact, anchors = data[j]
            z = r[:, :, 2]
            end = c - z
            diff = end - origin
            sight = ray * dot(ray, diff)[:, None] - diff
            push = 1.54 * weight[:, None] * cap(sight, 0.49)
            shift = end - tip
            push -= 0.23 * shift
            push += 1.16 * (smooth(shift, 0.039, fps) - shift)
            spin = np.cross(-z, push)
            rot = z - u[:, :, 2]
            spin += 0.36 * np.cross(z, -rot) + 1.24 * np.cross(z, smooth(rot, 0.045, fps) - rot)
            if it < 46:
                rate = 0.088 * (1.0 - it / 66)
                v = z + np.cross(cap(rate * spin, 0.031), z)
                r[:] = frame(u[:, :, 0], v)
                c += cap(push * rate, 0.048)
            g, d = separate(mid, chest, CHEST, c, r, HALF)(mid, c)
            c += d * (np.clip(g, -0.496, -0.010) - g)[:, None]
            for x, y, size in ((crown, head, HEAD), (*blocks[2], HALF), (*blocks[3], HALF)):
                g, d = separate(x, y, size, c, r, HALF)(x, c)
                c += d * np.maximum(-0.132 - g, 0.0)[:, None]
        a, u = blocks[0]
        b, v = blocks[1]
        gap, d = separate(a, u, HALF, b, v, HALF)(a, b)
        delta = 0.5 * d * np.maximum(-0.132 - gap, 0.0)[:, None]
        a -= delta
        b += delta
        for j, (c, r) in enumerate(blocks[:2]):
            sole, tip, ray, origin, weight, contact, anchors = data[j]
            height = clearance(c, r, HALF)
            c[:, 2] += np.where(
                contact | (sole < 0.025),
                -height,
                np.clip(height, np.maximum(0, sole - 0.067), sole + 0.10) - height,
            )
            for a, b, at in anchors:
                current = c[a:b, :2] - r[a:b, :2, 2]
                change = current - at
                err = norm(change - np.mean(change, axis=0))
                pin = np.average(change, axis=0, weights=(0.001 if it < 43 else 0.000003) + err**2)
                pin *= min(1.0, 0.48 / max(0.00001, norm(pin)))
                c[a:b, :2] = r[a:b, :2, 2] + at + pin
    from toe_guard import safe

    return safe(mid, chest, crown, head, blocks, before, data, plan, support)
