"""Re-seat the upper sleeve around the wrist ray, under joint limits."""

import numpy as np
from capture_rig import unit, frame, separate, HALF, CHEST, HEAD, dot
from capture_support import norm, smooth


def clip(v, m):
    return v * (np.minimum(m / np.maximum(norm(v), 1.0e-8), 1.0))[:, None]


def shape(mid, chest, crown, head, blocks, observed, plan, eye):
    fps = plan["fps"]
    n = len(mid)

    def reach(p, r, anchor):
        rel = np.einsum("nji,nj->ni", r, anchor - p)
        d = np.clip(rel, [-0.48, -0.48, 0.135], [0.48, 0.48, 1.0])
        offset = np.einsum("nij,nj->ni", r, d)
        return offset, anchor - p - offset

    radial = unit(crown - eye)

    from arm_guard import flat, importance, commit

    from arc_return import soften, preserve

    before = [(q.copy(), u.copy()) for q, u in blocks[2:]]
    keep = preserve(n, observed, plan)
    soften(mid, blocks, observed, plan, keep)
    data = []
    vertical = unit(flat(np.broadcast_to([0.0, 0.0, 1.0], mid.shape), radial))

    # Do not fight a deliberate hand to face pose. The original forearm
    # must read below the eyes and the hand must be independently visible.
    def intention(j):
        strength = np.zeros(n)
        role = ("right_", "left_")[j]
        for f, obs in observed.items():
            uv = obs["uv"]
            if not all(
                k in uv
                for k in ("hip", "neck", "head", role + "wrist", role + "elbow", role + "shoulder")
            ):
                continue
            aspect = [plan["aspect"], 1.0]
            size = norm((np.asarray(uv["hip"]) - uv["neck"]) * aspect)
            if size < 0.065:
                continue
            q = (
                np.array(
                    [
                        (np.asarray(uv[role + k]) - uv["head"]) * aspect
                        for k in ("wrist", "elbow", "shoulder")
                    ]
                )
                / size
            )
            fd = np.clip((norm(q[0]) - 0.32) / 0.36, 0.0, 1.0)
            if q[1, 1] < 0.06 or q[2, 1] < 0.065:
                continue
            strength[f - 1] = fd
        return smooth(strength, 0.045, fps)

    for j, (c, r) in enumerate(blocks[2:]):
        start = c.copy()
        old = r.copy()
        sign = 1 - 2 * j
        target = mid + chest @ [sign, 0, 0.5]
        _, d = reach(c, r, target)
        offset = norm(target - c - r[:, :, 2])
        stress = np.minimum(norm(d) - 0.185, offset * 0.46 - 0.385)
        w = np.clip(np.maximum(stress, norm(d) - 0.36) / 0.087, 0, 1)
        w = np.clip(1.55 * smooth(w, 0.032, fps), 0, 1)[:, None]
        end = c - r[:, :, 2]
        ray = unit(end - eye)
        data.append((start, old, target, w, end, ray, intention(j)))

    region = importance(before, data, crown, head, radial, keep, fps)
    if not region.any():
        for (p, r), (x, u) in zip(blocks[2:], before):
            p[:] = x
            r[:] = u
        return
    # Gradually favour the measured wrist as the shoulder seats. The
    # guard below scores the solved pose before accepting each interval.
    iterations = 71
    for i in range(iterations):
        for j, (c, r) in enumerate(blocks[2:]):
            base, old, target, w, end, ray, intent = data[j]
            sign = 1 - 2 * j
            z = r[:, :, 2]
            loc, toward = reach(c, r, target)
            near = c + z
            wrist = c - z
            offset = wrist - end
            shoulder = mid + chest @ [1.28 * sign, 0, 0.72]
            top = shoulder - near
            force = w * 1.6 * (toward - clip(toward, 0.105))
            inertial = np.clip((norm(near - target) - 0.99) / 0.17, 0.0, 1.0)[:, None]
            force += (5.5 * inertial) * (toward - clip(toward, 0.23))
            guide = w * 0.22 * (top - clip(top, 0.59))
            spin = np.cross(loc, force) + np.cross(z, guide)
            push = force + guide
            # Flattening to the viewer, estimate where the arm obscures the head.
            across = flat(z, radial)
            at = dot(crown - c, across) / np.maximum(dot(across, across), 1.0e-5)
            at = np.clip(at, -0.97, 1)
            locus = at[:, None] * z
            centre = flat(c + locus - crown, radial)
            dep = dot(crown - c - locus, radial)
            depth = np.clip((dep - 0.08) / 0.65, 0.0, 1.0)
            below = dot(centre, vertical)

            downward = unit(centre - vertical * np.maximum(0.185, 0.34 + below)[:, None])
            space = np.maximum(0.735 - norm(centre), 0.0)
            active = intent * depth * np.clip((at + 0.85) * 1.85, 0.0, 1.0)
            direction = 1.05 * downward * (active * space)[:, None]
            push += direction
            spin += np.cross(locus, direction)
            stabilise = -0.065 * offset - (4.2 + 9.2 * (i / iterations) ** 4) * flat(offset, ray)
            push += stabilise
            spin += np.cross(-z, stabilise)
            shift = c - base
            spin += 0.065 * np.cross(z, old[:, :, 2])
            push += -0.048 * shift
            from_rest = z - old[:, :, 2]
            push += 1.18 * (smooth(shift, 0.039, fps) - shift)
            spin += 1.35 * np.cross(z, smooth(from_rest, 0.039, fps) - from_rest)
            step = 0.074 * (1.0 - 0.66 * i / iterations)
            angle = clip(spin * step, 0.026)
            delta = z + np.cross(angle, z)
            r[:] = frame(old[:, :, 0], delta)
            c += clip(step * push, 0.047)
            for p, q, size, lo, hi in (
                (mid, chest, CHEST, -0.491, -0.015),
                (crown, head, HEAD, -0.124, 100),
                (*blocks[0], HALF, -0.126, 100),
                (*blocks[1], HALF, -0.126, 100),
            ):
                g, d = separate(p, q, size, c, r, HALF)(p, c)
                c += d * (np.clip(g, lo, hi) - g)[:, None]
        a, u = blocks[2]
        b, v = blocks[3]
        g, d = separate(a, u, HALF, b, v, HALF)(a, b)
        slip = 0.5 * d * np.maximum(-0.13 - g, 0.0)[:, None]
        a -= slip
        b += slip
    commit(mid, chest, crown, head, blocks, before, data, region, eye, keep, fps)


def stage(mid, chest, crown, head, blocks, observed, plan):
    if not observed or len(mid) < 6 or plan.get("motion_reader"):
        return
    if any(a.get("corrected") or a.get("method") != "2d" for a in observed.values()):
        return
    eyes = np.array([d["projection"][:3] for d in observed.values()])
    if np.ptp(eyes, axis=0).max() > 0.0002:
        return
    eye = np.broadcast_to(eyes[0], mid.shape)
    shape(mid, chest, crown, head, blocks, observed, plan, eye)
