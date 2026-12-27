"""Recover the two knee and ankle paths together through a change of facing.

An actor can go from profile into a run toward or away from the lens in
one shot. Hip width then matters as well as the animated chest twist.
Keep the camera, upper body, exposure timing and block sizes unchanged.
"""

import numpy as np

from paired_fit import Drawings, CHEST, HEAD, HALF, change, dot, gap, norm, solve, unit


def evidence(data, aspect):
    names = ("hip", "neck", "right_hip", "left_hip", "right_ankle", "left_ankle")
    if not 8 <= len(data) <= 64 or any(
        d.get("method") != "2d"
        or d.get("corrected")
        or d.get("rigid")
        or "leg" in d.get("identity_review", ())
        or "leg" in d.get("reassigned", ())
        or d.get("hint") not in ("auto", None)
        or set(d) & {"camera", "fov", "follow", "stage_offset"}
        or not all(k in d["uv"] for k in names)
        for d in data
    ):
        return
    hip, neck, r, left, a, b = np.array([[d["uv"][k] for d in data] for k in names])
    length = norm((neck - hip) * [aspect, 1.0])
    if min(length) < 0.078:
        return
    width = (r - left)[:, 0] * aspect / length
    high = (a - b)[:, 1] / length
    if (
        np.median(abs(width[:3])) > 0.30
        or np.median(abs(width[-4:])) < 0.45
        or np.min(abs(width[-3:])) < 0.32
        or np.min(width[-4:]) * np.max(width[-4:]) <= 0
        or (high > 0.55).sum() < 2
        or (high < -0.55).sum() < 2
    ):
        return
    return width, high


def prepare(observed, plan):
    """Require evidence on the exposures the player will actually see."""
    if (
        not plan.get("actor_clock")
        or not plan.get("hold_camera")
        or not plan.get("fit_scale")
        or plan.get("plants")
        or plan.get("flights")
        or plan.get("motion_reader")
        or plan.get("tripod")
        or len(plan.get("holds", ())) < 2
        or len(observed) != plan.get("frames")
    ):
        return False
    skip = {f for a, b in plan["holds"] for f in range(a + 1, b + 1)}
    if evidence([observed[f] for f in sorted(observed) if f not in skip], plan["aspect"]) is None:
        return False
    for a, b in plan["holds"]:
        if a in observed:
            observed[a]["exposed_until"] = b
    for d in observed.values():
        d["turning_stride"] = True
    return True


def fit(body, origin, rays, evidence, fps):
    mid, chest = body[0]
    width, high = evidence
    # The guide script stores free leg rotations in the original actor
    # frame. Turn the pelvis with the chest only where both hips agree.
    hip = mid - 0.85 * chest[..., 2] - [0.0, 0.0, 0.15]
    view = unit((mid - origin) * [1, 1, 0])
    across = np.cross(view, [0.0, 0.0, 1.0])
    turned = unit(chest[..., 0] * [1, 1, 0])
    yaw = np.where(
        dot(turned, across) * width > 0, np.clip((abs(width) - 0.14) / 0.43, 0.0, 1.0), 0.0
    )
    axis = unit([1.0, 0.0, 0.0] + (turned - [1.0, 0.0, 0.0]) * yaw[:, None])

    # Work with the separation of the two ankles. The human shin can
    # project farther than an entire R6 leg. Keep one provisional sole
    # down rather than stretching the block past the measurable endpoint.
    def moved(x):
        blocks = []
        for j, ((c, m), y) in enumerate(zip(body[4:], np.split(x, 2, -1))):
            r = change(y[..., 3:]) @ m
            p = c + y[..., :3]
            side = (1 - 2 * j) * high
            can_lift = side < -0.20
            rest = np.maximum(0.075, c[:, 2] - np.abs(m[:, 2, :]) @ HALF)
            p[..., 2] = (
                np.abs(r[..., 2, :]) @ HALF
                + 0.001
                + np.where(can_lift, np.maximum(0.0, rest + y[..., 2]), 0.0)
            )
            blocks.append((p, r))
        return blocks

    def sample(x, s):
        legs = moved(x)
        terms = [1.13 * x]
        path = [0.32 * x]

        for j, (c, r) in enumerate(legs):
            sign = 1 - 2 * j
            v = r[..., 2]
            tip = c - v
            top = c + v

            ray = rays[j]
            residual = tip - origin
            error = residual - dot(residual, ray)[..., None] * ray
            socket = top - hip - sign * 0.5 * axis
            sole = c[..., 2] - np.abs(r[..., 2, :]) @ HALF
            join = gap(body[0], (c, r), CHEST)
            upper = gap(body[0], (c + v * 0.5, r), CHEST, [0.5, 0.5, 0.5])
            lift = np.clip((-sign * high - 0.44) * 0.51, 0.0, 0.55)
            terms.extend(
                [
                    (5.0 + 3.0 * np.clip(-sign * high, 0.0, 1.0))[:, None] * error,
                    2.89 * socket,
                    11.0 * np.maximum(norm(socket)[..., None] - 0.78, 0.0),
                    s * np.maximum(join + 0.064, 0.0),
                    s * np.minimum(join + 0.35, 0.0),
                    s * np.maximum(upper + 0.044, 0.0),
                    s * np.minimum(gap(body[1], (c, r), HEAD) + 0.12, 0.0),
                    s * np.minimum(gap(body[2], (c, r)) + 0.052, 0.0),
                    s * np.minimum(gap(body[3], (c, r)) + 0.052, 0.0),
                    10.0 * np.minimum(0.0, sole - lift)[..., None],
                ]
            )
            # A stable ankle can still flicker if the solver alternates
            # which corner of its square sole contacts the ground.
            path.extend(
                [0.82 * (tip - hip), 0.76 * v, 0.70 * socket, 0.95 * r[..., 0], 0.95 * r[..., 1]]
            )
        p = legs[0][0] - legs[1][0]
        spread = dot(axis, p)
        for _, m in legs:
            spread -= np.abs(np.einsum("...ni,...nij->...nj", axis, m)) @ HALF
        terms.extend(
            [
                s * np.minimum(gap(*legs) + 0.015, 0.0),
                8.0 * np.minimum(dot(axis, p)[..., None] - 0.7, 0.0),
                11.0 * yaw[:, None] * np.minimum(spread[..., None] + 0.13, 0.0),
            ]
        )
        return np.concatenate(terms, -1), np.concatenate(path, -1)

    return moved(solve(sample, len(mid), 12, fps, grounded=True))


def stride(samples, observed, plan, classic):
    if (
        not plan.get("actor_clock")
        or not plan.get("fit_scale")
        or plan.get("plants")
        or plan.get("flights")
        or plan.get("motion_reader")
        or plan.get("tripod")
    ):
        return False
    clip = Drawings(sorted(observed), samples, observed, plan, {}, classic)
    if not clip.body:
        return False
    info = evidence(clip.data, plan["aspect"])
    if info is None:
        return False
    rays = [clip.ray(k) for k in ("right_ankle", "left_ankle")]
    try:
        right, left = fit(clip.body, clip.origins, rays, info, plan["fps"])
    except np.linalg.LinAlgError:
        return False

    # A fitting compromise must earn its motion on the source evidence.
    # Compare distances to the image rays in studs, before floor clamping.
    def error(legs):
        delta = np.array([c - r[..., 2] - clip.origins for c, r in legs])
        return norm(delta - dot(delta, np.asarray(rays))[..., None] * rays)

    before = error(clip.body[4:])
    after = error((right, left))
    if (
        not np.isfinite(after).all()
        or after.mean() >= before.mean()
        or np.any(after.mean(1) > before.mean(1) + 0.018)
        or np.max(after - before) > 0.32
    ):
        return False
    if not clip.update(samples, {4: right, 5: left}):
        return False
    for d in clip.data:
        d["held_reach"] = [
            "right_leg",
            "right_knee",
            "right_leg_shift",
            "left_leg",
            "left_knee",
            "left_leg_shift",
        ]
    return True
