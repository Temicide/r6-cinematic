"""Keep the shoulder seated without pushing a thick R6 sleeve out of the frame."""

import math
import numpy as np
from seating import HALF, HEAD, CHEST, gap, sole, classic_pose, portable_pose, matrix
from retarget import unit, length
from frame_limits import SIGNS
from landmarks import CHAINS


def limits(camera, aspect):
    back = unit(camera[:3] - camera[3:6])
    right = unit(np.cross([0.0, 0.0, 1.0], back))
    up = np.cross(back, right)
    c, s = math.cos(math.radians(camera[7])), math.sin(math.radians(camera[7]))
    basis = np.stack([c * right + s * up, c * up - s * right, back])
    span = math.tan(math.radians(camera[6] / 2)) * np.array([aspect, 1]) * 0.96

    def outside(center, r):
        corners = (center - camera[:3] + (SIGNS * HALF) @ r.T) @ basis.T
        return np.maximum(0, (abs(corners[:, :2]) + corners[:, 2:] * span)).ravel()

    return outside


def socket(chest, arm, sign):
    """Error from the anatomical socket to the upper portion of the arm cuboid."""
    anchor = chest[0] + chest[1] @ [sign, 0.0, 0.5]
    point = arm[1].T @ (anchor - arm[0])
    offset = point - np.clip(point, [-0.5, -0.5, 0.08], [0.5, 0.5, 1.0])
    return offset, length(point - [0.0, 0.0, 1.0])


def fit(blocks, part, base, prior, outside, classic, eye=None):
    center, r = blocks[part]
    chest = blocks["torso"]
    upper = np.array([0.50, 0.50, 0.45])
    sign = 1 if part == "right_arm" else -1
    others = [
        (q, HEAD if k == "head" else HALF) for k, q in blocks.items() if k not in ("torso", part)
    ]
    clear = [min(-0.143, gap(q, size, (center, r))) for q, size in others]

    def trial(x):
        mat = matrix(base + np.degrees(x[3:]), sign)
        return center + x[:3], mat if classic else chest[1] @ mat

    # During a second pass keep the already solved wrist on its camera ray.
    # This is a depth adjustment, constrained by the first pass and other limbs.
    anchor = eye is not None
    if anchor:
        ray = unit(center - r[:, 2] - eye)
        blocked = outside(center, r)

    def residual(x):
        y, q = trial(x)
        arm = (y, q)
        seam = gap(chest, CHEST, arm)
        top = gap(chest, CHEST, (y + 0.55 * q[:, 2], q), upper)
        cover = [min(0, gap(o, size, arm) - g) for (o, size), g in zip(others, clear)]
        shoulder = chest[1].T @ (y + q[:, 2] - chest[0]) - [sign * 1.10, 0.0, 0.56]
        delta = x[:3] + r[:, 2] - q[:, 2]
        overflow = outside(y, q)
        if anchor:
            miss, end = socket(chest, arm, sign)
            priorities = np.r_[
                2.4 * (x - prior),
                0.60 * shoulder,
                7.0 * miss,
                4.0 * max(0, end - 0.88),
                14.0 * (delta - ray * (delta @ ray)),
                1.5 * delta,
            ]
            overflow = np.maximum(0, overflow - blocked)
        else:
            priorities = np.r_[1.3 * (x - prior), shoulder, 1.10 * delta]
        return np.r_[
            x,
            priorities,
            20 * overflow,
            18 * min(0, seam + 0.31),
            35 * max(0, seam + 0.04),
            36 * max(0, top + 0.01),
            30 * min(0, sole(arm)),
            16 * np.array(cover),
        ]

    # Work in world studs and small angular changes in radians. Damping
    # handles a contact axis changing as the block turns past a corner.
    def run(x):
        loss = residual(x)
        score = loss @ loss
        damping = 0.85
        for _ in range(11):
            grad = np.stack([(residual(x + di) - loss) / 0.002 for di in np.eye(6) * 0.002], axis=1)
            step = np.linalg.solve(grad.T @ grad + damping * np.eye(6), -grad.T @ loss)
            if length(step) < 0.0006:
                break
            step *= min(1.0, 0.34 / length(step))
            for alpha in (1.0, 0.45, 0.18):
                target = x + alpha * step
                value = residual(target)
                if value @ value + 0.00001 < score:
                    x = target
                    loss = value
                    score = loss @ loss
                    damping = max(0.2, damping / 2)
                    break
            else:
                damping *= 10
        return score, x

    score, x = run(np.zeros(6))
    if score > (7.0 if anchor else 1.1) or length(x[:3]) > 0.72:
        for ax in (-0.53, 0.53):
            y = prior * 0.45
            y[3] += ax
            val, solution = run(y)
            if val < score:
                score, x = val, solution
    return x, trial(x)


def adjust(samples, observed, plan, classic=False):
    if plan.get("fit_silhouette") and not plan.get("holds"):
        solve(samples, observed, plan, classic, anchor=False)
    solve(samples, observed, plan, classic, anchor=True)


def solve(samples, observed, plan, classic, anchor):
    if not classic:
        from body import Actor

        actor = Actor("Fit", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])

    def pose(row):
        return classic_pose(row, {}) if classic else portable_pose(row, actor)

    past = {}
    cuts = set(plan.get("cuts", []))
    for f, d in sorted(observed.items()):
        if f in cuts:
            past.clear()
        if d["method"] not in ("2d", "3d") or d.get("corrected"):
            continue
        blocks = d["body"]
        row = samples[f]
        outside = limits(d["projection"], plan["aspect"])
        for part in ("right_arm", "left_arm"):
            joint, _, tip = CHAINS[part]
            if part not in blocks or part not in row:
                continue
            orig = blocks[part]
            over = max(outside(*orig))
            if anchor:
                sign = 1 if part == "right_arm" else -1
                chest = blocks["torso"]
                old, before = socket(chest, orig, sign)
                if length(old) < 0.16 and before < 0.93:
                    continue
            elif not {joint, tip} <= d["uv"].keys() or not 0.005 <= over <= 0.94:
                continue
            prior = past.get((f - 1, part), np.zeros(6))
            x, (center, r) = fit(
                blocks,
                part,
                row[part],
                prior,
                outside,
                classic,
                d["projection"][:3] if anchor else None,
            )
            shade = gap(blocks["torso"], CHEST, (center, r))
            if not (-0.49 < shade < 0.002) or sole((center, r)) < -0.004:
                continue
            if anchor:
                miss, after = socket(chest, (center, r), sign)
                if length(miss) > length(old) + 0.03 or after > before + 0.19:
                    continue
                if max(outside(center, r)) > over + 0.023 or length(x[3:]) > 0.65:
                    continue
            elif max(outside(center, r)) >= 0.9 * over or length(x[3:]) > 1.05:
                continue
            key = part + "_shift"
            draw = row[part] + np.degrees(x[3:])
            bind = pose({**row, part: draw, key: np.zeros(3)})
            shift = center - blocks["torso"][0] + bind["torso"][0] - bind[part][0]
            if length(shift) > 1.62 or length(x[:3]) > 1.30:
                continue
            if any(
                gap(block, HEAD if key2 == "head" else HALF, (center, r))
                < min(-0.19, gap(block, HEAD if key2 == "head" else HALF, orig)) - 0.01
                for key2, block in blocks.items()
                if key2 not in (part, "torso")
            ):
                continue
            past[f, part] = x
            row[part] = draw
            row[key] = shift
            blocks[part] = center, r
