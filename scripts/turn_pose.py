"""Resolve a sustained shoulder turn in a fixed shot from the visible midline."""

import numpy as np
from capture_rig import frame, dot
from capture_support import unit, norm, smooth
from refine import axes


def yaw(mid, chest, crown, head, blocks, observed, plan, *, swing=True):
    from full_turn import follow

    if follow(mid, chest, crown, head, blocks, observed, plan):
        return
    ticks = np.array(sorted(observed)) - 1
    rows = [observed[t + 1] for t in ticks]

    right, up, back = axes(rows)
    if plan.get("advancing"):
        back = unit(back * [1, 1, 0])
    if abs(back[2]) > 0.032 or max(abs(back[:2])) < 0.98:
        return
    order = np.arange(len(mid))
    asp = plan["aspect"]
    fps = plan["fps"]

    def sample(name):
        v = np.array([d["uv"].get(name, [np.nan, np.nan]) for d in rows])
        good = np.isfinite(v[:, 0])
        if good.mean() < 0.65:
            return
        return np.stack([np.interp(order, ticks[good], col[good]) for col in v.T], 1) * [asp, 1.0]

    left, right_shoulder, nose, neck, hip = map(
        sample, ("left_shoulder", "right_shoulder", "nose", "neck", "hip")
    )
    if any(p is None for p in (left, right_shoulder, nose, neck, hip)):
        return
    spine = unit(neck - hip)
    across = np.column_stack([-spine[:, 1], spine[:, 0]])
    segment = norm(neck - hip)
    neutral = np.percentile(segment, 85)
    if neutral < 0.08 or np.percentile(-spine[:, 1], 10) < 0.73:
        return
    width = smooth(dot(left - right_shoulder, across), 0.060, fps)
    # Use the widest stable span as a neutral reading. In a nearly
    # profile shot it can remain foreshortened throughout.
    side = abs(back[0]) > 0.9
    typical = np.clip(
        np.percentile(abs(width), 96), (0.73 if side else 0.61) * neutral, 0.88 * neutral
    )
    cos = np.clip(width / typical, -1, 1)
    if np.ptp(np.percentile(cos, [8, 92])) < 0.20:
        return
    evidence = smooth(dot(nose - neck, across) / neutral, 0.16, fps)
    if side:
        angle = np.arccos(np.clip(cos, -0.956, 0.956)) * np.sign(back[0])
    else:
        # A face staying level relative to the shoulders can still turn
        # into profile. Only use its direction when the shoulders narrow.
        profile = abs(cos) < 0.72
        sign_source = evidence
        front = sample("head")
        sign_from_face = None
        if front is not None:
            sign_from_face = smooth(dot(nose - front, across) / neutral, 0.115, fps)
            clear = profile & (abs(sign_from_face) > 0.049)
            crossing = (cos * np.sign(back[1]) < -0.15).mean() > 0.08
            if clear.mean() > 0.12 and (abs(evidence[profile]).mean() < 0.081 or crossing):
                sign_source = sign_from_face * 1.48
        frac = profile & (abs(sign_source) > 0.066)
        if frac.mean() < 0.08:
            return
        strength = smooth(frac * np.clip(sign_source / 0.12, -1, 1), 0.24, fps)
        sign = np.clip(strength / 0.165, -1, 1)
        angle = np.arccos(np.clip(cos * np.sign(back[1]), -0.987, 1)) * sign
        if back[1] < 0:
            angle = np.pi - angle
    angle = smooth(angle, 0.077, fps)
    new = frame(back * np.sin(angle[:, None]) - right * np.cos(angle[:, None]), chest[:, :, 2])
    before = chest.copy()
    yaw_delta = new @ before.transpose(0, 2, 1)
    gaze = frame((yaw_delta @ head)[:, :, 0], unit(0.47 * head[:, :, 2] + 0.53 * new[:, :, 2]))
    # A two-handed swing can turn the shoulders while the head
    # remains on the incoming play. Preserve that independent gaze.
    if swing and not side:
        from swing_grip import windup

        drive = windup(angle, width, neutral, observed, plan, back)
        if drive is not angle:
            plan["windup"] = True
            new = frame(
                back * np.sin(drive[:, None]) - right * np.cos(drive[:, None]), chest[:, :, 2]
            )
    result = []
    # Keep the acting end. Re-aim each sleeve towards the new shoulder and
    # allow a partial step in depth along the existing sightline.
    off = new[:, :, 0] - before[:, :, 0]
    eye = rows[0]["projection"][:3]
    for j, (c, r) in enumerate(blocks[2:]):
        sign = 1 if j % 2 == 0 else -1
        z = r[:, :, 2].copy()
        tip = c - z
        delta = sign * 1.37 * off
        step = (delta @ back)[:, None]
        ray = (eye - tip) / np.maximum((eye - tip) @ back, 1.0)[:, None]
        travel = ray * step * 0.75
        direction = unit(z + 0.5 * (delta - travel))
        direction = unit(0.19 * z + 0.81 * direction)
        if np.min(norm(direction)) < 0.99 or np.any(dot(z, direction) < -0.72):
            raise ValueError("Ambiguous arm direction during the shoulder turn.")
        # Parallel transport keeps roll connected across the reach.
        diff = direction + z
        x = r[:, :, 0].copy()
        pole = x - diff * (dot(x, direction) / np.maximum(1.0 + dot(z, direction), 0.25))[:, None]
        turn = frame(pole, direction)
        result.append((tip + travel + direction, turn))
    for (c, r), (point, axis) in zip(blocks[2:], result):
        c[:], r[:] = point, axis
    chest[:] = new
    head[:] = gaze
    crown[:] = mid + chest[:, :, 2] + 0.5 * head[:, :, 2]
