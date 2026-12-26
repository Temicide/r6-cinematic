"""Estimate constraints from measured 3D joints, with no assumptions about the action."""

from dataclasses import dataclass
import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1.0e-9)


def intervals(mask):
    marks = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(i), int(j)) for i, j in marks.reshape(-1, 2)]


def smooth(x, seconds, fps):
    """Symmetric filtering with a short radius. No phase shift on a linear path."""
    sigma = seconds * fps
    if sigma < 0.25:
        return x.copy()
    n = len(x)
    radius = min(n - 1, max(1, round(2.5 * sigma)))
    t = np.arange(-radius, radius + 1)
    w = np.exp(-0.5 * (t / sigma) ** 2)
    pad = np.pad(x, [(radius, radius)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return sum(k * pad[i : i + n] for i, k in enumerate(w / w.sum()))


@dataclass
class Stage:
    points: np.ndarray
    head: np.ndarray
    shoulders: np.ndarray
    pelvis: np.ndarray
    arm_span: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    support: list
    scaled_floor: float
    scale: float
    fps: float
    transform: np.ndarray
    seated: np.ndarray
    adjustments: list
    stand_drop: np.ndarray


def supports(path, low, fps, part, inverted=None, possible_load=None):
    """A loaded print uses height, horizontal speed and vertical speed.

    Stop the print if the foot rolls too far from its starting place. Do not
    count a slow apex as support. All times are on the requested output clock.
    """
    n = len(path)
    delta = np.diff(path, axis=0) * fps
    step = np.r_[norm(delta[:1, :2]), norm(delta[:, :2])]
    speed = np.minimum(step, np.r_[step[1:], step[-1]])
    vz = np.abs(np.gradient(low) * fps)
    hand = part.endswith("arm")
    armed = (
        (low < (0.18 if hand else 0.094))
        & (speed < (2.1 if hand else 1.25))
        & (vz < (2.6 if hand else 1.7))
    )
    if hand and inverted is not None:
        # The marker is at the wrist above the palm. During a handstand or
        # cartwheel accept a slightly elevated wrist only next to a low,
        # stationary hand sample and only with the chest below the hip.
        early = inverted & (low < 0.27) & (speed < 2.2) & (vz < 4.1)
        near = (low < 0.32) | ((np.gradient(low) < 0) & (low < 0.48))
        possible = inverted & near & (speed < 2.7) & (vz < 3.9)
        for a, b in intervals(possible):
            if np.any(early[a:b]):
                armed[a:b] = True
    if hand:
        # A wrist close to the floor can pass briefly between the
        # loading and rolling tests. Bridge only very short gaps with
        # small measured travel. Never join a release over an obstacle.
        for a, b in intervals(~armed):
            if (
                a
                and b < n
                and b - a <= max(1, round(0.09 * fps))
                and np.max(low[a:b]) < 0.265
                and norm(path[b, :2] - path[a - 1, :2]) < 0.31
            ):
                armed[a:b] = True
    if possible_load is not None:
        armed &= possible_load
    result = []
    weight = np.zeros(n)
    targets = path[:, :2].copy()
    fade = max(1, round(0.085 * fps))
    minimum = max(2, round(fps * (0.06 if hand else 0.095)))
    for a, b in intervals(armed):
        i = a
        while i < b:
            j = i + 1
            while j < b and norm(path[j, :2] - path[i, :2]) < 0.23:
                j += 1
            # A loading palm can roll from fingers to heel while the
            # body turns around it. Treat a compact interval as one
            # contact, otherwise two fits can put it on opposite sides.
            if hand and j < b:
                ray = path[i:b, :2]
                if norm(ray.max(0) - ray.min(0)) <= 0.69:
                    j = b
                elif j - i >= minimum:
                    # A moving support needs a transfer frame. Never
                    # jump between unrelated fixed prints on adjacent keys.
                    j -= 1
            if j - i >= minimum:
                at = np.median(path[i:j, :2], axis=0)
                result.append({"part": part, "from": i + 1, "to": j, "at": at.round(6).tolist()})
                for k in range(max(0, i - fade), min(n, j + fade)):
                    f = 1 - max(i - k, k - j + 1, 0) / (fade + 1.0)
                    ease = f * f * (3 - 2 * f)
                    if ease > weight[k]:
                        targets[k] = (1 - ease) * path[k, :2] + ease * at
                        weight[k] = ease
            i = j + int(hand and j < b)
    return targets, weight, result


def measure(samples, floor=None, keep_heading=False, grounded=True):
    """Place the initial hip at the origin and normalise the two leg lengths to R6."""
    p = samples.xyz.copy()
    fps = samples.fps
    leg = np.median(norm(p[:, [9, 12]] - p[:, [10, 13]]) + norm(p[:, [10, 13]] - p[:, [11, 14]]))
    if not np.isfinite(leg) or leg < 1e-6:
        raise ValueError("Invalid source leg length")
    scale = 2 / leg
    p *= scale
    origin = p[0, 0, :2].copy()
    p[:, :, :2] -= origin
    # Establish a world heading once, then retain the yaw of the entire action.
    right = p[0, 9] - p[0, 12]
    if norm(right[:2]) < 0.14:
        right = p[0, 3] - p[0, 6]
    yaw = 0.0 if keep_heading else np.arctan2(right[1], right[0])
    c, s = np.cos(yaw), np.sin(yaw)
    align = np.array([[c, s, 0], [-s, c, 0], [0.0, 0.0, 1.0]])
    p = p @ align.T
    head = align @ samples.head
    # A short low-pass removes sub-pixel marker chatter, preserving fast turns.
    p = smooth(p, 0.012, fps)
    feet = p[:, [11, 14]]
    toes = p[:, [15, 16]]
    toe_seen = np.array([name in samples.names for name in ("right_toe", "left_toe")])
    arch = np.where(toe_seen, 0.08, 0.0)
    level = np.minimum(feet[:, :, 2], toes[:, :, 2] + arch)
    stand_drop = np.zeros(len(p))
    if floor is None:
        # Use both sides. A lifted knee, seated performer or aerial sequence
        # may never show the ground. An explicit floor is authoritative.
        ground = float(np.percentile(level, 3))
        other = float(np.percentile(p[:, [0, 2, 5, 8, 10, 13], 2], 2))
        ground = min(ground, other + 0.12)
        if grounded:
            bias = standing_offset(p, level, ground, fps)
            if bias:
                # Human ankle markers sit above the sole. During standing
                # adapt their height to the loaded end of a rigid block.
                # Do not lower an already supported sit or floor roll.
                weight = np.clip((p[:, 0, 2] - ground - 0.90) / 0.98, 0.0, 1.0)
                weight *= np.clip((p[:, 1, 2] - ground - 1.24) / 0.95, 0.0, 1.0)
                weight = smooth(weight * weight * (3.0 - 2.0 * weight), 0.083, fps)
                stand_drop = bias * weight
                p[:, :, 2] -= stand_drop[:, None]
                level -= stand_drop[:, None]
    else:
        if not np.isfinite(floor):
            raise ValueError("Floor must be finite in source units")
        ground = float(floor) * scale
    if not grounded:
        if floor is not None:
            raise ValueError("A free take cannot also specify a floor")
        ground = p[0, 0, 2] - 2.0
    p[:, :, 2] -= ground
    shoulders = unit(p[:, 3] - p[:, 6])
    pelvis = unit(p[:, 9] - p[:, 12])
    arm_span = np.median(
        norm(p[:, [3, 6]] - p[:, [4, 7]]) + norm(p[:, [4, 7]] - p[:, [5, 8]]), axis=0
    )
    lift = np.maximum(0, level - ground)
    target = p[:, [11, 14, 5, 8]].copy()
    target[:, :2, 2] = lift
    # Widen the hip spacing to two one-stud blocks without changing which
    # ankle crosses in front. Keep each locked target in stage coordinates.
    width = norm((p[:, 9] - p[:, 12]))[:, None]
    expansion = np.clip(0.5 * (1.05 - width), 0.0, 0.44) * pelvis
    target[:, 0, :2] += expansion[:, :2]
    target[:, 1, :2] -= expansion[:, :2]
    weight = np.zeros((len(p), 4))
    inverted = (p[:, 1, 2] < p[:, 0, 2] - 0.12) & (p[:, 2, 2] < 1.82)
    # A hand can touch before a wrist marker reaches the ground.
    target[:, 2:, 2] -= 0.15 * np.clip((p[:, [4, 7], 2] - p[:, [5, 8], 2]) / 0.4, 0, 1)
    support = []
    for j, part in enumerate(("right_leg", "left_leg", "right_arm", "left_arm")):
        if not grounded:
            continue
        # A floor roll can load the upper arm, shoulder or folded
        # shin. A stationary distal marker need not carry any weight.
        shoulder, elbow, wrist = (3, 4, 5) if j % 2 == 0 else (6, 7, 8)
        hip, knee, ankle = (9, 10, 11) if j % 2 == 0 else (12, 13, 14)
        if j >= 2:
            slope = p[:, shoulder, 2] - p[:, wrist, 2]
            rise = p[:, elbow, 2] - p[:, wrist, 2]
            possible_load = (slope > 0.20) | ((rise > 0.23) & (slope > -0.075))
        else:
            folded = (p[:, knee, 2] < 0.2) & (p[:, knee, 2] < p[:, ankle, 2] + 0.055)
            possible_load = ~(folded & (p[:, hip, 2] < 0.68))
        target[:, j, :2], weight[:, j], events = supports(
            target[:, j], target[:, j, 2], fps, part, inverted, possible_load
        )
        if j >= 2:
            for event in events:
                event["check"] = "inferred palm contact"
        support.extend(events)
        target[:, j, 2] = np.maximum(0, target[:, j, 2]) * (1 - weight[:, j])
        if j < 2:
            # A shuffling step between separate stationary prints needs room for
            # the sole to pass. Leave deliberate glides and long swings alone.
            for q, r in zip(events, events[1:]):
                lo, hi = q["to"], r["from"] - 1
                shift = norm(np.subtract(q["at"], r["at"]))
                if not 1 <= hi - lo <= 0.21 * fps or not 0.14 < shift < 1.4:
                    continue
                u = np.arange(1, hi - lo + 1) / (hi - lo + 1)
                height = np.minimum(0.09, 0.31 * shift) * 4 * u * (1 - u)
                target[lo:hi, j, 2] = np.maximum(target[lo:hi, j, 2], height)

    seated = np.zeros(len(p))
    if grounded:
        # An unsupported low pelvis can carry the load while the feet rise.
        # Test the recording before fitting. A fast roll through the same
        # height or a raised knee during a stride must not trigger a seat.
        velocity = norm(np.gradient(p[:, 0], axis=0)) * fps
        still = (velocity < 1.80) & (p[:, 0, 2] < 0.74)
        tucked = np.min(p[:, [10, 13], 2], axis=1) > p[:, 0, 2] + 0.035
        high = (p[:, 1, 2] - p[:, 0, 2]) > 0.25
        clear = np.min(lift, axis=1) > 0.15
        for lo, hi in intervals(still & high & (clear | tucked)):
            if hi - lo >= max(3, round(fps * 0.12)):
                seated[lo:hi] = 1.0
        seated = np.maximum(seated, smooth(seated, 0.066, fps))
    transform = np.eye(4)
    transform[:3, :3] = align * scale
    transform[:3, 3] = -(align @ np.r_[origin, ground])
    return Stage(
        p,
        head,
        shoulders,
        pelvis,
        arm_span,
        target,
        weight,
        support,
        ground,
        scale,
        fps,
        transform,
        seated,
        [],
        stand_drop,
    )


def standing_offset(p, level, ground, fps):
    height = p[:, 0:1, 2] - p[:, [11, 14], 2]
    low = level - ground
    speed = norm(np.gradient(p[:, [11, 14]], axis=0)) * fps

    # A slow flat foot under an upright, raised hip. Exclude crouches,
    # brief deceleration at flight peaks and knees loaded on the stage.
    stance = (
        (height > 1.39)
        & (low < 0.70)
        & (speed < 1.02)
        & (low < (low.min(1, keepdims=True) + 0.14))
        & (p[:, 1:2, 2] - p[:, :1, 2] > 0.44)
    )
    selected = np.zeros_like(stance)
    for k in range(2):
        for a, b in intervals(stance[:, k]):
            if b - a >= max(4, round(0.2 * fps)):
                selected[a:b, k] = True
    a = low[selected]
    if len(a) < max(8, 0.38 * fps):
        return 0.0
    level = np.percentile(a, 24)
    low_cluster = np.sum(abs(a - 0.035) < 0.10)
    if low_cluster >= max(6, len(a) * 0.15) or np.sum(abs(a - level) < 0.123) < len(a) * 0.5:
        return 0.0
    return float(level) if level > 0.115 else 0.0
