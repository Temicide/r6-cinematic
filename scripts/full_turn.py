"""Estimate a continuous turn from the signed shoulder width and profile."""

from capture_rig import frame, dot
from capture_support import unit, norm, smooth
from refine import axes
import numpy as np


def facing(mid, observed, plan):
    ticks = np.array(sorted(observed)) - 1
    rows = [observed[i + 1] for i in ticks]
    fps = plan["fps"]
    if len(rows) < 6 or not plan.get("clip") or any(k != 1 for k in plan.get("cuts", ())):
        return
    if any(r.get("corrected") or "projection" not in r for r in rows):
        return
    if len(rows) < 0.76 * len(mid) or np.max(np.diff(ticks)) > max(3, round(0.38 * fps)):
        return
    if not np.allclose([d["projection"] for d in rows], rows[0]["projection"], atol=1.0e-5, rtol=0):
        return
    _, _, back = axes(rows)
    if plan.get("advancing"):
        back = unit(back * [1.0, 1.0, 0])
    if abs(back[2]) > 0.032 or max(abs(back[:2])) < 0.98:
        return
    n = len(mid)
    t = np.arange(n)
    if n < 0.6 * fps or ticks[0] < 0 or ticks[-1] >= n:
        return

    def sample(name):
        v = np.array([r["uv"].get(name, [np.nan, np.nan]) for r in rows])
        good = np.isfinite(v[:, 0])
        if good.sum() < len(rows) * 0.5:
            return
        return np.stack([np.interp(t, ticks[good], q[good]) for q in v.T], 1) * [
            plan["aspect"],
            1.0,
        ]

    left, r, p, h, nose, head = map(
        sample, "left_shoulder right_shoulder hip neck nose head".split()
    )
    if any(x is None for x in (left, r, p, h, nose, head)):
        return
    spine = h - p
    length = norm(spine)
    scale = np.percentile(length, 85)
    up = -unit(spine)[:, 1]
    upright = (up > 0.67) & (length >= 0.57 * scale)
    if scale < 0.08 or upright.mean() < 0.75 or np.percentile(up, 2) < -0.25:
        return
    across = unit(np.stack([-spine[:, 1], spine[:, 0]], 1))
    mag = smooth(np.clip(length, 0.81 * scale, 1.16 * scale), 0.14, fps)
    raw = dot(left - r, across) / mag
    # When the upper arms have clearly been exchanged during a short
    # observation failure, use both surrounding poses for shoulder order.
    from capture_support import intervals

    questionable = np.zeros(n, bool)
    for i, row in zip(ticks, rows):
        if "arm" in (row.get("reassigned") or ()):
            questionable[i] = True
    if questionable.any():
        spread = max(1, round(fps * 0.052))
        marked = np.convolve(questionable, np.ones(min(2 * spread + 1, n)), "same") > 0
        for a, b in intervals(marked):
            if a == 0 or b >= n or b - a > 0.42 * fps:
                continue
            l0 = np.median(raw[max(0, a - spread) : a])
            r0 = np.median(raw[b : b + spread])
            if l0 * r0 < 0.045 or np.min(raw[a:b] * np.sign(l0)) > -0.21:
                continue
            raw[a:b] = np.linspace(raw[a - 1], raw[b], b - a + 2)[1:-1]
    width = smooth(raw, 0.044, fps)
    neutral = np.clip(np.percentile(abs(width), 93), 0.56, 0.78)
    cosine = np.clip(width / neutral, -1.0, 1.0)
    if np.percentile(cosine, 7) > -0.27 or np.percentile(cosine, 93) < 0.27:
        return
    fid = smooth(dot(nose - head, across) / mag, 0.068, fps)
    off = smooth(dot(nose - h, across) / mag, 0.095, fps)
    face = np.clip(0.66 * fid / 0.135 + 0.34 * off / 0.235, -1.0, 1.0)
    # Resolve the two possible profiles over the whole continuous movement.
    # Near an axial view the head can turn alone. Prioritise the shoulders there.
    reliable = (abs(cosine) < 0.70) & (abs(face) > 0.34)
    if reliable.sum() < max(4, 0.06 * n):
        return
    opts = np.radians(np.arange(-180, 180, 4))
    x = np.cos(opts)
    y = np.sin(opts)
    energy = (cosine[:, None] - x) ** 2
    weight = np.clip(1.28 - 1.4 * abs(cosine), 0.04, 1.0)
    energy += 0.19 * weight[:, None] * (face[:, None] - y) ** 2
    energy += 0.55 * (np.minimum(face[:, None] * y, 0) ** 2)
    moving = (1 - np.cos(opts[:, None] - opts[None, :])) * 13.0 * (fps / 50.0) ** 2
    prev = energy[0]
    cross = []
    for row in energy[1:]:
        score = moving + prev[None, :]
        best = np.argmin(score, axis=1)
        prev = row + np.min(score, axis=1)
        cross.append(best)
    picks = [np.argmin(prev)]
    for link in reversed(cross):
        picks.append(link[picks[-1]])
    heading = smooth(np.unwrap(opts[picks[::-1]]), 0.073, fps)
    # A brief bend can shorten the spine without obscuring an earlier
    # turn. A shorter turn needs independent, sustained evidence on both
    # sides of an upright profile. A glance or a single bad shoulder is
    # insufficient. Leave an already resolved side view on its own arc.
    span = np.ptp(heading)
    if span < np.radians(150) or np.percentile(up, 10) < 0.67:
        if span < np.radians(100) or plan.get("advancing"):
            return
        lhip, rhip = sample("left_hip"), sample("right_hip")
        if lhip is None or rhip is None:
            return
        hips = dot(lhip - rhip, across) / mag
        seen = np.zeros(n, bool)
        seen[ticks] = [
            all(k in r["uv"] for k in ("left_hip", "right_hip", "left_shoulder", "right_shoulder"))
            for r in rows
        ]
        if not supported(cosine, hips, face, upright & seen, fps, back, span):
            return
    return heading


def supported(width, hips, face, reliable, fps, back, span):
    """Verify a change of side through the shoulders, pelvis and head."""
    from capture_support import intervals

    minimum = max(3, round(0.24 * fps))
    stances = []
    for side in (-1, 1):
        stable = reliable & (side * width > 0.44) & (side * hips > 0.10)
        stances.extend((a, b, side) for a, b in intervals(stable) if b - a >= minimum)
    stances.sort()
    for (_, a, first), (b, _, second) in zip(stances, stances[1:]):
        if first == second or b - a > 2.0 * fps:
            continue
        profile = reliable[a:b] & (abs(width[a:b]) < 0.65)
        for side in (-1, 1):
            clear = profile & (side * face[a:b] > 0.3)
            if not any(hi - lo >= max(2, round(0.072 * fps)) for lo, hi in intervals(clear)):
                continue
            if span < np.radians(150) and side * back[0] > 0.9:
                continue
            return True
    return False


def follow(mid, chest, crown, head, blocks, observed, plan):
    """Propose on copies. A singular direction leaves the original draft intact."""
    from turning_arms import aim, signals
    from folded_arms import read_hold, pair

    plan.pop("continuous_turn", None)
    angle = facing(mid, observed, plan)
    if angle is None:
        return False
    rows = [observed[k] for k in sorted(observed)]
    right, _, back = axes(rows)
    if plan.get("advancing"):
        back = unit(back * [1.0, 1.0, 0.0])
    fps = plan["fps"]
    carry = read_hold(observed, plan)
    centre = mid.copy()
    try:
        turn = frame(back * np.sin(angle[:, None]) - right * np.cos(angle[:, None]), chest[:, :, 2])
        change = turn @ chest.transpose(0, 2, 1)
        gaze = frame((change @ head)[:, :, 0], unit(0.47 * head[:, :, 2] + 0.53 * turn[:, :, 2]))
        top = mid + turn[:, :, 2] + 0.5 * gaze[:, :, 2]
        if carry is not None:
            arms = pair(centre, turn, top, gaze, observed, plan, carry)
        else:
            arms = []
            for side, block in zip((1, -1), blocks[2:]):
                eye, ray = signals(block, observed, plan, side)
                arms.append(aim(mid, turn, top, gaze, blocks[:2], eye, ray, side, fps))
    except ValueError:
        return False
    if any(
        not np.isfinite(x).all() for x in [centre, turn, top, gaze, *(v for q in arms for v in q)]
    ):
        return False
    mid[:], chest[:], crown[:], head[:] = centre, turn, top, gaze
    for (c, r), (p, q) in zip(blocks[2:], arms):
        c[:], r[:] = p, q
    plan["continuous_turn"] = "paired" if carry is not None else "independent"
    return True
