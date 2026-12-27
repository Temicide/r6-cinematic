"""Keep a fast crossing leg free above the plant, with a visible release."""

from step_floor import measure
from capture_support import norm, unit, smooth
from camera_reach import sightline
from refine import axes
from capture_rig import frame, clearance, HALF, swing
from path_bridge import between
import numpy as np


def events(observed, plan, hold):
    """Find two recorded rises around a low, fast change of ankle order."""
    times = np.array(sorted(observed))
    fps = plan["fps"]
    n = len(hold)
    if len(times) != n or n < max(fps, 12) or fps < 18 or times[0] != 1 or times[-1] != n:
        return
    raw = measure([observed[k] for k in times], times, plan["aspect"], fps)
    if raw is None:
        return
    _, q, seen, _ = raw
    height = smooth(np.clip(norm(q[:, 0] - q[:, 1]), 0.75, 1.25), 0.11, fps)
    step = max(3, round(0.115 * fps))
    pad = max(step + 1, round(0.24 * fps))
    for j in (0, 1):
        a, b = 2 + j, 3 - j
        x = smooth(q[:, a, 0] - q[:, b, 0], 0.024, fps)
        speed = abs(np.gradient(x) * fps / height)
        support = q[:, b]
        lift = smooth((q[:, b, 1] - q[:, a, 1]) / height, 0.024, fps)
        last = -n
        for i in np.flatnonzero(x[:-1] * x[1:] <= 0) + 1:
            if i < pad or i + pad >= n or i - last < 2 * pad:
                continue
            s = slice(i - step, i + step)
            window = slice(i - pad, i + pad + 1)
            if not seen[s, 2:].all() or not seen[window, 2:].mean() > 0.92:
                continue
            if speed[i] < 6.0 or abs(x[i - step] - x[i + step]) / height[i] < 1.40:
                continue
            if norm(np.ptp(support[s], axis=0)) > 0.29 or np.any(hold[s, j]):
                continue
            if not np.any(hold[s, 1 - j]):
                continue
            peak = i + int(np.argmax(lift[i : i + pad]))
            valley = i - step + np.argmin(lift[i - step : i + 1])
            start = i - pad + np.argmax(lift[i - pad : valley + 1])
            if peak <= i + 1 or valley - start < 2:
                continue
            if (
                lift[s].min() < -0.045
                or min(lift[peak], lift[start]) < 0.235
                or min(lift[peak], lift[start]) - lift[valley] < 0.09
            ):
                continue
            if any(i - pad < k <= i + pad for k in plan.get("pins", ())):
                continue
            if any(f["from"] <= i + pad and f["to"] > i - pad for f in plan.get("flights", [])):
                continue
            if any(k <= i + pad and end > i - pad for k, end in plan.get("holds", ())):
                continue
            last = i
            yield j, start, valley, i, peak, lift, seen[:, b], support


def prepare(observed, plan, hold, spans):
    """Extend an existing print only over the same stationary ankle."""
    if not plan.get("advancing") or plan.get("motion_reader"):
        return []
    if any(k != 1 for k in plan.get("cuts", ())):
        return []
    rows = list(observed.values())
    if len(rows) < 12 or any(r.get("corrected") or r["method"] != "2d" for r in rows):
        return []
    if not np.allclose(
        [d["projection"] for d in rows], rows[0]["projection"], atol=0.00001, rtol=0
    ):
        return []
    fps = plan["fps"]
    result = []
    for j, start, valley, i, peak, lift, seen, support in events(observed, plan, hold):
        k = 1 - j
        for idx, (a, b, side) in enumerate(spans):
            if side != k or not (a - round(fps * 0.12) <= i < b) or a <= start:
                continue
            xy = np.median(support[a:b], axis=0)
            lo = a
            while (
                lo > 0
                and i - lo < 0.26 * fps
                and seen[lo - 1]
                and norm(support[lo - 1] - xy) < 0.128
                and not hold[lo - 1, k]
            ):
                lo -= 1
            if lo > start or not seen[lo:b].all():
                continue
            enter = max(start - round(fps * 0.14), 0)
            leave = min(len(hold) - 1, peak + round(0.21 * fps))
            while enter < start and np.any(hold[enter:valley, j]):
                enter += 1
            while leave > peak and np.any(hold[peak : leave + 1, j]):
                leave -= 1
            if enter >= start or leave <= peak:
                continue
            pad = max(1, round(0.12 * fps))
            lower = min(enter, lo - pad)
            upper = max(leave, b + pad - 1)
            if any(x <= upper + 1 and y > lower for x, y in plan.get("holds", ())):
                continue
            if any(lower < t <= upper + 1 for t in plan.get("pins", ())):
                continue
            if any(f["from"] <= upper + 1 and f["to"] > lower for f in plan.get("flights", [])):
                continue
            if any(r[-1] >= lower for r in result):
                continue
            if np.any(hold[max(0, lo - pad) : lo, k]) or np.any(hold[b : b + pad, k]):
                continue
            # Project the support onto the stage only when it lies below the horizon.
            name = ("right_ankle", "left_ankle")[k]
            ground = []
            for t in range(lo, b):
                row = observed[t + 1]
                if name in row.get("discounted", {}):
                    break
                camera = np.asarray(row["projection"])
                ray = sightline(camera, plan["aspect"], row["uv"][name])[0]
                if ray[2] >= -0.075 or camera[2] < 0.30:
                    break
                ground.append(camera[:3] + (0.13 - camera[2]) / ray[2] * ray)
            if len(ground) != b - lo:
                continue
            spans[idx] = (lo, b, k)
            hold[lo:b, k] = 1.0
            result.append(
                (
                    lo,
                    b,
                    k,
                    np.median(ground, axis=0),
                    enter,
                    start,
                    valley,
                    i,
                    peak,
                    leave,
                    lift,
                    upper,
                )
            )
            break
    return result


def brace(blocks, mid, chest, lo, b, k, pin, fps):
    c, r = blocks[k]
    current = c - r[:, :, 2]
    center = np.median(mid[lo:b], axis=0)
    diff = pin[:2] - center[:2]
    at = center[:2] + diff * min(1.0, 0.89 / max(1.0e-6, norm(diff)))
    upper = mid - chest[:, :, 2] + (0.5 - k) * chest[:, :, 0]
    end = np.tile(np.r_[at, 0.15], (len(mid), 1))
    ticks = np.arange(len(mid))
    fade = max(1, round(0.12 * fps))
    w = np.clip(1 - np.maximum(lo - ticks, ticks - b + 1) / fade, 0, 1)
    ticks = ticks[w > 0]
    across = np.median(chest[lo:b, :, 0], axis=0)
    if norm(across) < 0.52:
        raise ValueError("Support turns too far for a single brace.")
    target = frame(across, upper[ticks] - end[ticks])
    for f, angle in zip(ticks, target):
        r[f] = between(r[f], angle, w[f])
        c[f] = current[f] * (1 - w[f]) + w[f] * end[f] + r[f, :, 2]


def place(blocks, mid, chest, observed, plan, passages):
    fps = plan["fps"]
    for lo, b, k, pin, enter, start, valley, i, peak, leave, lift, _ in passages:
        brace(blocks, mid, chest, lo, b, k, pin, fps)
        j = 1 - k
        q = slice(enter, leave + 1)
        ticks = np.arange(enter, leave + 1)
        c, r = blocks[j]
        upper = mid[q] - chest[q, :, 2] + (0.5 - j) * chest[q, :, 0]
        tip = c[q] - r[q, :, 2]
        forward = unit(chest[q, :, 1] * [1.0, 1.0, 0.0])

        # Keep the preparation, sweep the shoe over the supporting foot,
        # then draw the release in front of the body's line of action.
        h = smooth(lift, 0.039, fps)
        points = [enter, start, valley, peak, leave]
        blend = np.interp(ticks, [enter, start, peak, leave], [0.0, 1.0, 1.0, 0.0])
        blend = blend * blend * (3.0 - 2.0 * blend)
        follow = np.interp(
            ticks, [enter, start, valley, i + 1, peak, leave], [0.0, -0.82, 0.28, 1.0, 1.37, 0.50]
        )
        forward_dist = np.einsum("ij,ij->i", tip - upper, forward)
        delta = smooth(follow - forward_dist, 0.039, fps)
        point = tip + forward * delta[:, None] * 0.28
        level = np.interp(
            ticks,
            points,
            [
                0.0,
                np.clip(1.6 * lift[start], 0.27, 0.80),
                0.025,
                np.clip(1.4 * lift[peak], 0.27, 0.80),
                0.0,
            ],
        )
        point[:, 2] = np.clip(0.37 * level + 0.68 * h[q], 0.035, 0.75) + 0.08
        axis = unit(upper - point)
        axis = unit(smooth(axis, 0.025, fps))
        for _pass in range(2):
            turn = swing(axis, chest[q], fps)
            point[:, 2] += np.maximum(0.35 * level - clearance(point + axis, turn, HALF), 0)
            axis = unit(upper - point)
        # A crossing foot should also swing in side view. A single rigid
        # shin needs to carry the implied bend and release of the knee.
        release = smooth(
            np.interp(
                ticks,
                [enter, start, valley, i + 1, peak, leave],
                [0.0, -0.19, 0.04, 0.26, 0.42, 0.13],
            ),
            0.037,
            fps,
        )
        guide = unit(axis - 0.45 * forward * release[:, None])
        turn = swing(guide, chest[q], fps)
        # Preserve the timing of the visible crossing, allowing the R6
        # upper leg to shift before the shoe reaches the original ray.

        right = axes(list(observed.values()))[0]
        move = np.zeros(len(ticks))

        key = ("right_ankle", "left_ankle")[j]
        for index, tick in enumerate(ticks):
            row = observed.get(tick + 1)
            if not row or key not in row["uv"] or key in row.get("discounted", {}):
                continue
            cam = np.asarray(row["projection"])
            ray = sightline(cam, plan["aspect"], row["uv"][key])[0]
            v = point[index] - cam[:3]
            screen = right - ray * (right @ ray)
            move[index] = -v @ screen / max(0.3, screen @ screen)

        point += right * np.clip(smooth(move, 0.023, fps), -0.65, 0.65)[:, None]
        for f, w, new in zip(ticks, blend, turn):
            r[f] = between(r[f], new, w)
        c[q] = tip + blend[:, None] * (point - tip) + r[q, :, 2]
        c[q, 2] -= np.minimum(clearance(c[q], r[q], HALF), 0.0)
