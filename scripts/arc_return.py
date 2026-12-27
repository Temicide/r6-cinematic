"""Reconnect a one-frame wrist glitch surrounded by occlusion."""

import numpy as np
from capture_support import norm
from path_bridge import between


def preserve(n, observed, plan):
    keep = np.zeros((n, 2), bool)
    for a, b in plan.get("holds", ()):
        keep[a - 1 : b] = True
    for f in plan.get("pins", ()):
        keep[f - 1] = True
    for f, row in observed.items():
        for j, k in enumerate(("right_wrist", "left_wrist")):
            if row.get("corrected") or k in row.get("rechecked", {}):
                keep[f - 1, j] = True
    return keep


def soften(mid, blocks, observed, plan, keep):
    n = len(mid)
    fps = plan["fps"]
    if n < 7 or fps < 19:
        return
    for j, (c, r) in enumerate(blocks[2:]):
        locked = keep[:, j]
        side = ("right_", "left_")[j]
        w, e = side + "wrist", side + "elbow"
        seen = np.zeros(n, bool)
        elbow = np.zeros(n, bool)
        uv = np.zeros((n, 2))
        scale = np.zeros(n)
        for f, obs in observed.items():
            if w not in obs["uv"]:
                continue
            q = obs["uv"]
            seen[f - 1] = True
            if e not in q or "neck" not in q or "hip" not in q:
                continue
            elbow[f - 1] = True
            asp = [plan["aspect"], 1.0]
            uv[f - 1] = (np.asarray(q[w]) - q[e]) * asp
            scale[f - 1] = norm((np.asarray(q["neck"]) - q["hip"]) * asp)
        relative = c - r[:, :, 2] - mid
        angle = np.degrees(
            np.arccos(np.clip(0.5 * (np.einsum("nij,nij->n", r[1:], r[:-1]) - 1), -1.0, 1.0))
        )
        acceleration = norm(np.diff(relative, n=2, axis=0))
        stutter = np.zeros(n, bool)
        for i in range(3, n - 3):
            if seen[i - 3 : i + 4].all() or not elbow[i - 1 : i + 2].all():
                continue
            if angle[i - 1 : i + 1].max() * fps < 1600 or acceleration[i - 1] < 0.46:
                continue
            a, b = uv[i - 1] - uv[i], uv[i + 1] - uv[i]
            if a @ b < 0.58 * norm(a) * norm(b) or norm(a + b) < 0.38 * scale[i]:
                continue
            if locked[i - 1 : i + 2].any():
                continue
            stutter[i] = True
        # A one-frame return inside an occlusion should constrain the arc
        # without pulling the hand into and straight back out of the torso.
        for i in range(3, n - 3):
            if (
                not seen[i]
                or np.any(seen[[i - 2, i - 1, i + 1, i + 2]])
                or locked[i - 2 : i + 3].any()
            ):
                continue
            if not elbow[i] or acceleration[i - 1] < 0.52:
                continue
            span = max(3, round(0.12 * fps))
            a = i - 3
            b = i + 3
            while a > max(i - span, 0) and not seen[a]:
                a -= 1
            while b < min(i + span, n - 1) and not seen[b]:
                b += 1
            if not seen[a] or not seen[b] or locked[a + 1 : b].any():
                continue
            if norm(relative[b] - relative[a]) > 2.18:
                continue
            dv = relative[i + 1] - relative[i]
            du = relative[i - 1] - relative[i]
            if dv @ du < 0.31 * norm(dv) * norm(du):
                continue
            idx = slice(a + 1, b)
            prev = relative[idx].copy()
            offset = np.linspace(0, 1, b - a + 1)[1:-1, None]
            guide = (1.0 - offset) * relative[a] + offset * relative[b]
            chord = 0.5 * (relative[a : b - 1] + relative[a + 2 : b + 1])
            relative[idx] = 0.34 * prev + 0.14 * guide + 0.52 * chord
            c[idx] = relative[idx] + mid[idx] + r[idx, :, 2]
        for i in np.flatnonzero(stutter):
            a = i - 1
            b = i + 1
            while a > i - 3 and not locked[a] and angle[a - 1] * fps > 570:
                a -= 1
            while b < i + 3 and not locked[b] and angle[b] * fps > 570:
                b += 1
            if norm(relative[b] - relative[a]) > 2.58:
                continue
            if locked[a + 1 : b].any():
                continue
            for v in range(a + 1, b):
                t = (v - a) / (b - a)
                r[v] = between(r[a], r[b], t)
                c[v] = mid[v] + relative[a] * (1.0 - t) + t * relative[b] + r[v, :, 2]
