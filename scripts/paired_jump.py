"""Keep adjacent ankles together during an axial two-foot jump."""

import numpy as np
from capture_rig import norm, frame, unit, smooth


def heels(mid, chest, blocks, observed, plan):
    fps = plan["fps"]
    aspect = plan["aspect"]
    plan["paired_push"] = []
    for s in plan.get("flights", []):
        a, e = s["from"] - 1, s["to"]
        idx = np.arange(a, e)
        if a < 0 or e > len(mid) or len(idx) < 3:
            continue
        rows = [observed.get(f + 1, {}) for f in idx]
        marks = ("hip", "neck", "left_ankle", "right_ankle")
        if not all("projection" in d and set(marks) <= d.get("uv", {}).keys() for d in rows):
            continue
        eye = rows[0]["projection"]
        back = unit(eye[None, :3] - eye[None, 3:6])[0]
        if abs(back[2]) > 0.025 or abs(back[1]) < 0.93:
            continue
        hip, neck, left, right = (np.stack([d["uv"][k] for d in rows]) for k in marks)
        size = norm((hip - neck) * [aspect, 1])
        if (
            not np.isfinite(size).all()
            or np.any(size < 0.04)
            or np.any(norm(chest[idx, :2, 1]) < 0.8)
        ):
            continue
        if (
            np.median(abs(left[:, 1] - right[:, 1]) / size) > 0.17
            or np.max(abs(left[:, 1] - right[:, 1]) / size) > 0.35
        ):
            continue
        if np.median(norm((left - right) * [aspect, 1]) / size) > 0.71:
            continue
        # A two-foot tuck imposes similar ankle elevations. Independent
        # 2D fits can put one shoe all the way up at the hip.
        plan["paired_push"].append((a + 1, e))
        x = mid[idx]
        u = chest[idx]
        rays = np.stack([d["projection"][:3] for d in rows])
        height = (rays - x) @ back * (2 * np.tan(np.radians(eye[6]) * 0.5))
        forward = u[:, :, 1].copy()
        forward[:, 2] = 0
        forward = unit(forward)
        side = np.cross(forward, [0, 0, 1])
        vertical = np.array([0.0, 0.0, 1.0])
        edge = np.minimum(idx - a, e - idx - 1)
        ease = np.clip(edge / max(2, 0.075 * fps), 0, 1)
        ease = (ease * ease * (3 - 2 * ease))[:, None]
        changes = []
        for j, (c, r) in enumerate(blocks[:2]):
            seat = x + side * (0.506 if not j else -0.506) - [0, 0, 0.982]
            goal = rays[:, 2] + (0.5 - (right if not j else left)[:, 1]) * height
            angle = np.arccos(np.clip(0.5 * (seat[:, 2] - goal), 0.19, 1))
            angle = smooth(angle, 0.038, fps)
            z = np.cos(angle[:, None]) * vertical + forward * np.sin(angle[:, None])
            top = c[idx] + r[idx, :, 2]
            try:
                aim = frame(
                    (1 - ease) * r[idx, :, 0] + ease * side, (1 - ease) * r[idx, :, 2] + ease * z
                )
            except ValueError:
                break
            changes.append((c, r, aim, top * (1 - ease) + seat * ease - aim[:, :, 2]))
        if len(changes) == 2:
            for center, rotation, aim, at in changes:
                rotation[idx[1:-1]] = aim[1:-1]
                center[idx[1:-1]] = at[1:-1]
        else:
            plan["paired_push"].pop()


def prints(spans, plan, q, seen, first):
    """Keep a stationary print up to the toe roll and return onto the same landing."""
    waiting = max(1, round(plan["fps"] * 0.2))
    spans = sorted(spans)
    out = []
    for a, e, j in spans:
        for start, stop in plan["paired_push"]:
            if 0 < start - e <= waiting:
                left = e - first
                right = start - first
                after = any(i == j and e <= s < start for s, _, i in spans)
                if not after and steady(q[left : right + 1, 2 + j], seen[left : right + 1, 2 + j]):
                    e = max(e, start - int(0.06 * plan["fps"]))
            if 0 < a + 1 - stop <= waiting:
                left = stop - first
                right = a + 1 - first
                prev = any(i == j and stop <= v <= a for _, v, i in spans)
                if not prev and steady(q[left : right + 1, 2 + j], seen[left : right + 1, 2 + j]):
                    a = stop - 1
        out.append((a, e, j))
    return sorted(out)


def steady(v, seen):
    return len(v) > 1 and seen.all() and np.ptp(v[:, 0]) < 0.15 and np.ptp(v[:, 1]) < 0.32
