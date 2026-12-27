"""Repair a shoulder during an occlusion on the Classic guide rig."""

import numpy as np
from paired_fit import Drawings, HEAD, HALF, CHEST, gap
from seating import place
from space import inverse, mix, frame, angle, rz
from sleeve_bridge import shoulder, measures, speed
from landmarks import CHAINS
from capture_support import intervals


def interleave(poses, ticks):
    # A new exposure after a stepped hold is a jump, not an in-between.
    return {
        key: np.array(
            [
                (mix(a, b, u) if ticks[i + 1] == ticks[i] + 1 else a)
                for i, (a, b) in enumerate(zip(seq, seq[1:]))
                for u in (0.0, 0.25, 0.50, 0.75)
            ]
            + [seq[-1]]
        )
        for key, seq in poses.items()
    }


def bridge(samples, observed, plan, feet, ticks, j, following=None):
    clip = Drawings(ticks, samples, observed, plan, feet, True)
    if not clip.body or any(clip.keys[j] not in samples[t] for t in ticks):
        return False
    part = clip.keys[j]
    poses = {k: [frame(p, t) for p, t in zip(*block)] for k, block in zip(clip.keys, clip.body)}
    base = interleave(poses, ticks)
    before = shoulder(base, part)
    if before.max() <= 0.0 or before[[0, -1]].max() > 0.0:
        return False
    window = Drawings(ticks[1:-1], samples, observed, plan, feet, True)
    if not window.body:
        return False
    limit = np.maximum(0.0, measures(base, part)) + 0.0005
    turn, peak, length = speed(base, part)
    chest = poses["torso"]
    arm = poses[part]
    side = 1 if j == 2 else -1
    lo, hi = (inverse(chest[i]) @ arm[i] for i in (0, -1))
    elbow = CHAINS[part][1]
    rays = window.ray(elbow)

    def elbow_error(seq):
        d = np.array(seq[1:-1])[:, :3, 3] - window.origins
        return np.linalg.norm(np.cross(d, rays), axis=1).mean()

    old = elbow_error(arm)
    exit_pose = None
    if following is not None and part in samples[following]:
        # Keep the first visible wrist after the gap. If the elbow was
        # quiet, arrive going the same way it is travelling on release.
        keys = (ticks[-2], ticks[-1], following)
        cues = [observed[f]["uv"] for f in keys]
        if all(elbow in u for u in cues):
            travel = np.array([(u[elbow] - u["neck"]) * [plan["aspect"], 1.0] for u in cues])
            if np.linalg.norm(np.diff(travel, axis=0), axis=1).max() < 0.09:
                exit_pose = frame(*clip.pose(samples[following])[part])
    options = []
    paths = [(1.0, 0.0), (0.8, 0.0), (1.25, 0.0)]
    if exit_pose is not None:
        backward = arm[-1] @ inverse(exit_pose) @ arm[-1]
        paths.extend((rate, amount) for rate in (1.0, 0.8, 0.7) for amount in (0.21, 0.42, 0.65))
    for exponent, follow in paths:
        for power in (0.4, 0.7, 1.0):
            rows = arm.copy()
            for i in range(1, len(ticks) - 1):
                u = (i / (len(ticks) - 1)) ** exponent
                shirt = chest[i]
                r = (shirt @ mix(lo, hi, u))[:3, :3]
                if follow:
                    r = mix(frame(r=r), backward, follow * (i / (len(ticks) - 2)) ** 2)[:3, :3]
                top = (1 - u) * (lo[:3, 3] + lo[:3, 2]) + u * (hi[:3, 3] + hi[:3, 2])
                top = 0.5 * (top + [side * 1.35, 0.0, 0.56])
                center = shirt[:3, 3] + shirt[:3, :3] @ top - r[:, 2]
                c = arm[i][:3, 3] + power * (center - arm[i][:3, 3])
                eye = window.origins[i - 1]
                axis = rays[i - 1]
                toward = (eye - c) + axis * ((c - eye) @ axis)
                c += toward * min(0.33, 0.32 / max(0.001, np.linalg.norm(toward)))
                others = [
                    ((v[i], m[i]), HEAD if k == 1 else HALF)
                    for k, (v, m) in enumerate(clip.body)
                    if k not in (0, j)
                ]
                delta = place(
                    (c, r), (shirt[:3, 3], shirt[:3, :3]), others, True, shirt[:3, 1], np.zeros(3)
                )
                rows[i] = frame(c + delta, r)
            after = interleave({**poses, part: rows}, ticks)
            if shoulder(after, part).max() > 0.0 or np.any(measures(after, part) > limit):
                continue
            m = after[part]
            t = after["torso"]
            if (
                gap((m[:, :3, 3], m[:, :3, :3]), (t[:, :3, 3], t[:, :3, :3]), HALF, CHEST).max()
                > 0.005
            ):
                continue
            bend, step, total = speed(after, part)
            if bend > turn + 0.01 or step > peak + 0.06 or total > length * 1.23:
                continue
            elbow_miss = elbow_error(rows)
            if elbow_miss > old + 0.065:
                continue
            reverse = 0.0
            if exit_pose is not None:
                incoming = angle(rows[-2], rows[-1])
                outgoing = angle(rows[-1], exit_pose)
                reverse = max(0.0, incoming + outgoing - angle(rows[-2], exit_pose) - 20.0)
            score = bend + 8.0 * step + 4.0 * total + 20.0 * elbow_miss + 1.1 * reverse
            options.append((score, np.array(rows[1:-1])))
    for _, v in sorted(options, key=lambda q: q[0]):
        if window.update(samples, {j: (v[:, :3, 3], v[:, :3, :3])}):
            return True
    return False


def occluded(samples, observed, plan, feet):
    held = {f: a for a, b in plan.get("holds", ()) for f in range(a + 1, b + 1)}
    ticks = [f for f in sorted(observed) if f not in held]
    notes = []
    for j, part in enumerate(("right_arm", "left_arm"), 2):
        joint, elbow, tip = CHAINS[part]
        for a, b in intervals([tip not in observed[f]["uv"] for f in ticks]):
            if a < 1 or b >= len(ticks) or ticks[b] - ticks[a] > max(3, round(0.24 * plan["fps"])):
                continue
            group = ticks[a - 1 : b + 1]
            if not any(ticks[a] <= f < ticks[b] for f in held):
                continue
            if any(
                f not in observed
                or not {joint, elbow} <= observed[f]["uv"].keys()
                or tip in observed[f].get("inferred", {})
                for f in range(group[0], group[-1] + 1)
            ):
                continue
            following = (
                ticks[b + 1] if b + 1 < len(ticks) and ticks[b + 1] == ticks[b] + 1 else None
            )
            if bridge(samples, observed, plan, feet, group, j, following):
                plan.setdefault("arm_lines", []).extend(
                    [x, part] for x, y in zip(group, group[1:]) if y == x + 1
                )
                for f in group:
                    observed[f].setdefault("held_reach", []).extend((part, elbow, part + "_shift"))
                notes.append(
                    f"F{ticks[a]}–{ticks[b] - 1} kept the {part} shoulder seated between visible wrists. Verify the inferred arc in profile."
                )
    return notes


def roll(samples, observed, plan):
    """Remove a spurious twist at a stepped exposure.

    Unmarked image points contain no roll. A quarter turn around the
    native square section preserves every corner, guide, tip and join.
    Only rebase at a stepped boundary, never across a visible tween.
    """
    from seating import matrix

    notes = []
    stops = {b for a, b in plan.get("holds", ())}
    held = {f for a, b in plan.get("holds", ()) for f in range(a + 1, b + 1)}
    for side, part in ((1, "right_arm"), (-1, "left_arm")):
        prior = None
        offset = 0
        for f in sorted(samples):
            if f in held:
                continue
            q = samples[f]
            if part not in q:
                prior = None
                offset = 0
                continue
            turn = matrix(q[part], side) @ rz(offset)
            if prior is not None and f - 1 in stops:
                a = angle(frame(r=prior), frame(r=turn))
                if a > 92.0:
                    best, n = min(
                        (angle(frame(r=prior), frame(r=turn @ rz(d))), d)
                        for d in (-90.0, 90.0, 180.0)
                    )
                    if best < 0.76 * a:
                        offset += n
                        turn = turn @ rz(n)
                        notes.append(
                            f"F{f} continued the {part} roll over a stepped drawing. Check any asymmetric sleeve detail."
                        )
            if offset:
                q[part] = q[part] - [0.0, 0.0, side * offset]
                observed[f].setdefault("held_reach", []).append(part)
            prior = turn
    return notes


def restore(samples, observed, plan, feet):
    if (
        not plan.get("actor_clock")
        or not plan.get("hold_camera")
        or len(plan.get("holds", ())) < 2
        or plan.get("motion_reader")
        or plan.get("plants")
        or plan.get("flights")
        or len(observed) != plan.get("frames")
        or any(
            d.get("method") != "2d"
            or d.get("corrected")
            or d.get("rigid")
            or "arm" in d.get("identity_review", ())
            or "arm" in d.get("reassigned", ())
            for d in observed.values()
        )
    ):
        return []
    return occluded(samples, observed, plan, feet) + roll(samples, observed, plan)
