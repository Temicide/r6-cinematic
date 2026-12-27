"""Adapt quiet prints and crossing poses to the played rigid blocks."""

from types import SimpleNamespace
import numpy as np
from capture_rig import PARTS, settle
from capture_support import norm
from recorded_motion import channels
from background_motion import quiet_spans
from step_floor import measure
from refine import axes
from foot_pair import brace_support, bracket, overlaps, snaps


def raw_contacts(observed, plan, n):
    ticks = np.array(sorted(observed))
    rows = [observed[k] for k in ticks]
    data = measure(rows, ticks, plan["aspect"], plan["fps"])
    if data is None:
        return []
    full, q, seen, size = data
    side = abs(axes(rows)[0, 1]) > 0.75
    flights = [(d["from"] - ticks[0], d["to"] - ticks[0], 0.0) for d in plan.get("flights", [])]
    spans = quiet_spans(q, side, flights, plan["fps"])
    out = []
    # Merge adjacent heel and toe phases only when the same ankle remains
    # at one low position throughout. A swing near its apex is not a plant.
    for leg in range(2):
        earlier = None
        for a, b, j in spans:
            if j != leg or seen[a : b + 1, 2 + j].mean() < 0.75:
                continue
            if earlier is not None and a - earlier[1] <= max(2, round(0.10 * plan["fps"])):
                lo, hi = earlier
                span = q[lo : b + 1, 2 + j]
                bridge = overlaps(plan, j, full[lo], full[b])
                if (
                    np.ptp(span[:, 0]) < (0.31 if bridge else 0.245)
                    and np.ptp(span[:, 1]) < (0.335 if bridge else 0.27)
                    and not any(p < b and r > lo for p, r, _ in flights)
                ):
                    earlier[1] = b
                    continue
            if earlier is not None:
                lo, hi = earlier
                out.append((int(full[lo]) - 1, int(full[hi]), j))
            earlier = [a, b]
        if earlier is not None:
            a, b = earlier
            out.append((int(full[a]) - 1, int(full[b]), leg))
    if plan.get("paired_push"):
        from paired_jump import prints

        out = prints(out, plan, q, seen, int(full[0]))
    out.sort()
    return out


def shape(body, observed, plan, classic=False):
    plan.pop("bridged_feet", None)
    plan.pop("foot_retry", None)
    plan.pop("settled_rolls", None)
    video = not plan.get("motion_reader") and all(
        d["method"] == "2d" and not d.get("corrected") for d in observed.values()
    )
    if video:
        observed = bracket(observed, plan)
    return draft(body, observed, plan, classic, video, True)


def draft(body, observed, plan, classic, video, brace, gestures=True, swing=True):
    for key in (
        "continuous_turn",
        "crossing_steps",
        "raised_steps",
        "knee_folds",
        "coupled_hands",
        "windup",
        "turn_repairs",
        "gathered",
        "sole_adjustments",
        "shoulder_repairs",
        "hip_turns",
    ):
        plan.pop(key, None)
    n = len(body)

    def part(k):
        return np.array([b[k][:3, 3] for b in body]), np.array([b[k][:3, :3] for b in body])

    mid, chest = part("torso")
    crown, head = part("head")
    blocks = [part(k) for k in PARTS]
    fps = plan["fps"]
    hold = np.zeros((n, 4))
    spans = raw_contacts(observed, plan, n)
    for a, e, j in spans:
        hold[a:e, j] = 1.0
    lifts = []
    folds = []
    from chest_turn import bend
    from turn_pose import yaw

    if all(d["method"] == "2d" for d in observed.values()) and not plan.get("motion_reader"):
        if video and gestures:
            from high_step import sequence, direct

            lifts = sequence(observed, plan, hold)
            if lifts and not direct(mid, chest, crown, head, blocks, observed, plan, lifts):
                lifts = []
        if not lifts:
            bend(mid, chest, crown, head, blocks, observed, plan)
            try:
                yaw(
                    mid,
                    chest,
                    crown,
                    head,
                    blocks,
                    observed,
                    plan,
                    swing=video and gestures and swing,
                )
            except ValueError:
                if not plan.get("windup"):
                    raise
                return draft(body, observed, plan, classic, video, brace, gestures, False)
        from upright import compress

        if video and gestures and not lifts:
            from low_stance import kneeling

            folds = kneeling(observed, plan, hold)
        compress(mid, crown, blocks, observed, plan, folds)
        if plan.get("flights"):
            from stance_fold import load

            load(mid, chest, crown, head, blocks, observed, plan)
    # Extend the torso over a supporting toe before the centre of mass
    # takes over. Retain the moving leg's own heel height and ground plane.
    for launch, land in plan.get("toe_rolls", ()):
        f0, f1 = launch - 1, land - 1
        index = np.arange(n)
        softness = max(1.0, 0.055 * fps)
        dist = np.minimum(abs(index - f0), abs(index - f1))
        extension = 0.186 if plan.get("extended_launch") else 0.085
        height = max(
            (d.get("height", 0.0) for d in plan.get("flights", []) if d["from"] == launch),
            default=0.0,
        )
        if "deep_offset" in plan:
            extension = max(extension, 0.085 + np.clip(0.21 * (height - 0.75), 0.0, 0.08))
        extension += plan.get("deep_offset", 0.0) * 0.87
        w = extension * np.exp(-0.5 * (dist / softness) ** 2)
        for center in (mid, crown, blocks[2][0], blocks[3][0]):
            center[:, 2] += w
    if video and plan.get("flights") and "deep_offset" in plan:
        from paired_jump import heels

        heels(mid, chest, blocks, observed, plan)
    from path_bridge import align
    from crossing_step import prepare, place

    passages = prepare(observed, plan, hold, spans) if video and gestures and not lifts else []
    align(blocks, mid, observed, plan, hold)
    if lifts:
        from raised_pose import guide

        try:
            guide(mid, chest, blocks, observed, plan, hold, lifts)
        except ValueError:
            return draft(body, observed, plan, classic, video, brace, False)
        plan["raised_steps"] = [(PARTS[j], a + 1, b) for j, lo, hi, a, b, *_ in lifts]
    if video and plan.get("advancing"):
        from approach_depth import swing

        swing(mid, chest, crown, blocks, hold, observed, plan)
    if folds:
        from low_stance import trail

        spans = sorted(spans + trail(mid, chest, blocks, hold, folds, fps, observed, plan))
        plan["knee_folds"] = folds
    if passages:
        try:
            place(blocks, mid, chest, observed, plan, passages)
        except ValueError:
            return draft(body, observed, plan, classic, video, brace, False)
        plan["crossing_steps"] = [
            (PARTS[k], int(lo + 1), int(b), int(i + 1))
            for lo, b, k, _, _, _, _, i, *_rest in passages
        ]
    hold.fill(0)
    support = []
    target = np.stack([c - r[:, :, 2] for c, r in blocks], 1)
    extra = False
    for a, e, j in spans:
        x, u = blocks[j]
        raw = target[a:e, j, :2]
        pin = np.median(raw, axis=0)
        if norm(raw - pin).max() > 0.95:
            if not (
                video
                and brace
                and brace_support(
                    raw, target[a:e, j, 2], (e - a) / fps, overlaps(plan, j, a + 1, e)
                )
            ):
                continue
            extra = True
        support.append({"from": a + 1, "to": e, "at": pin.tolist(), "part": PARTS[j]})
        hold[a:e, j] = 1.0
        fade = max(1, round(0.08 * fps))
        lo = max(0, a - fade)
        hi = min(n, e + fade)
        keep = np.arange(lo, hi)
        w = np.clip(1 - np.maximum(a - keep, keep - e + 1) / (fade + 1), 0.0, 1.0)
        w[hold[lo:hi, j] >= 1.0] = 0.0
        off = np.clip(keep, a, e - 1)
        x[lo:hi, :2] += (pin - target[off, j, :2]) * (w * w * (3 - 2 * w))[:, None]
        x[a:e, :2] = pin + u[a:e, :2, 2]
    data = SimpleNamespace(
        weight=hold,
        fps=fps,
        seated=np.zeros(n),
        support=support,
        target=target,
        adjustments=[],
    )
    settle(data, mid, chest, crown, head, blocks, True)
    from capture_pivot import align as pivot

    pivot(mid, chest, crown, head, blocks, hold > 0.999, fps, tolerance=0.012)
    from grip_fit import aim

    aim(mid, chest, crown, head, blocks, observed, plan)
    from silhouette import stage

    stage(mid, chest, crown, head, blocks, observed, plan)
    if video:
        from foot_sight import fit

        fit(mid, chest, crown, head, blocks, observed, plan, support)
    if video:
        from print_roll import repair

        repair(mid, chest, crown, head, blocks, observed, plan, support)
    if folds:
        from low_stance import bridge

        bridge(mid, chest, crown, head, blocks, hold, folds, fps)
    if lifts:
        from raised_pose import steady

        steady(mid, chest, crown, head, blocks, hold, fps)
    if video and gestures and not (folds or lifts or plan.get("continuous_turn")):
        from swing_grip import guide as couple

        plan["coupled_hands"] = couple(mid, chest, crown, head, blocks, observed, plan)
    if plan.get("windup") and not plan.get("coupled_hands"):
        plan.pop("settled_rolls", None)
        return draft(body, observed, plan, classic, video, brace, gestures, False)
    if gestures and video and plan.get("continuous_turn") == "independent":
        from turn_wrist import fix

        plan["turn_repairs"] = fix(mid, chest, crown, head, blocks, observed, plan)
        from gather import repair as gather

        plan["gathered"] = gather(mid, chest, crown, head, blocks, observed, plan)
    if video and gestures and not (folds or lifts) and plan.get("continuous_turn"):
        from sole_corner import inside

        plan["sole_adjustments"] = inside(mid, chest, crown, head, blocks, observed, plan, support)
    if video and gestures and not plan.get("coupled_hands"):
        from seat_sleeve import repair as reseat

        plan["shoulder_repairs"] = reseat(mid, chest, crown, head, blocks, observed, plan)
    if video and gestures:
        from hip_roll import repair as roll

        plan["hip_turns"] = roll(mid, chest, crown, head, blocks, observed, plan, support)
    if extra:
        jumps = snaps(blocks, target, mid, fps)
        if len(jumps):
            plan.pop("settled_rolls", None)
            plan["foot_retry"] = (jumps + 1).tolist()
            return draft(body, observed, plan, classic, video, False, gestures, swing)
    for a, b in plan.get("holds", []):
        for ar in (mid, chest, crown, head, *(v for pair in blocks for v in pair)):
            ar[a:b] = ar[a - 1]
    parts = {"torso": (mid, chest), "head": (crown, head), **dict(zip(PARTS, blocks))}
    fixed = {i + 1: {"parts": {k: (x[i], r[i]) for k, (x, r) in parts.items()}} for i in range(n)}
    rows = channels(fixed, classic)[0]
    path = {
        "floor": True,
        "contacts": [{k: s[k] for k in ("part", "from", "to", "at")} for s in support],
        "seated": [],
    }
    return rows, path, support
