"""Fit a measured single performance to the six rigid blocks on a fixed stage."""

import numpy as np
from capture_rig import PARTS
from seat_track import shape


def report(plan, contacts, notes):
    plan["stage_contacts"] = contacts
    for a, b, j in plan.get("knee_folds", ()):
        notes.append(
            f"Folded the trailing {PARTS[j]} at F{a + 1}–{b}. Inspect the knee and sole in profile. The load can change before the torso rises."
        )
    if plan.get("windup"):
        notes.append(
            "Turned the chest with a two-handed wind-up. Compare the gaze and loaded shoulder with the source at speed."
        )
    for start, stop in plan.get("coupled_hands", ()):
        notes.append(
            f"Kept both cuffs together during a swing at F{start}–{stop}. Check the handle in depth. This pass does not track a prop."
        )
    for part, start, stop in plan.get("sole_adjustments", ()):
        notes.append(
            f"Adjusted the {part} pivot at F{start}–{stop} during double support. Check the corners of both shoes through the weight transfer."
        )
    for start, stop in plan.get("gathered", ()):
        notes.append(
            f"Guided both cuffs through a rising reach at F{start}–{stop}. The far sleeve position is inferred. Confirm the separation in the side view and the release at speed."
        )
    for part, start, stop in plan.get("hip_turns", ()):
        notes.append(
            f"Rebalanced {part} across the print and release at F{start}–{stop}. Check the upper joint, heel and first step."
        )
    for part, start, stop in plan.get("shoulder_repairs", ()):
        notes.append(
            f"Reseated {part} over F{start}–{stop}. A short hidden arc uses surrounding observations. Compare the wrist and shoulder from the side."
        )
    for part, start, stop in plan.get("turn_repairs", ()):
        notes.append(
            f"Reconnected the {part} arc over F{start}–{stop}. Verify the direction of the swing and the shoulder in the side view."
        )
    if plan.get("continuous_turn"):
        action = (
            "followed the close hand pair with the chest"
            if plan["continuous_turn"] == "paired"
            else "traced the wrists separately"
        )
        notes.append(
            f"Estimated a continuous turn from shoulder order and face direction, then {action}. Check profiles and the far arm at speed and from the side."
        )
    for name, start, stop, cross in plan.get("crossing_steps", ()):
        notes.append(
            f"F{start}–{stop} uses a stationary {name} under a crossing swing at F{cross}. Check the weight shift and the release from the side."
        )
    for name, start, stop in plan.get("raised_steps", ()):
        notes.append(
            f"F{start}–{stop} brings both hands toward the raised {name}. Verify the forward lift, clearances and grip from the side."
        )
    for name, start, stop in plan.get("bridged_feet", ()):
        notes.append(
            f"Both detections approached one foot. Used a temporary {name} guide for frames {start}–{stop}. Check the original for a real crossing."
        )
    for begin, end in plan.get("paired_push", ()):
        notes.append(
            f"F{begin}–{end} uses a two-foot jump. Check leg depth, the tuck and the first frame of weight on each foot. Use measured marks if one leg should lead."
        )
    for name, start, stop in plan.get("settled_rolls", ()):
        notes.append(
            f"Rechecked a sharp reversal on the planted {name} at F{start}–{stop}. Check the sole, hip and neighbouring free passage in slow playback."
        )
    if plan.get("foot_retry"):
        notes.append(
            "Withdrew the extended support after conflicting foot movements. Check the following frames and their neighbours. "
            + ", ".join(map(str, plan["foot_retry"]))
        )
    notes.append(
        f"Fitted {len(contacts)} quiet supports to the rigid blocks. Check the loaded end, pivots, weight shift and release in playback. Use free support for an unconstrained study."
    )


def adapt(movie, role, observed, plan, notes):
    from take import Take
    from inspect_motion import judge

    # Operate on the decoded pose. The discovery pass already solved the
    # camera, travel, held drawings and any brief airborne interval.
    src = Take(movie)
    actor = movie["actors"][role]
    candidate = dict(actor)
    rows, path, contacts = shape(src.poses[role], observed, plan)
    candidate.pop("tangents", None)
    candidate.update(
        keys=rows,
        linear=["travel"],
        capture=path,
        pins=sorted(set(actor["pins"]) | {q[k] for q in contacts for k in ("from", "to")}),
    )
    trial = {**movie, "actors": {role: candidate}}
    fit = Take(trial)
    if judge(fit)["errors"] > judge(src)["errors"]:
        notes.append("Kept the first take after the footprint pass added a review error.")
        return
    # This computes all intervening quarter-frames in bounded batches.
    # Reject an unreachable rolling contact before committing the take.
    if fit.n > 1:
        fitted = fit.actors[role]
        fitted.capture.at(fitted, 0, 0.25)
    movie["actors"][role] = candidate
    report(plan, contacts, notes)


def classic_samples(samples, plan, observed):
    """Read continuous guides before reducing channels. Fill only brief, internal gaps."""
    from seating import classic_pose
    from grounding import flight_preview
    from path_bridge import between

    n = plan["frames"]
    entries = {}
    for i, row in samples.items():
        entries[i] = dict(body=classic_pose(row, {}))
    flight_preview(entries, plan.get("flights", ()), True)
    body = [{} for _ in range(n)]
    for key in ("torso", "head", *PARTS):
        frames = sorted(i for i, d in entries.items() if key in d["body"])
        if (
            not frames
            or frames[0] > max(3, 0.12 * plan["fps"])
            or n - frames[-1] > max(3, 0.12 * plan["fps"])
        ):
            return
        if len(frames) > 1 and max(np.diff(frames)) > max(4, 0.32 * plan["fps"]):
            return
        for f in range(1, n + 1):
            i = np.searchsorted(frames, f)
            a = frames[max(i - 1, 0)]
            b = frames[min(i, len(frames) - 1)]
            p, v = entries[a]["body"][key]
            q, w = entries[b]["body"][key]
            u = 0.0 if a == b else (f - a) / (b - a)
            m = np.eye(4)
            m[:3, 3] = p + u * (q - p)
            m[:3, :3] = between(v, w, u)
            body[f - 1][key] = m
    rows, path, contacts = shape(body, observed, plan, classic=True)
    plan["stage_path"] = path
    plan["stage_contacts"] = contacts
    return {int(k): v for k, v in rows.items()}
