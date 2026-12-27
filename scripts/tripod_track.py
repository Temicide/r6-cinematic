"""Recover stage travel in the units of a locked delivery camera."""

import math
import numpy as np
from refine import axes, spacing
from walk_fit import relocate


def follow_track(observed, samples, cuts, plan, pins, classic):
    if (
        plan.get("plants")
        or plan.get("flights")
        or plan.get("pan_holds")
        or len(cuts) != 1
        or not plan.get("clip")
    ):
        return []
    ticks = np.array(sorted(observed))
    fps = plan["fps"]
    rows = [observed[int(f)] for f in ticks]
    if len(rows) < max(0.66 * plan["frames"], 0.25 * fps, 6) or any(
        d["method"] not in ("2d", "3d") or d.get("corrected") or "follow" in d for d in rows
    ):
        return []
    right, up, back = axes(rows)
    if abs(back[2]) > 0.18 or abs(right[2]) > 0.01:
        return []
    cam = rows[0]["projection"]
    eye = cam[:3]
    if not all(np.allclose(d["projection"], cam) for d in rows):
        return []
    aspect = plan["aspect"]
    mid = np.array([d["torso"] for d in rows])
    source = np.array([0.5 * (d["uv"]["hip"] + d["uv"]["neck"]) for d in rows])
    scale = ((eye - mid) @ back) * 2 * math.tan(math.radians(cam[6] / 2))
    if scale.min() < 2.5:
        return []
    pitch = 0.0
    zoom = np.zeros(3)
    distance = np.zeros(len(rows))
    if abs(back[2]) < 0.025:
        heel = np.array(
            [
                [d["uv"].get(k + "_ankle", (np.nan, np.nan))[1] for k in ("left", "right")]
                for d in rows
            ]
        )
        face = np.array([d["uv"].get("head", (np.nan, np.nan))[1] for d in rows])
        low = np.fmax(*heel.T)
        dense = np.isfinite(low + face)
        if dense.mean() > 0.65:
            rest = np.nanmedian(low)
            top = np.nanpercentile(face, 24)
            typical = np.median(scale)
            if 0.28 < rest - top < 0.90 and 2.4 < (rest - top) * typical < 7.2:
                new = np.clip(4.53 / (rest - top), 0.77 * typical, 1.09 * typical)
                # A human torso is shorter than the rigid block relative to the
                # legs. Compromise between height and torso scale on a wide track.
                from retarget import bar

                # Classic also measures the torso on its fixed widescreen
                # canvas. Reserve room for the shortest upright exposure.
                spine = [bar(d, aspect) for d in rows]
                full, neutral = np.percentile(spine, [85, 4 if classic else 25])
                near = np.clip(neutral, (0.84 if classic else 0.90) * full, full)
                new = max(
                    new,
                    min((1.551 if classic else 1.53) / near, new * (1.221 if classic else 1.105)),
                )
                scale += new - typical
                zmid = mid[:, 2] + scale * (source[:, 1] - 0.5)
                reference = np.percentile(zmid, 22)
                above = (rest - 0.5) * new
                z = 0.40 * reference + 0.60 * above + 0.071
                from upright import estimate

                gain = 2 * math.tan(math.radians(cam[6] / 2))
                before = new
                from step_floor import measure, airborne

                seq = measure(rows, ticks, aspect, fps)
                arcs = airborne(seq[1], seq[2], fps) if seq is not None else []
                shift = np.zeros(len(rows))
                if arcs:
                    # At the bottom of a deep squat the end face rotates onto
                    # its edge. Allow room for the half-width above the plane.
                    if (
                        abs(back[1]) > 0.93
                        and rest > 0.64
                        and not plan.get("motion_reader")
                        and all(d["method"] == "2d" for d in rows)
                        and any(
                            (
                                (ticks >= seq[0][land])
                                & (low - source[:, 1] < 0.265)
                                & (low > rest - 0.045)
                            ).sum()
                            >= fps * 0.12
                            for _, land, _, _, _ in arcs
                        )
                    ):
                        new *= 0.924
                        extra = np.clip((rest - 0.5) * new + 0.23 - z, 0, 0.24)
                        z += extra
                        plan["deep_offset"] = float(extra)
                        if classic:
                            upright = source[:, 1] < np.percentile(source[:, 1], 55)
                            upright &= low > rest - 0.045
                            if upright.sum() > 0.15 * fps:
                                # A single offset bounded by a small fraction of the frame.
                                aim = 3.02 + new * (source[:, 1] - 0.5)
                                z -= np.clip(
                                    z - np.median(aim[upright]) - 0.057 * new, 0.0, 0.012 * new
                                )
                            plan["fold_scale"] = float(new)
                    elif any(rise > peak for _, _, peak, rise, _ in arcs):
                        z -= 0.083
                        new *= 0.963
                        plan["extended_launch"] = True
                else:
                    minimum = 0.0
                    if classic:
                        # During a clear front bow, chest rotation supplies
                        # the shortening. A three-quarter view must also
                        # reserve enough space for an upright rigid block.
                        span = (
                            max(near, 0.96 * full)
                            if abs(right[0]) >= 0.96 and abs(back[2]) <= 0.035
                            else near
                        )
                        minimum = min(1.59 / span, 1.34 * new)
                    new, z, shift = estimate(ticks, fps, source, low, face, new, z, mid, minimum)
                if (
                    arcs
                    and "deep_offset" not in plan
                    and abs(back[2]) < 0.001
                    and abs(back[1]) > 0.96
                    and not plan.get("motion_reader")
                    and all(d["method"] == "2d" for d in rows)
                ):
                    from approach_depth import approach

                    update = approach(ticks, fps, source, low, face, new, gain)
                    if update is not None:
                        new, shift, pitch, z = update
                        compensation = (new + shift) * (
                            (math.cos(pitch) - 1) / gain + math.sin(pitch) * (0.5 - source[:, 1])
                        )
                        plan["advancing"] = True
                scale += new - before + shift
                distance = shift / gain
                if pitch:
                    distance += compensation - compensation[0]
                    zoom = back * compensation[0]
                zoom += back * (new - typical) / gain
                zoom[2] = z - eye[2]
    target = (source - 0.5) * [aspect, -1] * scale[:, None]
    delta = target - (mid - eye) @ np.stack((right, up)).T
    weight = np.ones(len(ticks))
    derivative = np.clip((fps / 24) ** 4, 0.1, 160)
    key = "move" if classic else "travel"
    old = np.array([samples[int(f)][key][:2] for f in ticks])
    lateral = old + delta[:, :1] * right[:2]
    lateral -= distance[:, None] * back[:2]
    proposed = spacing(ticks, lateral, weight, 1.2 * derivative)
    # Keep the world origin at the first hip and change the optical centre once.
    correction = old[0] - proposed[0]
    position = proposed + correction
    if np.max(np.linalg.norm(np.diff(position, axis=0), axis=1) / np.diff(ticks)) * fps > 38:
        return []
    offset = np.r_[correction, 0.0] + zoom
    for c in plan["fitted"][cuts[0]].values():
        c[:3] = (np.asarray(c[:3]) + offset).tolist()
        c[3:6] = (np.asarray(c[3:6]) + offset).tolist()
        if pitch:
            c[5] -= math.dist(c[:3], c[3:6]) * math.tan(pitch)
    if np.ptp(source[:, 1]) > 0.055:
        dz = delta[:, 1] + zoom[2]
        if pitch:
            dz = (
                z
                - (scale / gain) * math.sin(pitch)
                + math.cos(pitch) * (0.5 - source[:, 1]) * scale
                - mid[:, 2]
            )
        crouch(samples, ticks, rows, dz, weight, derivative)
    for i, f in enumerate(ticks):
        row = samples[f]
        d = rows[i]
        relocate(d, row, key, np.r_[position[i], 0.0], row["hip"])
        d["projection"][:3] += offset
        d["projection"][3:6] += offset
        if pitch:
            c = d["projection"]
            c[5] -= np.linalg.norm(c[:3] - c[3:6]) * math.tan(pitch)
            d["angle"] = (d["angle"][0], math.degrees(pitch))
    plan["pins"] = sorted(set(plan.get("pins", [])) | set(pins))
    plan["locked_delivery"] = True
    if plan.get("advancing"):
        return [
            "Estimated a fixed lens pitch and approach from the shoes and change of height. Verify the turn and last toe on the floor."
        ]
    return ["Matched the lateral hip path and camera to a shared scale. Check the motion in depth."]


def crouch(samples, ticks, rows, dz, weights, strength):
    from seating import gap, CHEST

    low = spacing(ticks, dz, weights, 0.85 * strength)
    low = np.clip(np.minimum(low + 0.012, 0.0), -0.52, 0.0)
    poses = []
    for i, (f, d) in enumerate(zip(ticks, rows)):
        t, rot = d["body"]["torso"]
        # Do not bury the legs when compressing the pelvis. Preserve leg length and the contact plane.
        shift = low[i]
        for part in ("right_leg", "left_leg"):
            if part not in d["body"] or shift >= -0.001:
                continue
            leg = d["body"][part]
            if gap((t + [0, 0, shift], rot), CHEST, leg) < -0.52:
                limit, safe = shift, 0.0
                for j in range(6):
                    trial = (limit + safe) * 0.5
                    if gap((t + [0, 0, trial], rot), CHEST, leg) < -0.52:
                        limit = trial
                    else:
                        safe = trial
                shift = safe
        poses.append(shift)
    smooth = np.maximum(poses, spacing(ticks, np.array(poses), weights, 0.7 * strength))
    if min(smooth) > -0.045:
        return
    for f, d, amount in zip(ticks, rows, smooth):
        row = samples[f]
        row["hip"] += amount
        for k, (c, rot) in d["body"].items():
            if k.endswith("_leg"):
                row[k + "_shift"] = row.get(k + "_shift", np.zeros(3)) - [0, 0, amount]
            else:
                c[2] += amount
        d["torso"] = d["body"]["torso"][0]
