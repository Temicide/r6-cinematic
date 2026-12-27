"""Turn named observations into sparse, independent R6 channels. No media, Blender or game writes."""

from collections import defaultdict
import math

import numpy as np

from landmarks import CHAINS, SIDES


def length(v):
    return float(np.linalg.norm(v))


def unit(v):
    return v / max(length(v), 1e-10)


def spin(axis, angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    a, b = (axis + 1) % 3, (axis + 2) % 3
    mat = np.eye(3)
    mat[a, a], mat[a, b], mat[b, a], mat[b, b] = c, -s, s, c
    return mat


def close_angle(value, previous):
    return previous + ((value - previous + 180) % 360 - 180)


def angles(direction, sign, previous=None, flat=False):
    """Choose a continuous swing/spread representation even through a sideways extension."""
    x, y, z = unit(direction)
    old = np.zeros(2) if previous is None else previous
    swing = math.degrees(math.atan2(y, -z)) if math.hypot(y, z) > 0.005 else old[0]
    out = math.degrees(math.asin(np.clip(x * sign, -1, 1)))
    # A bent arm can cross the lateral pole without rolling 180 degrees around itself.
    choices = [np.array([swing, out]), np.array([swing + 180, 180 - out])]
    if flat and abs(y) < 1e-6:
        # A side-to-side reach drawn in the picture plane can cross
        # horizontal without turning the block over on its long axis.
        spread = math.degrees(math.atan2(x * sign, -z))
        return np.array([0.0, close_angle(spread, old[1])])
    if previous is None:
        return choices[0]
    # A high spread branch represents the same ray but also turns the side
    # of the block inward. Only cross that pole on a genuine lateral reach.
    # Otherwise the shoulder pivot teleports to the wrong edge of the block.
    candidates = [close_angle(c, old) for c in choices]
    if max(abs(out), abs(old[1])) < 65:
        return candidates[0]
    return min(candidates, key=lambda q: length(q - old))


def in_picture(data, direction):
    """The front or rear view provides no evidence of a depth rotation."""
    return (
        data.get("method") == "2d"
        and abs(math.sin(math.radians(data.get("angle", (0, 0))[0]))) < 1.0e-6
        and abs(direction[1]) < 1.0e-6
    )


def trunk(data):
    p = data["xyz"]
    spine = unit(p["neck"] - p["hip"])
    lean = math.degrees(math.atan2(spine[1], spine[2]))
    tilt = -math.degrees(math.asin(np.clip(spine[0], -1, 1)))
    if in_picture(data, spine):
        # At a lateral bend near 90°, a few pixels can alternate the
        # sign of the vertical component. atan2(0, z) would repeatedly
        # insert a half turn in depth. Continue the visible arc instead.
        lean = 0.0
        tilt = math.degrees(math.atan2(-spine[0], spine[2]))
    mat = spin(0, -lean) @ spin(1, -tilt)
    twist = 0.0
    if "right_shoulder" in p and "left_shoulder" in p:
        span = mat.T @ (p["right_shoulder"] - p["left_shoulder"])
        if (
            data.get("method") == "2d"
            and not data.get("corrected")
            and abs(math.cos(math.radians(data["angle"][0]))) < 0.01
        ):
            # In profile the unobserved lateral component is effectively zero.
            # atan2 of that rounding error would pin every twist to the limit.
            # Estimate the visible fraction of a shoulder span instead.
            span_length = 0.78 * length(p["neck"] - p["hip"])
            twist = math.degrees(
                math.asin(np.clip(span[1] / max(span_length, 1.0e-6), -0.94, 0.94))
            )
        elif length(span[:2]) > 0.15 * length(p["neck"] - p["hip"]) and span[0] > 0:
            twist = np.clip(math.degrees(math.atan2(span[1], span[0])), -70, 70)
    return lean, tilt, twist, mat @ spin(2, twist)


def bend(data, part, chest, previous, classic):
    """Map two guide bones onto one translating, rigid forearm or shin."""
    p = {**data.get("inferred", {}), **data["xyz"]}
    a, b, c = CHAINS[part]
    if a not in p or c not in p:
        return {}
    sign = 1 if part.startswith("right") else -1
    leg = part.endswith("_leg")
    minimum = 0.07 * length(p["neck"] - p["hip"])
    rigid = part in data["rigid"] or b not in p
    base = p[a]
    middle = (base + p[c]) * 0.5 if rigid else p[b]
    if min(length(middle - base), length(p[c] - middle)) < minimum:
        # A foreshortened forearm can put the wrist beside the elbow.
        # The end of the single block is still measurable from its base.
        if (
            rigid
            or data.get("method") not in ("2d", "3d")
            or data.get("corrected")
            or length(p[c] - base) < 2 * minimum
        ):
            return {}
        rigid = True
        middle = (base + p[c]) * 0.5
    u, d = unit(middle - base), unit(p[c] - middle)
    if not rigid:
        # Preserve the direction at the acting end. A very folded elbow needs
        # some of the shoulder-to-wrist line to keep its silhouette readable.
        d = unit(0.76 * d + 0.24 * unit(p[c] - base))
    if part in data.get("guides", {}):
        upper, lower, w = data["guides"][part]
        if np.dot(d, lower) > -0.25:
            u = unit((1.0 - w) * u + w * upper)
            d = unit((1.0 - w) * d + w * lower)
    # Classic expects both directions in actor space. The portable actor's arms
    # are chest-local. Supplying the same angles would turn the chest twice.
    if not classic and not leg:
        u, d = chest.T @ u, chest.T @ d
    flat = (
        data.get("method") == "2d"
        and abs(math.sin(math.radians(data.get("angle", (0, 0))[0]))) < 1e-6
    )
    guide = angles(u, sign, previous.get(b), flat)
    block = angles(d, sign, previous.get(part), flat)
    previous[part], previous[b] = block, guide
    slide = 0.0 if rigid else (0.66 if leg else 0.55)
    # A pure rigid direction has the same upper and lower angle. Keep a
    # consistent shape across occlusions and across mixed manual/Vision frames.
    return {part: np.r_[block, 0.0], b: np.r_[guide, slide]}


def shape(data, previous, classic, stand, reach_twist=None):
    lean, tilt, twist, chest = trunk(data)
    if data.get("inclined"):
        from oblique_pose import attitude

        lean, tilt, twist, chest = attitude(data["inclined"])
    if reach_twist is not None:
        chest = chest @ spin(2, reach_twist - twist)
        twist = reach_twist
    if "lean" in previous:
        lean = close_angle(lean, previous["lean"])
    p = data["xyz"]
    if in_picture(data, unit(p["neck"] - p["hip"])):
        if "plane" in previous:
            tilt = close_angle(tilt, previous["plane"])
        previous["plane"] = tilt
    else:
        previous.pop("plane", None)
    previous["lean"] = lean
    out = {"lean": lean, "tilt": tilt, "twist": twist}
    if "head" in p or "crown" in p:
        crown = p.get("crown", p.get("head"))
        if length(crown - p["neck"]) > length(p["neck"] - p["hip"]) * 0.08:
            ray = unit(crown - p["neck"])
            # The neck-to-crown line gives tilt, not a look target or independent eyes.
            pitch = math.degrees(math.atan2(-ray[1], ray[2]))
            roll = -math.degrees(math.asin(np.clip(ray[0], -1, 1)))
            if in_picture(data, ray):
                pitch = 0.0
                roll = close_angle(math.degrees(math.atan2(-ray[0], ray[2])), tilt)
            out["look"] = np.array(
                [
                    twist if reach_twist is None else 0.48 * twist,
                    -lean + np.clip(close_angle(pitch, -lean) + lean, -32, 32),
                    tilt + np.clip(roll - tilt, -30, 30),
                ]
            )
    for part in CHAINS:
        if stand and part.endswith("_leg"):
            continue
        out.update(bend(data, part, chest, previous, classic))
    return out


def simplify(times, values, tolerance, pinned):
    """Keep extrema and the strongest unrepresented breakdown on each individual track."""
    t = np.asarray(times, float)
    p = np.array([np.atleast_1d(v) for v in values])
    keep = {0, len(t) - 1} | {i for i, f in enumerate(times) if f in pinned}
    for i in range(1, len(t) - 1):
        left, right = p[i] - p[i - 1], p[i + 1] - p[i]
        if np.any((left * right < 0) & (np.minimum(abs(left), abs(right)) > tolerance)):
            keep.add(i)
    edges = sorted(keep)
    pending = list(zip(edges, edges[1:]))
    while pending:
        i, j = pending.pop()
        if j - i < 2:
            continue
        u = ((t[i + 1 : j] - t[i]) / (t[j] - t[i]))[:, None]
        predicted = p[i] + u * (p[j] - p[i])
        error = (abs(predicted - p[i + 1 : j]) / tolerance).max(axis=1)
        k = int(np.argmax(error))
        if error[k] > 1.0:
            mid = i + 1 + k
            keep.add(mid)
            pending.extend([(i, mid), (mid, j)])
    return sorted(keep)


def sparse(samples, observations, pins, cuts, classic):
    selected = defaultdict(dict)
    # A separate line per channel. A fast hand must not plant an incidental
    # hip key on every frame. Keep the two ends of a hold around a cut.
    for start, stop in zip(cuts, [*cuts[1:], math.inf]):
        tracks = defaultdict(list)
        for f, row in sorted(samples.items()):
            if start <= f < stop:
                for name, val in row.items():
                    tracks[name].append((f, val))
        for name, items in tracks.items():
            frames, values = zip(*items)
            v = np.array(values)
            margin = 3.0
            if name in ("move", "travel", "hip", "up") or name.endswith(("_shift", "_clearance")):
                margin = 0.028
            elif name.endswith(("_elbow", "_knee")):
                margin = np.array([5.0, 5.0, 0.09])
            # Dampen measurement noise only. Preserve a manual correction, a
            # contact, a cut and every abrupt pose seen on an adjoining drawing.
            filtered = v.copy()
            for i, f in enumerate(frames[1:-1], 1):
                if (
                    f in pins
                    or f not in observations
                    or observations[f]["method"] == "marks"
                    or (
                        observations[f].get("paired")
                        and (name == "twist" or name.endswith(("_arm", "_elbow", "_arm_shift")))
                    )
                    or name in observations[f].get("held_reach", ())
                    or frames[i + 1] - frames[i - 1] > 4
                ):
                    continue
                med = np.median(v[i - 1 : i + 2], axis=0)
                filtered[i] = v[i] + np.clip((med - v[i]) * 0.55, -margin * 1.5, margin * 1.5)
            for i in simplify(frames, filtered, margin, pins):
                selected[frames[i]][name] = filtered[i]
    rows = {}
    for f, keys in sorted(selected.items()):
        row = {}
        for name, v in keys.items():
            if classic and name.endswith(("_knee", "_elbow", "_shift")):
                continue
            if classic and name in CHAINS:
                continue
            row[name] = np.round(v, 5).tolist()
        if classic:
            for part, (_, guide, _) in CHAINS.items():
                if part in keys or guide in keys or part + "_shift" in keys:
                    u = samples[f][guide] if guide not in keys else keys[guide]
                    d = samples[f][part] if part not in keys else keys[part]
                    row[part] = dict(
                        up=np.round(u[:2], 4).tolist(),
                        low=np.round(d[:2], 4).tolist(),
                        slide=round(float(u[2]), 4),
                        roll=round(float(d[2]), 4),
                    )
                    shift = part + "_shift"
                    if shift in samples[f]:
                        row[part]["push"] = np.round(keys.get(shift, samples[f][shift]), 5).tolist()
        if row:
            rows[str(f)] = row
    return rows


def floor(samples, cuts=(1,)):
    """Look for quiet prints within each shot. A camera cut is not a step."""
    confirmed = 0
    for a, b in zip(cuts, [*cuts[1:], math.inf]):
        group = [d["uv"] for f, d in samples.items() if a <= f < b]
        if not group:
            continue
        for side in SIDES:
            key = side + "_ankle"
            rows = [row[key] for row in group if key in row]
            if len(rows) < max(2, len(group) * 0.55):
                if len(rows) > 1 and np.max(np.ptp(rows, axis=0)) > 0.07:
                    return False
                continue
            span = np.ptp(np.percentile(rows, [5, 95], axis=0), axis=0)
            if np.max(span) > 0.043 or np.max(np.ptp(rows, axis=0)) > 0.09:
                return False
            confirmed += 1
    # Insufficient evidence across the whole performance. Cropped feet
    # alone cannot decide whether an actor is standing or travelling.
    return confirmed >= 2 and all(
        sum(side + "_ankle" in row["uv"] for row in samples.values()) >= 2 for side in SIDES
    )


def stance(samples, aspect):
    """Recover a wide, quiet stance from visible front or back views."""
    measured = []
    for row in samples.values():
        pts = row["uv"]
        if row.get("method") not in ("2d", "3d") or row.get("rigid") or row.get("corrected"):
            continue
        if not {"left_ankle", "right_ankle", "hip", "neck"} <= pts.keys():
            continue
        yaw = float(row["angle"][0])
        view = math.cos(math.radians(yaw))
        if abs(view) < 0.84 or abs(row.get("bank", 0)) > 9:
            continue
        right, left = pts["right_ankle"], pts["left_ankle"]
        h = bar(row, aspect)
        if h < 0.065 or abs(right[1] - left[1]) > 0.34 * h:
            continue
        if min(left[1], right[1]) - pts["hip"][1] < 0.56 * h:
            continue
        width = (left[0] - right[0]) * aspect / (h * view)
        if 0.18 <= width <= 2.85:
            measured.append(width)
    if len(measured) < max(4, 0.62 * len(samples)):
        return
    low, mid, high = np.percentile(measured, [10, 50, 90])
    if low < 0.69 or mid < 0.78 or high - low > 0.30 * mid:
        return
    radius = round(float(np.clip(mid, 0.78, 1.66)), 4)
    out = round(math.degrees(math.asin((radius - 0.54) * 0.5)), 4)
    return {
        p: dict(at=[sign * radius, 0.0], out=out)
        for p, sign in [("left_leg", -1), ("right_leg", 1)]
    }


def bar(data, aspect):
    uv = data["uv"]
    return max(0.02, length((uv["neck"][:2] - uv["hip"][:2]) * [aspect, 1]))


def motion(observed, count, cuts, aspect, pins, support, classic, *, travel=False, plan=None):
    """Estimate body motion per view. A cut cannot add travel or change a plant by itself."""
    if not observed:
        raise ValueError(
            "No usable observations. Mark the visible torso and acting limb with --marks."
        )
    stand = support == "stand" or support == "auto" and floor(observed, cuts)
    auto = (
        support == "auto"
        and not travel
        and not pins
        and plan
        and plan.get("actor_clock")
        and not plan.get("tripod")
        and not plan.get("plants")
        and not plan.get("flights")
        and not plan.get("motion_reader")
    )
    close = (
        auto
        and len(plan.get("holds", ())) >= 2
        and all(d.get("lower_cropped") and not d.get("corrected") for d in observed.values())
    )
    if close:
        stand = True
    samples = {}
    notes = []
    together = []
    slanted = []
    if close and stand:
        notes.append(
            "Both feet are outside the picture. A provisional neutral base holds the torso. Set support or flight explicitly if the body is moving."
        )
    start_at = np.zeros(2)
    previous = {}
    for start, stop in zip(cuts, [*cuts[1:], count + 1]):
        group = {f: d for f, d in sorted(observed.items()) if start <= f < stop}
        if not group:
            notes.append(
                f"F{start}-{stop - 1} has no pose evidence. Author the hidden action across this shot."
            )
            continue
        height = float(np.median([bar(data, aspect) for data in group.values()]))
        # Judge the lateral axis at the shot centre. Using the first
        # oblique detection makes the actor walk away from the camera.
        from refine import axes

        right = axes(list(group.values()))[0, :2]
        hips = np.array([s["uv"]["hip"] for s in group.values()])
        center = np.median(hips, axis=0)
        # Reference translation is a screen-space estimate. Travel is opt-in
        # for a known locked camera. A pan must not launch the character.
        guided = group
        if plan and plan.get("motion_reader"):
            guided = plan["motion_reader"].assist(group, aspect, plan.get("holds", []))
        previous.pop("plane", None)
        twists = {}
        if close:
            from paired_reach import turn

            twists = turn(group, plan.get("holds", ()))
            if twists:
                for tick in twists:
                    observed[tick]["paired"] = True
                together.append(sorted(twists))
                notes.append(
                    f"F{start}–{stop - 1} inferred chest rotation from a sustained two-hand reach in a cropped shot. Confirm facing from a second view."
                )
        inclined = {}
        if auto and not stand and not plan.get("tripod"):
            from oblique_pose import suggest, guide

            inclined = suggest(group, plan.get("holds", ()))
            if inclined:
                slanted.append(sorted(group))
                part = next(iter(inclined.values()))[1]
                notes.append(
                    f"F{start}–{stop - 1} estimated a forward bend and a tucked {part} from the visible knee. Confirm the depth, height and support from a second view."
                )
        for f, data in guided.items():
            if f in inclined:
                observed[f]["angled"] = True
                data = guide(data, inclined[f])
            row = shape(data, previous, classic, stand, twists.get(f))
            uv = data["uv"]["hip"]
            x = (uv[0] - center[0]) * aspect * 2 / height
            z = (center[1] - uv[1]) * 2 / height
            if stand:
                row["move"] = right * np.clip(x, -0.23, 0.23)
                # Shift over the support, keeping both block tops in the torso.
                row["hip"] = np.clip(1.88 + z, 1.25, 1.97)
                if close:
                    row["hip"] = np.clip(row["hip"], 1.77, 1.94)
                    row["move"] *= 0.45
            else:
                if travel:
                    delta = right * (uv[0] - hips[0, 0]) * aspect * 2 / height
                    row["move" if classic else "travel"] = (
                        start_at + delta if classic else np.r_[start_at + delta, 0.0]
                    )
                row["hip"] = np.clip(1.88 + z, 1.25, 2.5)
                if classic:
                    row["up"] = 0.0
                else:
                    row.update(right_clearance=0.0, left_clearance=0.0)
            samples[f] = row
        if travel and not stand:
            start_at = start_at + right * (hips[-1, 0] - hips[0, 0]) * aspect * 2 / height
    missing = []
    for part in CHAINS:
        if stand and part.endswith("_leg"):
            continue
        if not any(part in row for row in samples.values()):
            missing.append(part)
    if len(missing) == (2 if stand else 4):
        raise ValueError(
            "No acting limb in this observation. Mark its base and tip in the source picture."
        )
    if missing:
        notes.append(
            "Unmeasured "
            + ", ".join(missing)
            + ". Stage the counterweight from the story before delivery."
        )
    if not stand:
        notes.append(
            "Free legs are an estimate. Mark support intervals, travel, takeoff and landing before delivery."
        )
    if slanted and len(cuts) == 1 and auto:
        from oblique_pose import head_tilt

        corrected = head_tilt(samples, observed, plan)
        if corrected:
            notes.append(
                f"The ear line collapsed while the nose stayed up at {corrected}. Carried nearby head tilt through these exposures. Verify the gaze against the face."
            )
    from seating import constrain
    from refine import stabilize, calibrate, adjust_tips

    if plan:
        from exposure_sheet import restrict

        pins = restrict(plan, pins)
        stabilize(samples, observed, cuts, pins, plan["fps"])
    legs = {"left_leg": [-0.55, 0.0], "right_leg": [0.55, 0.0]} if stand else {}
    if stand and support == "auto" and (wide := stance(observed, aspect)):
        legs = wide
        # Leave the upper face seated in the pelvis while the trunk shifts.
        tilt = math.radians(wide["left_leg"]["out"])
        top = 2 * math.cos(tilt) + 0.5 * math.sin(tilt)
        for row in samples.values():
            row["hip"] = min(row["hip"], top - 0.06)
        notes.append(
            "Matched a wide two-foot stance. Verify both outside shoe edges and the hip shift."
        )
    if plan and plan.get("clip") and not stand and plan.get("foot_analysis"):
        from clearance_fit import enter

        enter(samples, observed, cuts, plan["fps"])
    turning = False
    corrections = constrain(samples, observed, legs, classic, cuts)
    if plan:
        from grounding import turns, flight_preview, adjoining_support, plant_preview

        if (
            not stand
            and support == "auto"
            and plan.get("infer_flight", True)
            and not plan.get("plants")
            and not plan.get("flights")
        ):
            notes.extend(turns(observed, samples, cuts, plan, pins))
            if plan["flights"]:
                notes.extend(adjoining_support(observed, samples, plan, pins))
        if not stand and plan.get("foot_analysis"):
            from walk_fit import solve

            from background_motion import infer

            notes.extend(
                infer(observed, samples, cuts, plan, pins, classic)
                or solve(observed, samples, cuts, plan, pins, classic)
            )
        plant_preview(observed, samples, plan.get("plants", []))
        flight_preview(observed, plan.get("flights", []), classic)
        calibrate(observed, cuts, plan)
        people = any(d.get("method") in ("2d", "3d") for d in observed.values())
        if people and travel and plan.get("fit_travel"):
            from tripod_track import follow_track

            notes.extend(follow_track(observed, samples, cuts, plan, pins, classic))
        if people:
            from camera_reach import reach, normalize

            if not stand:
                from ankle_fit import ankles

                if auto and not slanted and len(cuts) == 1 and plan.get("fit_scale"):
                    from stride_pair import prepare

                    turning = prepare(observed, plan)
                ankles(samples, observed, plan, classic, cuts)
                from leg_spacing import separate

                separate(samples, observed, plan, classic, cuts)
            if plan.get("locked_delivery"):
                from step_floor import support as land

                notes.extend(land(observed, samples, cuts, plan, pins, classic))
            reach(samples, observed, plan, classic, cuts)
        adjust_tips(samples, observed, plan)
        if people:
            normalize(samples, observed, plan, classic, cuts)
            from arm_framing import adjust

            adjust(samples, observed, plan, classic)
            if plan.get("clip") and plan.get("foot_analysis") and not stand:
                from clearance_fit import fit

                fit(samples, observed, plan, classic, cuts)
    if turning:
        from stride_pair import stride

        if stride(samples, observed, plan, classic):
            notes.append(
                "Reconstructed alternating legs through the turn. The lower foot sets provisional height. Confirm actual plants and travel before delivery."
            )
    if slanted and not plan.get("plants") and not plan.get("flights"):
        from limb_line import straight

        for group in slanted:
            aligned = straight(group, samples, observed, plan, classic)
            if aligned:
                notes.append(
                    f"F{group[0]}–{group[-1]} matched straight limb directions on {', '.join(aligned)}. Check foreshortening in the source camera."
                )
        if len(slanted) == 1 and len(cuts) == 1 and auto:
            from oblique_pose import suspend

            if suspend(samples, observed, plan, classic):
                if classic and plan.get("hold_camera") and len(plan.get("holds", ())) >= 3:
                    plan["suspended_exposures"] = True
                notes.append(
                    "No planted foot is visible through the tucked pose. Staged above a provisional floor. Establish height and any takeoff or landing from the surrounding shots."
                )
    if plan and plan.get("fit_scale"):
        notes.append(
            "Adjusted subject size for a receding torso. Check the nearest hand and foot as well as the head against the reference."
        )
    if together:
        from paired_reach import restore

        for group in together:
            decisions = restore(group, samples, observed, plan, legs, classic)
            notes.extend(decisions)
    if close and not together and len(cuts) == 1 and not plan.get("tripod") and plan.get("clip"):
        from raised_hand import adapt

        notes.extend(adapt(samples, observed, plan, legs, classic))
    if (
        auto
        and classic
        and not stand
        and len(cuts) == 1
        and not plan.get("plants")
        and not plan.get("flights")
    ):
        from guide_bridge import restore as repair_guide

        notes.extend(repair_guide(samples, observed, plan, legs))
    if corrections:
        notes.append(
            "Inspect attachment offsets on "
            + ", ".join(sorted(corrections))
            + ". Torso and head clearance changed the first placement."
        )
    if plan and plan.get("flights") and not classic and not plan.get("automatic_travel"):
        for row in samples.values():
            row.pop("left_clearance", None)
            row.pop("right_clearance", None)
    if plan and plan.get("holds"):
        from exposure_sheet import freeze

        freeze(samples, plan["holds"])
    if classic and plan and plan.get("locked_delivery"):
        from video_path import classic_samples, report

        try:
            matched = classic_samples(samples, plan, observed)
        except (ValueError, np.linalg.LinAlgError) as exc:
            matched = None
            notes.append("Kept the first guide after an uncertain contact fit. " + str(exc)[:140])
        if matched is not None:
            report(plan, plan["stage_contacts"], notes)
            return matched, legs, notes
    rows = sparse(samples, observed, pins, cuts, classic)
    return rows, legs, notes
