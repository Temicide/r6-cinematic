"""One local reference pass. Build a candidate beside the evidence, without modifying the study."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from landmarks import VIEW, capture, coherent, detect, drawing, sheets
from grounding import intervals
from retarget import motion
import story


def unique(pairs):
    d = {}
    for key, value in pairs:
        if key in d:
            raise ValueError(f"Two entries for {key!r} in a reference file")
        d[key] = value
    return d


def read(path):
    with Path(path).open(encoding="utf8") as file:
        result = json.load(file, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def write(path, data):
    with Path(path).open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def local(src, name):
    file = (src / name).resolve(strict=True)
    if not file.is_file() or not file.is_relative_to(src):
        raise ValueError(f"Expected a study file inside {src}: {name}")
    return file


def frame(value, n, label):
    if isinstance(value, str) and re.fullmatch("[1-9][0-9]*", value):
        value = int(value)
    if type(value) is not int or not 1 <= value <= n:
        raise ValueError(f"{label} needs an integer frame in 1..{n}")
    return value


def boundary(data, n, defaults):
    cuts = data.get("cuts", defaults)
    if not isinstance(cuts, list):
        raise ValueError("cuts needs the first frame of each new shot")
    values = [frame(q, n, "cut") for q in cuts]
    if values != sorted(set(values)):
        raise ValueError("List unique cuts in increasing order")
    return sorted({1, *values})


def schedule(src, plan, opts, marks):
    """Clip frame numbers never drift. An untimed panel is placed only once."""
    n = plan["frames"]
    if type(n) is not int or not 2 <= n <= 1000000:
        raise ValueError("Set the duration for stills with --frames, at least two ticks")
    if plan["clip"]:
        if (opts.frames is not None and opts.frames != n) or "panels" in marks:
            raise ValueError("Preserve the clip clock. Use panels with stills only.")
        return {f: local(src, f"ref/{f:04d}.jpg") for f in range(1, n + 1)}, {}
    stills = plan["stills"]
    if not stills or len(stills) > n:
        raise ValueError("Supply one or more stills and at least one tick per panel")
    positions = marks.get("panels")
    if positions is None:
        positions = [1 + round(i * (n - 1) / max(1, len(stills) - 1)) for i in range(len(stills))]
    if not isinstance(positions, list) or len(positions) != len(stills):
        raise ValueError("panels needs one delivery frame per still, in order")
    times = [frame(f, n, "panel") for f in positions]
    if times != sorted(set(times)):
        raise ValueError("Panel times must increase")
    return {f: local(src, p) for f, p in zip(times, stills)}, {
        f: i + 1 for i, f in enumerate(times)
    }


def dimensions(paths, frames):
    ratios = {}
    for f in frames:
        image = cv2.imread(str(paths[f]), cv2.IMREAD_REDUCED_COLOR_2)
        if image is None:
            raise ValueError(f"Unreadable study image {paths[f]}")
        h, w = image.shape[:2]
        ratios[f] = w / h
    if not ratios:
        raise ValueError("No source samples to observe")
    return ratios


def box_arg(value):
    try:
        q = [float(i) for i in value.split(",")]
    except (TypeError, ValueError, AttributeError):
        q = []
    if len(q) != 4 or not (0 <= q[0] < q[2] <= 1 and 0 <= q[1] < q[3] <= 1):
        raise ValueError("--box needs left,top,right,bottom within 0..1")
    return q


def actor_region(plan, opts):
    if opts.box is not None:
        return opts.box
    if getattr(opts, "recording", None):
        return "0,0,1,1"
    return plan.get("actor_region", "0,0,1,1")


def observations(plan, paths, marks, opts):
    n = plan["frames"]
    unknown = set(marks) - {
        "frames",
        "fixes",
        "panels",
        "pins",
        "cuts",
        "view",
        "views",
        "lenses",
        "holds",
        "support",
        "actions",
        "plants",
        "flights",
    }
    if unknown:
        raise ValueError("Unknown marks fields: " + ", ".join(sorted(unknown)))
    cuts = boundary(marks, n, plan["cuts"])
    from exposure_sheet import declarations

    hold_starts = {a for a, _ in declarations(marks, n, cuts)}
    if not isinstance(marks.get("pins", []), list):
        raise ValueError("pins needs a list of frames")
    pins = {frame(f, n, "pin") for f in marks.get("pins", [])}
    if not isinstance(marks.get("actions", {}), dict):
        raise ValueError("actions must be keyed by delivery frame")
    pins.update(frame(k, n, "action") for k in marks.get("actions", {}))
    plan["plants"], plan["flights"], contact_pins = intervals(marks, n)
    pins.update(contact_pins)
    if not isinstance(marks.get("frames", {}), dict):
        raise ValueError("frames needs an object keyed by delivery frame number")
    manual = {frame(f, n, "mark"): values for f, values in marks.get("frames", {}).items()}
    if set(manual) - set(paths):
        raise ValueError("Mark a delivery frame where a source panel exists. Check panels.")
    from revise_points import parse, apply

    fixes = parse(marks, n, paths, manual)
    if fixes and manual and not (opts.assist or opts.track):
        raise ValueError("Use --assist to correct detected points alongside complete frames")
    pins.update(fixes)
    if not isinstance(marks.get("views", {}), dict):
        raise ValueError("views needs one camera side per cut frame")
    from view_hints import lens_hints, reorient

    lenses = lens_hints(marks, cuts, n)
    sides = {frame(f, n, "view"): v for f, v in marks.get("views", {}).items()}
    view = marks.get("view", opts.view)
    if set(sides) - set(cuts) or any(q not in (*VIEW, "auto") for q in [view, *sides.values()]):
        raise ValueError("Use auto, front, back, left or right at the start of each shot")

    def camera(f):
        return sides.get(max(a for a in cuts if a <= f), view)

    if opts.every < 1:
        raise ValueError("--every must be at least 1")
    if opts.track and (not plan["clip"] or len(manual) < 2):
        raise ValueError("Tracking needs at least two marked drawings in a clip")
    if (opts.travel or plan["plants"] or plan["flights"]) and marks.get(
        "support", opts.support
    ) == "stand":
        raise ValueError("Use free support for travel, individual plants or a flight")
    box = box_arg(actor_region(plan, opts))
    rows, rejected = {}, {}
    if opts.assist and not manual:
        raise ValueError("Use --assist only with frames in --marks")
    if manual and not opts.assist and (opts.detector != "auto" or opts.every != 1):
        raise ValueError("Use --assist for detection alongside measured frames")
    explicit_human = getattr(opts, "human_model", None)
    if explicit_human and manual and not opts.assist:
        raise ValueError(
            "Use --human-model for human detection, with --assist if also providing marks"
        )
    sample = not manual or opts.assist
    todo = set()
    if sample:
        todo = (
            set(range(1, n + 1, opts.every))
            | hold_starts
            | pins
            | set(cuts)
            | {a - 1 for a in cuts}
            | {n}
        ) & set(paths)
        if not plan["clip"]:
            todo = set(paths)
        todo -= set(manual)
    ratios = dimensions(paths, sorted(todo | set(manual)))
    for f, values in manual.items():
        rows[f] = drawing(values, ratios[f], camera(f), f"F{f}")
    if opts.track:
        from trace_marks import trace

        traced, missed = trace(paths, rows, cuts, ratios, plan["fps"])
        rows.update(traced)
        rejected.update(missed)
        todo -= set(traced)
    if todo:
        order = sorted(todo)
        model = explicit_human or os.environ.get("R6_HUMAN_MODEL")
        if not model:
            from install_rtmw import available

            model = available()
        if model and model != "vision":
            from human_pose import read_people

            fixed = opts.travel and not marks and opts.every == 1 and opts.support == "auto"
            options = {"locked_fps": plan["fps"]} if fixed else {}
            responses = read_people(
                model, paths, order, camera, plan.get("focus_boxes", box), cuts, **options
            )
        else:
            responses = {}
            found = capture([paths[f] for f in order])
            for f, data in zip(order, found):
                data["frame"] = f
                responses[f] = detect(
                    data, ratios[f], camera(f), plan.get("focus_boxes", {}).get(f, box)
                )
        for f, (q, reason) in responses.items():
            if q is None:
                rejected[f] = reason
            else:
                rows[f] = q
                rejected.pop(f, None)
    if plan["clip"] and not manual and "cuts" not in marks and ratios:
        from landmarks import reframes

        new = reframes(rows, cuts, float(np.median(list(ratios.values()))))
        if new:
            cuts = sorted(set(cuts) | set(new))
            plan["estimated_cuts"] = new
    if (
        plan["clip"]
        and not marks
        and not manual
        and opts.every == 1
        and opts.support == "auto"
        and not opts.travel
        and not plan.get("tripod")
        and all(d.get("method") in ("2d", "3d") for d in rows.values())
    ):
        from edge_pose import trim

        plan["actor_clock"] = True
        trim(rows, cuts)
    rows = coherent(rows, rejected, cuts, plan["fps"])
    if plan["clip"] and rows:
        from continuity import reconcile

        reconcile(rows, cuts, float(np.median(list(ratios.values()))), plan["fps"])
    if rows:
        reorient(
            rows, cuts, lenses, float(np.median(list(ratios.values()))), plan["clip"] and not manual
        )
    apply(rows, fixes, ratios)
    return rows, rejected, cuts, pins, set(manual), ratios


def facts(rows):
    return {
        str(f): dict(
            method=d["method"],
            detector=d.get("detector", d["method"]),
            reassigned=d.get("reassigned", []),
            **({"identity_review": d["identity_review"]} if d.get("identity_review") else {}),
            corrected=d.get("corrected", {}),
            hint=d.get("hint", "auto"),
            crops=d.get("views", 1),
            **({"rechecked": d["rechecked"]} if d.get("rechecked") else {}),
            **({"locator": d["locator"]} if "locator" in d else {}),
            **({"disputed_track": True} if d.get("disputed_track") else {}),
            **({"reacquired": True} if d.get("reacquired") else {}),
            **({"margin": d["margin"]} if d.get("margin") else {}),
            **({"lower_cropped": True} if d.get("lower_cropped") else {}),
            **({"focus": d["focus"]} if "focus" in d else {}),
            inferred={k: v.round(7).tolist() for k, v in d.get("inferred", {}).items()},
            **({"discounted": d["discounted"]} if d.get("discounted") else {}),
            **({"filtered": d["filtered"]} if d.get("filtered") else {}),
            confidence=d.get("confidence", {}),
            roll=d.get("roll", 0),
            bank=d.get("bank", 0),
            estimated_bank=d.get("bank_estimated", False),
            fov=d.get("fov"),
            turn=d.get("turn", False),
            angle=list(map(float, d["angle"])),
            rigid=sorted(d["rigid"]),
            uncertainty=d.get("uncertainty", {}),
            **{
                kind: {k: v.round(7).tolist() for k, v in d[kind].items()} for kind in ("uv", "xyz")
            },
        )
        for f, d in sorted(rows.items())
    }


def coverage(rows, cuts, n, fps, pins, clip):
    notes = []
    if missing := sorted(pins - set(rows)):
        notes.append(
            f"Pins without measured poses {missing}. Inspect their neighbours and supply explicit keys."
        )
    for start, stop in zip(cuts, [*cuts[1:], n + 1]):
        group = sorted(f for f in rows if start <= f < stop)
        if not group:
            raise ValueError(
                f"No subject resolved in shot F{start}–{stop - 1}. Check cuts and add actor marks. For a close-up or a missing body, use --scene and review coverage.json."
            )
        if clip and len(group) < 2 and stop - start >= 3:
            raise ValueError(
                f"F{start}–{stop - 1} has only one usable drawing. Mark a second distinct frame."
            )
        if not clip:
            continue
        intervals = [
            (a + 1, b - 1)
            for a, b in zip([start - 1, *group], [*group, stop])
            if b - a - 1 >= max(3, round(fps / 6))
        ]
        if intervals:
            notes.append(
                f"Unobserved ranges in F{start}–{stop - 1}: {intervals}. Inspect for missed accents."
            )
    return notes


def media(src, dest, plan, paths):
    """Only copy the study's frame range, panels and explicitly listed inputs."""
    names = {p.relative_to(src) for p in paths.values()} | set(
        map(Path, plan["stills"] + plan["extras"])
    )
    for name in sorted(names):
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Study input must use a local relative path")
        file = local(src, name)
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise ValueError(f"Duplicate candidate media path {name}")
        shutil.copyfile(file, target)


def solve(opts):
    import candidate

    src = Path(opts.folder).resolve(strict=True)
    story.require(src)
    dest = Path(opts.out).absolute() if opts.out else src / "blocked"
    if dest.is_symlink() or dest.exists():
        raise ValueError(f"Preserving {dest}. Choose --out with a new directory.")
    if getattr(opts, "scene", None):
        from scene_plan import solve as direct_scene

        return direct_scene(opts, src, dest, candidate)
    role = opts.role or candidate.DEFAULT
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}", role):
        raise ValueError("--role needs a cast identifier")
    marks = read(opts.marks) if opts.marks else {}
    support = marks.get("support", opts.support)
    if support not in ("auto", "stand", "free"):
        raise ValueError("Use auto, stand or free support")
    original = (src / story.FILE).read_bytes()
    plan = candidate.study(src, opts)
    # An immediate block and a later block must see the same actor. A small
    # difference in margins can redirect the full-frame detector to a bystander.
    if opts.box is None:
        from copy import copy

        opts = copy(opts)
        opts.box = actor_region(plan, opts)
    box_arg(opts.box)
    n = plan["frames"]
    if getattr(opts, "retarget", "solver") == "m11":
        if opts.recording or not plan["clip"]:
            raise ValueError("M11 expects 2D human motion from video")
        from motion_prior import Motion

        plan["motion_reader"] = Motion()
    if type(plan["fps"]) is not int or not 1 <= plan["fps"] <= 120:
        raise ValueError("Study needs integer fps in 1..120")
    plan["tripod"] = opts.tripod or opts.travel
    paths, panels = schedule(src, plan, opts, marks)
    leg_fix = False
    if opts.recording:
        from recorded_motion import measure

        observed, rejected, cuts, pins, manual, ratios = measure(
            plan, opts, marks, candidate.CLASSIC
        )
    else:
        if opts.source_role or opts.from_frame is not None:
            raise ValueError("--source-role and --from-frame require --recording")
        observed, rejected, cuts, pins, manual, ratios = observations(plan, paths, marks, opts)
        from exposure_sheet import detect as detect_holds

        plan["holds"] = detect_holds(plan, paths, observed, marks, cuts, pins, manual, opts.every)
        plan["hold_camera"] = "holds" not in marks
        leg_fix = any(
            k.endswith(("_hip", "_knee", "_ankle"))
            for row in observed.values()
            for k in row.get("corrected", {})
        )
        if leg_fix:
            if support == "stand":
                raise ValueError(
                    "A fixed stance would erase a corrected leg. Choose free support or correct the footprint."
                )
            support = "free"
        plan["foot_analysis"] = support == "auto" and "plants" not in marks and not manual
        plan["fit_travel"] = bool(
            opts.travel
            and support == "auto"
            and not marks
            and opts.every == 1
            and not manual
            and n <= 2000
        )
        if plan["fit_travel"] and plan["clip"] and ratios:
            from continuity import confirm_legs

            confirm_legs(
                observed, cuts, float(np.median(list(ratios.values()))), plan["fps"], plan["holds"]
            )
        if plan["plants"] or plan["flights"] or opts.travel:
            support = "free"
        plan["infer_flight"] = "flights" not in marks and "plants" not in marks and not manual
        if (
            plan["clip"]
            and opts.every == 1
            and support == "auto"
            and plan["infer_flight"]
            and not leg_fix
            and not opts.travel
        ):
            plan["_images"] = paths
    # Fit the original proportions. A portrait plate shown in a wide
    # scene should gain room beside the performer, never a wider reach.
    if candidate.CLASSIC and plan["clip"] and not opts.recording and ratios:
        source_ratio = float(np.median(list(ratios.values())))
        factor = source_ratio / plan["aspect"]
        if abs(factor - 1) > 0.001 and all(abs(r - source_ratio) < 0.001 for r in ratios.values()):
            plan["canvas"] = [min(factor, 1.0), min(1.0 / factor, 1.0)]
            plan["aspect"] = source_ratio
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "take"
        evidence = folder / "observations"
        reviewed = sorted(set(observed) | set(rejected))
        sheets(evidence, paths, observed, rejected, reviewed)
        write(
            evidence / "points.json",
            {
                "role": role,
                "frames": facts(observed),
                "region": list(box_arg(opts.box)),
                "rejected": rejected,
                "cuts": cuts,
                "pins": sorted(pins),
                "panels": panels,
                "holds": plan.get("holds", []),
                "pan_holds": plan.get("pan_holds", []),
                **({"actor_holds": plan["actor_holds"]} if plan.get("actor_holds") else {}),
                "aspect": ratios,
                "canvas": plan.get("canvas", [1.0, 1.0]),
                "recording": plan.get("recording"),
            },
        )
        if opts.marks:
            write(evidence / "marks.json", marks)
        from scene_sources import coverage_map

        write(
            evidence / "coverage.json", {"shots": coverage_map(observed, rejected, cuts, n, role)}
        )
        try:
            notes = coverage(observed, cuts, n, plan["fps"], pins, plan["clip"])
            if cropped := sorted(f for f, d in observed.items() if d.get("margin")):
                notes.append(
                    f"Lower body beyond the picture. Set aside unreliable ankle peaks at {cropped}. Inspect margin in observations/points.json and direct the unseen legs."
                )
            if regained := sorted(f for f, d in observed.items() if d.get("reacquired")):
                notes.append(
                    f"Two closer views recovered a possible foreground actor at {regained} after a jump to a neighbour. Inspect the return at speed."
                )
            if any(d.get("disputed_track") and not d.get("reacquired") for d in observed.values()):
                notes.append(
                    "The first torso path was inconsistent. Re-read the dominant foreground track. Confirm the same actor through crossings and occlusions."
                )
            if fixes := sorted(f for f, d in observed.items() if d.get("corrected")):
                notes.append(
                    f"Applied point corrections on frames {fixes}. Compare the original coordinates under corrected in observations/points.json."
                )
                if leg_fix:
                    notes.append(
                        "Automatic ground prints disabled to keep the leg corrections. Verify the floor and mark the load windows."
                    )
            if any(d.get("filtered") for d in observed.values()):
                notes.append(
                    "A weak wrist peak disagreed with both neighbours and the hand. Inspect filtered pixels in observations/points.json before trusting the contact."
                )
            if plan.get("holds"):
                origin = "Declared" if "holds" in marks else "Detected"
                notes.append(
                    f"{origin} {len(plan['holds'])} held drawings. Check the last still frame and the first frame after each release in observations/points.json."
                )
            if plan.get("actor_holds"):
                notes.append(
                    "A subject can hold a drawing while a separate layer moves. Check actor_holds in observations/points.json, especially hands and the next release."
                )
            if plan.get("estimated_cuts"):
                notes.append(
                    f"Possible same-set reframing cuts {plan['estimated_cuts']}. Compare both sides and override with cuts in the marks file."
                )
            if any(d.get("bank_estimated") for d in observed.values()):
                notes.append(
                    "Estimated a bank from the silhouette and rotated crops. Inspect the horizon. Set lenses in the marks file to fix the shot angle."
                )
            uncertain = [f for f in sorted(observed) if observed[f].get("inferred")]
            if uncertain:
                notes.append(
                    f"Used low-confidence limb guides at {len(uncertain)} frames. Check inferred entries in observations/points.json. These cannot verify visibility or a contact."
                )
            disputed = [f for f in sorted(observed) if observed[f].get("identity_review")]
            if disputed:
                notes.append(
                    f"Preserved sustained limb labels at {disputed}. Check identity_review against the crossing and the next step."
                )
            rechecked = [f for f in sorted(observed) if observed[f].get("rechecked")]
            if rechecked:
                notes.append(
                    f"Two closer crops agreed on a replacement arm path at {rechecked}. Check the previous pixels under rechecked."
                )
            resolved = [f for f in sorted(observed) if observed[f].get("reassigned")]
            if resolved:
                notes.append(
                    f"Reassigned sides on frames {resolved} for trajectory continuity. Confirm the arm or leg crossings on the source sheet."
                )
            if rejected:
                notes.append(
                    f"Skipped {len(rejected)} ambiguous readings. Inspect orange captions in observations."
                )
            if len(observed) == 1:
                notes.append(
                    "One still fixes a pose only. Author the approach and recovery before delivery."
                )
            if not plan["clip"] and "panels" not in marks:
                notes.append(
                    "The stills have no clock. The initial spacing is uniform. Retime from intent."
                )
            if len(set(round(r, 2) for r in ratios.values())) > 1:
                notes.append("Panels have different aspect ratios. Check composition individually.")
            aspect = float(np.median(list(ratios.values())))
            plan["input_aspect"] = aspect
            if opts.recording:
                from recorded_motion import channels

                rows, feet, warnings = channels(observed, candidate.CLASSIC)
            else:
                rows, feet, warnings = motion(
                    observed,
                    n,
                    cuts,
                    aspect,
                    pins | manual,
                    support,
                    candidate.CLASSIC,
                    travel=opts.travel,
                    plan=plan,
                )
            for flight in plan.get("flights", []):
                a, b = flight["from"], flight["to"]
                pins.update([a, a + 1, (a + b) // 2, b - 1, b])
            if reader := plan.get("motion_reader"):
                write(
                    evidence / "motion-guide.json",
                    dict(model="M11", sha256=reader.hash, frames=reader.records),
                )
                if reader.frames:
                    notes.append(
                        f"M11 guided {reader.frames} frames with {reader.inferred} estimated joints. Check depth and actor side against the measured pixels. Estimated support never sets a contact."
                    )
                else:
                    notes.append("No eligible 2D sequence for M11. Kept the measured solver.")
            notes += warnings
            media(src, folder, plan, paths)
            if (src / story.FILE).read_bytes() != original:
                raise ValueError("The agreement changed during analysis. Read it and regenerate.")
            (folder / story.FILE).write_bytes(original)
            story.require(folder)
            candidate.build(
                src, folder, plan, role, observed, rows, feet, cuts, pins, panels, marks, notes
            )
        except ValueError:
            # A failed attempt is still useful to the next correction. Never
            # leave a partial performance that looks ready to build.
            i = 1
            while (
                where := dest.with_name(dest.name + f"-observations-{i}")
            ).exists() or where.is_symlink():
                i += 1
            evidence.rename(where)
            print("Review the failed observations in", where)
            if plan["clip"] and not opts.recording and len(observed) < n:
                from shot_review import recovery

                try:
                    recovery(src, where, cuts, n)
                    print(
                        "For a close-up, cast change or object insert, complete",
                        where / "direction.json",
                        "and block with --scene.",
                    )
                except (OSError, ValueError) as exc:
                    print("Check the study clock before directing the missing shot.", exc)
            raise
        write(
            evidence / "report.json",
            {
                "observed": len(observed),
                "skipped": len(rejected),
                "pose_rows": len(rows),
                "role": role,
                "support": "stand" if feet else "free",
                "plants": plan.get("stage_contacts", plan.get("plants", [])),
                **(
                    {"foot_guides": plan["bridged_feet"]}
                    if plan.get("stage_contacts") is not None and plan.get("bridged_feet")
                    else {}
                ),
                **(
                    {"retried_footprints": plan["foot_retry"]}
                    if plan.get("stage_contacts") is not None and plan.get("foot_retry")
                    else {}
                ),
                **(
                    {"supported_rolls": plan["settled_rolls"]}
                    if plan.get("stage_contacts") is not None and plan.get("settled_rolls")
                    else {}
                ),
                "flights": plan.get("flights", []),
                "source_story": hashlib.sha256(original).hexdigest(),
                "notes": notes,
            },
        )
        from retake import finish

        finish(folder, opts, plan, observed, notes)
        if plan.get("editable") is not None:
            write(evidence / "editable.json", plan["editable"])
        # The replay may add warnings or decline every proposal. Persist
        # that decision in the same evidence that drove this candidate.
        result = read(evidence / "report.json")
        result["notes"] = notes
        if plan["clip"] and not opts.recording and opts.every == 1 and not manual:
            omitted = []
            for a, b in zip(cuts, [*cuts[1:], n + 1]):
                missing = [f for f in range(a, b) if f not in observed]
                if missing and len(missing) > 0.25 * (b - a):
                    omitted.append([a, b - 1, len(missing)])
            if omitted:
                notes.append(
                    f"Sparse measurements in {omitted} (first, last, missing). Recheck the player, narrow the selection or add anchors before trusting the motion."
                )
                result["sparse_shots"] = omitted
        revised = evidence / "reviewed-report.json"
        write(revised, result)
        revised.replace(evidence / "report.json")
        if (src / story.FILE).read_bytes() != original:
            raise ValueError("The agreement changed during playback. Read it and regenerate.")
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Preserving new work in {dest}")
        folder.rename(dest)
    print(
        f"Blocked {role}: {len(observed)} observations, {len(rows)} editable rows, {len(cuts)} shots in {dest}"
    )
    for note in notes:
        print("Review:", note)
    print(
        "Open observations/observations-*.jpg. Check actor sides, contacts and timing against STORY.md."
    )
    if opts.build or getattr(opts, "fast", False) or getattr(opts, "render", False):
        return candidate.play(dest, opts)
    print(f'Next: r6.py {candidate.NEXT} "{dest}"')
    return 0
