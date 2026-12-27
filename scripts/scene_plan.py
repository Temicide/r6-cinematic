"""Direct several performances on one source clock. Pose evidence, intent and review stay separate."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from timing import fields, integer, number
from take import Take, name
from reference_block import read, write, schedule, media
from scene_sources import STATES, label, fraction, observations_by_role, read_tracks
from scene_cues import blocking
from scene_views import cameras, check
import action_rules
import story


def contract(movie, direction):
    """Bind the cast, clock, camera and action to the reviewed source direction.

    Local actor keys and handles can change between successive passes.
    """
    fixed = deepcopy(movie)
    for actor in fixed["actors"].values():
        actor.pop("keys", None)
        actor.pop("tangents", None)
    content = json.dumps([direction, fixed], sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf8")).hexdigest()


def roles(data):
    if not isinstance(data, dict):
        raise ValueError("Describe a scene as a JSON object")
    people = data.get("actors")
    if not isinstance(people, dict) or not people:
        raise ValueError("Name at least one actor in the scene")
    props = data.get("props", {})
    if not isinstance(props, dict):
        raise ValueError("Index props by name")
    names = [name(r).casefold() for r in [*people, *props]]
    if len(set(names)) != len(names):
        raise ValueError("Use distinct names for all actors and props")
    return list(people)


def parse(data, plan, paths, panels):
    board = deepcopy(data)
    fields(
        board,
        "actors props contacts events shots beats panels tracks marks occlusions checks visibility cut_note notes stage pins",
        "scene",
    )
    people = roles(board)
    actors = board["actors"]
    from timing import vector

    for role in actors:
        if not isinstance(actors[role], dict):
            raise ValueError(f"Specify the {role} controls as an object")
        vector(actors[role].get("at", [0, 0, 0, 0]), 4, role + ".at")
        keys = actors[role].get("keys", {})
        if not isinstance(keys, dict) or not all(isinstance(row, dict) for row in keys.values()):
            raise ValueError(f"Give {role} a channel table at each key")
    props = board.setdefault("props", {})
    n = plan["frames"]
    for k in ("tracks", "beats", "marks", "visibility", "checks", "contacts", "shots", "pins"):
        if not isinstance(board.setdefault(k, []), list):
            raise ValueError(f"{k} must be a list")
    shots = board["shots"]
    if not shots:
        raise ValueError("Break the study into shots before blocking")
    starts = []
    for shot in shots:
        fields(shot, "frame label read cast keys aim fit margin linear tangents beat", "shot")
        f = integer(shot.get("frame"), "frame", 1, n)
        if (not starts and f != 1) or (starts and f <= starts[-1]):
            raise ValueError("Start at F1 and list shot starts in order")
        starts.append(f)
        cast = shot.get("cast")
        if not isinstance(cast, dict) or set(cast) != set(people) | set(props):
            raise ValueError(
                f"F{f} name the visibility of every role and prop, including those out of shot"
            )
        for subject, status in cast.items():
            if not isinstance(status, str) or status not in (
                STATES if subject in actors else {"detail", "hidden", "out", "partial", "inset"}
            ):
                raise ValueError(f"Check visibility for {subject} at F{f}")
        if "beat" in shot:
            beat = shot.pop("beat")
            if not isinstance(beat, dict):
                raise ValueError("A shot beat needs its own frame, who and what")
            shot.setdefault("label", beat.get("what"))
            shot.setdefault("read", beat.get("read"))
            beat.setdefault("read", shot.get("read"))
            board["beats"].append(beat)
            shot["_beat"] = integer(beat.get("frame"), "shot beat", f, n)
        label(shot.get("label"), "shot label")
        label(shot.get("read"), "shot read")
        if ("keys" in shot) == ("aim" in shot):
            raise ValueError("Use a camera aim or measured camera keys for each shot")
    for shot, stop in zip(shots, [*starts[1:], n + 1]):
        shot["end"] = stop - 1
        if shot.pop("_beat", shot["frame"]) >= stop:
            raise ValueError(f"Keep the inline beat inside its shot, before F{stop}")
    if plan["clip"] and set(starts) != {1, *plan["cuts"]}:
        label(board.get("cut_note"), "Explain any change to the detected cuts in cut_note")
    board["marks"] = observations_by_role(board, shots, actors, props, n, paths)
    for beat in board["beats"]:
        fields(beat, "frame who what read focus target tolerance ball event", "beat")
        f = integer(beat.get("frame"), "beat frame", 1, n)
        subject = label(beat.get("who"), "beat who")
        if subject not in actors and subject not in props:
            raise ValueError(f"Uncast beat subject {subject}")
        label(beat.get("what"), "beat what")
        label(beat.get("read"), "beat read")
        if "event" in beat:
            label(beat["event"], "beat event")
        if "ball" in beat:
            if "ball" not in props:
                raise ValueError("Measure the named ball only when it is staged")
            fraction(beat["ball"], "ball")
        if "focus" in beat or "target" in beat:
            if subject not in actors or beat.get("focus") not in (
                "left_arm",
                "right_arm",
                "left_leg",
                "right_leg",
                "head",
            ):
                raise ValueError("Focus requires an actor and the visible head, arm or leg")
            fraction(beat.get("target"), "focus")
            if not 0 < number(beat.get("tolerance", 0.06), "tolerance") <= 0.25:
                raise ValueError("Use a focus tolerance in (0,.25]")
        if f in panels:
            beat["panel"] = panels[f]
        if not plan["clip"] and f not in panels:
            raise ValueError(
                "Measure a panel beat on its actual delivery frame. Put original breakdowns in cues."
            )
    board["beats"].sort(key=lambda row: row["frame"])
    for s in shots:
        if not any(s["frame"] <= b["frame"] <= s["end"] for b in board["beats"]):
            raise ValueError(f"Name the action or object that reads in the shot at F{s['frame']}")
    if "notes" in board:
        label(board["notes"], "notes")
    if not isinstance(board.setdefault("events", {}), dict):
        raise ValueError("Index events by frame")
    return board


def direction_notes(board, clip):
    """Surface unresolved measurement and sparse-key assumptions before filming."""
    from timing import keyframe

    notes = []
    if clip:
        measured = set()
        for row in board["marks"]:
            if (
                "head_box" in row
                or "body_box" in row
                or (row["who"] in board["props"] and "box" in row)
                or {"hip", "neck"} <= set(row.get("seen", {}))
            ):
                measured.add(row["frame"])
        for shot in board["shots"]:
            start, end = shot["frame"], shot["end"]
            if not any(start <= f <= end for f in measured):
                notes.append(
                    f"F{start}–{end} lacks a lens measurement. A tracking box can cover just a shirt. "
                    "Measure a visible head_box, body_box, prop box or neck and hip on one drawing."
                )
    # With no earlier control, a late value can define the whole lead-in.
    # Preserve the authored curve and tell the animator where it begins.
    last = board["shots"][-1]["end"]
    for role, actor in board["actors"].items():
        first = {}
        for tick, row in actor.get("keys", {}).items():
            f = keyframe(tick, last, role)
            for k in row:
                first[k] = min(first.get(k, f), f)
        earlier = next(
            (s["frame"] for s in board["shots"] if s["cast"][role] not in ("hidden", "out")), last
        )
        late = sorted(
            (v, k)
            for k, v in first.items()
            if v > earlier and k in {"face", "lean", "tilt", "twist", "move", "look"}
        )
        if late:
            detail = ", ".join(f"{k} F{v}" for v, k in late)
            notes.append(
                f"{role} first uses these explicit keys after entering the picture ({detail}). "
                "An earlier cue can inherit a later value. Check the opening and key the intended starting pose."
            )
    return notes


def prepare_movie(plan, board, streams, notes, classic):
    movie = dict(
        name="DirectedTake",
        fps=plan["fps"],
        frames=plan["frames"],
        aspect=plan["aspect"],
        mode="scene",
        cadence="smooth",
        loop=False,
        actors={},
        beats=[],
        story=True,
    )
    if not classic:
        for k in ("name", "mode", "source"):
            movie[k] = deepcopy(plan["source"][k])
        if board.get("cut_note"):
            movie["source"]["cut_note"] = board["cut_note"]
    for k in ("props", "contacts", "checks", "events", "stage", "pins"):
        if k in board:
            movie[k] = deepcopy(board[k])
    used = {}
    for role, params in board["actors"].items():
        windows = [row for row in board["tracks"] if row["who"] == role]
        staged, views = blocking(role, params, plan["frames"], streams.get(role, ()), windows)
        for row in windows:
            lo = row.get("from", 1)
            hi = row.get("to", lo)
            if row.get("required") and not any(
                lo <= f <= hi and set(keys) & set(row["channels"]) for f, keys in views.items()
            ):
                raise ValueError(
                    f"All requested measurements were overridden for {role} F{lo}–{hi}"
                )
        movie["actors"][role] = staged
        used[role] = views
        if not views:
            notes.append(f"{role} uses original acting and blocking. No measured channels applied.")
    for beat in board["beats"]:
        f = beat["frame"]
        row = dict(frame=f, read=f"{beat['who']} {beat['what']}. {beat['read']}")
        if not classic:
            if "panel" in beat:
                row["panel"] = beat["panel"]
            else:
                row["ref"] = f
        if "focus" in beat:
            row["points"] = {beat["who"] + "." + beat["focus"]: beat["target"]}
            row["tolerance"] = beat.get("tolerance", 0.06)
        if "ball" in beat:
            row.setdefault("points", {})["ball"] = beat["ball"]
        if "event" in beat:
            event = beat["event"]
            queue = movie["events"].setdefault(str(f), [])
            if not isinstance(queue, list):
                raise ValueError("Use lists of named events per drawing")
            if event not in queue:
                queue.append(event)
            row["event"] = event
        movie["beats"].append(row)
    movie["notes"] = "\n".join(
        [board.get("notes", ""), *(f"F{b['frame']} {b['read']}" for b in movie["beats"])]
    ).strip()
    # A cut does not excuse a detached joint or two intersecting performers.
    cast = list(movie["actors"])
    for i, role in enumerate(cast):
        rule = {
            "kind": "assembly",
            "role": role,
            "against": cast[i + 1 :],
            "floor": movie["actors"][role].get("at", [0, 0, 0, 0])[2],
            "from": 1,
            "to": plan["frames"],
        }
        if rule not in movie["checks"]:
            movie["checks"].append(rule)
    # Preserve the source ledger separately. Do not equate an unobserved span
    # with either an entrance or a verified absence.
    movie["visibility"] = deepcopy(board["visibility"])
    for shot in board["shots"]:
        for subject, state in shot["cast"].items():
            if state == "partial":
                continue
            ref = subject
            if subject in movie["actors"]:
                if state == "face":
                    ref += ".head"
                if state == "upper":
                    ref += ".upper"
            expected = {"hidden": "occluded", "out": "out", "face": "face"}.get(state, "visible")
            threshold = 0.18 if state in ("detail", "inset", "upper") else 0.4
            rule = {
                "from": shot["frame"],
                "to": shot["end"],
                "target": ref,
                "state": expected,
                "minimum": threshold,
            }
            movie["visibility"].append(rule)
    rest = Take(movie)
    movie["shots"] = cameras(rest, board["shots"], board.get("marks", []), notes)
    take = Take(movie)
    return movie, take, used


def inspect(t, board):
    visibility = check(t, t.data.get("visibility", []))
    rules, _ = action_rules.split(t.data.get("checks", []))
    try:
        physical = action_rules.planned(t) if rules else []
    except KeyError as exc:
        raise ValueError(f"Unknown actor, body part or round prop in checks {exc}") from exc
    issues = [issue[2] for issue in action_rules.failures(physical)]
    for item in visibility:
        if item["failed"]:
            issues.append(f"{item['target']} expected {item['state']} at {item['failed']}")
    return {
        "visibility": visibility,
        "world": physical,
        "issues": issues,
        "lens_expansion": t.fitted,
        "status": "needs changes" if issues else "inspect playback",
        "basis": "Planned transforms only. Read the actual Blender motion and verify the export.",
    }


def solve(opts, src, dest, adapter):
    if (
        opts.marks
        or opts.recording
        or opts.role
        or opts.source_role
        or opts.from_frame is not None
        or opts.track
        or opts.assist
        or opts.every != 1
        or opts.view != "auto"
        or opts.travel
        or opts.tripod
        or opts.support != "auto"
        or opts.detector != "auto"
        or opts.retarget != "solver"
        or opts.refinement not in ("auto", "off")
    ):
        raise ValueError(
            "Put roles, views, motion, tracks and marks in --scene. Review a directed scene on its own timeline."
        )
    original = (src / story.FILE).read_bytes()
    plan = adapter.study(src, opts)
    integer(plan["fps"], "fps", 1, 120)
    data = read(opts.scene)
    roles(data)
    paths, panels = schedule(src, plan, opts, data)
    board = parse(data, plan, paths, panels)
    if opts.human_model and not any(r.get("via") == "human" for r in board["tracks"]):
        raise ValueError("Specify a human trace to use --human-model")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "take"
        evidence = folder / "observations"
        evidence.mkdir(parents=True)
        write(evidence / "scene.json", data)
        warnings = direction_notes(board, plan["clip"])
        notes = list(warnings)
        for line in warnings:
            print("Before filming", line, flush=True)
        streams = read_tracks(board, paths, plan, opts, evidence, notes)
        movie, t, used = prepare_movie(plan, board, streams, notes, adapter.CLASSIC)
        from trace_arm import adapt

        if opts.refinement == "auto":
            movie, t = seat_generated_arms(movie, t, board, notes)
        attempts = []
        if opts.refinement == "auto" and board["tracks"]:
            movie, t, attempts = adapt(
                movie, t, board, used, read(evidence / "points.json")["traces"]
            )
        report = inspect(t, board)
        if attempts:
            report["arm_comparisons"] = attempts
            for probe in attempts:
                if probe["kept"]:
                    notes.append(
                        f"Check the relaxed arm against the camera for {probe['who']}.{probe['part']} F{probe['first']}–{probe['last']}. See the arm comparison in the report."
                    )
        notes.extend(report["issues"])
        media(src, folder, plan, paths)
        (folder / story.FILE).write_bytes(original)
        story.require(folder)
        if adapter.CLASSIC:
            from scene_cast import generate

            generate(folder, plan, movie, board, board["marks"], notes)
        else:
            from study import reference

            reference(folder, t)
            write(folder / "motion.json", movie)
        report.update(
            {
                "source_story": hashlib.sha256(original).hexdigest(),
                "contract": contract(movie, data),
                "shots": board["shots"],
                "frames": plan["frames"],
                "fps": plan["fps"],
                "traced_channels": used,
                "keys": {k: len(v["keys"]) for k, v in movie["actors"].items()},
                "notes": notes,
            }
        )
        write(evidence / "report.json", report)
        if (src / story.FILE).read_bytes() != original or read(opts.scene) != data:
            raise ValueError(
                "The story or scene directions changed during preparation. Review them again."
            )
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Preserving new work in {dest}")
        folder.rename(dest)
    print(
        f"Directed {len(t.spec)} actors and {len(t.props)} props in {len(t.shots)} shots over {t.n} drawings. Review {dest}"
    )
    for text in notes:
        if text not in warnings:
            print("Review", text)
    print(
        "Keep the source, intended action and actual playback side by side. Review observations/report.json."
    )
    if opts.build or getattr(opts, "fast", False) or getattr(opts, "render", False):
        if opts.refinement != "auto" or getattr(opts, "fast", False):
            return adapter.play(dest, opts)
        from scene_review import initial

        # A failed physical check is a reason to inspect the pictures.
        # A diagnostic pass can never turn the original failure into success.
        try:
            code = adapter.play(dest, opts)
        except (RuntimeError, ValueError, SystemExit):
            try:
                initial(dest, adapter.CLASSIC)
            except (RuntimeError, OSError, ValueError) as exc:
                print("Scene review unavailable.", exc)
            raise
        initial(dest, adapter.CLASSIC)
        return code
    return 0


def seat_generated_arms(movie, take, board, notes):
    """Correct a thin shoulder silhouette on a free transition of an unmeasured cue."""
    import numpy as np
    from scene_views import shoulder_overlap
    from space import ARMS, SIZES, gap

    # A prop or a trace may depend on the exact hand path. Keep those for visual review.
    if (
        board.get("contacts")
        or board.get("tracks")
        or any(
            p.get("owner") or p.get("attach") or p.get("mount") or p.get("holds")
            for p in board.get("props", {}).values()
        )
    ):
        return movie, take
    protected = set(board.get("pins", [])) | {b["frame"] for b in board["beats"]}
    protected.update(s["frame"] for s in board["shots"])
    padding = max(2, round(0.15 * take.fps))
    candidate, proposals = deepcopy(movie), []
    for role, spec in board["actors"].items():
        marked = protected | {m["frame"] for m in board.get("marks", []) if m["who"] == role}
        for part in ARMS:
            side = part.split("_")[0]
            shift = part + "_shift"
            controls = {part, shift, side + "_elbow", side + "_clearance"}
            if any(controls.intersection(row) for row in spec.get("keys", {}).values()):
                continue
            if any(controls.intersection(spec.get(k, {})) for k in ("tangents", "lag", "linear")):
                continue
            if any(r.get("role") == role and r.get("part") == part for r in board["checks"]):
                continue
            if any(shift in row for row in movie["actors"][role]["keys"].values()):
                continue
            if any(controls.intersection(q.get("target", {})) for q in spec.get("cues", [])):
                continue
            for cue in spec.get("cues", []):
                if cue.get("action") not in (
                    "duck",
                    "dodge",
                    "brace",
                    "recoil",
                    "land",
                    "load",
                    "lift",
                    "signal",
                ):
                    continue
                if part not in cue.get("channels", ARMS):
                    continue
                hit = cue["beat"]
                hold = cue.get("hold", hit)
                for a, b in ((cue["from"], hit), (hold, cue["to"])):
                    # Keep first, last, beats, holds, measurements and cuts exactly still.
                    if b - a < 4:
                        continue
                    thin = {}
                    for f in range(a + 1, b):
                        v = shoulder_overlap(take, role, part, f - 1)
                        if v is not None and v < 0.12:
                            thin[f] = v
                    if not thin:
                        continue
                    first, last = min(thin), max(thin)
                    if last - first + 1 != len(thin) or min(thin.values()) < 0.045:
                        continue
                    low, high = max(a, first - padding), min(b, last + padding)
                    if first - low < 2 or high - last < 2 or any(low < f < high for f in marked):
                        continue
                    amount = round(min(0.11, (0.15 - min(thin.values())) * 1.2), 5)
                    direction = 1 if side == "left" else -1
                    keys = candidate["actors"][role]["keys"]
                    for frame, x in ((low, 0), (first, amount), (last, amount), (high, 0)):
                        keys.setdefault(str(frame), {})[shift] = [direction * x, 0, 0]
                    proposals.append((role, part, low, high, thin, amount))
    if not proposals:
        return movie, take
    trial = Take(candidate)
    # The shot and all unrelated curves must stay put. The full world and visibility
    # checks still run on this draft before it can reach playback review.
    if any(
        not np.array_equal(a[0], b[0]) or a[1] != b[1] for a, b in zip(take.camera, trial.camera)
    ):
        return movie, take
    for role, part, low, high, thin, amount in proposals:
        for f in range(low, high + 1):
            before, after = take.poses[role][f - 1], trial.poses[role][f - 1]
            new = after[part]
            if not np.array_equal(before[part][:3, :3], new[:3, :3]):
                return movie, take
            if f in (low, high) and not np.array_equal(before[part], new):
                return movie, take
            overlap = shoulder_overlap(trial, role, part, f - 1)
            if f in thin and (overlap is None or overlap < 0.125):
                return movie, take
            if gap(new, SIZES[part], after["torso"], SIZES["torso"]) < -0.36:
                return movie, take
    for obj, track in take.objects.items():
        if not np.array_equal(track, trial.objects[obj]):
            return movie, take
    if inspect(trial, board)["issues"]:
        return movie, take
    for role, part, low, high, thin, amount in proposals:
        notes.append(
            f"Check {role}.{part} F{low + 1}–{high - 1} in the shot and side view. Moved the block inward {amount:g} studs at F{min(thin)}–{max(thin)} for a narrow shoulder join."
        )
    return candidate, trial
