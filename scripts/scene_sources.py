"""Read only the visible reference evidence for the named actor and interval."""

from collections import defaultdict
from copy import copy
import numpy as np

from body import CHANNELS
from scene_views import ranges
from landmarks import CHAINS, JOINTS, VIEW, inside, centre
from timing import fields, integer, number, span, vector
from reference_block import box_arg, facts, observations, write

VISIBLE = {"body", "upper", "face", "detail", "inset"}
STATES = VISIBLE | {"out", "hidden", "partial"}


def label(text, where):
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise ValueError(f"{where} requires a brief description")
    return text.strip()


def region(value, where):
    rectangle = vector(value, 4, where)
    return box_arg(",".join(map(str, rectangle)))


def fraction(value, where):
    p = vector(value, 2, where)
    if min(p) < 0 or max(p) > 1:
        raise ValueError(f"Measure {where} inside the image. Keep inferred coordinates separate.")
    return list(map(float, p))


def coverage_map(observed, rejected, cuts, count, role):
    summary = []
    for a, b in zip(cuts, [*cuts[1:], count + 1]):
        got = [f for f in range(a, b) if f in observed]
        dropped = [f for f in range(a, b) if f in rejected]
        summary.append(
            dict(
                first=a,
                last=b - 1,
                role=role,
                observed=ranges(got),
                unresolved=ranges(dropped),
                visibility="unclassified" if not got else "inspect",
                review="Read the interval in order. Decide who is visible, any inset or object, and the desired action. Use --scene for missing or partial bodies."
                if not got
                else "Check actor identity and inferred landmarks.",
            )
        )
    return summary


def parse_marks(data, shots, actors, props, n, paths):
    if not isinstance(data, list):
        raise ValueError("marks is a list of role-specific observations")
    known = set()
    for row in data:
        fields(row, "frame who box head_box body_box seen hidden inferred read", "scene mark")
        f = integer(row.get("frame"), "frame", 1, n)
        if f not in paths:
            raise ValueError(f"F{f} needs a real source frame or a timed panel")
        who = label(row.get("who"), "who")
        if who not in actors and who not in props:
            raise ValueError(f"Unknown subject {who}")
        if (f, who) in known:
            raise ValueError(f"Combine the F{f} {who} observations")
        known.add((f, who))
        kind = next(s["cast"][who] for s in shots if s["frame"] <= f <= s["end"])
        seen = row.get("seen", {})
        est = row.get("inferred", {})
        hide = row.get("hidden", [])
        allowed = (
            JOINTS | {"left_eye", "right_eye", "chin", "mouth"} if who in actors else {"centre"}
        )
        fields(seen, allowed, "seen")
        fields(est, allowed, "inferred")
        if (
            not isinstance(hide, list)
            or not all(isinstance(x, str) for x in hide)
            or set(hide) - allowed
            or len(hide) != len(set(hide))
        ):
            raise ValueError("Use distinct anatomical names for hidden points")
        if set(seen) & (set(hide) | set(est)):
            raise ValueError("A landmark cannot be visible and hidden or inferred at once")
        if kind in ("out", "hidden") and (
            seen or "box" in row or "head_box" in row or "body_box" in row
        ):
            raise ValueError(f"{who} is {kind} at F{f}. Update the shot before using visible marks")
        if "head_box" in row and who not in actors:
            raise ValueError("A prop has no head box")
        if "body_box" in row and (who not in actors or kind != "body"):
            raise ValueError("Use body_box only for the full silhouette of an actor marked body")
        for key in ("box", "head_box", "body_box"):
            if key in row:
                region(row[key], key)
        if not any((seen, hide, est, "box" in row, "head_box" in row, "body_box" in row)):
            raise ValueError("Supply visible points, a measured box, or mark a missing landmark")
        for key, coord in seen.items():
            if not isinstance(coord, list) or len(coord) not in (2, 3):
                raise ValueError(f"Measure {key} as [u,v] with optional depth")
            fraction(coord[:2], key)
            if len(coord) == 3:
                number(coord[2], key)
        for key, coord in est.items():
            if not isinstance(coord, list) or len(coord) not in (2, 3):
                raise ValueError(f"Give two or three coordinates for estimated {key}")
            vector(coord, len(coord), key)
        if "read" in row:
            label(row["read"], "mark read")
    return data


def observations_by_role(data, shots, actors, props, n, paths):
    """Merge reviewed hidden intervals with sparse marks. Never relabel a visible point."""
    from copy import deepcopy

    rows = deepcopy(parse_marks(data.get("marks", []), shots, actors, props, n, paths))
    intervals = data.get("occlusions", [])
    if not isinstance(intervals, list):
        raise ValueError("occlusions must be a list of hidden intervals")
    if not intervals:
        return rows
    by_frame = {(m["who"], m["frame"]): m for m in rows}
    for entry in intervals:
        fields(entry, "who from to hidden read", "occlusion")
        who = label(entry.get("who"), "occlusion who")
        if who not in actors and who not in props:
            raise ValueError(f"Unknown subject {who}")
        if "from" not in entry or "to" not in entry:
            raise ValueError("Give an inclusive occlusion range")
        a, b = span(entry, n, "occlusion")
        if not any(s["frame"] <= a <= b <= s["end"] for s in shots):
            raise ValueError("Split a hidden interval at the cut and check the new angle")
        if "read" in entry:
            label(entry["read"], "occlusion read")
        hidden = entry.get("hidden")
        if (
            not isinstance(hidden, list)
            or not hidden
            or not all(isinstance(k, str) for k in hidden)
            or len(hidden) != len(set(hidden))
        ):
            raise ValueError("Name the distinct hidden points for this interval")
        for f in range(a, b + 1):
            if f not in paths:
                raise ValueError(f"F{f} has no corresponding source drawing")
            row = by_frame.setdefault((who, f), dict(frame=f, who=who))
            if set(row.get("seen", {})) & set(hidden):
                raise ValueError(f"Conflicting visibility for {who} at F{f}")
            row["hidden"] = sorted(set(row.get("hidden", [])) | set(hidden))
    return parse_marks(
        sorted(by_frame.values(), key=lambda d: (d["frame"], d["who"])),
        shots,
        actors,
        props,
        n,
        paths,
    )


def mask_observation(d, hidden):
    """Keep unsupported detector guesses out of both the trace and its temporal fit."""
    if "head" in hidden:
        hidden = hidden | {"crown", "nose", "left_eye", "right_eye"}
    for table in ("uv", "xyz", "inferred", "confidence"):
        if isinstance(d.get(table), dict):
            for key in hidden:
                d[table].pop(key, None)


def moving_boxes(track, board, marks, paths, plan, a, b):
    """Use the same local tracks in the source review and human tracing."""
    from source_follow import follow, overlap, reconcile

    # A competing performer's nearest anchors may bracket the trace.
    # Include them for identity, then restrict the measurements to the requested interval.
    shot = next(
        (s for s in board.get("shots", []) if s["frame"] <= a <= s["end"]), {"frame": a, "end": b}
    )
    if b > shot["end"]:
        raise ValueError("A moving trace cannot cross a cut")
    bounds = [
        m["frame"]
        for m in marks
        if m["who"] in board["actors"] and "box" in m and shot["frame"] <= m["frame"] <= shot["end"]
    ]
    first = min([a, *bounds])
    last = max([b, *bounds])
    selected = {f: paths[f] for f in range(first, last + 1) if f in paths}
    if not plan["clip"] or len(selected) != last - first + 1:
        raise ValueError("Follow moving subjects only on consecutive source frames")
    people = {}
    gaps = {}
    conflicts = {}
    who = track["who"]
    for name in board["actors"]:
        obs = {m["frame"]: m for m in marks if m["who"] == name and first <= m["frame"] <= last}
        hidden = {
            f
            for f, m in obs.items()
            if {"hip", "neck"} & (set(m.get("hidden", [])) | set(m.get("inferred", {})))
        }
        known = {f: m["box"] for f, m in obs.items() if "box" in m and f not in hidden}
        if not known:
            continue
        conflicts[name] = {}
        people[name], gaps[name] = follow(
            selected, known, plan["fps"], hidden, conflicts=conflicts[name]
        )
    reconcile(people, gaps, conflicts)
    if who not in people:
        raise ValueError(f"Give {who} at least one visible actor box inside this shot")
    crop = {f: v for f, v in people[who].items() if a <= f <= b}
    missing = {f: v for f, v in gaps[who].items() if a <= f <= b}
    for f, v in list(crop.items()):
        for name, other in people.items():
            if name != who and f in other and overlap(v["box"], other[f]["box"]) > 0.46:
                if (
                    v["basis"] == "anchor"
                    and other[f]["basis"] == "anchor"
                    and overlap(v["box"], other[f]["box"]) > 0.96
                ):
                    raise ValueError("Two roles have the same measured crop")
                del crop[f]
                missing[f] = f"crowded crop with {name}"
                break
    return crop, missing


def actor_window(track, board, marks, paths, plan, opts):
    """A crop has no authority over off-screen actions, ownership, camera or root travel."""
    fields(track, "who from to via view box channels required seat follow arm_fit", "trace")
    who = label(track.get("who"), "trace who")
    a, b = span(track, plan["frames"], "trace")
    if who not in board["actors"]:
        raise ValueError(f"Use an actor for the trace, got {who}")
    if type(track.get("required", False)) is not bool:
        raise ValueError("required must be true or false")
    cut = next(s for s in board["shots"] if s["frame"] <= a <= s["end"])
    if b > cut["end"] or cut["cast"][who] not in ("body", "upper", "partial", "inset"):
        raise ValueError(f"Trace {who} only inside one visible body interval")
    via = track.get("via", "marks")
    channels = track.get("channels")
    if (
        not isinstance(channels, list)
        or not channels
        or not all(isinstance(c, str) for c in channels)
        or len(channels) != len(set(channels))
        or set(channels) - (set(CHANNELS) - {"travel", "face", "move"})
    ):
        raise ValueError(
            "Specify the exact trace channels. Keep placement and heading with the director."
        )
    if type(track.get("seat", True)) is not bool:
        raise ValueError("seat must be a boolean")
    # A rigid arm needs its positional correction as well as its direction.
    # Never override a keyed translation or imply the offset was observed.
    owned = board["actors"][who]
    protected = {k for row in owned.get("keys", {}).values() for k in row}
    derived = []
    if track.get("seat", True):
        for p in ("right_arm", "left_arm"):
            key = p + "_shift"
            if p in channels and key not in channels and key not in protected:
                derived.append(key)
    if derived:
        track["channels"] = channels = [*channels, *derived]
    if via not in ("marks", "human"):
        raise ValueError("Use marks or human for the trace")
    style = track.get("arm_fit", "auto")
    if (
        style not in ("auto", "solver")
        or "arm_fit" in track
        and (via != "human" or not set(channels) & {"right_arm", "left_arm"})
    ):
        raise ValueError("Use arm_fit auto or solver on a human arm trace")
    moving = track.get("follow", False)
    if type(moving) is not bool or moving and ("box" in track or via != "human"):
        raise ValueError(
            "Use follow on a human trace with measured actor boxes in marks instead of a static crop"
        )
    rect = region(track.get("box", [0, 0, 1, 1]), "box")
    if (
        via == "human"
        and not moving
        and "box" not in track
        and sum(cut["cast"][p] not in ("out", "hidden") for p in board["actors"]) > 1
    ):
        raise ValueError("Supply an actor-specific trace box in a crowded shot")
    view = track.get("view", "auto")
    if view not in (*VIEW, "auto"):
        raise ValueError("Specify the camera side for the trace")
    focus = {f - a + 1: p for f, p in paths.items() if a <= f <= b}
    local = dict(
        frames=b - a + 1,
        clip=plan["clip"],
        fps=plan["fps"],
        aspect=plan["aspect"],
        cuts=[1],
        infer_flight=False,
        tripod=False,
        foot_analysis=False,
    )
    ref = {"cuts": [1], "view": view, "frames": {}}
    marked = {row["frame"]: row for row in marks if row["who"] == who and a <= row["frame"] <= b}
    skipped = {}
    if via == "marks":
        for f, row in marked.items():
            shown = {k: v for k, v in row.get("seen", {}).items() if k in JOINTS}
            visible = centre({k: np.asarray(v[:2]) for k, v in shown.items()})
            if not {"hip", "neck"} <= visible.keys():
                skipped[f] = "partial body"
            else:
                if not all(inside(visible[k], rect) for k in ("hip", "neck")):
                    raise ValueError(f"Check {who}'s torso and crop at F{f}")
                # Depth is optional and never inferred from an off-screen point.
                ref["frames"][str(f - a + 1)] = shown
    local_opts = copy(opts)
    local_opts.detector = "human" if via == "human" else "auto"
    local_opts.view = view
    local_opts.assist = local_opts.track = local_opts.travel = local_opts.tripod = False
    local_opts.every = 1
    local_opts.support = "free"
    local_opts.box = ",".join(map(str, rect))
    local_opts.human_model = opts.human_model if via == "human" else None
    result = {
        "who": who,
        "from": a,
        "to": b,
        "via": via,
        "frames": {},
        "rejected": skipped,
        "channels": channels,
        "solver_offsets": derived,
        "declared_hidden": {str(f): m["hidden"] for f, m in marked.items() if m.get("hidden")},
        "arm_fit": style,
        "notes": [],
    }
    if moving:
        regions, lost = moving_boxes(track, board, marks, paths, plan, a, b)
        result["follow"] = {str(k): v for k, v in regions.items()}
        skipped.update(lost)
        local["focus_boxes"] = {f - a + 1: v["box"] for f, v in regions.items()}
        focus = {f: p for f, p in focus.items() if f in local["focus_boxes"]}
    if not focus or (via == "marks" and not ref["frames"]):
        result["notes"].append("No visible torso available. Retain the directed action.")
        return {}, result
    rows, failed, cuts, pins, manual, ratios = observations(local, focus, ref, local_opts)
    skipped.update({f + a - 1: reason for f, reason in failed.items()})
    for f, d in list(rows.items()):
        world = f + a - 1
        mark = marked.get(world, {})
        if via == "human":
            bbox = local.get("focus_boxes", {}).get(f, mark.get("box", rect))
            uv = d["uv"]
            conflict = (
                d.get("identity_review")
                or d.get("disputed_track")
                or not all(
                    k in uv and inside(uv[k], rect) and inside(uv[k], bbox) for k in ("hip", "neck")
                )
            )
            for k, value in mark.get("seen", {}).items():
                if k in uv and k in ("neck", "hip", "head"):
                    conflict = (
                        conflict or np.linalg.norm((uv[k] - value[:2]) * [ratios[f], 1]) > 0.105
                    )
            if conflict:
                rows.pop(f)
                skipped[world] = "uncertain identity or outside the selected crop"
                continue
        hidden = set(mark.get("hidden", [])) | set(mark.get("inferred", {}))
        if moving:
            hidden.update(k for k, point in d["uv"].items() if not inside(point, bbox))
        if hidden & {"neck", "hip"}:
            rows.pop(f)
            skipped[world] = "torso hidden by the story breakdown"
            continue
        if hidden:
            mask_observation(d, hidden)
            result.setdefault("excluded", {})[str(world)] = sorted(hidden)
    result["frames"] = {str(int(k) + a - 1): v for k, v in facts(rows).items()}
    if not rows or (len(rows) < 2 and b - a > 1):
        result["notes"].append("Too few trustworthy marks. Retain the directed action.")
        return {}, result
    from retarget import motion

    aspect = float(np.median(list(ratios.values())))
    local["input_aspect"] = aspect
    try:
        out, _, notes = motion(
            rows,
            local["frames"],
            cuts,
            aspect,
            (pins | manual) & rows.keys(),
            "free",
            False,
            plan=local,
        )
    except ValueError as exc:
        if not str(exc).startswith("No acting limb"):
            raise
        result["notes"].append("Torso marks alone do not establish a limb path.")
        return {}, result
    result["notes"].extend(notes)
    values = {}
    for key, v in out.items():
        f = int(key)
        world = f + a - 1
        if f not in rows:
            continue
        mark = marked.get(world, {})
        uncertain = (
            set(mark.get("hidden", []))
            | set(mark.get("inferred", {}))
            | set(rows[f].get("inferred", {}))
        )
        allowed = set(channels)
        for part, (base, bend, tip) in CHAINS.items():
            if {base, tip} & uncertain or not {base, tip} <= rows[f]["uv"].keys():
                allowed -= {part, bend, part + "_shift", part.split("_")[0] + "_clearance"}
            if bend in uncertain:
                allowed.discard(bend)
        if not any(p in rows[f]["uv"] and p not in uncertain for p in ("head", "nose", "crown")):
            allowed.discard("look")
        sampled = {k: d for k, d in v.items() if k in allowed}
        if sampled:
            values[world] = sampled
    return values, result


def read_tracks(board, paths, plan, opts, evidence, notes):
    """Keep actor streams isolated and preserve gaps in the evidence."""
    channels = defaultdict(lambda: defaultdict(dict))
    traces = []
    claimed = defaultdict(list)
    for track in board.get("tracks", []):
        rows, report = actor_window(track, board, board["marks"], paths, plan, opts)
        who = report["who"]
        a, b = report["from"], report["to"]
        for key in report["channels"]:
            if any(x <= b and a <= y for x, y in claimed[who, key]):
                raise ValueError(f"Two tracks control {who}.{key} at once")
            claimed[who, key].append((a, b))
        if not rows:
            if track.get("required"):
                raise ValueError(f"No usable trace for {who} F{a}–{b}")
            notes.append(f"No usable {who} trace at F{a}–{b}. Check the authored fallback.")
        for f, row in rows.items():
            channels[who][f].update(row)
        report["used_candidates"] = ranges(rows)
        traces.append(report)
    # Neither omitted limbs nor numerical estimates are promoted to visible landmarks.
    write(evidence / "points.json", {"marks": board["marks"], "traces": traces})
    return {who: sorted(table.items()) for who, table in channels.items()}
