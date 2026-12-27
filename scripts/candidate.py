"""Portable adapter. Keep the study clock and build an independently editable motion."""

from observed_plan import compose
from reference_block import read, write
from take import Take, name
from study import reference

DEFAULT = "Lead"
CLASSIC = False
NEXT = "build"


def study(src, opts):
    plan = read(src / "motion.json")
    guide = read(src / "study.json")
    if (
        plan.get("beats")
        or plan.get("events")
        or plan.get("props")
        or plan.get("contacts")
        or list(plan.get("actors", {})) != ["Lead"]
        or set(plan["actors"]["Lead"]) - {"keys"}
        or any(plan["actors"]["Lead"].get("keys", {}).values())
    ):
        raise ValueError(
            "Use the unposed study folder. Keep existing actors, timing and keys intact."
        )
    if guide["fps"] != plan["fps"]:
        raise ValueError("Keep the study clock. Re-ingest the source for a change of fps.")
    count = guide.get("frames") or opts.frames or plan["frames"]
    extras = ["study.json"]
    if guide.get("audio"):
        extras.append(guide["audio"])
    return dict(
        actor_region=guide.get("actor_region", "0,0,1,1"),
        clip="clip" in guide,
        frames=count,
        fps=guide["fps"],
        cuts=guide.get("cuts", []),
        stills=[p["panel"] for p in guide.get("stills", [])],
        extras=extras,
        source=plan,
        aspect=plan["aspect"],
    )


def build(src, folder, plan, role, observed, rows, feet, cuts, pins, panels, marks, notes):
    name(role)
    shots, beats = compose(plan, observed, feet, cuts, pins, panels, marks)
    movie = plan["source"]
    movie["story"] = True
    # Match the measured clock. The automatic exposure selector may drop
    # an original drawing. Stepped cadence remains an explicit creative choice.
    movie["cadence"] = "smooth"
    movie["frames"] = plan["frames"]
    movie["actors"] = {role: dict(keys=rows, feet=feet, pins=sorted(pins))}
    if plan.get("holds"):
        movie["actors"][role]["timing"] = [[a, b, [b - a + 1]] for a, b in plan["holds"]]
    if plan.get("plants"):
        movie["actors"][role]["plants"] = plan["plants"]
    if plan.get("flights"):
        movie["actors"][role]["flights"] = plan["flights"]
    movie["shots"] = [
        {"frame": s["first"], "label": s["label"], "keys": s["cameras"]} for s in shots
    ]
    for shot in movie["shots"]:
        if observed.get(shot["frame"], {}).get("follow") is not None:
            shot["linear"] = True
            movie["actors"][role]["linear"] = ["travel"]
    if set(cuts) != {1, *plan["cuts"]}:
        movie["source"]["cut_note"] = (
            "Suspected same-set cut from the projected movement of the head, torso and shoulders. Inspect observations/points.json."
            if plan.get("estimated_cuts")
            else "Shot starts explicitly corrected in observations/marks.json"
        )
    movie["beats"] = []
    for b in beats:
        f = b["frame"]
        entry = dict(frame=f, read=f"{b['what']}. {b['read']}")
        if f in panels:
            entry["panel"] = panels[f]
        else:
            entry["ref"] = f
            uv = observed[f]["uv"]
            centre = (uv["hip"] + uv["neck"]) / 2
            if all(0 <= x <= 1 for x in centre):
                entry["points"] = {role + ".torso": centre.round(6).tolist()}
                entry["tolerance"] = 0.065
        if "focus" in b:
            from landmarks import CHAINS

            part = b["focus"]
            k = "head" if part == "head" else CHAINS[part][2]
            entry.setdefault("points", {})[role + "." + part] = (
                observed[f]["uv"][k].round(6).tolist()
            )
            entry["tolerance"] = b.get("tolerance", 0.05)
        if "event" in b:
            key = b["event"]
            entry["event"] = key
            movie["events"].setdefault(str(f), []).append(key)
        movie["beats"].append(entry)
    movie["notes"] = (
        movie.get("notes", "").strip()
        + "\n"
        + f"Local source drawings F{min(observed)}–{max(observed)}. "
        "Transfer the acting end of each limb to one rigid block. Review the support, depth and between-poses. "
        "See observations/points.json and the numbered comparisons."
    ).strip()
    if "recording" not in plan:
        from inbetweens import repair

        changed = repair(movie["actors"][role], plan["frames"], plan["fps"], observed)
        if changed:
            notes.append(
                f"Adjusted interpolated block offsets on frames {changed}. Check those arcs."
            )
            rows.update(movie["actors"][role]["keys"])
    if plan.get("actor_clock") and plan.get("holds") and not marks:
        from arc_clearance import ease

        curved = ease(movie["actors"][role], plan["frames"], plan["fps"], observed, cuts)
        if curved:
            notes.append(
                f"Adjusted clearance between drawings on {curved}. Confirm the passing arcs in profile."
            )
            rows.update(movie["actors"][role]["keys"])
        from sleeve_bridge import repair as sleeves

        bridged = sleeves(movie["actors"][role], plan["frames"], plan["fps"], observed, cuts)
        if bridged:
            notes.append(
                f"Reseated a sleeve inside wrist occlusions on {bridged}. Check the hidden action in profile."
            )
            rows.update(movie["actors"][role]["keys"])
    if plan.get("locked_delivery"):
        from video_path import adapt
        import numpy as np

        try:
            adapt(movie, role, observed, plan, notes)
        except (ValueError, np.linalg.LinAlgError) as exc:
            notes.append("Kept the first guide after an uncertain contact fit. " + str(exc)[:140])
        if "stage_contacts" in plan:
            rows.update(movie["actors"][role]["keys"])
    take = Take(movie)
    reference(folder, take)
    write(folder / "motion.json", movie)


def play(dest, opts):
    from pipeline import build as produce, verify
    from types import SimpleNamespace

    fast = opts.fast
    if not (fast or opts.render):
        from native import template
        from pipeline import blender

        try:
            blender()
            template()
        except ValueError as exc:
            print("Using the fast build.", exc)
            fast = True
    result = produce(
        SimpleNamespace(
            file=dest,
            fast=fast,
            edited=None,
            mapping=None,
            render=opts.render,
            out=None,
            stills_only=False,
            width=960,
            samples=8,
            keep_frames=False,
        )
    )
    verify(result, dest)
    print("Inspect the matched comparisons, arcs and interval warnings before delivery.")
    return 0
