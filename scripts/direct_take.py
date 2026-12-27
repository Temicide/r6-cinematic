"""Let an animator inspect measured playback, supply decisions and compare separate editable takes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import shutil
import subprocess
import time


from direct_checks import compare, grade
from direct_keys import apply, validate
from direct_review import review
from motion_evidence import measure
from reference_block import read, write, local, box_arg
from retake import Project, sha
import story


def load(folder, classic):
    folder = Path(folder).resolve(strict=True)
    story.require(folder)
    desc = None
    if classic:
        import candidate

        file = folder / "observations/editable.json"
        if not file.is_file():
            raise ValueError("Use a freshly blocked Classic scene with its numeric controls")
        desc = candidate.controls(read(local(folder, "observations/editable.json")))
        local(folder, "cast.blend")
    project = Project(folder, desc)
    project.refs.mass = (0.48, 0.08, 0.055, 0.055, 0.165, 0.165) if classic else (2, 1, 1, 1, 1, 1)
    if not classic:
        from played_arc import Evidence

        r = project.refs
        # The blocker's soft torso targets are distinct from planted
        # limbs, user pins, authored events, cuts and airborne anchors.
        hard = Evidence(
            read(local(folder, "observations/points.json")),
            read(local(folder, "observations/report.json")),
            r.n,
            r.aspect,
            r.fps,
            {int(f) for f in project.plan.get("events", {})},
        )
        other = set()
        torso = set()
        for beat in project.plan.get("beats", []):
            points = beat.get("points", {})
            kind = torso if set(points) == {project.role + ".torso"} else other
            kind.add(int(beat["frame"]))
        r.torso_only = torso - other - hard.guard
    return project


def inputs(p):
    """Include story, source, measurements and even missing frames in the identity."""
    items = ["STORY.md", p.file, "observations/points.json", "observations/report.json"]
    if p.classic:
        items += ["cast.blend", "plan.json", "review.json", "observations/editable.json"]
    opt = [
        "observations/skeleton.npz",
        "observations/marks.json",
        "study.json",
        "layout.json",
        "brief.md",
    ]
    opt.extend(f"ref/{i:04d}.jpg" for i in range(1, p.refs.n + 1))
    items.extend(s for s in opt if (p.folder / s).is_file())
    return {s: local(p.folder, s) for s in items}


def token(p):
    manifest = {k: sha(file) for k, file in inputs(p).items()}
    if manifest[p.file] != p.source:
        raise ValueError("Source changed while preparing the review")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def retain(out, p, best, plan):
    """Restore only editable source and the inputs needed for another pass. No previous approval."""
    for name, file in inputs(p).items():
        if name in (p.file, "observations/editable.json", "review.json"):
            continue
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, path)
    if p.classic:
        write(out / "observations/editable.json", plan)
        data = read(local(p.folder, "review.json"))
        for key in ("build", "passed", "render", "released"):
            data.pop(key, None)
        write(out / "review.json", data)
        write(out / "seen.json", dict(shots={}, ask={}))
    shutil.copyfile(best.folder / p.file, out / p.file)
    shutil.copyfile(best.blend, out / "best.blend")
    shutil.copyfile(best.folder / "played.npz", out / "played.npz")


def direct(opts, classic=False):
    start = time.monotonic()
    folder = Path(opts.folder).resolve(strict=True)
    dest = Path(opts.out).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(folder):
        raise ValueError("Choose a new review folder outside the source")
    if getattr(opts, "beats", None) and not getattr(opts, "watch", False):
        raise ValueError("Use --beats with --watch")
    if (folder / "observations/scene.json").is_file():
        from scene_review import direct_scene

        return direct_scene(opts, folder, dest, classic)
    p = load(folder, classic)
    src = token(p)
    info = read(folder / "observations/points.json")
    if getattr(opts, "decision", None):
        from watch_choice import decide

        return decide(opts, p, dest, src, info)
    instruction = read(opts.plan) if opts.plan else None
    visual = instruction is not None and "visual" in instruction
    if instruction is not None and getattr(opts, "watch", False) and not visual:
        raise ValueError("Use a visual plan with --watch. Inspect before choosing a take.")
    if visual and not getattr(opts, "watch", False):
        raise ValueError("Use --watch for a visual revision")
    if getattr(opts, "review", None) and not visual:
        raise ValueError("Use --review with a visual plan or --decision")
    if instruction is not None and instruction.get("source") != src:
        raise ValueError("Stale direction. Inspect the current source again.")
    reader = None
    if "capture" in info:
        if opts.guide != "off" or opts.box:
            raise ValueError("This study already includes the original articulated capture")
        opts.guide = "bvh"
        reader = local(folder, "observations/skeleton.npz")
    elif opts.guide == "rtmw3d":
        from depth_guide import Reader

        reader = Reader(folder, box_arg(opts.box) if opts.box else None)
    elif opts.box:
        raise ValueError("The optional fallback rectangle applies to RTMW3D only")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".direct-") as tmp:
        root = Path(tmp)
        out = root / "review"
        out.mkdir()
        before = best = p.probe(root / "source", p.plan)
        kept = p.plan
        track = measure(info, before, opts.guide, reader)
        track.details["source"] = src
        from pose_reader import windows

        track.details["role"] = p.role
        track.details["windows"] = windows(track.arrays, before)
        track.details["pivot"] = 0.825 if classic else 0.85
        track.details["aspect"] = p.refs.aspect
        track.details["canvas"] = info.get("canvas", [1.0, 1.0])
        if getattr(opts, "watch", False):
            from watch_focus import index

            index(track, before)
        track.save(out)
        shutil.copyfile(before.folder / "played.npz", out / "before.npz")
        journal = dict(
            source=src,
            role=p.role,
            guide=opts.guide,
            original=before.summary(),
            trials=[],
            selected=None,
            needs_visual_review=True,
        )
        frames = set(opts.at or [])
        if instruction is not None:
            protect, goals, trials = validate(instruction, src, info, before)
            if visual:
                from watch_choice import require_review
                from watch_motion import audit

                note = instruction["visual"]
                require_review(opts.review, note, src, before, opts.guide)
                frames.update((int(note["from"]), int(note["to"])))
                journal["candidate"] = None
                journal["draft_watch"] = note["watch"]
            write(out / "direction.json", instruction)
            minimum = grade(before, goals)
            journal["baseline"] = minimum
            frames.update(f for f, _ in goals)
            for i, (label, reason, edits) in enumerate(trials, 1):
                since = time.monotonic()
                item = dict(name=label, reason=reason, frames=sorted(edits), rejected=[])
                journal["trials"].append(item)
                try:
                    plan = apply(p, edits)
                    if visual:
                        from watch_motion import shape

                        plan = shape(p, plan, edits, instruction)
                    candidate = p.probe(root / f"trial-{i}", plan)
                    measured = grade(candidate, goals)
                    item["result"] = measured
                    item["rejected"] = compare(before, candidate, item, edits, protect, goals)
                    if visual:
                        item["rejected"] += audit(before, candidate, note, item)
                        if not item["rejected"]:
                            best = candidate
                            journal["candidate"] = sha(candidate.folder / p.file)
                            shutil.copyfile(candidate.folder / "played.npz", out / "candidate.npz")
                    elif measured["error"] >= journal["baseline"]["error"] - 1.0e-5:
                        item["rejected"].append("No measurable gain at the authored targets")
                    if (
                        not visual
                        and not item["rejected"]
                        and measured["error"] < minimum["error"] - 1.0e-5
                    ):
                        kept, best, minimum = plan, candidate, measured
                        journal["selected"] = i
                except (ArithmeticError, ValueError, subprocess.TimeoutExpired) as e:
                    item["rejected"].append(str(e)[-550:])
                item["seconds"] = round(time.monotonic() - since, 3)
            if not visual:
                journal["kept"] = minimum
                retain(out / "take", p, best, kept)
                journal["kept_sha256"] = sha(out / "take" / p.file)
        if not frames and getattr(opts, "watch", False) and not opts.beats:
            frames.update(p["frame"] for p in track.details["attention"])
        if not frames:
            frames.update(x["first"] for x in track.details["review"][:6])
        journal["stills"] = review(folder, out, track, before, best, frames, opts.movie)
        if getattr(opts, "watch", False):
            from watch_views import watch, spans

            ranges = opts.beats
            if visual:
                ranges = list(ranges or []) + [f"{note['from']}-{note['to']}"]
            if not ranges and not opts.at:
                from watch_focus import include_support_edges

                frames = include_support_edges(before, frames)
            intervals = spans(before.count, before.refs.cuts, ranges, frames, before.refs.fps)
            journal["watch"] = watch(p, out, before, best, intervals, src, track)
        if visual:
            from watch_choice import stamp

            journal["comparison"] = stamp(out, journal)
        journal["seconds"] = round(time.monotonic() - start, 3)
        if token(p) != src:
            raise ValueError("Source changed during review, keeping the new edits")
        write(out / "report.json", journal)
        if dest.exists() or dest.is_symlink():
            raise ValueError("Review destination now exists")
        out.rename(dest)
    print(
        f"Inspected {before.count} frames in Blender. Guide available on {track.details['guide_frames']}."
    )
    print(f"Review {dest / 'index.json'} and the matched images before deciding.")
    if visual:
        if journal["candidate"]:
            print(
                "Watch the draft and revision at speed and through the beat. Record a --decision before keeping a take."
            )
        else:
            print(
                "The proposed edit failed the playback checks. Keep the draft and see report.json."
            )
    elif instruction is not None:
        print(
            f"Retained trial {journal['selected'] or 'none'}. Compare {dest / 'take' / 'best.blend'} before release."
        )
    return 0
