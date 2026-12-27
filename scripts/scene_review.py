"""Review the whole cast, compare a local visual edit and retain a reverified take."""

import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from direct_keys import fields, text
from reference_block import local, read, schedule, write
from scene_reel import make, setup, windows
from scene_revision import edits, protected
from scene_score import grade, compare_passages
from take import Take
from watch_views import signature
import story

HERE = Path(__file__).resolve().parent


def digest(files):
    result = hashlib.sha256()
    for name, path in sorted(files.items()):
        item = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                item.update(block)
        result.update(name.encode("utf8") + b"\0" + item.digest())
    return result.hexdigest()


def validate_direction(folder, original, t, guide, classic):
    from scene_plan import contract

    report = read(local(folder, "observations/report.json"))
    # Earlier directed scenes had the story, shot ledger and clock but no
    # contract. Preserve that evidence when reopening an older draft.
    shots = [s["frame"] for s in original["shots"]]
    if classic:
        intervals = [(s["first"], s["last"]) for s in guide["shots"]]
        if intervals != list(zip(shots, [k - 1 for k in shots[1:]] + [t.n])):
            raise ValueError("The cast review and shot intervals disagree")
    elif guide.get("frames", t.n) != t.n:
        raise ValueError("The study and take have different running times")
    if (
        report.get("fps") != t.fps
        or report.get("frames") != t.n
        or t.fps != guide["fps"]
        or shots != sorted(t.cuts)
        or shots != [s["frame"] for s in report.get("shots", [])]
        or set(original["actors"]) != set(t.spec)
        or set(original.get("props", {})) != set(t.props)
    ):
        raise ValueError("The shot ledger, actors or clock differ from the direction")
    if (
        report.get("source_story")
        != hashlib.sha256(local(folder, "STORY.md").read_bytes()).hexdigest()
    ):
        raise ValueError("Rebuild from the revised story before reviewing the draft")
    if "contract" in report and report["contract"] != contract(t.data, original):
        raise ValueError("The direction changed. Reblock the scene before reviewing a new take.")


def inputs(folder, classic):
    story.require(folder)
    motion = "blocking.json" if classic else "motion.json"
    required = [
        "STORY.md",
        motion,
        "observations/scene.json",
        "observations/report.json",
        "observations/points.json",
    ]
    original = read(local(folder, "observations/scene.json"))
    t = Take(read(local(folder, motion)))
    if t.loop or t.n < 2 or not t.shots:
        raise ValueError("Review a non-looping directed scene on its original clock")
    if classic:
        from scene_cast import LOADER

        required.extend(["cast.blend", "brief.md", "plan.json", "review.json", "scene.py"])
        if local(folder, "scene.py").read_text() != LOADER:
            raise ValueError(
                "Preserve the custom scene. The cast review only rebuilds its own JSON loader."
            )
        guide = read(local(folder, "plan.json"))
        cfg = read(local(folder, "review.json"))
        if cfg.get("build") or cfg.get("passed") or cfg.get("asked"):
            raise ValueError(
                "Retain the Classic review and approval scope of this custom or locked scene"
            )
        clip = bool(guide.get("source", {}))
        if clip:
            required.append("layout.json")
        stills = [v["person"] for v in guide.get("stills", [])]
        sound = cfg.get("sound")
        if guide.get("checks", []) != t.data.get("checks", []) or guide.get(
            "visibility", []
        ) != t.data.get("visibility", []):
            raise ValueError(
                "The Classic plan and editable take disagree about the required checks"
            )
    else:
        from pipeline import isolated

        required.append("study.json")
        guide = read(local(folder, "study.json"))
        clip = "clip" in guide
        stills = [v["panel"] for v in guide.get("stills", [])]
        sound = guide.get("audio")
    validate_direction(folder, original, t, guide, classic)
    plan = dict(clip=clip, frames=t.n, stills=stills)
    refs, _ = schedule(folder, plan, SimpleNamespace(frames=None), original)
    files = {name: local(folder, name) for name in required}
    for path in refs.values():
        files[str(path.relative_to(folder))] = path
    if sound:
        audio = local(folder, sound)
        if audio.suffix.lower() not in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"):
            raise ValueError("Use local study audio")
        files[str(audio.relative_to(folder))] = audio
    if classic:
        from r6 import binary

        cmd = [
            binary("BLENDER"),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            str(files["cast.blend"]),
            "--python-exit-code",
            "1",
        ]
    else:
        cmd = isolated()
    return SimpleNamespace(
        folder=folder,
        take=t,
        source=digest(files),
        refs=refs,
        files=files,
        classic=classic,
        motion=motion,
        cmd=cmd,
    )


def probe(p, t, where, title, views=None, focus=()):
    where.mkdir()
    write(where / "motion.json", t.data)
    if not p.classic:
        from deliver import record

        write(where / "tracks.json", record(t))
    write(where / "probe.json", dict(views=views, ticks=focus, classic=p.classic))
    cmd = [*p.cmd, "--python", str(HERE / "scene_probe.py"), "--", str(where)]
    log = where / "blender.log"
    with log.open("wb") as stream:
        result = subprocess.run(
            cmd, cwd=where, stdout=stream, stderr=stream, timeout=600 + 5 * t.n + len(focus) * 6
        )
    if (
        result.returncode
        or not (where / "played.blend").is_file()
        or "Verified scene probe" not in log.read_text(errors="replace")
    ):
        raise ValueError(
            "The fresh cast failed Blender verification. " + log.read_text(errors="replace")[-1400:]
        )
    with np.load(where / "played.npz", allow_pickle=False) as data:
        samples = dict(data)
    score = grade(t, samples)
    if p.classic:
        score["errors"].extend(read(where / "cast.json")["errors"])
    else:
        from inspect_motion import judge

        base = judge(t)
        score["errors"].extend(
            q["detail"] + " " + q["part"] for q in base["issues"] if q["level"] == "error"
        )
    return SimpleNamespace(
        folder=where, take=t, title=title, classic=p.classic, data=samples, score=score
    )


def identical(folder, who, played):
    with np.load(local(folder, who + ".npz"), allow_pickle=False) as old:
        if set(old.files) != set(played.data) or any(
            old[k].shape != v.shape or not np.allclose(old[k], v, atol=5.0e-5, rtol=0)
            for k, v in played.data.items()
        ):
            raise ValueError("The evaluated rig differs from the watched performance")


def seal(root, compare):
    a = ["report.json", "draft.npz"]
    if compare:
        a.extend(["direction.json", "revision.npz"])
    return digest({name: local(root, name) for name in a})


def packet(where, p, token, compare):
    if not where:
        raise ValueError("Name the earlier watched review with --review")
    path = Path(where).resolve(strict=True)
    report = read(local(path, "report.json"))
    if (
        report.get("source") != p.source
        or report.get("compare") is not compare
        or not token
        or token != report.get("watch")
        or (path / "watch").is_symlink()
        or token != signature(path / "watch")
    ):
        raise ValueError("Inspect the correct source and the unmodified review pictures")
    if seal(path, compare) != local(path, "receipt.txt").read_text().strip():
        raise ValueError("Recreate the changed scene review")
    timing = read(local(path, "watch/timing.json"))
    expected = [[row["first"], row["last"]] for row in timing["clips"]]
    if (
        timing["source"] != p.source
        or report["windows"] != expected
        or timing["frames"] != p.take.n
        or timing["fps"] != p.take.fps
    ):
        raise ValueError("Review the same source exposures and windows")
    from watch_focus import check_support

    check_support(path / "watch", timing, p.take.spec, compare)
    return path, report


def compare(p, base, revision, bounds, anchors, instruction):
    changed, issues = protected(
        base.data,
        revision.data,
        p.take.spec,
        p.take.props,
        bounds,
        anchors,
        instruction["visual"].get("protect", []),
    )
    issues.extend(revision.score["errors"])
    return changed, issues


def retain(p, chosen, out):
    out.mkdir()
    for name, path in p.files.items():
        if name == p.motion:
            continue
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    write(out / p.motion, chosen.take.data)
    if p.classic:
        write(out / "seen.json", dict(shots={}, ask={}))
    shutil.copyfile(chosen.folder / "played.npz", out / "played.npz")
    shutil.copyfile(chosen.folder / "played.blend", out / "best.blend")
    story.require(out)


def decide(p, opts, tmp, out):
    if opts.plan or opts.beats or opts.at:
        raise ValueError("Choose one watched comparison without supplying new edits")
    decision = fields(
        read(opts.decision),
        "source watch comparison choice at_speed sequence alternate verdict",
        "decision",
    )
    if decision.get("source") != p.source or decision.get("choice") not in (
        "draft",
        "revision",
    ):
        raise ValueError("Choose draft or revision from the same source")
    for name in ("at_speed", "sequence", "alternate", "verdict"):
        text(decision.get(name), name)
    folder, report = packet(opts.review, p, decision.get("watch"), True)
    if seal(folder, True) != decision.get("comparison"):
        raise ValueError("The decision must identify the exact comparison")
    instruction = read(local(folder, "direction.json"))
    if instruction.get("source") != p.source:
        raise ValueError("Stale edit plan")
    t, bounds, anchors = edits(p.take, instruction, report["windows"])
    base = probe(p, p.take, tmp / "draft", "Draft")
    identical(folder, "draft", base)
    picked = base
    if decision["choice"] == "revision":
        if report["rejected"]:
            raise ValueError("This trial failed checks. Keep the draft or review a new edit.")
        candidate = probe(p, t, tmp / "trial", "Revision")
        identical(folder, "revision", candidate)
        _, bad = compare(p, base, candidate, bounds, anchors, instruction)
        if bad:
            raise ValueError("The revision failed verification. " + " ".join(bad[:4]))
        picked = candidate
    retain(p, picked, out / "take")
    write(out / "direction.json", instruction)
    write(out / "decision.json", decision)
    write(
        out / "report.json",
        dict(
            source=p.source,
            kept=decision["choice"],
            review=decision["comparison"],
            checked=picked.score,
            remaining="Run the normal build or Classic review and verify the destination player.",
        ),
    )
    print("Retained", decision["choice"], "on the reviewed clock. Full delivery checks remain.")


def review(p, opts, tmp, out):
    if not opts.watch:
        raise ValueError("Use direct --watch to review the played scene")
    trial = None
    if opts.plan:
        if opts.beats or opts.at:
            raise ValueError("Use the same viewed windows. Watch again to change the scope.")
        note = read(opts.plan)
        if not isinstance(note, dict) or note.get("source") != p.source:
            raise ValueError("Review the current source before changing it")
        old, report = packet(opts.review, p, note.get("watch"), False)
        clips = report["windows"]
        trial, bounds, anchors = edits(p.take, note, clips)
        write(out / "direction.json", note)
    elif opts.review:
        raise ValueError("Supply --plan or --decision with a previous review")
    else:
        clips = windows(p.take, opts.beats, opts.at)
    views, focus = setup(p.take, clips)
    base = probe(p, p.take, tmp / "draft", "Draft", views, focus)
    packet_items = [base]
    result = dict(
        cast={r: {"floor": v.get("at", [0, 0, 0, 0])[2]} for r, v in p.take.spec.items()},
        objects={
            name: {"shape": prop["shape"], "size": prop["size"]}
            for name, prop in p.take.props.items()
        },
        events=[(f, title) for f, title, *_ in p.take.events],
        source=p.source,
        windows=clips,
        compare=trial is not None,
        draft=base.score,
        rejected=[],
    )
    if trial:
        identical(old, "draft", base)
        candidate = probe(p, trial, tmp / "trial", "Revision", views, focus)
        candidate.who = bounds[0][0]
        packet_items.append(candidate)
        changed, bad = compare(p, base, candidate, bounds, anchors, note)
        passages = compare_passages(base.data, candidate.data, bounds, changed)
        result.update(revision=candidate.score, changed=changed, rejected=bad, passages=passages)
        for pair in passages:
            if pair["inspect"]:
                print(
                    "Inspect",
                    pair["target"],
                    pair["draft"]["first"],
                    pair["draft"]["last"],
                    ", ".join(pair["inspect"]),
                )
    for item in packet_items:
        shutil.copyfile(item.folder / "played.npz", out / (item.title.lower() + ".npz"))
    result["watch"] = make(out, packet_items, p.refs, clips, views, p.source)
    write(out / "report.json", result)
    receipt = seal(out, trial is not None)
    (out / "receipt.txt").write_text(receipt + "\n")
    print("Source", p.source)
    print("Watch", result["watch"])
    if trial:
        print("Comparison", receipt)
        print(
            "Keep draft or revise" if result["rejected"] else "Watch both before selecting a take"
        )
    for error in (result["rejected"] if trial else result["draft"]["errors"])[:8]:
        print("Check", error)


def direct_scene(opts, folder, dest, classic):
    if opts.guide != "off" or opts.box or opts.movie:
        raise ValueError(
            "Use --watch for a directed scene. Per-role evidence belongs to the scene file."
        )
    p = inputs(folder, classic)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".cast-") as stage:
        tmp = Path(stage)
        out = tmp / "result"
        out.mkdir()
        (decide if opts.decision else review)(p, opts, tmp, out)
        if p.source != digest(p.files):
            raise ValueError("The source changed during review")
        if dest.is_symlink() or dest.exists():
            raise ValueError("Choose a fresh destination")
        out.rename(dest)
    print("Review", dest / ("take" if opts.decision else "watch/index.html"))
    return 0


def initial(folder, classic):
    """Run after directed blocking, on a new review path, never inside the source."""
    src = folder.resolve(strict=True)
    if classic and not (src / "cast.blend").is_file():
        print("Use direct --watch after staging the cast.")
        return
    if not classic:
        from native import template
        from pipeline import blender

        try:
            blender()
            template()
        except ValueError as exc:
            print("Use direct --watch after configuring Blender and the rig.", exc)
            return
    dest = src.with_name(src.name + "-review")
    if dest.is_symlink() or dest.exists():
        raise ValueError("Preserving the earlier review. Use direct --watch with a new --out.")
    args = SimpleNamespace(
        watch=True,
        at=None,
        beats=None,
        plan=None,
        decision=None,
        review=None,
        guide="off",
        movie=False,
        box=None,
    )
    return direct_scene(args, src, dest, classic)
