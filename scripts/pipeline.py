"""Build into a new folder, measure the real export, and protect manual work from reruns."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import story
from deliver import check_clip, check_kit, record, sha, stage
from diagnostics import make
from inspect_motion import judge
from roundtrip import apply
from study import reference
from take import Take, load, write

HERE = Path(__file__).resolve().parent
STAMP = ".r6-build.json"


def blender():
    candidates = (
        [os.environ.get("BLENDER")]
        if os.environ.get("BLENDER")
        else [
            shutil.which("blender"),
            *sorted(
                Path("/Applications").glob("Blender [0-9]*.app/Contents/MacOS/Blender"),
                reverse=True,
            ),
            *sorted(
                Path("C:/Program Files/Blender Foundation").glob("Blender */blender.exe"),
                reverse=True,
            ),
            "/Applications/Blender.app/Contents/MacOS/Blender",
        ]
    )
    for v in candidates:
        found = shutil.which(str(v)) if v else None
        if found:
            return found
    raise ValueError("Set BLENDER to Blender 4.5+ or use build --fast for the pose and Roblox pass")


def command(cmd, folder):
    with tempfile.TemporaryFile("w+b") as log:
        p = subprocess.run(list(map(str, cmd)), cwd=folder, stdout=log, stderr=log)
        if p.returncode:
            log.seek(max(0, log.tell() - 2400))
            raise ValueError(f"{Path(cmd[0]).name} failed\n" + log.read().decode(errors="replace"))


def isolated(blend=None):
    cmd = [blender(), "--background", "--factory-startup", "--disable-autoexec"]
    if blend:
        cmd.append(blend)
    return cmd + ["--python-exit-code", "1"]


def run_blender(folder, opts, t):
    path = folder / (t.name + ".blend")
    if opts.edited:
        blend = Path(opts.edited).resolve(strict=True)
        if blend.suffix.lower() != ".blend":
            raise ValueError("Use a standalone or packed .blend")
        args = [folder / "motion.json", folder / "evaluated.json"]
        if opts.mapping:
            mapping = load(Path(opts.mapping).resolve(strict=True))
            if (
                not isinstance(mapping, dict)
                or "actors" not in mapping
                or set(mapping) - {"actors", "props", "roots"}
            ):
                raise ValueError("Map actors, optional roots and props by object name.")
            write(folder / "centres.json", mapping)
            args.append(folder / "centres.json")
        shutil.copy2(blend, path)
        command(isolated(path) + ["-P", HERE / "roundtrip.py", "--", *args], folder)
        apply(t, folder / "evaluated.json")
        audit = {"frameCount": t.n, "readFromBlend": True, "mapped": bool(opts.mapping)}
        if t.data.get("checks"):
            world = load(folder / "evaluated.json").get("world")
            if world:
                audit["world"] = world
        write(folder / "blender.json", audit)
    else:
        command(
            isolated() + ["-P", HERE / "blender_scene.py", "--", folder, opts.width, opts.samples],
            folder,
        )
    return path


def render(folder, path, t, opts):
    frames = folder / ".frames"
    frames.mkdir()
    movie = folder / (t.name + ".mp4")
    print(f"Rendering {t.n} frames in Blender", flush=True)
    code = (
        "import bpy; sc=bpy.context.scene; sc.render.resolution_percentage=100; "
        f"sc.render.resolution_x={opts.width}; sc.render.resolution_y={round(opts.width / t.aspect / 2) * 2}; "
        f"sc.render.engine='BLENDER_EEVEE_NEXT' if bpy.app.version<(5,0,0) else 'BLENDER_EEVEE'; sc.eevee.taa_render_samples={opts.samples}; "
        "sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='RGB'; "
        "sc.render.use_compositing=False; sc.render.use_sequencer=False; sc.render.use_overwrite=True; "
        "sc.render.use_file_extension=True; sc.render.use_border=False; sc.render.frame_map_old=100; "
        "sc.render.frame_map_new=100; sc.frame_step=1; sc.render.pixel_aspect_x=1; sc.render.pixel_aspect_y=1; "
        "sc.render.film_transparent=False; sc.render.image_settings.color_depth='8'"
    )
    command(
        isolated(path) + ["--python-expr", code, "-o", frames / "####", "-s", 1, "-e", t.n, "-a"],
        folder,
    )
    command(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-framerate",
            t.fps,
            "-start_number",
            1,
            "-i",
            frames / "%04d.png",
            "-frames:v",
            t.n,
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            15,
            "-threads",
            6,
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            movie,
        ],
        folder,
    )
    media_check(movie, t)
    write(folder / "render-check.json", picture_check(movie, t))
    return frames


def media_check(path, t):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,nb_read_frames,duration,avg_frame_rate,width,height",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    video = next(x for x in info["streams"] if x["codec_type"] == "video")
    a, b = map(int, video["avg_frame_rate"].split("/"))
    if (
        a != b * t.fps
        or int(video["nb_read_frames"]) != t.n
        or abs(float(video["duration"]) - t.duration) > 0.0001
    ):
        raise ValueError(f"Duration or frame rate changed in {path.name}")
    if abs(video["width"] / video["height"] - t.aspect) > 0.02:
        raise ValueError("The preview aspect changed")


def picture_check(path, t):
    """Check the decoded delivery. Correct matrices and frame counts can still render black."""
    import cv2
    import numpy as np

    from inspect_motion import ranges

    video = cv2.VideoCapture(str(path))
    flat = []
    contrast = []
    try:
        for f in range(1, t.n + 1):
            ok, pixels = video.read()
            if not ok:
                raise ValueError(f"Cannot read rendered frame {f} from {path.name}")
            thumb = cv2.resize(pixels, (160, 90), interpolation=cv2.INTER_AREA)
            span = int(np.max(np.ptp(thumb.reshape(-1, 3), axis=0)))
            contrast.append(span)
            if span < 6:
                flat.append(f)
    finally:
        video.release()
    if flat:
        action = "Check the camera side, walls, lighting and floor. Use stage void for an open set."
        if len(flat) == t.n:
            raise ValueError(f"{path.name} is blank on every frame. {action}")
        print(f"Look at nearly blank rendered frames {ranges(flat)[:12]}. {action}")
    return dict(frames=len(contrast), flatFrames=ranges(flat), minimumChannelRange=min(contrast))


def evidence(source):
    if not source:
        return None
    folder, src = source
    h = hashlib.sha256(json.dumps(src, sort_keys=True).encode())
    files = [folder / "ref" / f"{i:04d}.jpg" for i in range(1, src.get("frames", 0) + 1)]
    files += [folder / s["panel"] for s in src.get("stills", [])]
    if src.get("audio"):
        files.append(folder / src["audio"])
    for name in ("points.json", "marks.json"):
        measurements = folder / "observations" / name
        if measurements.is_file():
            h.update(name.encode())
            files.append(measurements)
    for file in files:
        h.update(sha(file).encode())
    return h.hexdigest()


def inventory(folder):
    table = {}
    for p in folder.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Leave linked work untouched. Choose a fresh folder for {p.name}")
        if p.is_file() and p.name not in (".DS_Store",) and p != folder / STAMP:
            table[p.relative_to(folder).as_posix()] = sha(p)
    return table


def guard(folder):
    if folder.is_symlink():
        raise ValueError("Choose a real build folder")
    if not folder.exists():
        return None
    if not folder.is_dir():
        raise ValueError(f"Choose a directory other than {folder}")
    if not list(folder.iterdir()):
        return {}
    p = folder / STAMP
    if not p.is_file() or p.is_symlink():
        raise ValueError(f"Preserving an existing folder {folder}. Use --out with a fresh path.")
    stamp = load(p)
    if stamp.get("format") != "r6-cinematic/1" or not isinstance(stamp.get("files"), dict):
        raise ValueError("Unknown build. Choose a fresh --out path.")
    now = inventory(folder)
    diff = sorted(k for k in set(now) | set(stamp["files"]) if now.get(k) != stamp["files"].get(k))
    if diff:
        raise ValueError(
            "Build was edited. Preserving "
            + ", ".join(diff[:4])
            + ". Use --out and --edited for Blender changes."
        )
    return stamp


def switch(folder, dest, old):
    if guard(dest) != old:
        raise ValueError("The destination changed during this build. Use another folder.")
    previous = folder.parent / "prior"
    if dest.exists():
        dest.rename(previous)
    try:
        folder.rename(dest)
    except BaseException:
        if previous.exists():
            previous.rename(dest)
        raise


def explain(report):
    print(f"{report['errors']} errors, {report['warnings']} visual checks")
    for role, m in report["metrics"].items():
        print(
            f"  {role}  {m['drawings']} drawings   exposures {m['exposures']}   widest gap {m['maxJointGap']:.4f}"
        )
    for v in report["issues"][:18]:
        frames = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in v["frames"][:8])
        print(f"  {v['level']}  {v['kind']} {v['part']} F{frames}   {v['detail']}")


def plan(path):
    path = Path(path).resolve(strict=True)
    if path.is_dir():
        path = path / "motion.json"
    data = load(path)
    t = Take(data)
    src = reference(path.parent, t)
    return path, t, src


def agreed(path, t):
    body = story.require(
        path.parent, t.data.get("story", False) or (path.parent / "study.json").is_file()
    )
    if not body:
        return None
    status = story.parts(story.file_at(path.parent))[1].splitlines()[0]
    return body + "\n" + story.MARK + "\n" + status + "\n\n" + story.seal(body)


def build(opts):
    path, t, src = plan(opts.file)
    body = agreed(path, t)
    if opts.fast and (opts.render or opts.edited):
        raise ValueError("Drop --fast to run Blender")
    if opts.mapping and not opts.edited:
        raise ValueError("Use --map with --edited")
    if not 240 <= opts.width <= 7680 or opts.width % 2 or not 1 <= opts.samples <= 2048:
        raise ValueError("Set an even width between 240 and 7680 and samples between 1 and 2048")
    if opts.width / t.aspect > 8192:
        raise ValueError("Set a smaller width for this tall aspect")
    if opts.out:
        dest = Path(opts.out).absolute()
    else:
        dest = path.parent / "build" / t.name
    if dest.resolve() in path.parents:
        raise ValueError("Write to a build directory outside the source file's ancestors")
    if opts.edited and dest.resolve() in Path(opts.edited).resolve().parents:
        raise ValueError("Use a new --out folder to preserve the edited .blend")
    if opts.mapping and dest.resolve() in Path(opts.mapping).resolve().parents:
        raise ValueError("Keep the centre map outside the new build")
    external = {
        Path(p).resolve(strict=True): sha(Path(p)) for p in (opts.edited, opts.mapping) if p
    }
    old = guard(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    encode = bool(shutil.which("ffmpeg")) and not opts.stills_only
    if opts.render and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise ValueError("Install FFmpeg including ffprobe for --render")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".r6-") as temp:
        folder = Path(temp).resolve() / "take"
        folder.mkdir()
        write(folder / "motion.json", t.data)
        if body:
            (folder / story.FILE).write_text(body + "\n", encoding="utf8")
        ref_digest = evidence(src)
        blend = None
        if opts.edited:
            blend = run_blender(folder, opts, t)
        report = judge(t)
        write(folder / "qa.json", report)
        explain(report)
        data = record(t)
        write(folder / "tracks.json", data)
        clean = not report["errors"]
        if clean:
            stage(folder / "game", t, data)
            if not opts.fast and not opts.edited:
                blend = run_blender(folder, opts, t)
        rendered = render(folder, blend, t, opts) if clean and opts.render else None
        make(folder / "review", t, data, report, src, encode, rendered)
        if rendered and not opts.keep_frames:
            shutil.rmtree(rendered)
        if any(sha(p) != digest for p, digest in external.items()):
            raise ValueError(
                "The edited Blender scene or centre map changed during export. Build the latest edit."
            )
        if load(path) != t.data or evidence(reference(path.parent, t)) != ref_digest:
            raise ValueError("Motion plan or reference changed. Build the revised version.")
        if agreed(path, t) != body:
            raise ValueError("STORY.md changed during export. Build the latest story.")
        stamp = {
            "story": bool(body),
            "format": "r6-cinematic/1",
            "take": t.name,
            "frames": t.n,
            "fps": t.fps,
            "game": clean,
            "blend": blend is not None,
            "movie": bool(rendered),
            "edited": bool(opts.edited),
            "reference": ref_digest,
            "files": inventory(folder),
        }
        write(folder / STAMP, stamp)
        switch(folder, dest, old)
    print("Read", dest / "review", "and qa.json")
    if not clean:
        raise ValueError(
            "Fix the listed errors, then rebuild. The review is saved. Game export was withheld."
        )
    if not encode:
        print(
            "Diagnostic sheets only."
            if opts.stills_only
            else "Review sheets only. FFmpeg is needed for movies."
        )
    print("Checked export in", dest / "game")
    if blend:
        print("Blender", dest / blend.name)
    if rendered:
        print("Preview", dest / (t.name + ".mp4"))
    return dest


def verify(path, source=None):
    folder = Path(path).absolute()
    stamp = guard(folder)
    if not stamp or not stamp["game"]:
        raise ValueError("No clean game build here")
    t = Take(load(folder / "motion.json"))
    if source:
        current, new, src = plan(source)
        prev = (
            (folder / story.FILE).read_text(encoding="utf8").strip() if stamp.get("story") else None
        )
        if agreed(current, new) != prev:
            raise ValueError("STORY.md changed since this build. Review and rebuild.")
        if new.data != t.data or evidence(src) != stamp["reference"]:
            raise ValueError("Motion plan or reference changed since this build")
    if stamp["edited"]:
        apply(t, folder / "evaluated.json")
    rec = record(t)
    if rec != load(folder / "tracks.json"):
        raise ValueError("Pose or lens tracks changed. Rebuild this take.")
    report = judge(t)
    if report["errors"] or report != load(folder / "qa.json"):
        raise ValueError("QA changed. Rebuild and inspect the differences.")
    dest = folder / "game"
    exports = load(dest / "exports.json")
    if t.mode in ("both", "clip"):
        for r in t.spec:
            check_clip(t, r, dest / exports[r]["file"])
    check_kit(dest, t, rec, dest / exports["kit"])
    if stamp["movie"]:
        media_check(folder / (t.name + ".mp4"), t)
    print(f"Verified {t.name}  {t.n} frames at {t.fps} fps  {len(stamp['files'])} files")
    return t, report, stamp


def finish(opts):
    """Freeze the reviewed version, with a rebuildable plan but no source footage."""
    folder = Path(opts.build).resolve(strict=True)
    t, report, stamp = verify(folder, opts.source)
    if stamp.get("story") and not opts.source:
        raise ValueError("Verify the current STORY.md with --source path/to/motion.json")
    if stamp["reference"] and not opts.source:
        raise ValueError("Verify the current reference with --source path/to/motion.json")
    note = opts.notes.strip()
    if not note:
        raise ValueError(
            "Describe the frame you checked, the result and unresolved visual limitations"
        )
    dest = Path(opts.zip).absolute() if opts.zip else folder.parent / (t.name + ".zip")
    if dest.exists() or dest.is_symlink():
        raise ValueError("Keep the previous delivery. Choose a new --zip name.")
    if dest.suffix.lower() != ".zip" or folder in dest.resolve().parents:
        raise ValueError("Write a new .zip outside the build")
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = t.data.copy()
    data.pop("story", None)
    if "source" in data:
        data.pop("source")
        data["beats"] = [{k: v for k, v in b.items() if k not in ("panel", "ref")} for b in t.beats]
    copy = [
        f
        for f in stamp["files"]
        if f.startswith("game/")
        or f
        in (
            t.name + ".blend",
            t.name + ".mp4",
            "qa.json",
            "blender.json",
            "render-check.json",
            "review/timing.json",
            story.FILE,
            "tracks.json",
            "evaluated.json",
            "centres.json",
        )
    ]
    portable = getattr(opts, "portable", False)
    if portable:
        copy = [f for f in copy if not f.endswith(".blend") and f != "centres.json"]
    readme = (HERE.parent / "references" / "playback.md").read_text(encoding="utf-8")
    details = f"# {t.name}\n\n{t.n} frames at {t.fps} fps. {t.duration:.3f} seconds. {t.mode}.\n\n"
    details += note + "\n\n"
    if portable and stamp["edited"]:
        details += "This archive contains the evaluated export. The plan predates Blender edits. Keep the edited source separately.\n\n"
    elif stamp["edited"]:
        details += "The .blend holds manual edits. Export it again with --edited. The JSON is the initial plan.\n\n"
    if "centres.json" in copy:
        details += "Use the supplied `--map centres.json` with this Blender file.\n\n"
    if stamp["reference"]:
        details += "Reference media stays with the animator. The enclosed plan is detached for rebuilding.\n\n"
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        from studio_lab import create

        preview = Path(temp) / (t.name + ".preview.rbxlx")
        from stock import MissingPreview

        if portable:
            preview = None
            details += "The portable archive omits local rig files. Verify the motion on the destination rig.\n\n"
        else:
            try:
                create(preview, [folder], announce=False)
            except MissingPreview as err:
                print(f"Studio preview omitted. {err}")
                details += "Studio preview omitted. Verify in the destination place.\n\n"
                preview = None
            else:
                details += f"Open `{preview.name}` separately in Studio and press Play to review. Keep the review place separate from the game.\n\n"
        details += "Use the kit in `game/` with the existing cast and props for integration.\n\n"
        z = Path(temp) / dest.name
        with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as out:
            if preview:
                out.write(preview, t.name + "/" + preview.name)
            for f in copy:
                if sha(folder / f) != stamp["files"][f]:
                    raise ValueError(f"Changed during release {f}")
                out.write(folder / f, t.name + "/" + f)
            out.writestr(
                t.name + "/motion.json", json.dumps(data, indent=2, ensure_ascii=False) + "\n"
            )
            out.writestr(t.name + "/README.md", details + readme)
        with zipfile.ZipFile(z) as out:
            if out.testzip():
                raise ValueError("Damaged delivery zip")
        with z.open("rb") as file, dest.open("xb") as target:
            shutil.copyfileobj(file, target)
    print("Released", dest)
