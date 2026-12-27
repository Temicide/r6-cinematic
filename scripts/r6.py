#!/usr/bin/env python3
"""Portable R6 motion. One entry for studying, blocking, polishing and delivering animation."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def environment():
    """Reuse an existing interpreter. Never install packages behind the animator's back."""
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    prefer = os.environ.get("R6_PYTHON")
    if os.environ.pop("_R6_READY", "") == str(HERE):
        prefer = sys.executable
    options = (
        [prefer]
        if prefer
        else [
            sys.executable,
            ROOT / ".venv/bin/python",
            ROOT / ".venv/Scripts/python.exe",
            shutil.which("python3"),
            "/opt/anaconda3/bin/python3",
            Path.home() / "miniconda3/bin/python3",
            "/opt/homebrew/bin/python3",
        ]
    )
    probe = "import sys, numpy, cv2, PIL; assert sys.version_info >= (3,10)"
    for v in dict.fromkeys(str(x) for x in options if x):
        path = shutil.which(v)
        if not path or subprocess.run([path, "-c", probe], capture_output=True).returncode:
            continue
        if os.path.abspath(path) != sys.executable:
            os.execve(
                path,
                [path, str(Path(__file__).resolve()), *sys.argv[1:]],
                {**os.environ, "_R6_READY": str(HERE)},
            )
        return
    raise ValueError(
        "Use Python 3.10+ with numpy, opencv-python and Pillow. Set R6_PYTHON to that interpreter."
    )


def doctor():
    import cv2
    import numpy
    import PIL

    from pipeline import blender

    print("Python", sys.version.split()[0], sys.executable)
    print("NumPy", numpy.__version__, "OpenCV", cv2.__version__, "Pillow", PIL.__version__)
    for binary, why in [
        ("ffmpeg", "reference clips and preview movies"),
        ("ffprobe", "video timing"),
        ("lune", "optional Luau playback tests"),
        ("swiftc", "optional Vision on macOS"),
    ]:
        print(binary, shutil.which(binary) or "Missing for " + why)
    try:
        b = blender()
        print(subprocess.check_output([b, "--version"], text=True).splitlines()[0], b)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(exc)
    from install_rtmw import available

    print(
        "Human motion reader",
        available() or "Use a local human model, macOS Vision or measured marks",
    )
    from native import template
    from rig_source import identify

    try:
        print("R6 colour rig", "Aeresei v" + identify(template()), template())
    except ValueError as exc:
        print(exc)
    from stock import studio_source, rojo

    stage = studio_source()
    print(
        "Studio colour rig", stage if stage.is_file() else "Set R6_STUDIO_RIG to a local R6 model"
    )
    if stage.suffix.lower() != ".rbxmx":
        print("Rojo", rojo() or "Set ROJO or use an existing .rbxmx")
    print("Examples", ", ".join(p.stem for p in sorted((ROOT / "examples").glob("*.json"))))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "story", help="Read or record the story agreement. Use story --help for details."
    )
    sub.add_parser("doctor", help="Check available tools and examples")
    g = sub.add_parser(
        "gait",
        help="Block a walk or run at the controller speed with editable weight and limb paths",
    )
    g.add_argument("kind", choices=("walk", "run"))
    g.add_argument("folder")
    g.add_argument("--speed", type=float, help="World speed in studs per second")
    g.add_argument("--fps", type=int, default=24)
    g.add_argument("--frames", type=int, help="Full two-step cycle in ticks")
    g.add_argument("--lead", choices=("left", "right"), default="right")
    g.add_argument("--name")
    g.add_argument("--role", default="Runner")
    e = sub.add_parser("example", help="Copy a worked motion into a fresh folder")
    e.add_argument("name", choices=[p.stem for p in sorted((ROOT / "examples").glob("*.json"))])
    e.add_argument("folder")
    s = sub.add_parser("study", help="Read a local clip, stills or both. Seed a motion plan")
    s.add_argument("folder")
    s.add_argument("--name", default="Take01")
    s.add_argument("--mode", choices=["clip", "scene", "both"], default="both")
    s.add_argument(
        "--use",
        choices=["match", "study"],
        default="match",
        help="Match a clip's clock or borrow individual motion ideas",
    )
    s.add_argument("--clip")
    s.add_argument("--stills", nargs="+")
    s.add_argument(
        "--fps",
        type=int,
        help="Delivery fps. Default matches common video rates for match, otherwise 24",
    )
    s.add_argument("--frames", type=int, help="Duration for stills only")
    s.add_argument("--start", type=float, default=0.0, help="Inclusive source seconds")
    s.add_argument("--end", type=float, help="Exclusive source seconds")
    s.add_argument("--crop", help="x,y,width,height in displayed pixels")
    s.add_argument(
        "--box",
        default="0,0,1,1",
        help="Subject area as left,top,right,bottom fractions, saved for blocking",
    )
    s.add_argument(
        "--audio",
        action="store_true",
        help="Extract a local timing WAV if available. Never included in the release",
    )
    s.add_argument(
        "--vision",
        nargs="?",
        const=1,
        type=int,
        help="macOS Vision landmark pass, optionally every Nth frame",
    )
    from block_options import register

    register(sub, s, portable=True)
    fit = sub.add_parser(
        "fit", help="Fit measured screen points without overwriting the first pose"
    )
    fit.add_argument("file")
    fit.add_argument("--out", required=True, help="New JSON beside the input")
    fit.add_argument("--kind", choices=("body", "lens", "tripod"), default="body")
    c = sub.add_parser(
        "check", help="Inspect geometry, timing and source agreement without writing"
    )
    c.add_argument("file")
    b = sub.add_parser(
        "build", help="Playblasts, reviews, editable Blender and checked Roblox exports"
    )
    b.add_argument("file", help="motion.json or its directory")
    b.add_argument("--out", help="Default is build/<name> beside the motion plan")
    b.add_argument("--fast", action="store_true", help="Skip Blender for quick revisions")
    b.add_argument("--render", action="store_true", help="Render a clean EEVEE MP4")
    b.add_argument("--samples", type=int, default=8)
    b.add_argument("--width", type=int, default=960)
    b.add_argument("--keep-frames", action="store_true", help="Keep individual PNGs with --render")
    b.add_argument("--stills-only", action="store_true", help="Skip the diagnostic MP4s")
    b.add_argument(
        "--edited", help="Read the evaluated poses from a separate .blend with matching timing"
    )
    b.add_argument(
        "--map", dest="mapping", help="Calibrated centre object names for a custom Blender rig"
    )
    v = sub.add_parser("verify", help="Recheck a build, including edited files and gameplay XML")
    f = sub.add_parser("finish", help="Make a new release ZIP after visual review")
    for x in (v, f):
        x.add_argument("build")
        x.add_argument(
            "--source", help="Recheck the current motion.json and reference before delivery"
        )
    f.add_argument(
        "--notes", required=True, help="Short review and relevant limitations for the recipient"
    )
    f.add_argument(
        "--portable",
        action="store_true",
        help="Omit local rigs, .blend and Studio preview from the ZIP",
    )
    f.add_argument("--zip", help="Fresh destination outside the build")
    lab = sub.add_parser("lab", help="Make an isolated Studio place with playback controls")
    lab.add_argument("place", help="A new .rbxlx path")
    lab.add_argument("builds", nargs="+", help="One or more verified builds")
    t = sub.add_parser("test", help="Exercise portable examples and injected mistakes")
    t.add_argument("--blender", action="store_true", help="Also evaluate a saved Blender rig")
    return p


def main():
    if sys.argv[1:2] == ["story"]:
        import story

        return story.main(sys.argv[2:])
    opts = parser().parse_args()
    environment()
    if opts.command == "mocap":
        from import_bvh import convert

        return convert(opts)
    if opts.command == "breakdown":
        from shot_review import inspect_source

        return inspect_source(opts)
    if opts.command == "poses":
        from pose_reader import show

        return show(opts)
    if opts.command == "direct":
        from direct_take import direct

        return direct(opts, classic=False)
    from pipeline import build, explain, finish, plan, verify

    if opts.command == "doctor":
        doctor()
    elif opts.command == "gait":
        from gait import prepare

        prepare(opts)
    elif opts.command == "example":
        import json
        import story

        dest = Path(opts.folder)
        story.fresh(dest)
        story.init(dest)
        story.require(dest)
        source = ROOT / "examples" / (opts.name + ".json")
        data = json.loads(source.read_text(encoding="utf8"))
        data["story"] = True
        with (dest / "motion.json").open("x", encoding="utf8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
        print("Edit", dest / "motion.json", "then run build")
    elif opts.command == "study":
        from study import prepare
        from block_options import prepare_story

        prepare_story(opts)
        prepare(opts)
        from shot_review import automatic

        automatic(opts)
        if opts.block:
            from reference_block import solve

            return solve(opts)
    elif opts.command == "block":
        from reference_block import solve

        return solve(opts)
    elif opts.command == "fit":
        from fit_points import fit

        fit(opts.file, opts.out, opts.kind)
    elif opts.command == "check":
        from inspect_motion import judge

        _, t, _ = plan(opts.file)
        result = judge(t)
        explain(result)
        if result["errors"]:
            return 2
    elif opts.command == "build":
        build(opts)
    elif opts.command == "verify":
        verify(opts.build, opts.source)
    elif opts.command == "finish":
        finish(opts)
    elif opts.command == "lab":
        from studio_lab import create

        create(opts.place, opts.builds)
    elif opts.command == "test":
        cmd = [sys.executable, str(ROOT / "tests" / "run.py")]
        if opts.blender:
            cmd.append("--blender")
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        if os.environ.get("R6_DEBUG"):
            raise
        print("R6:", exc, file=sys.stderr)
        sys.exit(2)
