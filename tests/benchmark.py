"""Compare recorded world transforms with the editable take played after round trip.

The example itself supplies the trajectories and lens. This measures the recording
importer, timing and solver independently of any image detector.
"""

# ruff: noqa: E402
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from deliver import record
from diagnostics import draw
from inspect_motion import judge
from r6 import parser
from reference_block import solve
from space import project
import story
from take import Take, load, write

CASES = ("greeting", "stop", "groove", "walk", "dash", "point", "trick", "flip")
PARTS = ("right_arm", "left_arm", "right_leg", "left_leg", "torso", "head")


def input_frames(folder, name, source=None):
    reference = Take(source if source is not None else load(ROOT / "examples" / (name + ".json")))
    track = record(reference)
    (folder / "ref").mkdir(parents=True)
    size = (round(360 * reference.aspect), 360)
    for i in range(reference.n):
        rgb = draw(reference, track, i, size)
        if not cv2.imwrite(str(folder / "ref" / f"{i + 1:04d}.jpg"), rgb):
            raise OSError("Cannot write the benchmark frames")
    # A fixture, never a decision on someone else's production.
    story.init(folder).write_text(
        "# Automated test fixture\n\n## Story\n\nRecover the motion in the " + name + " example.\n"
    )
    story.record(folder, "Test fixture only")
    base = dict(fps=reference.fps, frames=reference.n)
    write(
        folder / "study.json",
        dict(
            **base,
            cuts=sorted(reference.cuts - {1}),
            picture=list(size),
            stills=[],
            clip=dict(file="test-frames", **base, start=0.0, end=reference.duration),
        ),
    )
    write(
        folder / "motion.json",
        dict(
            **base,
            name="Recovered",
            mode=reference.mode,
            aspect=reference.aspect,
            actors={"Lead": {"keys": {"1": {}}}},
            beats=[],
            events={},
            shots=[],
            source={"file": "study.json", "use": "match"},
        ),
    )
    return reference


def positions(t, part):
    role = next(iter(t.actors))
    return np.array(
        [
            project(m, v, t.aspect, t.pose(role + "." + part, i))[:2]
            for i, (m, v) in enumerate(t.camera)
        ]
    )


def supports(source, actual):
    """Measure drift on the originally authored support intervals.

    Compare the same local sole corner with the authored one. Remove the common origin.
    Each stage uses local +Y forward and its ground plane at Z = 0.
    """
    from space import point, sole

    rig = next(iter(source.actors.values()))
    if rig.stride is None:
        return []
    role = next(iter(actual.actors))
    reference = next(iter(source.poses.values()))
    shift = actual.poses[role][0]["torso"][:3, 3] - reference[0]["torso"][:3, 3]
    spans = []
    stride = rig.stride
    for leg in ("right_leg", "left_leg"):
        for f in range(1, source.n + 1):
            if hasattr(stride, "phase"):
                held = stride.phase(f, leg) <= stride.stance
            else:
                held = stride.segment(f, leg)[0] is not None
            if not held:
                continue
            if not spans or spans[-1][0] != leg or spans[-1][2] != f - 1:
                spans.append([leg, f, f])
            else:
                spans[-1][-1] = f
    loads = []
    for leg, first, last in spans:
        prints = []
        ground = []
        for i in range(first - 1, last):
            expected, block = reference[i][leg], actual.poses[role][i][leg]
            pivot = tuple(0.5 if x < 0 else -0.5 for x in expected[2, :2]) + (-1,)
            prints.append(point(block, pivot) - point(expected, pivot) - shift)
            ground.append(abs(sole(block) - sole(expected) - shift[2]))
        travel = np.max(np.linalg.norm(prints, axis=1))
        loads.append(
            dict(
                part=leg,
                first=first,
                last=last,
                drift=float(travel),
                floor=float(max(ground)),
            )
        )
    return loads


def transforms(src, folder):
    """Save the original six rigid matrices and camera in Z-up recording coordinates."""
    import math

    actor = next(iter(src.poses.values()))
    blocks = {
        key: dict(
            at=[row[key][:3, 3].tolist() for row in actor],
            turn=[row[key][:3, :3].flatten().tolist() for row in actor],
        )
        for key in PARTS
    }
    cam = [
        [*m[:3, 3].tolist(), *m[:3, :3].flatten().tolist(), 2 * math.tan(math.radians(angle) / 2)]
        for m, angle in src.camera
    ]
    path = folder / "samples.json"
    write(
        path,
        dict(
            first=1,
            last=src.n,
            fps=src.fps,
            wide=src.aspect,
            cuts=sorted(src.cuts),
            cam=cam,
            roles={"Lead": blocks},
        ),
    )
    return path


def run(name, folder, source=None):
    src = input_frames(folder, name, source)
    opts = parser().parse_args(["block", str(folder), "--recording", str(transforms(src, folder))])
    with redirect_stdout(io.StringIO()):
        solve(opts)
    dst = folder / "blocked"
    observed = load(dst / "observations/points.json")
    actual = Take(load(dst / "motion.json"))
    qa = judge(actual)
    if (actual.n, actual.fps, actual.cuts) != (src.n, src.fps, src.cuts):
        raise ValueError("Reference clock changed")
    stats = {}
    for key in PARTS:
        expected = positions(src, key)
        played = positions(actual, key)
        # Include hidden or missed joints. There is a played block for every frame.
        delta = (expected - played) * [src.aspect, 1.0]
        gap = np.linalg.norm(delta, axis=1)
        step = np.linalg.norm(np.diff(delta, axis=0), axis=1)
        valid = [i for i in range(len(step)) if i + 2 not in src.cuts]
        stats[key] = dict(
            median=float(np.median(gap)),
            p90=float(np.percentile(gap, 90)),
            max=float(gap.max()),
            frame=int(gap.argmax() + 1),
            step90=float(np.percentile(step[valid], 90)) if valid else None,
        )
    contacts = supports(src, actual)
    return dict(
        frames=src.n,
        observations=len(observed["frames"]),
        source="world transforms",
        contacts=contacts,
        parts=stats,
        errors=qa["errors"],
        warnings=qa["warnings"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cases",
        nargs="*",
        metavar="EXAMPLE",
        help="Default: greeting, stop, groove. Other single actors: walk, dash, point, trick, flip",
    )
    p.add_argument("--out", type=Path, help="New JSON report outside the temporary test folders")
    args = p.parse_args()
    selected = args.cases or ["greeting", "stop", "groove"]
    if set(selected) - set(CASES):
        p.error("Choose from " + ", ".join(CASES))
    results = {}
    print("Measured recording round trip. Endpoint errors in picture heights over all frames.")
    print(
        "Example    observed  median R hand  L hand  R foot  L foot   torso    head  errors  looks"
    )
    with TemporaryDirectory(prefix="r6-bench-") as temp:
        for i, name in enumerate(selected):
            try:
                r = run(name, Path(temp) / str(i))
            except ValueError as exc:
                print(name, "unresolved:", exc)
                results[name] = {"failure": str(exc)}
                continue
            results[name] = r
            values = [r["parts"][k]["median"] for k in PARTS]
            print(
                f"{name:<10} {r['observations']:>3}/{r['frames']:<3}       "
                + " ".join(f"{x:>6.2%}" for x in values)
                + f" {r['errors']:>6} {r['warnings']:>6}",
                flush=True,
            )
    for name, r in results.items():
        if r.get("contacts"):
            contacts = r["contacts"]
            drift = max(row["drift"] for row in contacts)
            floor = max(row["floor"] for row in contacts)
            print(
                f"{name:<10}  {len(contacts)} source supports, max pivot difference {drift:.5f}, sole height error {floor:.5f} studs"
            )
    if args.out:
        with args.out.open("x", encoding="utf8") as out:
            json.dump(results, out, indent=2, allow_nan=False)
            out.write("\n")
    return (
        1
        if any(
            "failure" in r or r["errors"] or any(part["max"] > 1e-4 for part in r["parts"].values())
            for r in results.values()
        )
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
