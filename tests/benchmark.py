"""Hold out a performance, recover it from RGB and compare the played endpoints.

No annotated images, pose values, marker frames, 3D transforms or motion keys are
passed to the detector. The shot clock is known. Uses isolated temporary folders.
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

CASES = {
    "greeting": ["--view", "front", "--support", "stand"],
    "stop": ["--view", "right", "--travel"],
    "groove": ["--view", "front"],
    "walk": [],
    "dash": [],
    "point": [],
    "trick": [],
    "flip": [],
}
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
    """Reveal the original load windows only AFTER solving, even for a missed contact.

    Measure the footprint under the played block. Changing from the back to
    the front edge during roll should not count as a full stud of sliding.
    Each stage uses local +Y forward and its ground plane at Z = 0.
    """
    from space import inverse, point, sole

    rig = next(iter(source.actors.values()))
    if rig.stride is None:
        return []
    role = next(iter(actual.actors))
    local = inverse(actual.actors[role].stage)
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
        for row in actual.poses[role][first - 1 : last]:
            block = local @ row[leg]
            edge = 0.5 if block[2, 1] < 0 else -0.5
            prints.append(point(block, (0, edge, -1)) - [0, edge, 0])
            ground.append(abs(sole(block)))
        travel = np.ptp(prints, axis=0)
        loads.append(
            dict(
                part=leg,
                first=first,
                last=last,
                drift=float(np.linalg.norm(travel)),
                floor=float(max(ground)),
            )
        )
    return loads


def contact_timing(windows, actual):
    """Count the ticks spent on the wrong side of a planted-to-free transition."""
    if not windows:
        return None
    source = {(v["part"], f) for v in windows for f in range(v["first"], v["last"] + 1)}
    actor = next(iter(actual.actors.values()))
    inferred = {(leg, f) for leg, a, b, _, _ in actor.plants for f in range(a, b + 1)}
    inferred.update((leg, f) for leg in actor.fixed for f in range(1, actual.n + 1))
    return dict(
        expected=len(source),
        matched=len(source & inferred),
        missed=sorted(source - inferred),
        extra=sorted(inferred - source),
    )


def run(name, folder, automatic=False, source=None):
    src = input_frames(folder, name, source)
    flags = [] if automatic else CASES[name]
    opts = parser().parse_args(["block", str(folder), "--detector", "r6", *flags])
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
        flags=flags,
        contacts=contacts,
        support_timing=contact_timing(contacts, actual),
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
    p.add_argument(
        "--automatic", action="store_true", help="Remove the camera-side, travel and support hints"
    )
    p.add_argument("--out", type=Path, help="New JSON report outside the temporary test folders")
    args = p.parse_args()
    selected = args.cases or ["greeting", "stop", "groove"]
    if set(selected) - CASES.keys():
        p.error("Choose from " + ", ".join(CASES))
    results = {}
    print("Picture heights as percentages. All frames, including occluded joints.")
    print(
        "Example    observed  median R hand  L hand  R foot  L foot   torso    head  errors  looks"
    )
    with TemporaryDirectory(prefix="r6-bench-") as temp:
        for i, name in enumerate(selected):
            try:
                r = run(name, Path(temp) / str(i), args.automatic)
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
                f"{name:<10}  {len(contacts)} source supports, max pivot drift {drift:.5f}, sole height error {floor:.5f} studs"
            )
            clock = r["support_timing"]
            print(
                f"            {clock['matched']}/{clock['expected']} loaded ticks, {len(clock['extra'])} extra ticks"
            )
    if args.out:
        with args.out.open("x", encoding="utf8") as out:
            json.dump(results, out, indent=2, allow_nan=False)
            out.write("\n")
    return 1 if any("failure" in r or r["errors"] for r in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
