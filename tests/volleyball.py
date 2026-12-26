"""Repeat a single-subject study on the original Commons file. No network access."""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deliver import export_clip, check_clip
from inspect_motion import judge
from measure_playback import NAMES, score
from r6 import parser
from reference_block import solve
import story
from take import Take, load, write

CASES = {
    "serve": dict(
        sha="b7f853aeeb8d715f9fcf7b38a795c7752b742f6b623d00d11f63ec0877acc3b5",
        ticks=range(81, 131),
        crop=(1170, 56, 1920, 856),
        box=(0.449, 0.234, 1, 0.873),
        view="left",
        stances=[("left", 2, 12), ("right", 15, 21), ("left", 29, 34)],
    ),
    "second": dict(
        sha="b8d7c63c65598276306ab7e652a3fd0545013773217dd9374d09988a38806b16",
        ticks=range(10, 55),
        crop=(0, 300, 830, 1080),
        box=(0, 0.19, 0.94, 0.995),
        view="right",
        stances=[("left", 1, 8), ("right", 13, 18), ("left", 18, 21), ("left", 39, 43)],
    ),
    "pass": dict(
        sha="c56987bd7fe78fcd37d8b358415e6709d165e88841cec17887d487bc81febeb9",
        ticks=range(392, 558, 5),
        crop=(920, 390, 2150, 1890),
        box=(0.181, 0.248, 0.748, 0.992),
        view="back",
        stances=[("left", 3, 8), ("right", 4, 20), ("left", 24, 29)],
    ),
}


def prepare(folder, source, spec):
    sha = hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            sha.update(chunk)
    if sha.hexdigest() != spec["sha"]:
        raise ValueError("Use the original WebM for this study. See references/human-benchmark.md")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "ref").mkdir()
    left, top, right, bottom = spec["crop"]
    size = (2 * round(288 * (right - left) / (bottom - top)), 576)
    reader = cv2.VideoCapture(str(source))
    try:
        ticks = spec["ticks"]
        for frame in range(ticks[-1] + 1):
            if not reader.grab():
                raise OSError(f"Missing source frame {frame}")
            if frame not in ticks:
                continue
            ok, image = reader.retrieve()
            if not ok:
                raise OSError(f"Cannot decode frame {frame}")
            pic = cv2.resize(image[top:bottom, left:right], size, interpolation=cv2.INTER_AREA)
            path = folder / "ref" / f"{ticks.index(frame) + 1:04d}.jpg"
            if not cv2.imwrite(str(path), pic, [cv2.IMWRITE_JPEG_QUALITY, 97]):
                raise OSError(path)
    finally:
        reader.release()
    clock = dict(fps=24, frames=len(ticks))
    write(
        folder / "study.json",
        dict(
            **clock,
            cuts=[],
            picture=list(size),
            stills=[],
            clip=dict(file="test-frames", **clock, start=0.0, end=len(ticks) / 24),
        ),
    )
    write(
        folder / "motion.json",
        dict(
            **clock,
            name="Study",
            mode="both",
            aspect=size[0] / size[1],
            actors={"Lead": {"keys": {"1": {}}}},
            beats=[],
            events={},
            shots=[],
            source={"file": "study.json", "use": "match"},
        ),
    )
    story.init(folder).write_text(
        "# Test fixture\n\n## Story\n\nMeasure the actor's timing and contact with the floor.\n",
        encoding="utf-8",
    )
    story.record(folder, "Open benchmark fixture only")
    return size


def background(folder, case):
    """Median displacement on the distant stands or roofs, measured outside the actor."""
    prev = None
    result = []
    for path in sorted((folder / "ref").glob("*.jpg")):
        frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if prev is None:
            prev = frame
            continue
        mask = np.zeros_like(frame)
        if case == "serve":
            mask[:245] = 1
            mask[:, :160] = 1
        elif case == "second":
            mask[:119] = 1
        else:
            mask[:154] = 1
            mask[:, 355:] = 1
        p = cv2.goodFeaturesToTrack(prev, 240, 0.009, 7, mask=mask)
        value = None
        if p is not None:
            q, forward, err = cv2.calcOpticalFlowPyrLK(
                prev, frame, p, None, winSize=(31, 31), maxLevel=3
            )
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(
                frame, prev, q, None, winSize=(31, 31), maxLevel=3
            )
            ok = (
                (forward.ravel() > 0)
                & (reverse.ravel() > 0)
                & (np.linalg.norm((back - p)[:, 0], axis=1) < 1.5)
                & (err.ravel() < 35)
            )
            vectors = (q - p)[ok, 0]
            if len(vectors) >= 10:
                good = np.linalg.norm(vectors - np.median(vectors, axis=0), axis=1) < 4.5
                if good.mean() > 0.55:
                    value = (np.median(vectors[good], axis=0) / frame.shape[0]).tolist()
        result.append(value)
        prev = frame
    return result


def labels(case, size):
    import volleyball_labels

    points = [
        {k: p for k, p in zip(NAMES, row) if p is not None}
        for row in getattr(volleyball_labels, case.upper())
    ]
    result = dict(fps=24, picture=list(size), stances=CASES[case]["stances"], points=points)
    if case == "serve":
        result["strike"] = ["right_wrist", 42, 36, 47]
    if case == "second":
        result["strike"] = ["right_wrist", 30, 23, 35]
    return result


def run(case, file, folder, automatic=False, human_model=None):
    spec = CASES[case]
    size = prepare(folder, file, spec)
    args = ["block", str(folder)]
    if not automatic:
        args.extend(
            [
                "--detector",
                "human",
                "--box",
                ",".join(map(str, spec["box"])),
                "--view",
                spec["view"],
            ]
        )
    if human_model:
        args.extend(["--human-model", human_model])
    opts = parser().parse_args(args)
    start = time.perf_counter()
    solve(opts)
    elapsed = time.perf_counter() - start
    # Only now read the held-out positions, contact intervals and camera displacement.
    expected = labels(case, size)
    expected["background"] = background(folder, case)
    write(folder / "labels.json", expected)
    dst = folder / "blocked"
    actual = Take(load(dst / "motion.json"))
    measured = load(dst / "observations/points.json")["frames"]
    result = score(actual, expected)
    quality = judge(actual)
    result.update(
        errors=quality["errors"],
        warnings=quality["warnings"],
        seconds=elapsed,
        measured=len(measured),
        detectors=sorted(set(q["detector"] for q in measured.values())),
    )
    asset = folder / "Study.rbxmx"
    asset.write_text(export_clip(actual, "Lead", "Study"), encoding="utf-8")
    try:
        result["verification"] = check_clip(actual, "Lead", asset)
    except ValueError as exc:
        result["verificationError"] = str(exc)
    write(folder / "scores.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("video", type=Path)
    ap.add_argument(
        "--out", type=Path, required=True, help="New local directory outside the repository"
    )
    ap.add_argument(
        "--automatic", action="store_true", help="Omit the detector, region and side hints"
    )
    ap.add_argument("--human-model", help="Optional explicit human reader, as in r6.py block")
    opts = ap.parse_args()
    result = run(opts.case, opts.video, opts.out, opts.automatic, opts.human_model)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["errors"] or result.get("verificationError"):
        raise SystemExit(1)
