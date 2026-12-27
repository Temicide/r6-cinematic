"""Random access to the review clock. Keep every frame, summarize before opening a range."""

import json
from pathlib import Path

import numpy as np

from motion_evidence import ENDS, JOINTS, shots
from played_arc import LIMBS, length
from recorded_motion import axes, gaze
from reference_block import read


def windows(arrays, b):
    """Index short, overlapping inspection ranges without crossing edits or resampling."""
    n = b.count
    step = max(1, round(b.refs.fps * 1.5))
    pad = max(2, round(b.refs.fps * 0.12))
    speed = length(arrays["played_tip_velocity"])
    risk = arrays["image_difference"]

    def peak(data, start, end):
        part = data[start:end]
        if not np.isfinite(part).any():
            return None
        i, j = np.unravel_index(np.nanargmax(part), part.shape)
        return dict(frame=int(start + i + 1), part=LIMBS[j], value=round(float(part[i, j]), 5))

    sections = []
    for lo, hi in shots(b.refs.cut):
        for a in range(lo, hi, step):
            e = min(hi, a + step)
            sections.append(
                dict(
                    first=int(a + 1),
                    last=int(e),
                    context=[int(max(lo, a - pad) + 1), int(min(e + pad, hi, n))],
                    fastest=peak(speed, a, e),
                    disagreement=peak(risk, a, e),
                    anchors=sorted(int(f) for f in b.refs.guard if a + 1 <= f <= e),
                )
            )
    return sections


def number(x):
    y = np.asarray(x, dtype=float)
    return y.round(6).tolist() if np.isfinite(y).all() else None


def rows(folder, first, last, parts):
    info = read(folder / "index.json")
    if info.get("format") != "r6-trajectory-1":
        raise ValueError("Use an evidence folder made by direct")
    if first is None:
        first = 1
    if last is None:
        last = first
    if not 1 <= first <= last <= info["frames"]:
        raise ValueError("Range outside playback")
    wanted = [LIMBS.index(x) for x in parts] if parts else range(4)
    canvas = np.array(info["canvas"]) * [info["aspect"], -1.0]
    if np.any(abs(canvas) < 0.001):
        raise ValueError("Invalid canvas")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        # NPZ entries are compressed. Decompress each requested channel just once.
        take = (
            "frame time played hold cut played_screen played_tip_velocity played_bottom image guide_world "
            "guide_reliability suggestion constrained_support protected velocity acceleration"
        ).split()
        a = {key: z[key] for key in take}
    if len(a["frame"]) != info["frames"] or not np.array_equal(
        a["frame"], np.arange(1, len(a["frame"]) + 1)
    ):
        raise ValueError("Evidence clock differs from its index")
    prev = None
    for i in range(last):
        p = a["played"][i]
        t = p[0, :3, :3]
        if a["cut"][i]:
            prev = None
        prev = axes(t, prev)
        if i + 1 < first:
            continue
        v = info["pivot"]
        hip = p[0, :3, 3] - v * t[:, 2] - [0.0, 0.0, 1 - v]
        result = dict(
            frame=i + 1,
            seconds=number(a["time"][i]),
            held=bool(a["hold"][i]),
            cut=bool(a["cut"][i]),
            chest=number(prev),
            look=number(gaze(p[1, :3, :3], None)),
            hip_world=number(hip),
            parts={},
        )
        for j in wanted:
            block = p[j + 2]
            end = ENDS[j]
            near = block[:3, 3] + block[:3, 2]
            seat = t.T @ (near - p[0, :3, 3]) if j < 2 else near - hip
            result["parts"][LIMBS[j]] = dict(
                direction=number(-block[:3, 2]),
                seat=number(seat),
                observed_uv=number(a["image"][i, end] / canvas + 0.5),
                guide_uv=number(a["suggestion"][i, end] / canvas + 0.5),
                played_uv=number(a["played_screen"][i, j] / canvas + 0.5),
                guide_chain={
                    JOINTS[k]: number(a["guide_world"][i, k]) for k in range(end - 2, end + 1)
                },
                response=number(a["guide_reliability"][i, j]),
                velocity=number(a["velocity"][i, end]),
                acceleration=number(a["acceleration"][i, end]),
                played_velocity=number(a["played_tip_velocity"][i, j]),
                bottom=number(a["played_bottom"][i, j + 2]),
                support=bool(a["constrained_support"][i, j]),
                automatic_lock=bool(a["protected"][i, j]),
            )
        yield result


def show(opts):
    folder = Path(opts.folder).resolve(strict=True)
    if (folder / "draft.npz").is_file() and (folder / "watch/timing.json").is_file():
        from scene_score import scene_rows

        source = scene_rows(folder, opts)
    else:
        if opts.who or opts.take or opts.quarters:
            raise ValueError(
                "Use the actor, take and subframe options with a directed scene review"
            )
        source = rows(folder, opts.first, opts.last, opts.part)
    for row in source:
        print(json.dumps(row, allow_nan=False, separators=(",", ":")))
    return 0
