"""One local articulated recording to a fresh, editable six-block performance."""

import hashlib
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import shutil

import cv2
import numpy as np

import bvh_reader
from capture_rig import fit
from capture_view import choose
from capture_support import measure, smooth, unit, intervals
from direct_review import draw, note, BG
from motion_evidence import JOINTS
from played_arc import HALVES, LIMBS, SIGNS
from recorded_motion import channels
from reference_block import read, write
import story

WIDE = 16 / 9
FOV = 33.0


def lens(poses, source, yaw, fps, tripod=False):
    """Frame the performer and the articulated source with constant focal length."""
    n = len(poses)
    if not np.isfinite(yaw) or abs(yaw) > 360:
        raise ValueError("Specify camera yaw in degrees between -360 and 360")
    a = math.radians(yaw)
    back = unit(np.array([math.sin(a), math.cos(a), 0.14]))
    right = unit(np.cross([0, 0, 1.0], back))
    basis = np.column_stack([right, np.cross(back, right), back])
    clouds = [source]
    for j, part in enumerate(("torso", "head", *LIMBS)):
        c, r = (np.stack([p["parts"][part][i] for p in poses.values()]) for i in range(2))
        clouds.append(SIGNS * HALVES[j] @ r.swapaxes(1, 2) + c[:, None])
    points = np.concatenate(clouds, axis=1)
    centre = 0.5 * (points.min((0, 1)) + points.max((0, 1)))
    aim = np.tile(centre, (n, 1))
    if not tripod:
        # A small leap or a fall needs a stable horizon. Track sustained
        # travel, never the per-frame height of the head or a raised arm.
        focus = smooth(source[:, 0], 0.32, fps)
        extent = np.ptp(focus, axis=0)
        travel = float(np.linalg.norm(extent[:2]))
        weight = np.clip(
            (np.array([travel, travel, extent[2]]) - [3.0, 3.0, 4.0]) / [4.8, 4.8, 4.0], 0, 1
        )
        weight = weight**2 * (3 - 2 * weight)
        # Keep the largest excursion balanced on either side of the frame.
        pan = weight * focus
        relative = points - pan[:, None]
        aim = pan + 0.5 * (relative.min((0, 1)) + relative.max((0, 1)))
    local = (points - aim[:, None]) @ basis
    margin = np.maximum(abs(local[:, :, 0]) / WIDE, abs(local[:, :, 1])) / 0.80
    distance = max(5.0, float(np.max(local[:, :, 2] + margin / math.tan(math.radians(0.5 * FOV)))))
    eye = aim + back * distance
    q = (source - eye[:, None]) @ basis
    screen = q[:, :, :2] / (-2 * q[:, :, 2:3] * math.tan(math.radians(0.5 * FOV)))
    cameras = np.c_[eye, aim, np.full(n, FOV), np.zeros(n)]
    return {str(i + 1): row.round(7).tolist() for i, row in enumerate(cameras)}, screen, q[:, :, 2]


def reference(folder, role, screen, depth, names):
    """Project the actual measured joints separately from R6 to avoid circular labels."""
    ref = folder / "ref"
    ref.mkdir()
    frames = {}
    for i, q in enumerate(screen):
        canvas = np.full((360, 640, 3), BG, np.uint8)
        body = np.full((len(JOINTS), 2), np.nan)
        body[: len(q)] = q
        for j in (15, 16):
            if JOINTS[j] not in names:
                body[j] = np.nan
        draw(canvas, body, [360, -360], [320, 180], np.pad(depth[i], (0, len(body) - len(q))))
        note(canvas, f"BVH   F{i + 1:04d}")
        if not cv2.imwrite(str(ref / f"{i + 1:04d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError("Could not store an articulated source frame")
        uv = {
            JOINTS[j]: (v / [WIDE, -1.0] + 0.5).round(7).tolist()
            for j, v in enumerate(body)
            if np.all(np.isfinite(v))
        }
        frames[str(i + 1)] = dict(method="bvh", detector="bvh", uv=uv)
    return dict(
        role=role, frames=frames, cuts=[1], pins=[1, len(screen)], holds=[], canvas=[1.0, 1.0]
    )


def spine_targets(source, cameras, contacts, grounded):
    """Project an R6-length target from human hip and shoulder markers alone.

    The six-block chest runs two studs. A shoulder midpoint from a BVH can
    be less than one stud above the hip. Preserve its direction, rebasing
    the length around the Classic rig's hip. In a hand balance the pelvis
    also needs room for the longer inverted spine above the supporting arms.
    Never read the candidate blocks when measuring this target.
    """
    hip, top = source[:, 0], source[:, 1]
    axis = unit(top - hip)
    bottom = hip + 0.175 * (np.array([0.0, 0.0, 1.0]) - axis)
    if grounded:
        extra = np.maximum(0.0, 2.0 - np.linalg.norm(top - hip, axis=1))
        balance = np.max(contacts[:, 2:], axis=1) * (1.0 - np.max(contacts[:, :2], axis=1))
        bottom[:, 2] += np.clip(-axis[:, 2] * 1.8, 0, 1) * balance * extra
        # A recumbent torso needs room for its half width.
        shoulder = unit(source[:, 3] - source[:, 6])
        front = unit(np.cross(axis, shoulder))
        side = np.cross(front, axis)
        extent = np.abs(axis[:, 2]) + np.abs(side[:, 2]) + 0.5 * np.abs(front[:, 2])
        bottom[:, 2] = np.maximum(bottom[:, 2], extent - axis[:, 2])
    camera = np.array([cameras[str(i + 1)] for i in range(len(hip))])
    back = unit(camera[:, :3] - camera[:, 3:6])
    right = unit(np.cross([0.0, 0.0, 1.0], back))
    basis = np.stack([right, np.cross(back, right), back], axis=-1)
    pair = np.stack([bottom, bottom + 2.0 * axis], axis=1)
    local = (pair - camera[:, None, :3]) @ basis
    depth = -2.0 * local[:, :, 2:3] * np.tan(np.radians(camera[:, 6:7, None] * 0.5))
    if np.any(depth <= 0.01):
        raise ValueError("The chest target crossed the camera")
    return (local[:, :, :2] / depth / [WIDE, -1.0] + 0.5).round(7).tolist()


def native(folder, opts, role, n, rows, cameras, info, pins, targets, path):
    import candidate

    shutil.copyfile(Path(opts.cast).resolve(strict=True), folder / "cast.blend")
    shots = [dict(first=1, cameras=cameras)]
    source = candidate.controls(
        dict(
            role=role,
            n=n,
            fps=opts.fps,
            rows=rows,
            feet={},
            pins=sorted(pins),
            shots=shots,
            events=[],
            flights=[],
            plants=[],
            holds=[],
            free=opts.free,
            capture=path,
        )
    )
    write(folder / "observations/editable.json", source)
    (folder / "scene.py").write_text(candidate.script(**source), encoding="utf8")
    capture = info["capture"]

    def beat(f):
        tick = capture["first"] + (f - 1) * (capture["last"] - capture["first"]) / (n - 1)
        time = (tick - 1) / capture["source_fps"]
        legs = [
            e["part"]
            for e in read(folder / "observations/report.json")["plants"]
            if e["from"] <= f <= e["to"]
        ]
        support = ", ".join(legs) or "no firm plant detected"
        uv = info["frames"][str(f)]["uv"]
        hand = "right" if uv["right_wrist"][1] < uv["left_wrist"][1] else "left"
        return dict(
            frame=f,
            person=f"ref/{f:04d}.jpg",
            source=f"Local BVH {capture['file_sha256'][:12]}, source frame {tick:.3f}, {time:.4f}s",
            what=f"Follow the recorded posture. Higher wrist in this view is {hand}.",
            read=f"Inferred support on this drawing is {support}. Check the recorded arm and leg paths.",
            who=role,
        )

    write(
        folder / "plan.json",
        dict(
            way=1,
            fps=opts.fps,
            start=1,
            skip={},
            shots=[
                dict(
                    first=1,
                    last=n,
                    job="Follow the source performance.",
                    face="Check facing, support and recovery.",
                )
            ],
            poses=[beat(f) for f in sorted(pins)],
        ),
    )
    write(folder / "seen.json", dict(shots={}, ask={}, judge={}))
    write(
        folder / "review.json",
        dict(
            blend="cast.blend",
            story=True,
            who=[],
            clip="ref/%04d.jpg",
            curve_samples=max(1, min(4, (59 + opts.fps) // opts.fps)),
            inputs=["observations/points.json", "observations/skeleton.npz"],
        ),
    )
    write(
        folder / "layout.json",
        dict(
            clip="ref/%04d.jpg",
            frames={str(f): dict(spines={role: targets[f - 1]}) for f in sorted(pins)},
        ),
    )
    (folder / "brief.md").write_text(
        "# Recorded movement\n\n## Intent and references\n\nSee STORY.md and observations/points.json. The numbered reference shows the source skeleton.\n\n## Contact, continuity and cheats\n\nThe six rigid blocks preserve the recorded clock. Inspect the inferred contacts in observations/report.json.\n\n## Trigger, timing, sound and return\n\nFollow the agreed story. No unmeasured game events were added.\n",
        encoding="utf8",
    )


def portable(folder, opts, role, n, rows, cameras, pins, path):
    from take import Take

    data = dict(
        name=opts.name,
        fps=opts.fps,
        frames=n,
        mode=opts.mode,
        cadence="smooth",
        story=True,
        stage="void" if opts.free else "ground",
        actors={role: dict(keys=rows, linear=["travel"], pins=sorted(pins), capture=path)},
        shots=[dict(frame=1, label="Recorded action", linear=True, keys=cameras)],
        events={},
        beats=[],
        notes="Motion recorded with an articulated skeleton. Check palm placement, support and recovery before release.",
    )
    Take(data)
    write(folder / "motion.json", data)


def convert(opts):
    from block_options import confirm
    import candidate
    from retake import sha

    folder = Path(opts.folder).absolute()
    story.fresh(folder)
    if not 1 <= opts.fps <= 120:
        raise ValueError("Use a delivery rate of 1 to 120 fps")
    role = opts.role or candidate.DEFAULT
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}", role):
        raise ValueError("Choose a rig identifier")
    path = Path(opts.bvh).resolve(strict=True)
    if path.suffix.lower() != ".bvh" or not path.is_file():
        raise ValueError("Choose a local .bvh recording")
    if path.stat().st_size > bvh_reader.LIMIT:
        raise ValueError("Choose a recording of at most 128 MiB")
    filehash = sha(path)
    recording = bvh_reader.read(path)
    if sha(path) != filehash:
        raise ValueError("The source changed while reading")
    joint_map = read(opts.map) if opts.map else None
    samples = recording.sample(opts.fps, opts.first, opts.last, joint_map, opts.up)
    n = len(samples.xyz)
    if n > 2000:
        raise ValueError("Choose a range of up to 2,000 output frames with --first and --last")
    if candidate.CLASSIC:
        from r6 import cast_file

        cast_file(opts.cast)
    confirm(opts, True)
    original = (folder / story.FILE).read_bytes()
    stage = measure(samples, opts.floor, opts.heading, not opts.free)
    poses = fit(stage, candidate.CLASSIC, not opts.free)
    if opts.free:
        bottom = min(
            c[2] - np.abs(r[2]) @ HALVES[j]
            for p in poses.values()
            for j, name in enumerate(("torso", "head", *LIMBS))
            for c, r in [p["parts"][name]]
        )
        rise = max(0.0, 1.0 - bottom)
        stage.transform[2, 3] += rise
        for p in poses.values():
            for c, _ in p["parts"].values():
                c[2] += rise
    matrix = stage.transform
    source = samples.xyz @ matrix[:3, :3].T + matrix[:3, 3]
    turns = (matrix[:3, :3] / stage.scale) @ samples.rotations
    view = choose(poses, source, stage.weight) if opts.yaw is None else {"yaw": opts.yaw}
    yaw = view["yaw"]
    cameras, screen, depth = lens(poses, source, yaw, opts.fps, opts.tripod)
    rows, _, _ = channels(poses, candidate.CLASSIC)
    path_spec = dict(
        floor=not opts.free,
        contacts=[{key: e[key] for key in ("part", "at", "from", "to")} for e in stage.support],
        seated=[{"from": a + 1, "to": b} for a, b in intervals(stage.seated >= 0.999)],
    )
    pins = {1, n}
    for event in stage.support + path_spec["seated"]:
        pins.update((event["from"], event["to"]))
    with TemporaryDirectory(dir=folder.parent, prefix=".bvh-") as temp:
        work = Path(temp) / "take"
        o = work / "observations"
        o.mkdir(parents=True)
        info = reference(work, role, screen, depth, samples.names)
        data = o / "skeleton.npz"
        with data.open("xb") as f:
            np.savez_compressed(
                f,
                source_frame=np.linspace(samples.first, samples.last, n),
                source_seconds=np.linspace(samples.first - 1, samples.last - 1, n) * samples.period,
                xyz=source,
                rotation=turns,
                stage_from_source=matrix,
                contact_weight=stage.weight,
                stand_drop=stage.stand_drop,
            )
        info["capture"] = dict(
            format="r6-bvh-1",
            joints=bvh_reader.NAMES,
            bindings=samples.names,
            up=opts.up,
            file_sha256=filehash,
            source_fps=1.0 / samples.period,
            first=samples.first,
            last=samples.last,
            fps=opts.fps,
            scale=stage.scale,
            ground=None if opts.free else stage.scaled_floor / stage.scale,
            evidence_sha256=sha(data),
            heading=opts.heading,
            tripod=opts.tripod,
            yaw=yaw,
            automatic_view=opts.yaw is None,
            view_estimate=view,
        )
        write(o / "points.json", info)
        write(
            o / "report.json",
            dict(
                role=role,
                observed=n,
                skipped=0,
                pose_rows=n,
                plants=stage.support,
                adjustments=stage.adjustments,
                standing_offset=dict(
                    max_studs=float(np.max(stage.stand_drop)),
                    note="The fit lowers standing ankle markers toward the inferred sole. The recorded skeleton keeps its original height.",
                ),
                seated=path_spec["seated"],
                support="free" if opts.free else "measured",
                flights=[],
                source_story=hashlib.sha256(original).hexdigest(),
                notes=[
                    "Contacts are inferred. Verify the support changes, hand paths and floor in Blender."
                ],
            ),
        )
        if candidate.CLASSIC:
            targets = spine_targets(source, cameras, stage.weight, not opts.free)
            native(work, opts, role, n, rows, cameras, info, pins, targets, path_spec)
        else:
            portable(work, opts, role, n, rows, cameras, pins, path_spec)
        if original != (folder / story.FILE).read_bytes():
            raise ValueError("The story changed. Inspect it before rebuilding.")
        story.commit(work, folder)
    print(
        f"Mapped source {samples.first}–{samples.last} to {n} frames at {opts.fps} fps. {len(stage.support)} inferred supports."
    )
    print(f"Inspect {folder / 'observations/report.json'} and the numbered articulated reference.")
    if opts.build or getattr(opts, "fast", False) or getattr(opts, "render", False):
        return candidate.play(folder, opts)
    print(f'Next: r6.py {candidate.NEXT} "{folder}"')
    return 0
