"""Full-resolution motion evidence for an animator. No generation of approvals or unseen facts."""

from dataclasses import dataclass

import numpy as np

from played_arc import LIMBS, TIPS, length, spans

JOINTS = (
    "hip neck head right_shoulder right_elbow right_wrist left_shoulder left_elbow left_wrist "
    "right_hip right_knee right_ankle left_hip left_knee left_ankle right_toe left_toe "
    "right_heel left_heel right_palm left_palm"
).split()
ENDS = [5, 8, 11, 14]
# Lengths and orientations are in an estimated frame of reference. A line
# segment alone cannot determine twist about that segment.
SEGMENTS = (
    (0, 1),
    (1, 2),
    (3, 4),
    (4, 5),
    (6, 7),
    (7, 8),
    (9, 10),
    (10, 11),
    (12, 13),
    (13, 14),
    (11, 15),
    (14, 16),
    (11, 17),
    (14, 18),
    (5, 19),
    (8, 20),
)
LINES = (*SEGMENTS, (3, 6), (9, 12), (1, 3), (1, 6), (0, 9), (0, 12))


def shots(cut):
    starts = np.flatnonzero(cut)
    if not len(starts) or starts[0] != 0:
        raise ValueError("Missing first shot")
    return zip(starts, [*starts[1:], len(cut)])


def normalized(x):
    size = length(x)[..., None]
    return np.divide(x, size, out=np.full_like(x, np.nan, dtype=float), where=size > 1.0e-6)


def rate(x, time, cut):
    """One-sided at an observed boundary. Never differentiate across a cut or gap."""
    if (
        len(x) != len(time)
        or len(x) != len(cut)
        or not np.all(np.isfinite(time))
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Expected a strictly increasing source clock")
    result = np.full_like(x, np.nan, dtype=float)
    if len(x) < 2:
        return result
    ok = np.isfinite(x).all(axis=-1)
    valid = ok[1:] & ok[:-1] & ~cut[1:].reshape((-1,) + (1,) * (ok.ndim - 1))
    diff = np.diff(x, axis=0) / np.diff(time).reshape((-1,) + (1,) * (x.ndim - 1))
    result[:-1][valid] = diff[valid]
    result[1:][valid] = diff[valid]
    if len(time) > 2:
        t = (np.diff(time)[:-1] / (time[2:] - time[:-2])).reshape((-1,) + (1,) * (x.ndim - 1))
        central = (1.0 - t) * diff[:-1] + t * diff[1:]
        both = valid[1:] & valid[:-1]
        result[1:-1][both] = central[both]
    return result


def orient(right, vertical):
    up = normalized(vertical)
    forward = normalized(np.cross(up, right))
    return np.stack([np.cross(forward, up), forward, up], -1)


def facing(x):
    up = x[:, 1] - x[:, 0]
    return np.stack([orient(x[:, 9] - x[:, 12], up), orient(x[:, 3] - x[:, 6], up)], axis=1)


def segment_axes(x):
    """Right-handed guide frames using the bend plane. Leave axial ambiguity explicit."""
    out = np.full((len(x), len(SEGMENTS), 3, 3), np.nan)
    body = facing(x)
    out[:, 0] = body[:, 1]
    out[:, 1] = orient(body[:, 1, :, 0], x[:, 2] - x[:, 1])
    for j, (a, m, b) in enumerate(((3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14))):
        upper = x[:, a] - x[:, m]
        lower = x[:, m] - x[:, b]
        pole = np.cross(normalized(upper), normalized(lower))
        pole[length(pole) < 0.08] = np.nan
        out[:, 2 + 2 * j] = orient(pole, upper)
        out[:, 3 + 2 * j] = orient(pole, lower)
    for j, (a, b) in enumerate(SEGMENTS[10:], 10):
        out[:, j] = orient(body[:, int(j >= 14), :, 0], x[:, a] - x[:, b])
    return out


def local_points(info, b):
    uv = np.full((b.count, len(JOINTS), 2), np.nan)
    measured = np.zeros(uv.shape[:2], bool)
    fixed = measured.copy()
    normalized_scale = np.array([b.refs.aspect, -1.0]) * np.asarray(info.get("canvas", [1.0, 1.0]))
    for k, d in info["frames"].items():
        i = int(k) - 1
        for j, name in enumerate(JOINTS):
            if name not in d["uv"]:
                continue
            uv[i, j] = (np.asarray(d["uv"][name])[:2] - 0.5) * normalized_scale
            measured[i, j] = name not in d.get("discounted", {})
            fixed[i, j] = name in d.get("corrected", {}) or d["method"] == "marks"
    return uv, measured, fixed


def infer_m11(info, b, uv, seen, reader=None):
    from motion_prior import Motion, windows, probability

    model = reader if reader is not None else Motion()
    suggested = np.full_like(uv, np.nan)
    raw = np.full((*uv.shape[:2], 3), np.nan)
    scores = np.full((b.count, 4), np.nan)
    support = np.full((b.count, 2), np.nan)
    data = {int(f): d for f, d in info["frames"].items()}
    for a, e in shots(b.refs.cut):
        group = {
            f: data[f]
            for f in range(a + 1, e + 1)
            if f in data
            and data[f]["method"] == "2d"
            and {"hip", "neck"} <= set(data[f]["uv"])
            and not data[f].get("rigid")
            and not b.refs.r6[f - 1]
        }
        if not group:
            continue
        packed = windows(group, b.refs.aspect, info.get("holds", []))
        if packed is None:
            continue
        x, h, pts = packed
        pred = model.run(x)[:, 16]
        q = pred[:, :45].reshape(-1, 15, 3).copy()
        q[:, :, :2] += pts[:, :, :2]
        q -= q[:, :1].copy()
        canvas = np.array(info.get("canvas", [1.0, 1.0]))
        for f in group:
            i = f - 1
            j = f - min(group)
            suggested[i, :15] = q[j, :, :2] * h * canvas + uv[i, 0]
            raw[i, :15] = q[j] * h * np.r_[canvas, canvas[1]]
            scores[i] = probability(pred[j, 83:87])
            support[i] = probability(pred[j, 75:77])
    img = uv.copy()
    img[~seen] = suggested[~seen]
    return raw, img, suggested, scores, support


def lift(b, image, relative):
    """Align a relative depth proposal to the observed lens. Never use it as measured world motion."""
    w = b.p[:, 0, :3, 3] - b.p[:, 0, :3, 2]
    origin = b.lens[:, :3, 3]
    r = b.lens[:, :3, :3]
    hip_distance = np.sum((origin - w) * r[:, :, 2], axis=1)
    angle = 2 * np.tan(0.5 * np.radians(b.fov))
    depth = relative[:, :, 2] * ((angle * hip_distance)[:, None])
    distance = hip_distance[:, None] - depth
    distance[distance <= 0.05] = np.nan
    plane = image * (distance * angle[:, None])[..., None]
    local = np.concatenate([plane, -distance[..., None]], axis=2)
    return local @ r.swapaxes(1, 2) + origin[:, None]


def anomalies(uv, seen, b):
    """Review hints, including the easy-to-miss case where playback copied a bad observation."""
    hints = []

    def flag(mask, part, reason):
        for a, e in spans(mask):
            hints.append(dict(part=part, first=a, last=e, check=reason))

    for j, name in enumerate(TIPS):
        joint = ENDS[j]
        p = uv[:, joint]
        ok = seen[:, joint]
        flag(~ok, name, "no reliable image point")
        flag((b.distance[:, j] > 0.22) & ok, name, "check the played tip against the source")
        if b.count < 3:
            continue
        delta = np.diff(p, axis=0)
        before, after = delta[:-1], delta[1:]
        mask = ok[:-2] & ok[1:-1] & ok[2:] & ~b.refs.cut[1:-1] & ~b.refs.cut[2:]
        back = np.sum(before * after, axis=1) < -0.55 * length(before) * length(after)
        far = np.minimum(length(before), length(after)) > 0.45 * np.maximum(0.06, b.height[1:-1])
        flag(np.r_[False, mask & back & far, False], name, "reversal, impact or identity change")
    return sorted(hints, key=lambda v: (v["first"], v["part"], v["check"]))


@dataclass
class EvidenceTrack:
    arrays: dict
    details: dict

    def save(self, folder):
        from reference_block import write

        with (folder / "trajectory.npz").open("xb") as out:
            np.savez_compressed(out, **self.arrays)
        write(folder / "index.json", self.details)


def measure(info, b, guide="m11", reader=None):
    """Positions, velocities, rotations, support, confidence and provenance on one frame index."""
    uv, seen, fixed = local_points(info, b)
    time = np.arange(b.count, dtype=np.float64) / b.refs.fps
    cut = b.refs.cut
    raw = np.full((*uv.shape[:2], 3), np.nan)
    image, suggested = uv.copy(), np.full_like(uv, np.nan)
    confidence = np.full((b.count, 4), np.nan)
    support = np.full((b.count, 2), np.nan)
    recorded = {}
    if guide == "bvh":
        from retake import sha

        capture = info["capture"]
        if (
            capture.get("format") != "r6-bvh-1"
            or sha(reader) != capture["evidence_sha256"]
            or capture["joints"] != JOINTS[:17]
        ):
            raise ValueError("Mismatched articulated evidence")
        with np.load(reader, allow_pickle=False) as data:
            world = np.full_like(raw, np.nan)
            if data["xyz"].shape != (b.count, 17, 3) or data["rotation"].shape != (
                b.count,
                17,
                3,
                3,
            ):
                raise ValueError("Recorded skeleton is on a different clock")
            world[:, :17] = data["xyz"]
            world[~seen] = np.nan
            recorded = dict(
                capture_basis=data["rotation"],
                source_seconds=data["source_seconds"],
                source_frame=data["source_frame"],
                contact_weight=data["contact_weight"],
            )
            # Express the recorded offsets in the current reference lens for the side panel.
            hip = world[:, 0]
            distance = np.sum((b.lens[:, :3, 3] - hip) * b.lens[:, :3, 2], axis=1)
            scale = 2 * distance * np.tan(np.radians(0.5 * b.fov))
            if np.any(scale <= 0.01):
                raise ValueError("Recording crossed the camera")
            raw = ((world - hip[:, None]) @ b.lens[:, :3, :3]) / scale[:, None, None]
            suggested = image.copy()
    elif guide == "m11":
        raw, image, suggested, confidence, support = infer_m11(info, b, uv, seen, reader)
    elif guide == "rtmw3d" and reader is not None:
        raw, image, suggested, confidence, support = reader(info, b, uv, seen)
        image[fixed] = uv[fixed]
    elif guide != "off":
        raise ValueError("Choose off, m11 or the optional RTMW3D reader")
    if guide != "bvh":
        world = lift(b, image, raw)
    vel = rate(world, time, cut)
    camera_v = rate(uv, time, cut)
    measured_blocks = b.p.copy()
    solved = b.ends.copy()
    valid = np.isfinite(world).all(-1)
    segments = np.stack([world[:, e] - world[:, a] for a, e in SEGMENTS], axis=1)
    heading = facing(world)
    # The pelvis relative to the left and right ankles is a balance cue.
    # It does not measure normal force or pressure on either foot.
    offset = world[:, 0:1, :2] - world[:, [11, 14], :2]
    v = rate(solved, time, cut)
    result = dict(
        time=time,
        frame=np.arange(b.count) + 1,
        cut=cut,
        hold=b.refs.hold,
        image=uv,
        seen=seen,
        corrected=fixed,
        velocity_image=camera_v,
        acceleration_image=rate(camera_v, time, cut),
        suggestion=suggested,
        guide_relative=raw,
        guide_projected=image,
        guide_world=world,
        valid=valid,
        guide_orientation=heading,
        bone_direction=normalized(segments),
        bone_basis=segment_axes(world),
        velocity=vel,
        acceleration=rate(vel, time, cut),
        pelvis_to_support=offset,
        guide_reliability=confidence,
        guide_support=support,
        lens=b.lens,
        fov=b.fov,
        played=measured_blocks,
        played_tips=solved,
        played_tip_velocity=v,
        played_tip_acceleration=rate(v, time, cut),
        played_screen=b.xy,
        played_bottom=b.sole[:: b.grid],
        constrained_support=b.refs.support,
        protected=b.refs.lock,
        planned_air=b.refs.air,
    )
    details = dict(
        format="r6-trajectory-1",
        guide=guide,
        frames=b.count,
        fps=b.refs.fps,
        joints=JOINTS,
        segments=[[JOINTS[a], JOINTS[e]] for a, e in SEGMENTS],
        parts=["torso", "head", *LIMBS],
        tips=list(TIPS),
        orientation=["pelvis", "chest"],
        guide_frames=int(valid[:, 0].sum()),
        guide_intervals=spans(valid[:, 0]),
        cuts=sorted(b.refs.cuts),
        holds=info.get("holds", []),
        review=anomalies(uv, seen, b),
        notes=[
            "Guide motion is estimated in the fitted camera. Absolute depth, force and axial twist are unknown.",
            "Use seen and corrected to distinguish image measurements from model output. Missing numeric values are NaN.",
            "Time is in seconds on the delivery clock. World positions use studs. Image XY uses picture height from centre with positive Y up.",
            "An abrupt reversal may be intentional. Inspect each interval before moving an anchor.",
        ],
    )
    if guide == "bvh":
        result.update(recorded)
        details["capture"] = info["capture"]
        details["notes"][0] = (
            "Guide positions come from a local recording in aligned stage units. Contact and support remain estimates."
        )
    if guide == "rtmw3d" and getattr(reader, "raw", None) is not None:
        result["raw_wholebody"] = reader.raw
        result["regions"] = reader.regions
        details["raw_columns"] = ["u", "v", "z_bin", "x_peak", "y_peak", "z_peak"]
    result["image_difference"] = length(suggested[:, ENDS] - uv[:, ENDS])
    result["arm_leg_contact"] = b.sole[:: b.grid, 2:] < 0.025
    result["quarter_time"] = np.arange(len(b.world)) / (b.grid * b.refs.fps)
    for j, name in enumerate(TIPS):
        for a, e in spans(
            (result["image_difference"][:, j] > 0.35 * np.maximum(0.085, b.height))
            & seen[:, ENDS[j]]
        ):
            details["review"].append(
                dict(part=name, first=a, last=e, check="image and guide disagree")
            )
    for j, part in [(0, "wrists"), (2, "ankles")]:
        for a, e in spans(length(suggested[:, ENDS[j]] - suggested[:, ENDS[j + 1]]) < 0.018):
            details["review"].append(
                dict(part=part, first=a, last=e, check="overlap or identical guide points")
            )
    details["review"].sort(key=lambda v: (v["first"], v["part"]))
    return EvidenceTrack(result, details)
