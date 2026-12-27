"""Optional, local RTMW-x reader for a single subject. The session sees only a padded crop."""

from collections import Counter
import math

import cv2
import numpy as np

from landmarks import VIEW, centre, drawing, guess_view, inside

# COCO WholeBody begins with the conventional 17 body joints, in actor order.
NAMES = (
    "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder "
    "left_elbow right_elbow left_wrist right_wrist left_hip right_hip "
    "left_knee right_knee left_ankle right_ankle"
).split()
GRID = np.array([288, 384], np.float32)


def patch(image, box):
    """Map a normalized full-frame rectangle to the model grid without changing proportions."""
    h, w = image.shape[:2]
    pixels = np.array([w, h], np.float32)
    lo, hi = np.asarray(box, np.float32).reshape(2, 2) * pixels
    origin = (lo + hi) * 0.5
    extent = GRID * np.max((hi - lo) * 1.25 / GRID)
    zoom = float(GRID[0] / extent[0])
    m = np.column_stack((np.eye(2) * zoom, GRID * 0.5 - zoom * origin.astype(float)))
    tile = cv2.warpAffine(image, m, (288, 384))
    # This particular FP16 export takes floating-point normalized BGR in NCHW order.
    channels = (tile - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    return np.ascontiguousarray(channels.transpose(2, 0, 1), np.float32), (origin, extent, pixels)


def decode(x, y, rect, wrists=None):
    """Read raw SimCC maxima. A sharp peak on just one axis is insufficient."""
    if x.shape != (133, 576) or y.shape != (133, 768):
        raise ValueError("Expected RTMW-x with 133 whole-body points and 2x SimCC bins")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite RTMW predictions")
    origin, extent, pixels = rect
    indices = np.column_stack((x.argmax(1), y.argmax(1))).astype(np.float32)
    uv = (indices / (GRID * 2) * extent + origin - 0.5 * extent) / pixels
    peaks = np.stack([x.max(1), y.max(1)])
    strength = np.where(peaks.min(0) > 0, peaks.mean(0), 0)
    if wrists is not None:
        for key, point, q in zip(NAMES, uv, strength):
            if key.endswith("wrist") and q > 3.9 and inside(point, (0, 0, 1, 1)):
                # Median of the 20 finger points in the COCO WholeBody order.
                # A second region corroborates the direction. It is never used as a wrist.
                fingers = slice(113, 133) if key == "right_wrist" else slice(92, 112)
                wrists[key] = (
                    point.astype(float),
                    float(q),
                    np.median(uv[fingers], axis=0),
                    float(np.median(strength[fingers])),
                )
    named = {
        k: v.astype(float)
        for k, v, q in zip(NAMES, uv, strength)
        if q > 5.5 and inside(v, (0, 0, 1, 1)) and not k.endswith(("ear", "eye"))
    }
    if min(strength[3:5]) > 5.5:
        mid = uv[3:5].mean(axis=0)
        if inside(mid, (0, 0, 1, 1)):
            named["head"] = mid.astype(float)
    return centre(named)


def approach(rows, votes):
    """Follow a clear profile run into a turn, even if the chin vanishes during the hit."""
    if len(rows) < 14:
        return
    # A head turn alone cannot establish an approach. Require translation,
    # several narrow shoulder/hip pairs, and movement towards the nose.
    count = Counter(votes)
    lead = max(6, min(18, round(0.29 * len(rows))))
    measurements = []
    for p, aspect in rows[:lead]:
        if (
            not {
                "head",
                "nose",
                "neck",
                "hip",
                "left_shoulder",
                "right_shoulder",
                "left_hip",
                "right_hip",
            }
            <= p.keys()
        ):
            continue
        h = max(0.055, np.linalg.norm((p["neck"] - p["hip"]) * [aspect, 1]))

        def delta(a, b):
            return (p[a][0] - p[b][0]) * aspect / h

        measurements.append(
            [
                delta("nose", "head"),
                delta("nose", "neck"),
                abs(delta("left_shoulder", "right_shoulder")),
                abs(delta("left_hip", "right_hip")),
                p["hip"][0] * aspect,
                h,
            ]
        )
    if len(measurements) < max(5, 0.72 * lead):
        return
    nose, chin, shoulders, hips, path, size = np.asarray(measurements).T
    sign = 1 if np.median(nose) > 0 else -1
    credible = (nose * sign > 0.10) & (chin * sign > 0.13) & (shoulders < 0.46) & (hips < 0.36)
    if (
        credible.mean() >= 0.70
        and np.median(np.diff(path) * sign) > 0.025 * np.median(size)
        and (path[-1] - path[0]) * sign > 1.15 * np.median(size)
        and count[90 * sign] >= max(5, 0.2 * len(rows))
        and count[-90 * sign] <= 0.04 * len(rows)
    ):
        return "right" if sign > 0 else "left"


def facing(rows):
    """Vote within a shot. A turned head by itself does not make a profile."""
    votes = []
    skew = []
    for uv, aspect in rows:
        if (view := guess_view(uv, aspect)) is not None:
            votes.append(view)
        if not {"nose", "head", "left_shoulder", "right_shoulder"} <= uv.keys():
            continue
        size = np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1])
        skew.append(
            [(uv["nose"][0] - uv[q][0]) * aspect / size for q in ("head", "neck")]
            + [abs(uv["left_shoulder"][0] - uv["right_shoulder"][0]) * aspect / size]
        )
    if len(skew) >= max(4, len(rows) * 0.50):
        profile, lean, width = np.median(skew, axis=0)
        if abs(profile) > 0.122 and abs(lean) > 0.18 and profile * lean > 0 and width < 0.55:
            return "left" if profile < 0 else "right"
        # The arm can hide the chin while the player turns through a strike.
        # Require several agreeing side views and no sustained opposite turn.
        sign = 1 if profile > 0 else -1
        count = Counter(votes)
        if (
            width < 0.48
            and lean * sign > 0.09
            and np.percentile(np.asarray(skew)[:, 0] * sign, 25) > 0.105
            and count[90 * sign] >= max(5, 0.40 * len(rows))
            and count[-90 * sign] <= 0.06 * len(rows)
        ):
            return "left" if sign < 0 else "right"
    if votes:
        yaw, support = Counter(votes).most_common(1)[0]
        if support <= 0.72 * len(rows) and (entry := approach(rows, votes)):
            return entry
        if support * 100 >= len(rows) * 56:
            return next(k for k, v in VIEW.items() if v == yaw)
    return "auto"


def session(path):
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Install onnxruntime in the selected Python to read an RTMW-x .onnx file"
        ) from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    try:
        net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"Cannot open local RTMW-x weights. {exc}") from exc
    inputs = net.get_inputs()
    outputs = net.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].type != "tensor(float)"
        or inputs[0].shape[1:] != [3, 384, 288]
        or len(outputs) != 2
        or [q.shape[-1] for q in outputs] != [576, 768]
    ):
        raise ValueError("Use the 384x288 RTMW-x SimCC model with float32 input and two outputs")
    return net


def predict(net, paths, order, box, wrists=None):
    inp = net.get_inputs()[0]
    batch = inp.shape[0] if isinstance(inp.shape[0], int) else 2
    if batch not in (1, 2):
        raise ValueError("Use an RTMW-x export with a variable batch or batch size 1 or 2")
    for i in range(0, len(order), batch):
        group = order[i : i + batch]
        images = []
        frames = []
        for f in group:
            image = cv2.imread(str(paths[f]))
            if image is None:
                raise ValueError(f"Cannot open study frame {f}")
            data, frame = patch(image, box[f] if isinstance(box, dict) else box)
            images.append(data)
            frames.append(frame)
        while len(images) < batch:
            images.append(images[-1])
        try:
            x, y = net.run(None, {inp.name: np.stack(images)})
        except Exception as exc:
            raise ValueError(f"RTMW-x inference failed at frame {group[0]}. {exc}") from exc
        if len(x) != batch or len(y) != batch:
            raise ValueError("Incomplete RTMW-x batch")
        for f, a, b, frame in zip(group, x, y, frames):
            w, h = frame[2]
            yield (
                f,
                decode(a, b, frame, None if wrists is None else wrists.setdefault(f, {})),
                float(w / h),
            )


def subject_window(rows, frames):
    """Retain the same performer when an uncropped wide shot misses most torsos."""
    keys = [f for f in frames if f in rows]
    if len(keys) < max(4, len(frames) * 0.12) or len(keys) > 0.80 * len(frames):
        return None
    aspect = rows[keys[0]][1]
    scale = np.array([aspect, 1.0])
    hip = np.array([rows[f][0]["hip"] for f in keys]) * scale
    neck = np.array([rows[f][0]["neck"] for f in keys]) * scale
    heights = np.linalg.norm(hip - neck, axis=1)
    length = np.median(heights)
    if not 0.055 <= length <= 0.143 or np.ptp(heights) > 0.82 * length:
        return None
    # Require one connected subject track. Two distinct players entering
    # the camera in succession are insufficient evidence for a new crop.
    span = np.linalg.norm(np.diff(hip, axis=0), axis=1)
    if (span > length * np.minimum(1.6, 0.52 * np.diff(keys))).any():
        return None
    if (np.ptp(hip, axis=0) > length * 2.6).any():
        return None
    center = np.median(hip, axis=0)
    half = length * np.array([2.25, 3.00])
    half = np.minimum(half, scale / 2)
    center = np.clip(center, half, scale - half)
    if np.allclose(2 * half, scale):
        return None
    return np.r_[(center - half) / scale, (center + half) / scale].clip(0, 1).tolist()


def recover(net, paths, order, box, rows):
    if tuple(box) != (0, 0, 1, 1):
        return None
    window = subject_window(rows, order)
    if window is None:
        return None
    trial = {}
    weak = {}
    for f, uv, aspect in predict(net, paths, order, window, weak):
        if not {"hip", "neck"} <= uv.keys() or not inside(uv["hip"], window):
            continue
        if np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1]) < 0.055:
            continue
        trial[f] = (uv, aspect)
    if len(trial) < max(0.82 * len(order), sum(f in rows for f in order) + 0.12 * len(order)):
        return None
    known = [f for f in trial if f in rows]
    if len(known) < 0.75 * sum(f in rows for f in order):
        return None
    error = [
        np.linalg.norm((rows[f][0]["hip"] - trial[f][0]["hip"]) * [rows[f][1], 1]) for f in known
    ]
    if np.quantile(error, 0.90) > 0.05:
        return None
    # A recrop should restore a continuous track, without filling holes with a bystander.
    last = None
    for f, (uv, aspect) in trial.items():
        if last is not None:
            a, u = last
            if np.linalg.norm((uv["hip"] - u) * [aspect, 1]) > min(0.15, 0.067 * (f - a)):
                return None
        last = (f, uv["hip"])
    return window, trial, weak


def initial_view(frames, readings, fps):
    """Use a stable opening angle for a turning actor in a known fixed view."""
    if len(frames) < 8:
        return "auto"
    end = frames[0] + max(9, round(0.35 * fps))
    group = [readings[f] for f in frames if f < end]
    if len(group) < max(7, 0.62 * (end - frames[0])):
        return "auto"
    votes = Counter(guess_view(*q) for q in group)
    best = facing(group)
    if best == "auto" or votes[VIEW[best]] < 0.63 * len(group):
        return "auto"
    if votes[(VIEW[best] + 180) % 360 if best in ("front", "back") else -VIEW[best]] > 0.16 * len(
        group
    ):
        return "auto"
    return best


def focused(net, paths, order, camera, boxes, cuts):
    """Use only the supplied per-frame windows. Never retry a missing actor in the full shot."""
    from same_person import inconsistent

    rows = {}
    answers = {}
    for f, uv, aspect in predict(net, paths, order, boxes):
        rect = boxes[f]
        if not all(k in uv and inside(uv[k], rect) for k in ("hip", "neck")):
            answers[f] = None, "no visible torso in the moving crop"
            continue
        if np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1]) < 0.055:
            answers[f] = None, "foreshortened or small torso"
            continue
        # The pose reader pads the crop. Keep measurements inside the
        # original window when another person is just outside its edges.
        rows[f] = ({k: p for k, p in uv.items() if inside(p, rect)}, aspect)
    for first, end in zip(cuts, [*cuts[1:], math.inf]):
        ids = [f for f in order if first <= f < end and f in rows]
        if not ids:
            continue
        if inconsistent(ids, rows):
            answers.update({f: (None, "unreliable torso in moving crop") for f in ids})
            continue
        vote = facing([rows[f] for f in ids])
        for f in ids:
            uv, ratio = rows[f]
            side = camera(f)
            if side == "auto":
                side = vote
            if side == "auto" and guess_view(uv, ratio) is None:
                answers[f] = None, "ambiguous side in the moving crop"
                continue
            d = drawing({k: p.tolist() for k, p in uv.items()}, ratio, side, f"F{f}", manual=False)
            d.update(detector="rtmw", focus=list(boxes[f]))
            answers[f] = d, None
    return answers


def observe(net, paths, order, camera, box, cuts=(1,), *, locked_fps=None):
    if isinstance(box, dict):
        return focused(net, paths, order, camera, box, cuts)
    from hidden_wrist import recover as hands
    from body_window import follow

    locator = None
    answers = {}
    wrists = {}
    readings = {}
    for f, uv, aspect in predict(net, paths, order, box, wrists):
        if not {"hip", "neck"} <= uv.keys() or not inside(uv["hip"], box):
            answers[f] = None, "no full human torso inside --box"
        elif np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1]) < 0.055:
            answers[f] = None, "human torso too small or foreshortened"
        else:
            readings[f] = (uv, aspect)
    for start, end in zip(cuts, [*cuts[1:], math.inf]):
        subset = [f for f in order if start <= f < end]
        from same_person import inconsistent, consistent

        mixed = inconsistent(subset, readings)
        if mixed:
            # A full frame can have a high-confidence hip and neck from
            # different people. A coverage check alone cannot catch this.
            # Withhold those votes and require one clear foreground track.
            from install_rtmw import available, PEOPLE
            from person_path import People, follow as track

            if locator is None:
                weight = available(PEOPLE)
                locator = People(weight) if weight else False
            recovery = track(net, paths, subset, box, {}, predict, locator) if locator else None
            if not consistent(subset, readings, recovery):
                raise ValueError(
                    f"Torso points conflict at F{start}–{subset[-1]}. Inspect actor identity and rerun with an isolated --box or marked poses."
                )
        else:
            recovery = follow(net, paths, subset, box, readings, predict)
        # A torso may be visible at wide scale even when the shoulder pair
        # and face are too small to establish a direction. Use the confident
        # positions to request new pixels before inferring any missing sides.
        if recovery is None and locked_fps and subset and camera(subset[0]) == "auto":
            anchors = {
                f: readings[f]
                for f in subset
                if f in readings and guess_view(*readings[f]) is not None
            }
            if len(anchors) < 0.85 * len(subset) and len(anchors) < sum(
                f in readings for f in subset
            ):
                recovery = follow(net, paths, subset, box, anchors, predict)
        if recovery is None:
            recovery = recover(net, paths, subset, box, readings)
        by_person = mixed
        if (
            not recovery
            and len(subset) >= 6
            and sum(f in readings for f in subset) < 0.87 * len(subset)
        ):
            from install_rtmw import available, PEOPLE
            from person_path import People, follow as track

            if locator is None:
                weight = available(PEOPLE)
                locator = People(weight) if weight else False
            if locator:
                recovery = track(net, paths, subset, box, readings, predict, locator)
                by_person = bool(recovery)
        if recovery:
            window, found, revised = recovery
            wrists.update({f: revised[f] for f in found})
            if isinstance(window, dict):
                # Drop unresolved ends of the wide path instead of splicing in a bystander.
                for f in subset:
                    if f not in found:
                        readings.pop(f, None)
                        answers[f] = (None, "uncertain person in a moving crop")
            readings.update(found)
        from split_torso import disputed, recover as recheck

        boundary = {}
        if not recovery and disputed(subset, readings):
            local = recheck(net, paths, subset, box, readings, predict)
            if local is None:
                raise ValueError(
                    "Two actors may share a torso near the edge of the shot. Isolate the performer with --box or check those poses."
                )
            boundary, corrected, votes = local
            readings.update(corrected)
            wrists.update({f: votes.get(f, {}) for f in corrected})
        # Check for a short hop to a visible neighbour before a coherent
        # but wrong torso can be mistaken for a hard editorial cut.
        rejoined = set()
        if not recovery and not boundary:
            from return_track import restore

            for f, replacement in restore(net, paths, subset, box, readings, predict).items():
                if replacement is None:
                    readings.pop(f, None)
                    wrists.pop(f, None)
                    answers[f] = None, "actor jump in a continuous shot, no agreeing replacement"
                else:
                    boundary[f], readings[f], wrists[f] = replacement
                    rejoined.add(f)
        frames = [f for f in subset if f in readings]
        side = facing([readings[f] for f in frames])
        if side == "auto" and locked_fps:
            side = initial_view(frames, readings, locked_fps)
        for f in frames:
            uv, aspect = readings[f]
            view = camera(f)
            if view == "auto":
                view = side
            if view == "auto" and guess_view(uv, aspect) is None:
                answers[f] = None, "ambiguous camera side, use --view"
                continue
            data = drawing(
                {k: v.tolist() for k, v in uv.items()}, aspect, view, f"F{f}", manual=False
            )
            data["detector"] = "rtmw"
            if recovery and f in found:
                data["views"] = 2
                if by_person:
                    data["locator"] = "yolox-s"
                    if mixed:
                        data["disputed_track"] = True
                rect = window[f] if isinstance(window, dict) else window
                data["focus"] = [round(float(u), 6) for u in rect]
            if f in boundary:
                data["views"] = 2
                data["disputed_track"] = True
                data["focus"] = [round(float(u), 6) for u in boundary[f]]
                if f in rejoined:
                    data["reacquired"] = True
            answers[f] = data, None
        if frames:
            from crossing_arm import verify

            group = {f: answers[f][0] for f in frames if answers[f][0] is not None}
            verify(net, paths, group, readings[frames[0]][1], predict)
            hands(
                {f: answers[f][0] for f in frames if answers[f][0] is not None},
                wrists,
                readings[frames[0]][1],
            )
            from raised_hand import cues

            cues(group, wrists, readings[frames[0]][1])
    return answers
