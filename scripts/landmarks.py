"""Local pose observations for R6 blocking. Detector output and animator marks stay distinct."""

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np


SIDES = ("right", "left")
CHAINS = {
    side + "_" + limb: tuple(side + "_" + key for key in chain)
    for side in SIDES
    for limb, chain in (("arm", ("shoulder", "elbow", "wrist")), ("leg", ("hip", "knee", "ankle")))
}
JOINTS = {"hip", "neck", "head", "nose", "crown", *(k for chain in CHAINS.values() for k in chain)}
VIEW = {"front": 0, "right": 90, "back": 180, "left": -90}


def capture(files):
    """Read only these frames in this order. Never scan a reference folder for unrelated media."""
    swift = shutil.which("swiftc")
    fallback = (
        "Read the source frames and supply --marks with the visible joint or block endpoints."
    )
    if not swift or sys.platform != "darwin":
        raise ValueError("Local Vision unavailable. " + fallback)
    with TemporaryDirectory(prefix="R6 landmarks ") as temp:
        exe = Path(temp) / "landmarks"
        try:
            subprocess.run(
                [swift, "-O", str(Path(__file__).with_name("vision.swift")), "-o", str(exe)],
                check=True,
                capture_output=True,
                timeout=150,
            )

            def batch(selected):
                raw = subprocess.run(
                    [str(exe), "--files"],
                    input=json.dumps([str(p) for p in selected]).encode(),
                    capture_output=True,
                    check=True,
                    timeout=max(120, 3 * len(selected)),
                )
                samples = json.loads(raw.stdout)
                if [row.get("frame") for row in samples] != list(range(1, len(selected) + 1)):
                    raise ValueError(
                        "Local detector returned an incomplete time range. " + fallback
                    )
                return samples

            samples = batch(files)
            # A narrowly cropped limb on the edge often suppresses both hips.
            # Re-run just these uncertain pictures with a margin and map every
            # result back into the original coordinates before checking it.
            retry = []
            for i, (path, sample) in enumerate(zip(files, samples)):
                people = sample.get("people", [])
                if len(people) > 1 or (
                    people and all(people[0].get(k, [0, 0, 0])[2] >= 0.35 for k in ("hip", "neck"))
                ):
                    continue
                image = cv2.imread(str(path))
                if image is None:
                    continue
                h, w = image.shape[:2]
                dx, dy = max(1, round(0.14 * w)), max(1, round(0.06 * h))
                expanded = cv2.copyMakeBorder(image, dy, dy, dx, dx, cv2.BORDER_REPLICATE)
                target = Path(temp) / f"{i:06d}.png"
                if cv2.imwrite(str(target), expanded):
                    retry.append((i, target, dx / w, dy / h))
                if len(retry) >= 64 or i == len(files) - 1:
                    padded_batch(samples, retry, batch)
            padded_batch(samples, retry, batch)
        except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
            msg = (getattr(exc, "stderr", b"") or b"").decode(errors="replace")[-240:]
            raise ValueError(f"Pose detection failed. {fallback} {msg}") from exc
    return samples


def padded_batch(samples, retry, batch):
    """Keep padding outside the evidence and discard temporary files as each batch finishes."""
    if not retry:
        return
    readings = batch([p for _, p, _, _ in retry])
    for (i, path, x, y), trial in zip(retry, readings):
        path.unlink()
        trial["frame"] = samples[i]["frame"]
        points = [*trial.get("people", []), trial.get("depth", {}).get("screen", {})]
        for person in points:
            for value in person.values():
                value[0] = value[0] * (1 + 2 * x) - x
                value[1] = value[1] * (1 + 2 * y) - y
        samples[i]["padded"] = trial
    retry.clear()


def vector(seq, lengths, label):
    if not (
        isinstance(seq, list)
        and len(seq) in lengths
        and all(type(x) in (int, float) and math.isfinite(x) for x in seq)
    ):
        raise ValueError(f"{label} needs {sorted(lengths)} finite coordinates")
    return np.array(seq, float)


def centre(points):
    """Estimate the two central joints only from a pair, never from one visible side."""
    for key, pair in (("hip", "hip"), ("neck", "shoulder")):
        sides = [f"{side}_{pair}" for side in SIDES]
        if key not in points and all(p in points for p in sides):
            points[key] = sum(points[p] for p in sides) * 0.5
    return points


def angles(eye):
    unit = eye / max(1e-9, np.linalg.norm(eye))
    return (
        math.degrees(math.atan2(unit[0], unit[1])),
        math.degrees(math.asin(np.clip(unit[2], -1.0, 1.0))),
    )


def lens_hint(space, pixels, aspect):
    """Approximate an observer direction. A collapsed fit cannot tell front from back."""
    names = sorted(space.keys() & pixels.keys())
    if len(names) < 5:
        return None
    pos = np.array([space[k] for k in names])
    xy = np.array([pixels[k][:2] for k in names]) * [aspect, -1]
    pos -= pos.mean(axis=0)
    xy -= xy.mean(axis=0)
    fit, _, rank, _ = np.linalg.lstsq(pos, xy, rcond=None)
    u, scales, vt = np.linalg.svd(fit, full_matrices=False)
    if rank < 3 or scales.min() < 0.4 * scales.max() or scales.min() < 1e-5:
        return None
    right, up = (u @ vt).T
    return angles(np.cross(right, up))


def projected(azimuth):
    """Horizontal camera axes in the actor's frame. Image right is actor left from the front."""
    a = math.radians(azimuth)
    return np.array([-math.cos(a), math.sin(a), 0.0]), np.array([math.sin(a), math.cos(a), 0.0])


def guess_view(uv, aspect):
    """Use a clear left/right pair. A side-on view needs the direction of the nose."""
    for part in ("shoulder", "hip"):
        r, left = uv.get("right_" + part), uv.get("left_" + part)
        if r is None or left is None:
            continue
        width = (left[0] - r[0]) * aspect
        if abs(width) > 0.36 * np.linalg.norm((uv["neck"][:2] - uv["hip"][:2]) * [aspect, 1]):
            return 0 if width > 0 else 180
    if "nose" in uv and abs(uv["nose"][0] - uv["neck"][0]) * aspect > 0.018:
        return 90 if uv["nose"][0] > uv["neck"][0] else -90
    return None


def drawing(data, aspect, view, label, *, manual=True):
    """Two ends for a rigid R6 block or three human guide points. Optional depth in image heights."""
    points = {}
    rigid = set()
    if not isinstance(data, dict):
        raise ValueError(f"{label} needs an object of named landmarks")
    for key, vals in data.items():
        if key in CHAINS:
            if not isinstance(vals, list) or len(vals) not in (2, 3):
                raise ValueError(f"{label} {key} needs [base,tip] or [base,bend,tip]")
            names = CHAINS[key] if len(vals) == 3 else CHAINS[key][::2]
            if len(vals) == 2:
                rigid.add(key)
            pairs = zip(names, vals)
        elif key in JOINTS:
            pairs = [(key, vals)]
        else:
            raise ValueError(f"{label} unknown joint {key}. Use hip, neck, head or a named limb.")
        for name, coord in pairs:
            if name in points:
                raise ValueError(f"{label} duplicate {name}")
            v = vector(coord, {2, 3}, label + " " + name)
            if manual and ((v[:2] < 0).any() or (v[:2] > 1).any()):
                raise ValueError(
                    f"{label} measure {name} inside the image or omit this hidden point"
                )
            points[name] = v if len(v) == 3 else np.r_[v, 0.0]
    centre(points)
    if not {"neck", "hip"} <= points.keys():
        raise ValueError(f"{label} needs hip and neck or both sides of each")
    az = guess_view(points, aspect) if view == "auto" else VIEW[view]
    if az is None:
        raise ValueError(f"{label} cannot distinguish front/back or screen direction. Set --view.")
    right, back = projected(az)
    xyz = {}
    for name, (u, v, d) in points.items():
        xyz[name] = u * aspect * right - np.array([0.0, 0.0, v]) + d * back
    trunk = xyz["neck"] - xyz["hip"]
    if np.linalg.norm(trunk) < 0.015:
        raise ValueError(f"{label} unresolved torso. Choose more separated marks.")
    # The spine and acting endpoint constrain the image plane only. With no
    # depth on a frontal study keep left and right sockets on their own sides.
    return dict(
        uv={k: v[:2] for k, v in points.items()},
        xyz=xyz,
        angle=(az, 0.0),
        rigid=rigid,
        method="marks" if manual else "2d",
    )


def inside(p, box):
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def detect(sample, aspect, view, box):
    primary, reason = vision(sample, aspect, view, box)
    if reason == "multiple actors in the selection" or "padded" not in sample:
        return primary, reason
    other, why = vision(sample["padded"], aspect, view, box)
    if why == "multiple actors in the selection":
        return None, why
    if other is None:
        return primary, reason
    other["detector"] = "vision-margin"
    if primary is None:
        return other, None
    same = max(
        np.linalg.norm((primary["uv"][k] - other["uv"][k]) * [aspect, 1]) for k in ("neck", "hip")
    )
    if same > 0.13:
        return None, "inconsistent subject after reframing"

    def score(row):
        return sum(
            k in row["uv"] for k in ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
        ) + (0.6 if row["method"] == "3d" else 0)

    return (other, None) if score(other) > score(primary) else (primary, None)


def confirm(person, uv, aspect, box, depth):
    """Let a weak trunk point identify an actor only with independent anatomical support."""
    if not depth:
        return
    marks = {
        k: np.array(v[:2])
        for k, v in person.items()
        if k in JOINTS and len(v) == 3 and v[2] >= 0.12 and inside(v, [0, 0, 1, 1])
    }
    centre(marks)
    pts = depth["screen"]
    if any(k not in marks or k not in pts for k in ("neck", "hip")) or not inside(
        marks["hip"], box
    ):
        return

    def gap(k):
        return np.linalg.norm((marks[k] - pts[k]) * [aspect, 1])

    span = np.linalg.norm((marks["neck"] - marks["hip"]) * [aspect, 1])
    if span < 0.065 or max(gap("hip"), gap("neck")) > 0.48 * span:
        return
    if sum(k in pts and gap(k) < 0.42 * span for k in uv if k in marks) < 4:
        return
    for k in ("neck", "hip"):
        uv.setdefault(k, marks[k])


def vision(sample, aspect, view, box):
    """Select a single subject. Avoid fixing wrong identities with invented interpolations."""
    people = []
    for person in sample.get("people", []):
        uv = centre(
            {
                k: np.array(v[:2])
                for k, v in person.items()
                if k in JOINTS and len(v) == 3 and v[2] >= 0.35 and inside(v, [0, 0, 1, 1])
            }
        )
        if "neck" not in uv or "hip" not in uv:
            confirm(person, uv, aspect, box, sample.get("depth"))
        if "hip" in uv and "neck" in uv and inside(uv["hip"], box):
            people.append(uv)
    if len(people) > 1:
        return None, "multiple actors in the selection"
    depth = sample.get("depth")
    reason = "no full figure"
    if depth:
        uv = {k: np.asarray(v) for k, v in depth["screen"].items()}
        xyz = {k: np.asarray(v) for k, v in depth["space"].items()}
        if (
            {"neck", "hip"} <= uv.keys()
            and inside(uv["hip"], box)
            and inside(uv["neck"], [0, 0, 1, 1])
        ):
            height = np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1])
            hint = lens_hint(xyz, uv, aspect)
            if height < 0.065:
                reason = "figure too small or foreshortened"
            elif hint is None:
                reason = "depth ambiguous"
            elif (
                people
                and max(
                    np.linalg.norm((people[0][k] - uv[k]) * [aspect, 1]) for k in ("hip", "neck")
                )
                > 0.5 * height
            ):
                reason = "2D and 3D trackers disagree on the subject"
            elif not people:
                reason = "3D estimate lacks a matching 2D subject"
            elif view != "auto" and abs((hint[0] - VIEW[view] + 180) % 360 - 180) > 80:
                reason = "depth side disagrees with selected camera"
            else:
                # Never use the detector's hallucinated off-screen endpoints as evidence.
                visible = {k for k, q in uv.items() if inside(q, [0, 0, 1, 1])}
                # Suppress individual limbs when the two detectors point to
                # different wrists/ankles. Do not throw out a usable torso.
                for part, (_, mid, end) in CHAINS.items():
                    for k in (mid, end):
                        if (
                            k in visible
                            and k in people[0]
                            and np.linalg.norm((people[0][k] - uv[k]) * [aspect, 1]) > 0.45 * height
                        ):
                            visible -= {mid, end}
                            break
                return dict(
                    uv={k: v for k, v in uv.items() if k in visible},
                    xyz={k: v for k, v in xyz.items() if k in visible},
                    rigid=set(),
                    method="3d",
                    detector="vision",
                    angle=hint if view == "auto" else (VIEW[view], hint[1]),
                ), None
    if people:
        if np.linalg.norm((people[0]["neck"] - people[0]["hip"]) * [aspect, 1]) < 0.065:
            return None, "figure too small or foreshortened"
        try:
            return drawing(
                {k: v.tolist() for k, v in people[0].items()},
                aspect,
                view,
                f"F{sample['frame']}",
                manual=False,
            ), None
        except ValueError as exc:
            reason = str(exc)
    return None, reason


def coherent(rows, rejected, cuts, fps):
    """A one-sample reversal of the camera side is a common detector identity swap."""
    for first, end in zip(cuts, [*cuts[1:], math.inf]):
        keys = sorted(f for f in rows if first <= f < end)
        for a, f, b in zip(keys, keys[1:], keys[2:]):
            if rows[f]["method"] == "marks" or b - a > max(5, fps * 0.25):
                continue

            def change(i, j):
                return abs((rows[i]["angle"][0] - rows[j]["angle"][0] + 180) % 360 - 180)

            if change(a, b) < 40 and min(change(a, f), change(b, f)) > 105:
                rejected[f] = "implausible one-frame side change"
                continue

            def delta(i, j):
                return np.linalg.norm(rows[i]["uv"]["hip"] - rows[j]["uv"]["hip"])

            if delta(a, b) < 0.075 and min(delta(a, f), delta(f, b)) > 0.21:
                rejected[f] = "subject jumped away from the neighbours"
    return {f: v for f, v in rows.items() if f not in rejected}


def sheets(folder, paths, rows, rejected, selected):
    """Always show skipped drawings. Green is actor right. Orange is actor left."""
    folder.mkdir(exist_ok=True, parents=True)
    size = (340, 225)
    for n, f in enumerate(selected):
        if n % 12 == 0:
            page = np.full((size[1] * 3, size[0] * 4, 3), (31, 24, 18), np.uint8)
        image = cv2.imread(str(paths[f]))
        if image is None:
            raise ValueError(f"Unreadable source for F{f}: {paths[f]}")
        h, w = image.shape[:2]
        scale = min((size[0] - 4) / w, (size[1] - 26) / h)
        src = cv2.resize(
            image,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        h, w = src.shape[:2]
        if f in rows:
            d = rows[f]
            points = {k: (round(u * w), round(v * h)) for k, (u, v) in d["uv"].items()}
            lines = list(CHAINS.items()) + [("spine", ("hip", "neck", "head"))]
            for part, chain in lines:
                color = (
                    (88, 235, 128)
                    if part.startswith("right")
                    else (45, 150, 255)
                    if part.startswith("left")
                    else (215, 245, 250)
                )
                p = [points[x] for x in chain if x in points]
                for a, b in zip(p, p[1:]):
                    cv2.line(src, a, b, (15, 18, 19), 4, cv2.LINE_AA)
                    cv2.line(src, a, b, color, 2, cv2.LINE_AA)
                for q in p:
                    cv2.circle(src, q, 3, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(src, q, 2, color, -1, cv2.LINE_AA)
            label = f"F{f}    {d['method']}    camera {round(d['angle'][0])} deg"
            ink = (219, 231, 239)
        else:
            label = f"F{f}   {rejected.get(f, 'missing')}"
            ink = (85, 150, 255)
        x, y = (n % 4) * size[0], (n // 4 % 3) * size[1]
        left = x + (size[0] - w) // 2
        page[y : y + h, left : left + w] = src
        cv2.putText(page, label[:45], (x + 5, y + size[1] - 8), 0, 0.4, ink, 1, cv2.LINE_AA)
        if n % 12 == 11 or n == len(selected) - 1:
            path = folder / f"observations-{n // 12 + 1:02d}.jpg"
            if not cv2.imwrite(str(path), page[: y + size[1]]):
                raise ValueError(f"Cannot save {path}")


def reframes(rows, cuts, ratio):
    """A same-set cut can change the entire actor's framing with almost no palette change.

    Require a coherent step in head, spine and at least one shoulder or hip.
    Never call a fast hand a new shot. An isolated jump right back is a bad
    detection, handled separately in coherent().
    """
    places = ("hip", "neck", "head", "right_shoulder", "left_shoulder", "right_hip", "left_hip")

    def motion(a, b):
        u = rows[a]["uv"]
        v = rows[b]["uv"]
        return np.array([(v[k] - u[k]) * [ratio, 1.0] for k in places if k in u and k in v])

    deltas = {}
    for f in sorted(rows):
        if f - 1 not in rows or f in cuts or rows[f]["method"] != rows[f - 1]["method"]:
            continue
        m = motion(f - 1, f)
        if len(m) >= 4:
            deltas[f] = np.median(m, axis=0)
    found = []
    for f, step in deltas.items():
        if f - 1 not in deltas or f + 1 not in deltas:
            continue
        span = np.linalg.norm(step)
        if span < 0.095:
            continue

        def adjacent(direction):
            # On twos and threes the immediate neighbours can both be
            # holds. Compare the movement to the previous and next new
            # drawings, without looking across a cut or a missing sample.
            i = f + direction
            if rows[f]["method"] in ("2d", "3d"):
                for _ in range(2):
                    if np.linalg.norm(deltas[i]) > 0.008 or i + direction not in deltas:
                        break
                    i += direction
            return deltas[i]

        neighbours = np.array([adjacent(-1), adjacent(1)])
        if span < 3.8 * np.max(np.linalg.norm(neighbours, axis=1)):
            # The actor may carry momentum across an edit. Test for
            # a sudden reframe on the other axis, corroborated by a
            # lasting change in the size of the torso.
            axis = int(np.argmax(abs(step)))
            if abs(step[axis]) < max(0.091, 4.2 * np.max(abs(neighbours[:, axis]))):
                continue

            def size(tick):
                p = rows[tick]["uv"]
                return np.linalg.norm((p["neck"] - p["hip"]) * [ratio, 1.0])

            before = np.mean([size(f - 2), size(f - 1)])
            after = np.mean([size(f), size(f + 1)])
            if abs(after - before) < 0.075 * max(before, after):
                continue
            if abs(np.median(motion(f - 2, f + 1), axis=0)[axis]) < 0.76 * abs(step[axis]):
                continue
        if min(step @ (v / span) for v in motion(f - 1, f)[:2]) < 0.52 * span:
            continue
        if np.median(motion(f - 1, f) @ step) < 0.72 * span * span:
            continue
        if np.linalg.norm(np.median(motion(f - 2, f + 1), axis=0)) < 0.7 * span:
            continue
        found.append(f)
    return found
