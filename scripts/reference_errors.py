"""Compare the final evaluated blocks against local observations on the source clock.

This is a consistency check. An estimator that mislabeled a hand can be wrong
in both the motion and the scores. Draw the original image under every vector.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from landmarks import CHAINS
from refine import landmarks

ENDS = ("head", "hip", "neck", *(tip for _, _, tip in CHAINS.values()))


def project(body, eye, rotation, gain, aspect):
    """Return visible-side UVs. Do not clamp an off-screen endpoint to the frame."""
    uv = {}
    if not {"torso", "head"} <= body.keys():
        return uv
    for k, p in landmarks(body).items():
        x, y, z = (p - eye) @ rotation
        if z < -0.01:
            uv[k] = np.array([0.5 + x / (-z * gain * aspect), 0.5 - y / (-z * gain)])
    return uv


def portable(source, t, dest):
    def evaluated(r, f):
        if r not in t.poses or not 1 <= f <= t.n:
            return {}
        row = t.poses[r][f - 1]
        body = {k: (m[:3, 3], m[:3, :3]) for k, m in row.items()}
        c, lens = t.camera[f - 1]
        return project(body, c[:3, 3], c[:3, :3], 2 * math.tan(math.radians(lens / 2)), t.aspect)

    folder, study = source
    return compare(folder, dest, t.aspect, evaluated, [s["panel"] for s in study.get("stills", [])])


def classic(folder, data, dest):
    def evaluated(role, f):
        i = f - data["first"]
        if role not in data["roles"] or not 0 <= i < len(data["cam"]):
            return {}
        src = data["roles"][role]
        body = {}
        for k in ("torso", "head", *CHAINS):
            if k in src and ("seen" not in src[k] or src[k]["seen"][i]):
                body[k] = np.array(src[k]["at"][i]), np.array(src[k]["turn"][i]).reshape(3, 3)
        c = np.asarray(data["cam"][i])
        return project(body, c[:3], c[3:12].reshape(3, 3), c[12], data["wide"])

    if not (Path(folder) / "observations/points.json").is_file():
        return
    study = json.loads((Path(folder) / "plan.json").read_text())
    return compare(
        folder, dest, data["wide"], evaluated, [s["person"] for s in study.get("stills", [])]
    )


def assess(measurement, aspect, evaluated):
    """Measure each observed endpoint, including the in-betweens, and the motion between ticks."""
    role = measurement["role"]
    frames = {}
    results = {}
    cuts = set(measurement["cuts"])
    # Compare in the original source coordinates, including any centred
    # scale used to fit a tall or wide clip into the output camera.
    canvas = np.asarray(measurement.get("canvas", [1.0, 1.0]), float)
    if (
        canvas.shape != (2,)
        or not np.isfinite(canvas).all()
        or not ((0 < canvas) & (canvas <= 1)).all()
    ):
        raise ValueError("Invalid framing scale in the observations")
    aspect *= canvas[0] / canvas[1]
    for tick, d in sorted(measurement["frames"].items(), key=lambda p: int(p[0])):
        f = int(tick)
        got = evaluated(role, f)
        points = {}
        frames[f] = {"method": d["method"], "points": points}
        for k in ENDS:
            if k not in d["uv"]:
                continue
            target = np.asarray(d["uv"][k], float)
            if not (np.isfinite(target).all() and target.shape == (2,)):
                raise ValueError(f"Bad observation at F{f} {k}")
            if np.any((target < 0) | (target > 1)):
                continue
            p = points[k] = dict(target=target.tolist(), actual=None, error=None)
            if k not in got:
                continue
            uv = 0.5 + (np.asarray(got[k]) - 0.5) / canvas
            gap = (uv - target) * [aspect, 1.0]
            p.update(actual=uv.round(6).tolist(), error=round(float(np.linalg.norm(gap)), 6))
            prev = frames.get(f - 1, {}).get("points", {}).get(k)
            if f not in cuts and prev and prev["actual"] is not None:
                prior = (np.array(prev["actual"]) - prev["target"]) * [aspect, 1.0]
                p["step_error"] = round(float(np.linalg.norm(gap - prior)), 6)
    for k in ENDS:
        picked = {f: r["points"][k] for f, r in frames.items() if k in r["points"]}
        if not picked:
            continue
        pairs = [(p["error"], f) for f, p in picked.items() if p["error"] is not None]
        item = results[k] = {
            "observed": len(picked),
            "compared": len(pairs),
            "missing": [f for f, p in picked.items() if p["error"] is None],
        }
        if pairs:
            median, p90 = np.percentile([x for x, _ in pairs], [50, 90])
            high, at = max(pairs)
            step = max(
                [(p["step_error"], f) for f, p in picked.items() if "step_error" in p], default=None
            )
            item.update(
                median=round(float(median), 6), p90=round(float(p90), 6), worst=high, frame=at
            )
            if step:
                item.update(largest_step_error=step[0], step_frame=step[1])
    return {
        "role": role,
        "units": "fraction of picture height",
        "summary": results,
        "frames": frames,
    }


def photo(path, data, f):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Unreadable source for comparison at F{f}")
    h, w = img.shape[:2]
    scale = min(490 / w, 302 / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    card = np.full((348, 500, 3), (30, 24, 20), np.uint8)
    x, y = (500 - w) // 2, (304 - h) // 2
    canvas = card[y : y + h, x : x + w]
    cv2.resize(img, (w, h), dst=canvas, interpolation=cv2.INTER_AREA)
    worst = (0.0, "")

    def pos(q):
        return tuple(np.rint(np.clip(q, -1.0, 2.0) * [w, h]).astype(int))

    for k, p in data["points"].items():
        a = pos(p["target"])
        b = pos(p["actual"]) if p["actual"] is not None else None
        if b:
            cv2.line(canvas, a, b, (9, 13, 21), 4, cv2.LINE_AA)
            cv2.line(canvas, a, b, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(canvas, b, (10, 5, 2), cv2.MARKER_CROSS, 13, 4, cv2.LINE_AA)
            cv2.drawMarker(canvas, b, (25, 174, 255), cv2.MARKER_CROSS, 11, 2, cv2.LINE_AA)
        cv2.circle(canvas, a, 5, (10, 5, 2), 4, cv2.LINE_AA)
        cv2.circle(canvas, a, 5, (224, 245, 66), 2, cv2.LINE_AA)
        worst = max(worst, (p["error"] if b else math.inf, k))
    score = "behind lens" if math.isinf(worst[0]) else f"{worst[0]:.1%}"
    title = f"F{f}   {data['method']}   {worst[1]}   {score}"
    cv2.putText(card, title, (11, 321), 0, 0.53, (239, 242, 242), 1, cv2.LINE_AA)
    cv2.putText(card, "O  observed", (11, 341), 0, 0.45, (224, 245, 66), 1, cv2.LINE_AA)
    cv2.putText(card, "+  played", (129, 341), 0, 0.45, (25, 174, 255), 1, cv2.LINE_AA)
    return card


def compare(folder, dest, aspect, evaluated, panels):
    folder = Path(folder)
    file = folder / "observations/points.json"
    if not file.is_file():
        return
    obs = json.loads(file.read_text(encoding="utf8"))
    if "role" not in obs:
        return
    result = assess(obs, aspect, evaluated)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "match.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )

    def priority(f):
        points = result["frames"][f]["points"].values()
        return max(
            [
                max(
                    p["step_error"] if "step_error" in p else 0.0,
                    p["error"] if p["error"] is not None else math.inf,
                )
                for p in points
            ]
            + [0]
        )

    # Persist all measurements, with two small pages for the largest misses.
    order = sorted(result["frames"], key=lambda f: -priority(f))
    if not order:
        return result
    for index in range(0, min(len(order), 18), 9):
        page = np.zeros((1044, 1500, 3), np.uint8)
        for i, f in enumerate(order[index : index + 9]):
            panel = obs.get("panels", {}).get(str(f))
            path = folder / (panels[panel - 1] if panel else f"ref/{f:04d}.jpg")
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Comparison images must stay inside the study")
            x, y = i % 3 * 500, i // 3 * 348
            page[y : y + 348, x : x + 500] = photo(path, result["frames"][f], f)
        if not cv2.imwrite(str(dest / f"match-{1 + index // 9:02d}.jpg"), page[: y + 348]):
            raise ValueError("Failed to write reference overlays")
    worst = order[0]
    if priority(worst) > 0.06:
        print(
            f"LOOK  compare {result['role']} F{worst} with the original. Largest endpoint or step difference "
            f"{priority(worst):.1%} of picture height. See match-01.jpg and match.json."
        )
    return result
