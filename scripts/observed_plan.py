"""Select legible source accents and an initial camera. All distances are in native R6 studs."""

import math
import numpy as np

from landmarks import CHAINS
from retarget import bar, length, trunk, unit


def lens(group, aspect, output_aspect):
    """One stable lens per shot. Never chase single-frame head jitter with the camera."""
    data = list(group.values())
    from refine import axes

    right, up, back = axes(data)
    bank = float(np.median([d.get("bank", 0.0) for d in data]))
    span = np.median([bar(d, aspect) for d in data])
    # The observation supplies the composition, not a focal length. Approximate
    # steady perspective using the projected length of a two-stud torso.
    sizes = []
    for d in data:
        a = unit(d["xyz"]["neck"] - d["xyz"]["hip"])
        h = 2 * math.hypot(np.dot(a, right), np.dot(a, up))
        if h > 0.45:
            sizes.append(h / bar(d, aspect))
    height = float(np.clip(np.median(sizes) if sizes else 2 / span, 3.0, 50.0))
    u, v = np.median([d["uv"]["hip"] for d in data], axis=0)
    aim = np.array([0.0, 0.0, 1.9]) - height * ((u - 0.5) * output_aspect * right + (0.5 - v) * up)
    fov = float(data[0].get("fov", 36.0))
    eye = aim + back * height / (2 * math.tan(math.radians(fov / 2)))
    return np.round(np.r_[eye, aim, fov, bank], 6).tolist()


def change(prev, now, aspect):
    keys = prev.keys() & now.keys()
    return max([length((prev[k] - now[k]) * [aspect, 1]) for k in keys] + [0.0])


def select(group, pins, aspect, fps):
    """Keep entry/exit, explicit cues and the clearest extremes, not every detection."""
    frames = sorted(group)
    picked = {frames[0], frames[-1], *set(frames).intersection(pins)}
    if len(group) <= 3:
        return frames
    coords = {f: group[f]["uv"] for f in frames}
    first, last = frames[0], frames[-1]
    # Largest departure from the straight path, including an accent on a hold.
    for _ in range(min(8, max(1, round((last - first) / fps * 2)))):
        best, at = 0.025, None
        selected = sorted(picked)
        for a, b in zip(selected, selected[1:]):
            for f in frames:
                if not a < f < b:
                    continue
                u = (f - a) / (b - a)
                q = {
                    k: coords[a][k] * (1 - u) + coords[b][k] * u
                    for k in coords[a].keys() & coords[b].keys()
                }
                err = change(q, coords[f], aspect)
                if err > best:
                    best, at = err, f
        if at is None:
            break
        picked.add(at)
    return sorted(picked)


def describe(data, feet):
    lean, tilt, twist, _ = trunk(data)
    uv = data["uv"]
    limbs = []
    for name, (base, _, end) in CHAINS.items():
        if base not in uv or end not in uv:
            continue
        delta = uv[end] - uv[base]
        direction = "above" if delta[1] < -0.02 else "below" if delta[1] > 0.02 else "level with"
        limbs.append(f"{end.replace('_', ' ')} {direction} {base.replace('_', ' ')}")
    line = ", ".join(limbs) or "torso only"
    weight = "hold both prints" if feet else "verify the supporting leg"
    return (
        line,
        f"{data['method']} estimate. Lean {lean:.0f}°, tilt {tilt:.0f}°, shoulder turn {twist:.0f}°. {weight.capitalize()}.",
    )


def compose(plan, observed, feet, cuts, pins, panels, marks):
    from reference_block import frame

    n = plan["frames"]
    if not isinstance(marks.get("actions", {}), dict):
        raise ValueError("actions needs an object of named frame cues")
    actions = {frame(k, n, "action"): v for k, v in marks.get("actions", {}).items()}
    for f, a in actions.items():
        if not isinstance(a, dict) or set(a) - {"what", "read", "event", "focus", "tolerance"}:
            raise ValueError(f"F{f} action accepts what, read, event, focus and tolerance")
        if any(not isinstance(v, str) or not v.strip() for k, v in a.items() if k != "tolerance"):
            raise ValueError(f"F{f} action fields need descriptive text")
        if f not in observed:
            raise ValueError(f"Action F{f} needs an observed pose. Mark this frame.")
        if "tolerance" in a:
            tol = a["tolerance"]
            if "focus" not in a or type(tol) not in (int, float) or not 0 < tol <= 0.25:
                raise ValueError(
                    f"F{f} tolerance needs a focus and a distance in (0,.25] picture heights"
                )
        if "focus" in a:
            endpoint = {k: v[2] for k, v in CHAINS.items()} | {"head": "head"}
            key = endpoint.get(a["focus"])
            uv = observed[f]["uv"]
            if key is None or key not in uv or not all(0 <= v <= 1 for v in uv[key]):
                raise ValueError(
                    f"F{f} focus requires a measured, visible arm, leg or head. Use right_arm, left_leg, etc."
                )
    pins.update(actions)
    shots = []
    beats = []
    for first, end in zip(cuts, [*cuts[1:], n + 1]):
        group = {f: d for f, d in observed.items() if first <= f < end}
        cam = lens(group, plan["input_aspect"], plan["aspect"])
        selected = select(group, pins | set(panels), plan["input_aspect"], plan["fps"])
        # An automatic accent is also a playback pin. Placing it on the
        # second tick of a held drawing would restart the actor's clock
        # and interpolate any occluded channels on that tick.
        origin = {f: a for a, b in plan.get("holds", ()) for f in range(a + 1, b + 1)}
        selected = sorted({f if f in pins or f in panels else origin.get(f, f) for f in selected})
        for f in selected:
            what, read = describe(group[f], feet)
            item = dict(frame=f, what=what, read=read)
            item.update(actions.get(f, {}))
            beats.append(item)
        cameras = {str(f): data["camera"] for f, data in sorted(group.items()) if "camera" in data}
        if not cameras:
            cameras = plan["fitted"][first]
        shots.append(
            dict(
                first=first,
                last=end - 1,
                cam=cam,
                cameras=cameras,
                label=f"F{selected[0]} to F{selected[-1]}. {beats[-1]['what']}",
            )
        )
    return shots, beats
