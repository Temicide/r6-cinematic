"""Camera roll and explicit lens corrections in the original actor coordinate system."""

import math
import numpy as np

from landmarks import projected


def basis(yaw, pitch, bank=0.0):
    right, level = projected(yaw)
    elevation = math.radians(pitch)
    back = math.cos(elevation) * level + np.array([0.0, 0.0, math.sin(elevation)])
    up = np.cross(back, right)
    turn = math.radians(bank)
    c, s = math.cos(turn), math.sin(turn)
    return np.array([c * right + s * up, -s * right + c * up, back])


def lens_hints(marks, cuts, count):
    from reference_block import frame

    lenses = marks.get("lenses", {})
    if not isinstance(lenses, dict):
        raise ValueError("lenses needs one object per shot, keyed by first frame")
    result = {}
    limits = {"yaw": (-360, 360), "pitch": (-65, 65), "bank": (-180, 180), "fov": (5, 110)}
    for k, lens in lenses.items():
        at = frame(k, count, "lens")
        if at not in cuts or not isinstance(lens, dict) or not lens or set(lens) - limits.keys():
            raise ValueError("Use yaw, pitch, bank or fov at the beginning of a shot")
        for name, value in lens.items():
            lo, hi = limits[name]
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError(f"{name} must be in {lo}..{hi} degrees")
        result[at] = lens
    return result


def inclination(group, aspect):
    """Only a sustained preference for rotated crops, supported by the spine, may roll a lens."""
    from screen_pose import tilt

    if len(group) < 8 or any(d.get("detector") != "uniform" or "views" not in d for d in group):
        return 0.0
    angles = np.array([d["roll"] for d in group])
    bank = float(np.median(angles))
    if abs(bank) < 18 or np.mean(np.sign(angles) == np.sign(bank)) < 0.74:
        return 0.0
    spines = np.array([tilt(d, aspect) for d in group])
    if abs(bank - np.median(spines)) > 16 or np.mean((spines * np.sign(bank)) > 5) < 0.62:
        return 0.0
    return float(np.clip(bank, -27, 27))


def reorient(rows, cuts, lenses, aspect, infer):
    """Rotate 3D observations into the selected camera. All measured UVs stay unchanged."""
    for a, b in zip(cuts, [*cuts[1:], math.inf]):
        group = [row for f, row in rows.items() if a <= f < b]
        override = lenses.get(a, {})
        bank = override.get("bank")
        if bank is None:
            bank = inclination(group, aspect) if infer else 0.0
        if not bank and not override:
            continue
        for d in group:
            yaw, pitch = d["angle"]
            old = basis(yaw, pitch, d.get("bank", 0.0))
            view = (override.get("yaw", yaw), override.get("pitch", pitch))
            new = basis(*view, bank)
            change = new.T @ old
            centre = d["xyz"]["hip"].copy()
            for key in ("xyz", "inferred"):
                for k, pt in d.get(key, {}).items():
                    d[key][k] = centre + change @ (pt - centre)
            d.update(angle=view, bank=bank, bank_estimated="bank" not in override and bool(bank))
            if "fov" in override:
                d["fov"] = override["fov"]
