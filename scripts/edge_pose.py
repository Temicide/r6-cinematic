"""Distinguish a hem at the bottom of a close shot from a visible knee or shoe."""

import numpy as np


def trim(rows, cuts):
    """Do not let a handful of edge peaks animate invisible legs across a whole shot."""
    for first, stop in zip(cuts, [*cuts[1:], np.inf]):
        group = [d for f, d in sorted(rows.items()) if first <= f < stop]
        if len(group) < 6 or any(
            d.get("detector") != "rtmw" or d.get("corrected") or "uv" not in d for d in group
        ):
            continue
        points = [d["uv"] for d in group]
        if any(not {"hip", "neck"} <= u.keys() for u in points):
            continue
        pelvis = np.array([u["hip"][1] for u in points])
        height = pelvis - np.array([u["neck"][1] for u in points])
        if min(pelvis) < 0.72 or np.median(pelvis) < 0.86 or np.median(height) < 0.28:
            continue
        tips = ("right_knee", "right_ankle", "left_knee", "left_ankle")
        legs = [u[k][1] for u in points for k in tips if k in u]
        if legs and (min(legs) < 0.90 or np.median(legs) < 0.945):
            continue
        # A real low stance can put the ankle by the lower edge. Retain
        # knee guides and reject the crop hypothesis for a visible shin.
        ankles = ("right_ankle", "left_ankle")
        if not all("right_shoulder" in u and "left_shoulder" in u for u in points):
            continue
        if any(any(k in d.get("inferred", {}) for k in ankles) for d in group):
            continue
        if any(
            u[k][1] - u[k.replace("ankle", "knee")][1] > 0.10 * size
            for u, size in zip(points, height)
            for k in ankles
            if k in u and k.replace("ankle", "knee") in u
        ):
            continue
        if any("left_ankle" in u and "right_ankle" in u for u in points) and sum(
            "left_knee" in u and "right_knee" in u for u in points
        ) > 0.5 * len(points):
            continue
        for d in group:
            removed = {}
            for key in ankles:
                if key in d["uv"]:
                    removed[key] = np.round(d["uv"][key], 7).tolist()
                    for name in ("uv", "xyz", "inferred", "confidence"):
                        d.get(name, {}).pop(key, None)
            if removed:
                d["margin"] = removed
            d["lower_cropped"] = True
