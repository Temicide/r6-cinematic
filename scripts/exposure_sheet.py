"""Carry visible held drawings from the source clock through the two R6 backends."""

import cv2
import numpy as np


def declarations(marks, count, cuts):
    """Inclusive ranges. A named hold must be intentional and fit in one shot."""
    from reference_block import frame

    items = marks.get("holds", [])
    if not isinstance(items, list):
        raise ValueError("holds needs a list of [first,last] frame pairs")
    result = []
    for item in items:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("Each hold needs [first,last]")
        a, b = [frame(q, count, "hold") for q in item]
        if a >= b or (result and result[-1][1] >= a):
            raise ValueError(
                "Write holds in increasing order, at least two frames each, without overlaps"
            )
        if any(a < x <= b for x in cuts):
            raise ValueError("A hold cannot cross a camera cut")
        result.append((a, b))
    return result


def thumbnail(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot check exposure on {path}")
    h, w = image.shape[:2]
    scale = min(1.0, 384 / max(h, w))
    if scale == 1.0:
        return image
    return cv2.resize(
        image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )


def same(a, b):
    """Keep a small H.264 change. Reject a moving fingertip on an otherwise still drawing."""
    if a.shape != b.shape:
        return False
    diff = cv2.absdiff(a, b)
    if not np.any(diff):
        return True
    if diff.mean() > 0.55:
        return False
    # Small isolated codec speckles can be much brighter than the average.
    # Sustained changes over the area of a hand, face or prop break the hold.
    return cv2.blur(diff, (5, 5)).max() <= 5 and np.mean(diff > 9) < 0.00022


def detect(plan, paths, rows, marks, cuts, pins, manual, every):
    count = plan["frames"]
    fixed = set(pins) | set(manual) | set(cuts)
    spans = plan.get("flights", [])
    air = {f for r in spans for f in range(r["from"] + 1, r["to"])}
    if "holds" in marks:
        runs = declarations(marks, count, cuts)
        for a, b in runs:
            if a not in rows:
                raise ValueError(f"Hold F{a} needs a measured starting drawing")
            if any(f in fixed or f in air for f in range(a + 1, b + 1)) or a in air:
                raise ValueError(
                    f"Hold F{a}–{b} would skip a pinned pose, support change or flight"
                )
            if not plan["clip"] and any(a < k <= b for k in paths):
                raise ValueError("A held panel cannot erase the next storyboard drawing")
        return runs
    if not plan["clip"] or every != 1 or not rows:
        return []
    runs = []
    first = None
    trial = None
    # Compare the whole image to the FIRST drawing. A slow moving hold must
    # not be mistaken for a frozen one because each individual step is small.
    for f in range(1, count + 1):
        current = thumbnail(paths[f]) if f in rows and f not in air else None
        if current is not None and trial is not None and f not in fixed and same(trial, current):
            continue
        if first is not None and f - first > 1:
            runs.append((first, f - 1))
        first, trial = (f, current) if current is not None else (None, None)
    if first is not None and first < count:
        runs.append((first, count))
    if (
        count >= 6
        and plan.get("fps", 24) <= 36
        and not manual
        and not spans
        and not plan.get("plants")
        and not plan.get("tripod")
        and any(d.get("method") in ("2d", "3d") for d in rows.values())
    ):
        from drawing_clock import repeated, merge_runs

        exact = {f for a, b in runs for f in range(a + 1, b + 1)}
        added = repeated(paths, rows, fixed, exact, thumbnail)
        if added:
            plan["pan_holds"] = [a for a, b, pan in added if pan]
            runs = sorted(runs + [(a, b) for a, b, pan in added])
        runs = merge_runs(runs, paths, rows, fixed, set(plan.get("pan_holds", [])), thumbnail)
        if plan.get("actor_clock"):
            from actor_clock import extend

            runs, kept = extend(paths, rows, fixed, runs, set(plan.get("pan_holds", [])), thumbnail)
            if kept:
                plan["actor_holds"] = kept
    return runs


def restrict(plan, pins):
    """Require exact values at the held drawing and the release. Never move a story pin."""
    held = set()
    for a, b in plan.get("holds", ()):
        held.update((a, b))
        if b < plan["frames"]:
            held.add(b + 1)
    return held | pins


def freeze(samples, holds):
    """Save both ends in the editable curves as well as the exposure sheet."""
    from copy import deepcopy

    for a, b in holds:
        for f in range(a + 1, b + 1):
            samples[f] = deepcopy(samples[a])
