"""Choose short passages to inspect. The animator decides if anything is wrong."""

import numpy as np

from played_arc import LIMBS, length
from motion_evidence import ENDS, shots


def moments(take, evidence, limit=8):
    """Find events on the original clock without assuming a particular action.

    Track change in the wrist and ankle paths relative to the chest.
    A parallel pan cancels. Weight shifts, held drawings and a reversal in
    the image can matter even if all the projected endpoints line up.
    """
    rows = evidence.arrays
    seen = rows["seen"][:, ENDS]
    image = rows["image"][:, ENDS]
    played = rows["played_screen"]
    raw_center = take.refs.trunk.mean(axis=1)
    center = take.trunk.mean(axis=1)
    valid = take.refs.measured[:, None] & seen
    motion = image - raw_center[:, None]
    mismatch = played - center[:, None] - motion
    fps = take.refs.fps
    events = []

    def add(i, part, reason, priority):
        events.append((priority, int(i) + 1, part, reason))

    for start, end in shots(take.refs.cut):
        # A cut resets the derivative. Neither side of a cut is a swing.
        cells = np.arange(start + 1, end)
        for i in cells:
            if take.refs.hold[i - 1] and not take.refs.hold[i]:
                add(i, "body", "Check the release from a held drawing.", 6)
            if take.refs.air[i - 1] != take.refs.air[i]:
                add(i, "legs", "Check the last load or first landing.", 7)
            elif np.any(take.refs.support[i - 1] != take.refs.support[i]):
                add(i, "legs", "Follow the pelvis over the supporting end.", 4)
        for d in evidence.details["review"]:
            if start < d["first"] <= end and "reversal" in d["check"]:
                add(d["first"] - 1, d["part"], "Distinguish an accent from a mistaken reversal.", 8)
        # Find a representative action and a residual timing change per
        # short window. Require real observations on both sides of a step.
        width = max(2, round(1.5 * fps))
        for i in range(0, len(cells), width):
            f = cells[i : i + width]
            paired = valid[f] & valid[f - 1]
            for data, why, rank in (
                (motion, "Inspect the fastest motion relative to the trunk.", 3),
                (mismatch, "Compare the change of speed and direction.", 5),
            ):
                step = length(data[f] - data[f - 1])
                step[~paired | ~np.isfinite(step)] = 0.0
                if step.size and step.max() > 0.001:
                    t, j = np.unravel_index(np.argmax(step), step.shape)
                    add(f[t], LIMBS[j], why, rank + min(0.95, float(step[t, j]) * 5))
            # If a tip goes behind a prop or a second actor, inspect both
            # sides of the loss. Do not infer that it changed ownership.
            mask = (seen[f] != seen[f - 1]) & (take.refs.measured[f] & take.refs.measured[f - 1])[
                :, None
            ]
            for t, j in np.argwhere(mask):
                add(f[t], LIMBS[j], "Verify identity across a missing measurement.", 2)

    # Keep full-rate playback for the whole shot. Spread the expensive
    # quarter-frame inspections across time before revisiting any section.
    selected = []
    radius = max(2, round(0.22 * fps))
    used = set()
    span = max(1, int(np.ceil(take.count / limit)))
    events.sort(key=lambda row: (-row[0], row[1], row[2]))
    for gaps in (True, False):
        for _, f, part, why in events:
            cell = (f - 1) // span
            if (gaps and cell in used) or any(abs(f - p["frame"]) <= radius for p in selected):
                continue
            selected.append(dict(frame=f, part=part, question=why))
            used.add(cell)
            if len(selected) >= limit:
                break
        if len(selected) >= limit:
            break
    if not selected:
        selected = [
            dict(
                frame=(take.count + 1) // 2,
                part="body",
                question="Compare the sustained silhouette and support.",
            )
        ]
    return sorted(selected, key=lambda p: p["frame"])


def index(track, take):
    track.details["attention"] = moments(take, track)
    track.details["fixed_poses"] = sorted(
        int(i) for i in take.refs.guard - getattr(take.refs, "torso_only", set())
    )
    track.details["torso_targets"] = sorted(getattr(take.refs, "torso_only", set()))
    track.details["contacts"] = [
        dict(part=LIMBS[j], first=a + 1, last=e) for j, a, e in take.refs.contacts
    ]
