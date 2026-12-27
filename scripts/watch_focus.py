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
                add(
                    d["first"] - 1,
                    d["part"],
                    "Distinguish an accent from a mistaken reversal.",
                    8,
                )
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

    if hasattr(take, "plane"):
        # A profile check can reveal an unplanned lift invisible in the
        # moving delivery camera. Preserve declared flights and exposures.
        for row in lift_windows(take.world, take.plane, take.refs.cuts):
            stop = min((x for x in take.refs.cuts if x > row["peak"]), default=take.count + 1)
            at = min(stop - 2, int(row["peak"] - 0.5))
            if row["side"] == "above":
                if take.refs.air[at] or row["last"] - row["first"] < 0.5:
                    continue
                if row["first"] <= 1 and row["last"] >= take.count:
                    continue
                why = "Check the gap under the lowest block against the intended lift or weight transfer."
            else:
                why = "Check the low edge against the intended support surface."
            add(at, row["part"], why, 7 + min(0.95, abs(row["clearance"])))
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


# These are distances to the actor's stage plane. Nearness is not evidence
# of bearing weight. Keep the description independent of pose selection.
def heights(world, floor):
    from played_arc import HALVES

    m = np.asarray(world, dtype=float)
    if (
        m.ndim != 4
        or m.shape[1:] != (6, 4, 4)
        or len(m) < 1
        or not np.isfinite(m).all()
        or not np.isfinite(floor)
    ):
        raise ValueError("Expected finite evaluated six-block poses and actor height")
    return m[:, :, 2, 3] - (np.abs(m[:, :, 2, :3]) * HALVES).sum(-1) - floor


def periods(mask, cuts):
    """Return inclusive tick pairs. Keep a cut between adjacent true samples."""
    from played_arc import spans

    starts = [4 * (f - 1) for f in sorted(set(cuts) | {1})]
    if starts[0] != 0 or starts[-1] >= len(mask):
        raise ValueError("Shot outside the sample clock")
    for a, b in zip(starts, [*starts[1:], len(mask)]):
        for first, last in spans(mask[a:b]):
            yield a + first - 1, a + last - 1


def lift_windows(world, floor, cuts):
    """Locate off-plane passages and penetrations even between two drawings."""
    from space import PARTS

    h = heights(world, floor)
    base = np.min(h, axis=1)
    rows = []
    for above, mask in ((True, base > 0.075), (False, base < -0.025)):
        for a, b in periods(mask, cuts):
            tick = a + int(np.argmax(abs(base[a : b + 1])))
            rows.append(
                dict(
                    first=1 + a / 4,
                    last=1 + b / 4,
                    peak=1 + tick / 4,
                    clearance=round(float(base[tick]), 5),
                    part=PARTS[np.argmin(h[tick])],
                    side="above" if above else "below",
                )
            )
    return sorted(rows, key=lambda x: x["first"])


def support_record(world, floor, cuts):
    """Measure leaning, edge roll and potential slip in a reloaded rig."""
    from space import PARTS, SIGN, SIZES

    h = heights(world, floor)
    if len(h) % 4 != 1:
        raise ValueError("Keep the complete quarter-frame clock")
    intervals = []
    for j, part in enumerate(PARTS):
        for a, b in periods(np.abs(h[:, j]) <= 0.04, cuts):
            m = world[a : b + 1, j]
            points = (SIGN * (0.5 * SIZES[part])) @ m[:, :3, :3].transpose(0, 2, 1)
            points += m[:, None, :3, 3]
            # The same material point has to stay near the plane. A rocking
            # shoe can legitimately transfer from one edge to the other.
            shared = np.max(abs(points[:, :, 2] - floor), axis=0) <= 0.04
            xy = points[:, shared, :2]
            offset = length(xy - xy[:1]).max(0)
            row = dict(
                first=1 + a / 4,
                last=1 + b / 4,
                part=part,
                common_corners=int(shared.sum()),
                best_corner_drift=round(float(offset.min()), 5) if len(offset) else None,
            )
            if j >= 2:
                tip = m[:, :2, 3] - m[:, :2, 2]
                row["end_drift"] = round(float(np.max(length(tip - tip[0]))), 5)
            intervals.append(row)
    return dict(
        plane=float(floor),
        samples=len(h),
        excursions=lift_windows(world, floor, cuts),
        near=sorted(intervals, key=lambda x: (x["first"], x["part"])),
    )


def support_notes(path, records, fps):
    from reference_block import write

    write(
        path / "support.json",
        dict(
            fps=fps,
            units="studs",
            samples_per_frame=4,
            reference="The horizontal plane through each actor's stage origin. Check the real surface and intended action before changing a pose.",
            excursions="Every block clears 0.075 or the lowest block passes below -0.025. Check the signed extremum at the peak frame.",
            near="Within 0.04 of the plane. Drift measures the largest horizontal distance from the start. A null corner drift can indicate an edge change.",
            takes=records,
        ),
    )


def include_support_edges(take, frames):
    """Keep the previous load and the following return inside the same shot."""
    checks = set(frames)
    marks = sorted(set(take.refs.cuts) | {1, take.count + 1})
    for gap in lift_windows(take.world, take.plane, take.refs.cuts):
        start = max(f for f in marks if f <= gap["peak"])
        stop = min(f for f in marks if f > gap["peak"]) - 1
        peak = min(stop, int(gap["peak"] + 0.5))
        if peak not in frames or (gap["side"] == "above" and take.refs.air[peak - 1]):
            continue
        a = max(start, int(gap["first"]) - 1)
        b = min(stop, int(np.ceil(gap["last"])) + 1)
        # A long flight keeps its original speed in the primary reel. For
        # short intervals render every in-between drawing, including both ends.
        if b - a <= 1.5 * take.refs.fps:
            checks.update(range(a, b + 1))
        else:
            checks.update((a, b))
    return checks


def check_support(folder, timing, roles, pair):
    """Retain older reviews. Verify the exact watch table when the reel declares one."""
    from reference_block import local, read

    if "support" not in timing:
        return False
    if timing["support"] != "support.json":
        raise ValueError("Use the original support table")
    table = read(local(folder, "support.json"))
    expected = {"Draft", "Revision"} if pair else {"Draft"}
    if (
        not isinstance(table, dict)
        or table.get("fps") != timing["fps"]
        or table.get("samples_per_frame") != 4
        or table.get("units") != "studs"
        or not isinstance(table.get("takes"), dict)
        or set(table["takes"]) != expected
    ):
        raise ValueError("Support views or clock changed")
    for cast in table["takes"].values():
        if not isinstance(cast, dict) or set(cast) != set(roles):
            raise ValueError("Support actors changed")
        for data in cast.values():
            if (
                not isinstance(data, dict)
                or data.get("samples") != 4 * timing["frames"] - 3
                or type(data.get("plane")) not in (float, int)
                or not np.isfinite(data["plane"])
                or not isinstance(data.get("near"), list)
                or not isinstance(data.get("excursions"), list)
            ):
                raise ValueError("Support samples changed")
    return True
