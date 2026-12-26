"""Infer ground prints from alternating contacts in a clear side view."""

import math

import numpy as np

from grounding import LEGS
from refine import axes, spacing
from retarget import bar
from seating import sole
from sole_roll import pitch


def readings(observed, samples, ticks):
    """Estimate where each tilted block would be if rolled flat without slipping."""
    z = np.full((2, len(ticks)), np.nan)
    reach = z.copy()
    for i, f in enumerate(ticks):
        data = observed[f]
        hip = samples[f].get("travel", samples[f].get("move", [0.0, 0.0]))[1]
        for j, leg in enumerate(LEGS):
            if leg not in data["body"] or leg not in samples[f]:
                continue
            p, r = data["body"][leg]
            if r[2, 2] < 0.42:
                continue
            edge = -math.copysign(0.5, r[2, 1])
            reach[j, i] = p[1] - hip - r[1, 2] + edge * (r[1, 1] - 1)
            z[j, i] = sole((p, r))
    return reach, z


def contact_runs(d, z, direction):
    """Find near-floor passes from ahead of the hip to behind it.

    A passing free leg can cross under the torso too. Require a sustained
    backwards sweep, enough reach on both sides and a quiet contact edge.
    """
    intervals = set()
    for j, row in enumerate(direction * d):
        low = (z[j] < 0.175) & (np.abs(row) < 1.39)
        pairs = np.flatnonzero((row[:-1] >= 0) & (row[1:] < 0))
        for i in pairs:
            if not low[i] or not low[i + 1]:
                continue
            a, b = i, i + 1
            while a > 0 and low[a - 1] and row[a - 1] >= row[a] - 0.145:
                a -= 1
            while b + 1 < len(row) and low[b + 1] and row[b + 1] <= row[b] + 0.145:
                b += 1
            if b - a < 2 or min(row[a], -row[b]) < 0.14 or row[a] - row[b] < 1.0:
                continue
            x = np.arange(a, b + 1)
            speed, base = np.polyfit(x, -row[a : b + 1], 1)
            if speed <= 0.015 or np.percentile(abs(row[a : b + 1] + speed * x + base), 90) > 0.30:
                continue
            intervals.add((int(a), int(b), j, float(speed)))
    return sorted(intervals)


def trimmed_runs(d, z, direction):
    intervals = set()
    for j, row in enumerate(direction * d):
        low = (z[j] < 0.20) & (np.abs(row) < 1.54)
        pairs = np.flatnonzero((row[:-1] >= 0) & (row[1:] < 0))
        for i in pairs:
            if not low[i] or not low[i + 1]:
                continue
            a, b = i, i + 1
            while a > 0 and low[a - 1] and row[a - 1] >= row[a] - 0.145:
                a -= 1
            while b + 1 < len(row) and low[b + 1] and row[b + 1] <= row[b] + 0.145:
                b += 1
            if b - a < 2:
                continue
            # A fast foot can reach low in the recovery, stop, and only
            # then load. Use the sweep through the middle of the stance to
            # trim a late swing and the toe that is already lifting.
            k = np.arange(a, b + 1)
            x = k - i
            y = row[a : b + 1]
            # Take the contiguous pass through the hip. At high speed
            # the toe can enter this band once on the way up, leave it
            # at full reach and enter again when weight actually transfers.
            keep = np.abs(y) < 1.09
            keep[: i - a + 1] = np.logical_and.accumulate(keep[i - a :: -1])[::-1]
            keep[i - a + 1 :] = np.logical_and.accumulate(keep[i - a + 1 :])
            if keep.sum() < 3:
                keep = np.ones(len(y), bool)
            speed, at = np.polyfit(x[keep], -y[keep], 1)
            if speed <= 0.015:
                continue
            err = np.abs(y + x * speed + at)
            # Bound total movement away from the fitted support print.
            while a < i and (err[0] > 0.23 or row[a] - row[a + 1] < -0.07):
                a += 1
                err = err[1:]
            while b > i + 1 and (err[-1] > 0.23 or row[b - 1] - row[b] < -0.07):
                b -= 1
                err = err[:-1]
            if b - a < 2 or min(row[a], -row[b]) < 0.11 or row[a] - row[b] < 0.96:
                continue
            x = np.arange(a, b + 1)
            speed, at = np.polyfit(x, -row[a : b + 1], 1)
            if speed <= 0.015 or np.percentile(abs(row[a : b + 1] + speed * x + at), 90) > 0.27:
                continue
            intervals.add((int(a), int(b), j, float(speed)))
    return sorted(intervals)


def choose(d, z, root, fps, trim=False):
    moving = np.ptp(root) > 1.6
    results = []
    # Short, fast sweeps can look like a backward step. In a running
    # silhouette the recovering heel rises substantially on the trailing
    # side. Require this cue on both legs before excluding a direction.
    bias = []
    for i in range(2):
        rear = z[i, d[i] < -1.25]
        front = z[i, d[i] > 1.25]
        if len(rear) or len(front):
            bias.append(max(rear, default=0.0) - max(front, default=0.0))
    for direction in (1, -1):
        spans = (trimmed_runs if trim else contact_runs)(d, z, direction)
        if moving:
            spans = [
                (a, b, j, v)
                for a, b, j, v in spans
                if 0.42 < direction * (root[b] - root[a]) / ((b - a) * v) < 1.85
            ]
        if len(spans) < 2 or any(old[2] == new[2] for old, new in zip(spans, spans[1:])):
            continue
        speeds = np.array([x[3] for x in spans])
        speed = float(np.median(speeds))
        if not 0.9 < speed * fps < 30 or np.ptp(speeds) > speed * 0.95:
            continue
        centres = np.array([(a + b) * 0.5 for a, b, _, _ in spans])
        # A two-footed hop or platform shift can move both shoes past
        # the hip together. Demand distinct weight transfers.
        if np.min(np.diff(centres) * speed) < 0.70:
            continue
        if not moving:
            if len(bias) == 2 and max(direction * v for v in bias) < -0.19:
                continue
            # A locked framing and fixed pelvis only determine relative
            # motion. Accept a tracking shot only with a repeatable cycle.
            if np.max(abs(np.diff(centres) * speed - 2.55)) > 2.2:
                continue
            lead = max(3, (centres[1] - centres[0]) * 0.9)
            tail = max(3, (centres[-1] - centres[-2]) * 0.9)
            if spans[0][0] > lead or len(root) - 1 - spans[-1][1] > tail:
                continue
        bonus = 1.7 if len(bias) == 2 and min(direction * v for v in bias) > 0.19 else 1.0
        results.append((sum(b - a for a, b, _, _ in spans) * bonus, spans, direction * speed))
    if not results:
        return None
    results.sort(reverse=True)
    if len(results) > 1 and results[0][0] < results[1][0] * 1.35:
        return None
    _, spans, signed_speed = results[0]
    travel = root - root[0] if moving else np.arange(len(root)) * signed_speed
    return travel, spans


def behind_leg(group, d, z, travel, spans, view, aspect, size, fps):
    """Test a rolling support through a brief overlap in a three-quarter walk.

    A far foot can appear to lift at the instant the near shoe covers it.
    Require a low sweep on both legs and a matching rate of travel. Only
    estimate the hidden part of a print. Leave the observation untouched.
    """
    if len(spans) < 2 or not 0.48 < abs(view[0, 0]) < 0.78 or abs(view[2, 2]) > 0.25:
        return d, travel, spans
    if not np.allclose(np.diff(travel), travel[1] - travel[0], atol=1e-6):
        return d, travel, spans
    if any(b - a < 0.3 * fps for a, b, _, _ in spans):
        return d, travel, spans
    slopes = np.array([-np.median(np.diff(d[j, a : b + 1])) for a, b, j, _ in spans])
    speed = float(np.median(slopes))
    if not 1.5 < speed * fps < 6.75 or np.max(abs(slopes - speed)) > 0.22 * speed:
        return d, travel, spans
    far = 1 if view[2, 0] > 0 else 0
    overlap = np.zeros(len(group), bool)
    for i, g in enumerate(group):
        q = g["uv"]
        if not {"left_ankle", "right_ankle"} <= q.keys():
            continue
        diff = np.abs((q["left_ankle"] - q["right_ankle"]) * [aspect, 1]) / size[i]
        overlap[i] = diff[0] < 0.57 and diff[1] < 0.70
    if not np.any(overlap):
        return d, travel, spans
    proposed = np.arange(len(group)) * speed
    result = []
    guide = d.copy()
    useful = False
    for a, b, j, rate in spans:
        if j != far:
            result.append((a, b, j, rate))
            continue
        # Fit the intercept using the visible part of the pass, before
        # the laterally displaced shoe crosses over the trailing one.
        valid = (~overlap[a : b + 1]) & (z[j, a : b + 1] < 0.15)
        if valid.sum() < max(4, int(fps * 0.18)):
            return d, travel, spans
        anchors = (d[j] + proposed)[a : b + 1][valid]
        at = np.median(anchors)
        if np.ptp(anchors) > 0.35:
            return d, travel, spans
        # The leg can still be on the ground as the other one comes
        # through. Do not extend beyond a symmetric, reachable step.
        finish = b
        while finish + 1 < len(group) and finish - b < 0.17 * fps:
            k = finish + 1
            if (
                not overlap[k]
                or not np.isfinite(d[j, k])
                or not z[j, k] <= 0.25
                or proposed[k] - at > min(1.28, at - proposed[a] + 0.08)
            ):
                break
            finish = k
        amend = overlap[a : finish + 1]
        if amend.sum() > fps * 0.34:
            return d, travel, spans
        target = at - proposed[a : finish + 1]
        if np.any(abs(target[amend]) > 1.40):
            return d, travel, spans
        guide[j, a : finish + 1][amend] = target[amend]
        useful |= finish > b or np.max(np.abs(d[j, a : b + 1] - guide[j, a : b + 1])) > 0.25
        result.append((a, finish, j, rate))
    if useful:
        return guide, proposed, result
    return d, travel, spans


def estimate(observed, samples, ticks, plan):
    group = [observed[f] for f in ticks]
    if len(ticks) < 10 or ticks[-1] - ticks[0] + 1 != len(ticks):
        return None
    if any(g.get("turn") or g["method"] == "marks" for g in group):
        return None
    if max(abs(samples[f]["lean"]) for f in ticks) > 53:
        return None
    view = axes(group)
    if abs(view[0, 1]) < 0.63 or abs(view[2, 2]) > 0.55:
        return None
    aspect = plan["input_aspect"]
    size = np.array([bar(g, aspect) for g in group])
    if np.percentile(size, 90) > np.percentile(size, 10) * 1.35:
        return None
    hip = np.array([g["uv"]["hip"] for g in group])
    y = (hip - hip[0]) * [aspect, -1] @ view[:2, 1] * (2 / np.median(size))
    root = spacing(
        np.asarray(ticks), y, np.ones(len(y)), 1.8 * np.clip((plan["fps"] / 24) ** 4, 0.15, 90)
    )
    d, z = readings(observed, samples, ticks)
    brief = all(q.get("detector") == "stride" for q in group)
    result = choose(d, z, root, plan["fps"], brief)
    if result is None and brief:
        result = choose(d, z, root, plan["fps"])
    if result is None:
        return None
    travel, spans = result
    if brief:
        d, travel, spans = behind_leg(group, d, z, travel, spans, view, aspect, size, plan["fps"])
    if np.ptp(root) <= 1.6 and plan.get("tripod"):
        return None
    prints = []
    for a, b, j, _ in spans:
        at = float(np.median(travel[a : b + 1] + d[j, a : b + 1]))
        # A free swing often flattens just before contact. Trim frames
        # that still advance with the hip, even if the sole looks low.
        while a < b and abs(travel[a] + d[j, a] - at) > 0.245:
            a += 1
        while b > a and abs(travel[b] + d[j, b] - at) > 0.245:
            b -= 1
        if b - a < 2 or np.max(abs(travel[a : b + 1] + d[j, a : b + 1] - at)) > 0.34:
            return None
        at = float(np.median(travel[a : b + 1] + d[j, a : b + 1]))
        prints.append((a, b, j, at))
    # Identify a braking or quiet stance at the ends only when both shoes
    # and the hip stay in the same small region.
    for edge, sign in [(0, 1), (len(y) - 1, -1)]:
        if not np.all(abs(d[:, edge]) < 0.22):
            continue
        i = edge
        while (
            0 <= i + sign < len(y)
            and abs(travel[i + sign] - travel[edge]) < 0.19
            and np.all(abs(d[:, i + sign]) < 0.28)
        ):
            i += sign
        if abs(i - edge) < 3 or any(
            min(i, edge) <= b and max(i, edge) >= a for a, b, _, _ in prints
        ):
            continue
        a, b = sorted((edge, i))
        travel[a : b + 1] = np.median(travel[a : b + 1])
        for j in range(2):
            at = float(np.median(travel[a : b + 1] + d[j, a : b + 1]))
            lo, hi = a, b
            while (
                lo > 0
                and abs(travel[lo - 1] + d[j, lo - 1] - at) < 0.22
                and abs(d[j, lo - 1]) < 0.78
                and z[j, lo - 1] < 0.10
            ):
                lo -= 1
            while (
                hi + 1 < len(y)
                and abs(travel[hi + 1] + d[j, hi + 1] - at) < 0.22
                and abs(d[j, hi + 1]) < 0.78
                and z[j, hi + 1] < 0.10
            ):
                hi += 1
            if any(k == j and lo <= end + 1 and hi >= start - 1 for start, end, k, _ in prints):
                continue
            prints.append((lo, hi, j, at))
    # The shot can open on double support. Recover a trailing print only
    # while its observed heel stays low and its pivot stays in one place.
    for edge, sign in [(0, 1), (len(y) - 1, -1)]:
        for j in range(2):
            if not (0.48 < abs(d[j, edge]) < 1.2 and z[j, edge] < 0.09):
                continue
            at = travel[edge] + d[j, edge]
            i = edge
            while (
                0 <= i + sign < len(y)
                and z[j, i + sign] < 0.125
                and abs(d[j, i + sign]) < 1.38
                and abs(travel[i + sign] + d[j, i + sign] - at) < 0.14
            ):
                i += sign
            a, b = sorted((i, edge))
            if b - a < 1 or any(j == k and a <= hi + 1 and b >= lo - 1 for lo, hi, k, _ in prints):
                continue
            prints.append((a, b, j, float(np.median(travel[a : b + 1] + d[j, a : b + 1]))))
    # Recover the vertical weight shift before the lens fit. If every
    # drawing is lifted onto a flat floor first, the camera bobs instead.
    centre = np.array([(g["uv"]["hip"] + g["uv"]["neck"]) * 0.5 for g in group])
    up = (centre - np.median(centre, axis=0)) * [aspect, -1] @ view[:2, 2] * (2 / np.median(size))
    up = spacing(
        np.asarray(ticks), up, np.ones(len(y)), 0.22 * np.clip((plan["fps"] / 24) ** 4, 0.15, 90)
    )
    heights = 1.865 + np.clip(up, -0.20, 0.14)
    return travel, sorted(prints), heights, bool(np.ptp(root) <= 1.6)


def swing_phase(prints, tick, limb, interval):
    """Normalise the free swing. Estimate the ends of a clipped step from the other foot."""
    contacts = [(a, b) for a, b, j, _ in prints if j == limb]
    if any(a <= tick <= b for a, b in contacts):
        return 0.0
    before = max((b for a, b in contacts if b < tick), default=None)
    after = min((a for a, b in contacts if a > tick), default=None)
    if before is None:
        before = contacts[0][1] - 2 * interval
    if after is None:
        after = contacts[-1][0] + 2 * interval
    if not before < tick < after:
        return 0.0
    return (tick - before) / (after - before)


def swing(observed, samples, ticks, prints, travel, classic, fps):
    """Give a passing leg clearance. Keep the forward reach of the distal block."""
    from seating import classic_pose, portable_pose, gap, CHEST

    if not classic:
        from body import Actor

        actor = Actor("Rig", {"keys": {"1": {"hip": 2.0}}}, 2, False, [])
    # Use the alternating contacts to estimate cadence. Ignore the
    # clipped partial contact at the edge and the final static brace.
    centres = [(a + b) / 2 for a, b, _, _ in prints if abs(travel[b] - travel[a]) > 1.0]
    if len(centres) < 2:
        return
    interval = np.median(np.diff(centres))
    if interval <= 1:
        return
    speed = float(np.median(np.diff(travel))) * fps
    run = np.clip((abs(speed) - 6.0) / 8.0, 0.0, 1.0)
    for j, leg in enumerate(LEGS):
        side = leg.split("_")[0]
        knee = side + "_knee"
        shift = leg + "_shift"
        sign = 1 if j == 0 else -1
        # Use a short hole between two seen poses for interpolation only.
        # This does not create any observations or certify a missing ankle.
        visible = [f for f in ticks if leg in samples[f]]
        for a, b in zip(visible, visible[1:]):
            if b - a > max(2, round(0.15 * fps)):
                continue
            for f in range(a + 1, b):
                t = (f - a) / (b - a)
                for k in (leg, knee):
                    samples[f][k] = (1 - t) * samples[a][k] + t * samples[b][k]
        for i, f in enumerate(ticks):
            row = samples[f]
            if leg not in row:
                continue
            row.setdefault(shift, np.zeros(3))
            u = swing_phase(prints, i, j, interval)
            if u <= 0:
                continue
            # In a near-profile run, depth noise on the hidden side can
            # drive the passing knee through the planted leg. Bound only
            # the lateral deviation. Leave the observed swing untouched.
            for k in (leg, knee):
                row[k][1] = np.clip(row[k][1], -0.5, 6.0)
            row[shift][0] = np.clip(row[shift][0] * sign, 0.0, 0.11) * sign
            blocks = classic_pose(row, {}) if classic else portable_pose(row, actor)
            p, r = blocks[leg]
            w = math.sin(math.pi * u)
            lift = (0.13 + 0.34 * run) * w**1.25
            drive = math.copysign((0.06 + 0.22 * run) * w * w, speed)
            delta = np.array([0.0, drive, max(0.0, lift - sole((p, r)))])
            # Keep the top of the leg in the hip even on the fastest
            # passing pose. A closer floor is preferable to a broken joint.
            for _ in range(5):
                if gap(blocks["torso"], CHEST, (p + delta, r)) <= -0.02:
                    break
                delta[:2] *= 0.5
            if not classic:
                row[side + "_clearance"] = lift
                delta[2] = 0.0
            row[shift] += delta
            blocks = classic_pose(row, {}) if classic else portable_pose(row, actor)
            observed[f]["body"][leg] = blocks[leg]


def relocate(data, row, key, position, hip):
    """Move the sample and its camera-fit copy by exactly the same amount."""
    old = np.r_[row.get(key, [0.0, 0.0])[:2], row["hip"]]
    row[key] = position[:2].copy() if key == "move" else position.copy()
    delta = position + np.array([0.0, 0.0, hip]) - old
    row["hip"] = hip
    data["body"] = {p: (x + delta, r) for p, (x, r) in data["body"].items()}
    data["torso"] = data["body"]["torso"][0]


def solve(observed, samples, cuts, plan, pins, classic):
    """Infer each shot independently. A cut alone cannot create a step."""
    if not plan.get("clip") or plan.get("plants") or plan.get("flights"):
        return []
    if not plan.get("holds"):
        from brace import solve as brace

        if fixed := brace(observed, samples, cuts, plan, pins, classic):
            return fixed
    notes = []
    origin = np.zeros(3)
    key = "move" if classic else "travel"
    for start, end in zip(cuts, [*cuts[1:], plan["frames"] + 1]):
        ticks = sorted(f for f in observed if start <= f < end)
        if not ticks:
            continue
        held = any(start <= a < end for a, _ in plan.get("holds", ()))
        solved = (
            None if held or len(ticks) != end - start else estimate(observed, samples, ticks, plan)
        )
        if solved is None:
            # Preserve any explicit --travel curve and carry only the
            # distance already travelled before this shot.
            begin = np.r_[samples[ticks[0]].get(key, [0.0, 0.0])[:2], 0.0]
            for f in ticks:
                row = samples[f]
                position = np.r_[row.get(key, [0.0, 0.0])[:2], 0.0] + origin - begin
                if not np.allclose(begin, origin):
                    relocate(observed[f], row, key, position, row["hip"])
                    observed[f]["stage_offset"] = origin - begin
            origin = position
            continue
        travel, prints, heights, follow = solved
        if follow:
            pins.update((ticks[1], ticks[-2]))
        for a, b, j, target in prints:
            # A two-frame gap is enough for a one-frame release on
            # either side. At a cut keep the boundary fully discrete.
            edge = ticks[a] == start and start > 1 or ticks[b] == end - 1 and end <= plan["frames"]
            row = {
                "part": LEGS[j],
                "from": ticks[a],
                "to": ticks[b],
                "at": [
                    round(float(origin[0] + (0.54 if j == 0 else -0.54)), 5),
                    round(float(target + origin[1]), 5),
                ],
                "yaw": 0.0,
                "blend": 0 if edge else 1,
                "roll": True,
            }
            plan["plants"].append(row)
            pins.update((ticks[a], ticks[b]))
        for i, f in enumerate(ticks):
            row = samples[f]
            data = observed[f]
            position = origin + np.array([0.0, travel[i], 0.0])
            if follow:
                data["follow"] = position
            elif np.any(origin):
                data["stage_offset"] = origin
            hip = min(heights[i], row["hip"])
            for a, b, _, target in prints:
                if a <= i <= b:
                    # Keep the proximal end buried slightly within the hips.
                    theta = math.radians(pitch(target - travel[i]))
                    height = 2 * math.cos(theta) + 0.5 * abs(math.sin(theta))
                    hip = min(hip, height - 0.055)
            relocate(data, row, key, position, hip)
            if classic:
                row.pop("up", None)
        swing(observed, samples, ticks, prints, travel, classic, plan["fps"])
        origin = position
        notes.append(
            f"Estimated {len(prints)} rolling contacts F{ticks[0]}–{ticks[-1]}, {travel[-1] - travel[0]:.2f} studs of travel. Check heel, toe, transfer and camera. Use --support free to disable."
        )
    return notes
