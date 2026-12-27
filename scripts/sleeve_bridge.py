"""Repair a drifting shoulder inside a short wrist occlusion, preserving measured poses."""

from copy import deepcopy
import numpy as np
from body import Actor
from capture_support import intervals
from landmarks import CHAINS
from mechanics import PARTS, shoulder_seats
from polish_moves import put
from recorded_motion import limb
from rig_clearance import HALF, gap, fraction, upper_gap
from space import mix, inverse


def play(actor, start, stop, held):
    """Use the exposure clock even if an unkeyed channel interpolates through the hold."""
    rows = []
    for i in range(4 * start, 4 * stop + 1):
        f = i // 4
        t = held.get(f, i / 4)
        rows.append(actor.posed(t)[0])
    return {p: np.array([r[p] for r in rows]) for p in PARTS}


def shoulder(body, part):
    socket, end, _, _ = shoulder_seats(body)[part]
    return np.maximum(socket - 0.47, np.minimum(socket - 0.26, end - 1.10))


def measures(body, part):
    limb = body[part]
    torso = body["torso"]
    bury = fraction(limb, torso, HALF["torso"])
    collisions = [
        -gap(limb, HALF[part], body[k], HALF[k]) - 0.17 for k in PARTS if k not in ("torso", part)
    ]
    sole = limb[:, 2, 3] - np.abs(limb[:, 2, :3]) @ HALF[part]
    return np.stack([*collisions, -sole, upper_gap(limb, torso) - 0.025, bury - 0.33])


def speed(body, part):
    m = body[part][::4]
    r = m[:, :3, :3]
    turn = np.degrees(np.arccos(np.clip((np.sum(r[1:] * r[:-1], axis=(1, 2)) - 1) / 2, -1.0, 1.0)))
    length = np.linalg.norm(np.diff(m[:, :3, 3] - m[:, :3, 2], axis=0), axis=1)
    return turn.max(), length.max(), length.sum()


def shape(trial, actor, part, start, stop, held, mode):
    def relative(f):
        m = actor.posed(held.get(f, f))[0]
        return inverse(m["torso"]) @ m[part]

    def top(mat):
        return mat[:3, 3] + mat[:3, 2]

    a, b = relative(start), relative(stop)
    ticks = sorted({held.get(f, f) for f in range(start + 1, stop)})
    targets = {}
    for i, t in enumerate(ticks, 1):
        u = i / (len(ticks) + 1)
        # Test even timing, a leading change, a late change and a socket-only edit.
        if mode == "lead":
            u = 1.0 - (1.0 - u) ** 1.5
        if mode == "late":
            u = u**1.5
        original = actor.channels(t)
        chest = actor.posed(t)[0]["torso"]
        centre = (1 - u) * top(a) + u * top(b)
        rot = relative(t) if mode == "socket" else mix(a, b, u)
        position = chest[:3, 3] + chest[:3, :3] @ (centre - rot[:3, 2])
        angles = limb(rot[:3, :3], 1 if part == "right_arm" else -1, original[part])
        offset = part + "_shift"
        base = actor.posed(t, {**original, part: angles, offset: np.zeros(3)})[0][part][:3, 3]
        targets[t] = (angles, position - base)
    turns = {}
    shifts = {}
    for f in range(start + 1, stop):
        turn, shift = targets[held.get(f, f)]
        row = actor.channels(f)
        turns[f] = turn - row[part]
        shifts[f] = shift - row.get(offset, 0.0)
    if mode != "socket":
        put(trial, actor, part, turns)
    put(trial, actor, offset, shifts)


def try_gap(data, n, fps, part, start, stop, held):
    actor = Actor("Shoulder", data, n, False, [], fps)
    if part not in actor.curves or "face" in actor.curves or np.any(actor.at):
        return
    base = play(actor, start, stop, held)
    error = shoulder(base, part)
    if error.max() <= 0.0 or error[[0, -1]].max() > 0.0:
        return
    limit = np.maximum(0.0, measures(base, part)) + 0.001
    turn, peak, total = speed(base, part)
    # A sleeve detached from the shoulder shortens the apparent radius.
    # Allow only the travel needed to restore that radius on the way in and out.
    socket, end, _, _ = shoulder_seats(base)[part]
    extra = min(0.30 * total, 2.0 * max(0.0, socket.max() - 0.15) + max(0.0, end.max() - 1.0))
    best = None
    for mode in ("socket", "even", "lead", "late"):
        trial = deepcopy(data)
        shape(trial, actor, part, start, stop, held, mode)
        candidate = Actor("Check", trial, n, False, [], fps)
        after = play(candidate, start, stop, held)
        if (
            shoulder(after, part).max() > 0.0
            or np.any(measures(after, part) > limit)
            or not np.allclose(base[part][[0, -1]], after[part][[0, -1]], rtol=0.0, atol=1.0e-6)
        ):
            continue
        angle, travel, path = speed(after, part)
        if angle > turn + 0.01 or travel > peak + 0.07 or path > total + extra:
            continue
        score = angle + 8.0 * travel + 3.0 * path
        if best is None or score < best[0]:
            best = score, trial
    if best is not None:
        data.update(best[1])
        return True


def repair(data, n, fps, rows, cuts):
    if (
        not data.get("timing")
        or data.get("plants")
        or data.get("flights")
        or data.get("pins")
        or data.get("lag")
        or data.get("capture")
        or data.get("stride")
        or data.get("bridges")
        or data.get("linear")
    ):
        return []
    held = {f: a for a, b, _ in data["timing"] for f in range(a, b + 1)}
    result = []
    for part in ("left_arm", "right_arm"):
        joint, elbow, tip = CHAINS[part]
        absent = [tip not in rows.get(f, {}).get("uv", {}) for f in range(1, n + 1)]
        for start, end in intervals(absent):
            stop = end + 1
            if start < 1 or stop > n or end - start > max(3, round(0.24 * fps)):
                continue
            if stop != held.get(stop, stop) or any(
                held.get(f, f) <= start for f in range(start + 1, stop)
            ):
                continue
            if any(start < k <= stop for k in cuts):
                continue
            group = [rows.get(f, {}) for f in range(start, stop + 1)]
            if any(
                d.get("method") != "2d"
                or d.get("corrected")
                or tip in d.get("inferred", {})
                or not {joint, elbow} <= d.get("uv", {}).keys()
                for d in group
            ):
                continue
            if not any(f in held for f in range(start + 1, stop)):
                continue
            if try_gap(data, n, fps, part, start, stop, held):
                result.append((part, start + 1, stop - 1))
    return result
