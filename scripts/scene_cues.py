"""Sparse blocking for the parts of a performance that the reference cannot measure."""

from collections import defaultdict
from copy import deepcopy

import numpy as np

from body import CHANNELS, read_value
from timing import Curve, fields, integer, keyframe, number, span, vector


def action_targets(action, side):
    """A cue is an editable intention. The acting hand is always the actor's own."""
    sign = 1 if side == "right" else -1
    hand = side + "_arm"
    free = "left_arm" if sign == 1 else "right_arm"

    def pose(height, lean, turn, reach, other, gaze, shift=0, forward=0, bank=0):
        return dict(
            hip=height,
            lean=lean,
            twist=sign * turn,
            tilt=bank * sign,
            move=[shift * sign, forward],
            look=[gaze[0] * sign, gaze[1], 0],
            **{hand: [*reach, 0], free: [*other, 0]},
        )

    if action == "glance":
        return {"look": [-37 * sign, 5, -4 * sign], "twist": -7 * sign, "tilt": -3 * sign}
    if action == "nod":
        return {"look": [0, -22, 0], "lean": 6}
    if action == "brace":
        return pose(1.72, 13, 0, (29, 17), (35, 15), (0, 2), 0.07, -0.08, 2)
    if action == "duck":
        return pose(1.52, 45, 7, (47, 16), (21, 21), (-13, -14), -0.09, -0.45, 10)
    if action == "dodge":
        return pose(1.73, 11, -13, (-13, 15), (35, 11), (-18, 0), 0.21, 0.035, -18)
    if action == "reach":
        return pose(1.91, 9, 14, (92, 5), (-19, 12), (-8, -4), 0.07, 0.09, 3)
    if action == "offer":
        return pose(1.89, 4, 10, (85, 7), (1, 7), (-7, -12), 0.04, 0.04, 2)
    if action == "signal":
        return pose(1.96, -3, 5, (146, 31), (-4, 8), (-26, 13), -0.14, 0.045, 5)
    if action == "recoil":
        return pose(1.78, -17, -15, (41, 18), (55, 9), (-13, 11), -0.13, -0.14, -7)
    if action == "catch":
        return pose(1.81, 8, 7, (96, 5), (59, 11), (-6, -2), 0.09, 0.06, 2)
    if action == "throw":
        return pose(1.89, 15, 26, (122, 6), (-21, 17), (0, 9), -0.08, 0.12, 5)
    if action == "strike":
        return pose(1.84, 12, 22, (95, 3), (32, 7), (0, -1), 0.06, 0.13, 3)
    if action == "load":
        return pose(1.65, 21, -5, (-51, 13), (-43, 15), (0, 6), 0.03, -0.17, 2)
    if action == "land":
        return pose(1.63, 24, 5, (30, 26), (24, 21), (0, -16), -0.04, -0.08, 3)
    if action == "lift":
        return pose(1.98, -5, 0, (158, 12), (148, 17), (0, 25), 0, -0.04, 0)
    raise ValueError(f"Unknown scene cue {action!r}. Use a target pose for a new action.")


def as_channels(data, where):
    fields(data, CHANNELS, where)
    if not data:
        raise ValueError(f"{where} needs a channel")
    return {k: np.array(read_value(k, v, where), float) for k, v in data.items()}


def rest(k):
    if k == "hip":
        return np.array(1.94)
    if k.endswith("_arm"):
        return np.array([3.0, 5.0, 0.0])
    size = CHANNELS[k]
    return np.zeros(size) if size > 1 else np.array(0.0)


def emit(v):
    return np.round(np.asarray(v), 6).tolist()


def walk(path, n):
    """Place alternating contacts on a straight travel path. Both feet settle at the destination."""
    fields(path, "from to by first steps lift settle", "walk")
    a, b = span(path, n, "walk")
    end = vector(path.get("by"), 2, "walk.by")
    length = float(np.linalg.norm(end))
    if length < 0.18:
        raise ValueError("Use move for a small weight shift")
    # In a side-step the leading foot makes room before the other foot
    # closes. Never make the trailing leg pass through its planted partner.
    toward = "right" if end[0] > 0 else "left"
    first = path.get("first", toward)
    offset = int(first != toward)
    pairs = int(np.ceil(abs(end[0]) / 0.65))
    stagger = max(2, int(np.ceil(length / 1.35)) + 1)
    if first not in ("right", "left"):
        raise ValueError("Choose the first swinging foot")
    count = integer(
        path.get("steps", max(stagger, 2 * pairs + offset) if abs(end[0]) > 0.07 else stagger),
        "steps",
        2,
    )
    if b - a < 3 * count or length / (count - 1) > 1.85:
        raise ValueError(
            "Allow three or more frames per step and at most 1.85 studs between contacts"
        )
    sideways = abs(end[0]) > 0.07
    groups = (count - offset) // 2
    if sideways and (groups < 1 or abs(end[0]) / groups > 1.05):
        raise ValueError(
            "Allow paired steps towards the travel side, with the second foot closing the stance"
        )
    times = [a + round((b - a) * i / count) for i in range(count + 1)]
    rows, steps = {}, []
    support = {s: (1, np.array([s * 0.54, 0.0])) for s in (-1, 1)}
    direction = 1 if first == "right" else -1

    def plant(s, f):
        lo, xy = support[s]
        steps.append(
            {"part": "right_leg" if s == 1 else "left_leg", "from": lo, "to": f, "at": emit(xy)}
        )

    for i, (lo, hi) in enumerate(zip(times, times[1:])):
        s = direction * (-1) ** i
        plant(s, lo)
        xy = end * min(1.0, (i + 1) / (count - 1)) + [s * 0.54, 0]
        # Travel is midway between the two actual contacts at each exchange.
        position = 0.5 * (support[1][1] + support[-1][1])
        if sideways:
            advance = min(1.0, max(0.0, ((i + 2 - offset) // 2) / groups))
            xy[0] = end[0] * advance + s * 0.54
        support[s] = (hi, xy)
        mid = (lo + hi) // 2
        rows[lo] = dict(
            travel=[*emit(position), 0.0],
            hip=1.94 if i == 0 else 1.87,
            lean=3 if i == 0 else 6,
            move=[0, 0],
            twist=7 * s if i else 0,
            right_arm=[3 + s * (17 if i else 0), 7 + (10 if sideways else 0), 1],
            left_arm=[3 - s * (17 if i else 0), 7 + (10 if sideways else 0), -1],
        )
        rows[mid] = dict(hip=1.985, move=[-0.075 * s, 0], tilt=2.4 * s, twist=0)
    for s in (-1, 1):
        plant(s, n)
    rows[b] = dict(
        travel=[*emit(end), 0.0],
        hip=1.925,
        move=[0, 0],
        lean=2,
        tilt=0,
        twist=0,
        right_arm=[5, 6, 0],
        left_arm=[2, 6, 0],
    )
    stride = {"steps": steps, "lift": path.get("lift", 0.165), "sweep": 9}
    # When both feet have arrived, let the hips travel over a planted stance.
    # A zero interval requests continuing heel/toe rolls after the last step.
    settle = integer(path.get("settle", min(4, n - b)), "walk.settle", 0, n - b)
    if settle:
        stride["settle"] = settle
    return stride, rows


def blocking(role, source, n, readings=(), windows=()):
    """Keep complete authored channels, even between sparse keys. Fill unowned intervals only."""
    actor = deepcopy(source)
    if not isinstance(actor, dict):
        raise ValueError(f"Specify an actor object for {role}")
    cues = actor.pop("cues", [])
    path = actor.pop("walk", None)
    keys = actor.pop("keys", {})
    if not isinstance(cues, list) or not isinstance(keys, dict):
        raise ValueError(f"{role} needs a list of cues and a table of keys")
    tracks = defaultdict(dict)
    for k, v in keys.items():
        tick = keyframe(k, n, role)
        for channel, value in as_channels(v, f"{role} F{tick}").items():
            tracks[channel][tick] = value
    authored = {k: set(line) for k, line in tracks.items()}
    if path is not None:
        if any(k in actor for k in ("plants", "stride", "feet", "flights")) or "travel" in tracks:
            raise ValueError(f"{role} walk owns travel and both feet")
        actor["stride"], legs = walk(path, n)
        for f, row in legs.items():
            for k, v in as_channels(row, "walking").items():
                tracks[k].setdefault(f, v)
    staged = defaultdict(list)
    for cue in cues:
        fields(
            cue,
            "action hand from beat hold to strength target channels anticipate follow",
            role + " cue",
        )
        a, b = span(cue, n, "cue")
        hit = integer(cue.get("beat"), "beat", a, b)
        hold = integer(cue.get("hold", hit), "hold", hit, b)
        hand = cue.get("hand")
        act = cue.get("action")
        if (
            act in ("reach", "offer", "throw", "catch", "strike", "signal", "dodge", "glance")
            and hand is None
        ):
            raise ValueError(f"Name {role}'s own side for {act}")
        if hand is not None and hand not in ("right", "left"):
            raise ValueError("Choose left or right")
        if ("target" in cue) == ("action" in cue):
            raise ValueError("Specify either a target pose or an action")
        goal = as_channels(
            cue["target"] if "target" in cue else action_targets(act, hand or "right"),
            role + " cue",
        )
        channels = cue.get("channels", list(goal))
        if (
            not isinstance(channels, list)
            or not channels
            or any(not isinstance(k, str) or k not in goal for k in channels)
            or len(set(channels)) != len(channels)
        ):
            raise ValueError("Choose distinct channels present in this cue")
        strength = number(cue.get("strength", 1), "cue strength")
        if not 0 < strength <= 1.2:
            raise ValueError("Cue strength must be positive and at most 1.2")
        anticipate = number(
            cue.get("anticipate", 0.085 if act in ("throw", "strike", "signal") else 0),
            "anticipate",
        )
        follow = number(
            cue.get("follow", 0.075 if act in ("throw", "strike", "reach", "signal") else 0),
            "follow",
        )
        if not 0 <= anticipate <= 0.4 or not 0 <= follow <= 0.25:
            raise ValueError("Choose a bounded anticipation and follow-through")
        for k in channels:
            if k not in (
                "hip",
                "move",
                "lean",
                "tilt",
                "twist",
                "look",
                "right_arm",
                "left_arm",
                "right_leg",
                "left_leg",
                "face",
                "right_arm_shift",
                "left_arm_shift",
                "right_leg_shift",
                "left_leg_shift",
            ):
                raise ValueError(f"Key {k} separately from the cue")
            if any(max(a, s[0]) < min(b, s[1]) or (s[0] == a and s[1] == b) for s in staged[k]):
                raise ValueError(f"Overlapping cues for {role}.{k}. Split their channels.")
            staged[k].append((a, b, hit, hold, hand, goal[k], strength, anticipate, follow, act))
    # The sparse cue owns the phrase. Preserve every explicit key on that curve.
    extra_handles = defaultdict(dict)
    for k, phrases in staged.items():
        line = tracks[k]
        base = Curve(list(line.items())) if line else lambda f: rest(k)
        for a, b, hit, hold, hand, v, strength, anticipate, follow, act in sorted(phrases):
            # Walking supplies the unoccupied channels. A hand cue takes
            # priority over incidental counter-swing, never over authored keys.
            for f in list(line):
                if a < f < b and f not in authored.get(k, ()):
                    del line[f]

            def add(f, t):
                start = base(f)
                line.setdefault(f, start + (v - start) * t)

            lead = (
                1
                if k in ("move", "hip")
                else 2
                if k == "look"
                else -1
                if hand and k.endswith("_arm") and not k.startswith(hand)
                else 0
            )
            if a < hit:
                add(a, 0.0)
                if hit - a >= 6:
                    wind = a + max(2, round((hit - a) * 0.4))
                    if anticipate and k == "hip":
                        # Gather before stretching. Do not drive the pelvis up through lift-off.
                        start = base(wind)
                        load = max(1.48, min(start, v) - min(0.17, 1.25 * anticipate) * strength)
                        line.setdefault(wind, np.asarray(load))
                    elif anticipate and k == "move":
                        # Start over the other foot, then carry through to the acting side.
                        add(wind, -min(0.55, 4.0 * anticipate) * strength)
                    elif anticipate and k not in ("hip", "look"):
                        add(wind, -anticipate * strength)
                    elif lead > 0:
                        add(wind, strength * (0.54 if lead == 1 else 0.72))
                    elif lead < 0:
                        add(wind, 0.12 * strength)
            if act == "signal" and k == hand + "_arm":
                # Show the outside of a raised block. Straight interpolation through
                # a forward reach would hide its length in a frontal two-shot.
                def sweep(f):
                    start = base(f)
                    mid = np.array([81.0, 55.0, 0.0])
                    line.setdefault(f, start + (mid - start) * strength)

                def silhouette(start, end, reverse=False):
                    # Shape the lift in quarters of its own action time.
                    # Carry the elbow side past the lens before settling. Keep
                    # authored breakdowns, linear interpolation and any handles.
                    span = end - start
                    planned = authored.get(k, set())
                    if (
                        span < 6
                        or any(start <= f <= end for f in planned)
                        or k in actor.get("linear", [])
                        or k in actor.get("tangents", {})
                    ):
                        return False
                    for u, goal, deriv in (
                        (0.25, (9, 17, 0), None),
                        (0.5, (61, 41, 0), (295, 48, 0)),
                        (0.75, (129, 39, 0), (128, -65, 0)),
                    ):
                        f = start + round((1 - u if reverse else u) * span)
                        if f in line:
                            continue
                        initial = base(f)
                        line[f] = initial + (np.asarray(goal, dtype=float) - initial) * strength
                        if deriv:
                            slope = np.asarray(deriv) * (strength / span) * (-1 if reverse else 1)
                            extra_handles[k][str(f)] = {"in": emit(slope), "out": emit(slope)}
                    return True

                if hit - a >= 7:
                    start = a + max(2, round((hit - a) * 0.4)) if anticipate else a
                    if not silhouette(start, hit):
                        sweep(a + round((hit - a) * 0.74))
                if b - hold >= 8:
                    end_hold = (
                        hold + max(1, round(0.20 * (b - hold))) if follow and hold == hit else hold
                    )
                    if not silhouette(end_hold, b, True):
                        sweep(hold + round((b - hold) * 0.44))
            add(hit, strength)
            if hold > hit:
                held = line[hit]
                line.setdefault(hold, held)
            if hold < b:
                if b - hold >= 5 and follow and hold == hit and k not in ("hip", "move"):
                    add(hold + max(1, round(0.2 * (b - hold))), strength * (1.0 + follow))
                if b - hold >= 6 and lead:
                    add(hold + round(0.56 * (b - hold)), strength * (0.32 if lead > 0 else 0.58))
                add(b, 0)
    # Source-derived channels are selected by the director. A hard key or an acted phrase wins.
    original = {k: Curve(list(v.items())) for k, v in tracks.items() if v}
    used = defaultdict(list)
    for f, row in readings:
        for k, v in as_channels(row, "trace").items():
            if f in authored.get(k, ()) or any(a <= f <= b for a, b, *_ in staged[k]):
                continue
            tracks[k][f] = v
            used[f].append(k)
    # Do not let a first or last observation become a default pose for
    # an entire preceding or following shot. Preserve both sides of a cut.
    for window in windows:
        a, b = span(window, n, "trace")
        for k in window["channels"]:
            if not any(k in row and a <= f <= b for f, row in used.items()):
                continue
            for f in (a - 2, a - 1, b + 1, b + 2):
                if not 1 <= f <= n or any(
                    q.get("from", 1) <= f <= q.get("to", q.get("from", 1)) and k in q["channels"]
                    for q in windows
                ):
                    continue
                if k.endswith(("_elbow", "_knee")) and k not in original:
                    value = tracks[k][min(tracks[k], key=lambda z: abs(f - z))].copy()
                    value[2] = 0.0
                else:
                    value = original[k](f) if k in original else rest(k)
                tracks[k].setdefault(f, value)
    if not any(tracks.values()):
        raise ValueError(f"Give {role} at least a rest pose, a cue, a step or a measured interval")
    out = defaultdict(dict)
    for k, line in tracks.items():
        for f, v in line.items():
            out[str(f)][k] = emit(v)
    for name, handles in extra_handles.items():
        actor.setdefault("tangents", {}).setdefault(name, {}).update(handles)
    actor["keys"] = dict(sorted(out.items(), key=lambda q: int(q[0])))
    if not any(k in actor for k in ("plants", "flights", "stride", "feet")) and not any(
        k == "travel" or "_leg" in k or k.endswith(("_knee", "_clearance")) for k in tracks
    ):
        actor["feet"] = "stand"
    return actor, dict(used)
