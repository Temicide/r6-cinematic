"""Translate explicit load, push and flight spans to both R6 backends."""

import math
from landmarks import vector

LEGS = ("right_leg", "left_leg")


def intervals(marks, n):
    """Authoritative spans are inclusive. Flight endpoints are still grounded."""
    from reference_block import frame

    plants, flights = [], []
    pins = set()

    def rows(name, allowed):
        values = marks.get(name, [])
        if not isinstance(values, list):
            raise ValueError(f"{name} must be an array")
        for i, d in enumerate(values, 1):
            label = f"{name}[{i}]"
            if not isinstance(d, dict) or set(d) - set(allowed.split()):
                raise ValueError(f"{label} accepts {allowed}")
            a = frame(d.get("from"), n, label + " from")
            b = frame(d.get("to"), n, label + " to")
            if a > b:
                raise ValueError(f"{label} starts after it ends")
            pins.update(q for q in (a - 1, a, b, b + 1) if 1 <= q <= n)
            yield label, d, a, b

    for label, d, a, b in rows("plants", "part at from to yaw blend roll"):
        part = d.get("part")
        if part not in LEGS:
            raise ValueError(label + " needs right_leg or left_leg")
        point = vector(d.get("at"), {2}, label + " print in studs").tolist()
        yaw = d.get("yaw", 0)
        blend = d.get("blend", min(2, n))
        if type(yaw) not in (int, float) or not math.isfinite(yaw):
            raise ValueError(label + " yaw must be a finite angle")
        if type(blend) is not int or not 0 <= blend <= n:
            raise ValueError(label + " blend must be in frames")
        roll = d.get("roll", False)
        if type(roll) is not bool:
            raise ValueError(label + " roll must be true or false")
        for r in plants:
            if r["part"] != part:
                continue
            x, y = r["from"], r["to"]
            if min(y, b) >= max(x, a) or min(y, b) + blend + r["blend"] > max(x, a):
                raise ValueError(f"{label} overlaps another {part} plant or its blend")
        plants.append(
            {"part": part, "at": point, "from": a, "to": b, "yaw": float(yaw), "blend": blend}
        )
        if roll:
            plants[-1]["roll"] = True
    for label, d, a, b in rows("flights", "from to height"):
        height = d.get("height")
        if (
            b - a < 2
            or type(height) not in (int, float)
            or not math.isfinite(height)
            or height <= 0
        ):
            raise ValueError(label + " needs at least one air frame and positive height in studs")
        if any(r["from"] < b and r["to"] > a for r in plants + flights):
            raise ValueError(label + " overlaps a foot plant or flight")
        pins.update([a + 1, (a + b) // 2, b - 1])
        flights.append({"from": a, "to": b, "height": float(height)})
    return plants, flights, pins


def turns(observed, samples, cuts, plan, pins):
    """Suggest one clearance arc only for a complete, measured turn on a side view."""
    import numpy as np

    notes = []
    for a, b in zip(cuts, [*cuts[1:], plan["frames"] + 1]):
        ticks = sorted(k for k, d in observed.items() if a <= k < b and d.get("turn"))
        if len(ticks) < 6:
            continue
        lean = np.array([samples[x]["lean"] for x in ticks])
        direction = np.sign(lean[-1] - lean[0])
        total = (lean[-1] - lean[0]) * direction
        if not 290 < total < 430:
            continue
        angle = (lean - 360 * round(lean[0] / 360)) * direction
        moving = np.flatnonzero((angle > 26) & (angle < 334))
        if len(moving) < 4:
            continue
        first = ticks[max(0, int(moving[0]) - 3)]
        last = ticks[min(len(ticks) - 1, int(moving[-1]) + 3)]
        if first == a and first > 1 and first - 1 in samples:
            first -= 1
        # The torso usually unwinds before the feet reach a flat
        # landing. Look a short distance ahead for the first full sole.
        for f in range(last, min(b, last + max(2, round(plan["fps"] * 0.15)))):
            if f in observed and all(
                q in observed[f]["body"] and observed[f]["body"][q][1][2, 2] > 0.989 for q in LEGS
            ):
                last = f
                break
        if last - first < 4:
            continue
        if any(x < last and y > first for x, y in plan.get("holds", ())):
            notes.append(
                f"Skipped a guessed arc F{first}–{last} across held drawings. "
                "Mark takeoff and landing explicitly and check the timing."
            )
            continue
        # A moving camera cannot tell us launch velocity. Start with
        # a parabolic arc in rig units. Report the assumption as such.
        height = round(float(np.clip(4.5 * ((last - first) / plan["fps"]) ** 2, 1.0, 6.0)), 3)
        plan["flights"].append({"from": first, "to": last, "height": height})
        pins.update((first, first + 1, (first + last) // 2, last - 1, last))
        notes.append(
            f"Estimated a full rotation and flight F{first}–{last}, {height:g} studs high. Check takeoff, clearance and landing. Set flights explicitly to override."
        )
    return notes


def flight_preview(observed, flights, classic):
    """Account for the final mass-centre correction while solving the optical track."""
    from landmarks import CHAINS
    import numpy as np

    parts = ("torso", "head", *CHAINS)
    mass = (0.48, 0.08, 0.055, 0.055, 0.165, 0.165) if classic else (2, 1, 1, 1, 1, 1)

    def centre(d):
        use = [(d["body"][p][0], m) for p, m in zip(parts, mass) if p in d["body"]]
        points, weights = zip(*use)
        return np.average(points, weights=weights, axis=0)

    for jump in flights:
        a, b = jump["from"], jump["to"]
        if a not in observed or b not in observed:
            continue
        start = centre(observed[a])
        end = centre(observed[b])
        for f, d in observed.items():
            if not a < f < b:
                continue
            u = (f - a) / (b - a)
            offset = (1 - u) * start + u * end - centre(d)
            offset[2] += 4 * u * (1 - u) * jump["height"]
            d["body"] = {k: (p + offset, m) for k, (p, m) in d["body"].items()}
            d["torso"] = d["body"]["torso"][0]


def adjoining_support(observed, samples, plan, pins):
    """After an inferred turn, only hold a long stable stance beside it."""
    import numpy as np

    flights = plan["flights"]
    rows = []
    for a, b in zip(
        [1, *[r["to"] for r in flights]], [*[r["from"] for r in flights], plan["frames"]]
    ):
        group = [f for f in sorted(observed) if a <= f <= b]
        if b - a < 3 or len(group) < 0.7 * (b - a + 1):
            continue
        travel = np.array(
            [samples[f].get("travel", samples[f].get("move", [0.0, 0.0]))[:2] for f in group]
        )
        if np.ptp(travel, axis=0).max() > 0.3:
            continue
        if any(
            np.mean(
                [k in observed[f]["body"] and observed[f]["body"][k][1][2, 2] > 0.96 for f in group]
            )
            < 0.8
            for k in LEGS
        ):
            continue
        x, y = np.median(travel, axis=0)
        for sign, k in zip((1, -1), LEGS):
            rows.append(
                {
                    "part": k,
                    "at": [round(float(x + 0.54 * sign), 5), round(float(y), 5)],
                    "from": a,
                    "to": b,
                    "yaw": 0.0,
                    "blend": 1,
                }
            )
        pins.update([a, b])
    plan["plants"].extend(rows)
    return [
        f"Estimated planted stance F{r['from']}–{r['to']}. Check against both sole paths."
        for r in rows[::2]
    ]


def plant_preview(observed, samples, plants):
    """Match a planted end on the evaluation rig before estimating a camera."""
    import numpy as np
    from retarget import spin

    for f, d in observed.items():
        held = [p for p in plants if p["from"] <= f <= p["to"]]
        if not held:
            continue
        row = samples[f]
        # A sole lock replaces the free-leg swing. Preserve a low takeoff,
        # but avoid leaving the hips hanging above two upright leg blocks.
        if len(held) == 2 and not any(p.get("roll") for p in held):
            row.pop("up", None)
            offset = min(0.0, 1.94 - row["hip"])
            row["hip"] += offset
            d["body"] = {
                k: (p + np.array([0.0, 0.0, offset]), m) for k, (p, m) in d["body"].items()
            }
            d["torso"] = d["body"]["torso"][0]
        for p in held:
            standing = np.eye(4)
            standing[:3, 3] = np.r_[p["at"], 1.0]
            standing[:3, :3] = spin(2, p["yaw"])
            if p.get("roll"):
                from sole_roll import tilted

                hip = np.r_[row.get("move", [0.0, 0.0]), row["hip"]] + row.get("travel", 0.0)
                standing = tilted(standing, hip)
            d["body"][p["part"]] = standing[:3, 3], standing[:3, :3]
