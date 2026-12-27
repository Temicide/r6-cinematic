"""Stock R6 blocks. Authored angles drive rigid pieces, planted feet and timed endpoint constraints."""

from collections import defaultdict

import numpy as np

from space import LEGS, PARTS, SIZES, Z, frame, gap, point, rx, ry, rz, sole, xyz
from timing import (
    Curve,
    delayed,
    fields,
    integer,
    keyframe,
    number,
    span,
    vector,
    weight,
)

# Channel shape stays constant. Individual keys may omit any unchanging channels.
CHANNELS = {
    "move": 2,
    "travel": 3,
    "hip": 1,
    "face": 1,
    "lean": 1,
    "tilt": 1,
    "twist": 1,
    "look": 3,
    **{p: 3 for p in PARTS[2:]},
    **{p + "_shift": 3 for p in PARTS[2:]},
    **{side + "_" + joint: 3 for side in ("right", "left") for joint in ("elbow", "knee")},
    "left_clearance": 1,
    "right_clearance": 1,
}


def read_value(name, v, where):
    n = CHANNELS[name]
    if n == 1:
        return number(v, where)
    if name.endswith(("_elbow", "_knee")):
        row = vector(v, 3, where)
        if not 0 <= row[2] <= 1:
            raise ValueError(f"{where}: guide distance must be between 0 and 1 stud")
        return row
    if name in PARTS[2:] and isinstance(v, list) and len(v) == 2:
        v = [*v, 0]
    return vector(v, n, where)


def xyz_at(v, where):
    if isinstance(v, list) and len(v) == 2:
        v = [*v, 0.0]
    return vector(v, 3, where)


def tie(torso, m, part, size=None):
    """Keep an arm's upper edge seated through shoulder rotation without changing its length."""
    sa, sb = SIZES["torso"], SIZES[part] if size is None else size
    d = gap(torso, sa, m, sb)
    if d <= 0.00001:
        return
    # Pull against the separating axis only. Moving the entire hand backwards shortens a reach.
    diff = m[:3, 3] - torso[:3, 3]
    a, b = torso[:3, :3], m[:3, :3]
    cross = np.cross(a.T[:, None, :], b.T[None, :, :]).reshape(9, 3)
    lens = np.linalg.norm(cross, axis=1)
    ok = lens > 1e-6
    axes = np.vstack((a.T, b.T, cross[ok] / lens[ok, None]))
    lim = np.abs(axes @ a) @ (sa * 0.5) + np.abs(axes @ b) @ (sb * 0.5) - 0.025
    for _ in range(6):
        dot = axes @ diff
        ds = np.abs(dot) - lim
        i = int(np.argmax(ds))
        if ds[i] <= 1e-6:
            break
        diff -= np.sign(dot[i]) * ds[i] * axes[i]
    m[:3, 3] = torso[:3, 3] + diff


def guide_block(torso, m, part, axes, guide):
    """Translate one rigid limb. The second direction is a posing guide, never another bone.

    Follow the line to the reference elbow or knee while keeping the visible block
    parallel to the forearm or shin. Project the upper 45 percent back into contact.
    """
    swing, spread, amount = guide
    if amount == 0:
        return
    sign = 1 if part.startswith("right") else -1
    upper = axes @ rx(swing) @ ry(-sign * spread)
    delta = amount * (m[:3, 2] - upper[:, 2])
    if np.linalg.norm(delta) < 1e-9:
        return
    # Moving the middle to the elbow or knee can otherwise leave just the hand touching.
    shoulder = m.copy()
    proximal = 0.55 * m[:3, 2]
    shoulder[:3, 3] += delta + proximal
    tie(torso, shoulder, part, (SIZES[part] * (1, 1, 0.45)))
    base = m[:3, 3].copy()
    m[:3, 3] = shoulder[:3, 3] - proximal
    # Keep a folded block from disappearing inside the shirt. A deliberate manual
    # shift still comes afterwards, and the general collision pass checks that move.
    if gap(torso, SIZES["torso"], m, SIZES[part]) < -0.50:
        change = m[:3, 3] - base
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = (lo + hi) * 0.5
            m[:3, 3] = base + change * mid
            if gap(torso, SIZES["torso"], m, SIZES[part]) < -0.50:
                hi = mid
            else:
                lo = mid
        m[:3, 3] = base + change * lo


class Actor:
    def __init__(self, role, data, n, loop, anchors, fps=24):
        fields(
            data,
            "at keys feet plants stride flights pins lag linear tangents cadence timing color trim style mask bridges capture",
            role,
        )
        self.capture = None
        if "capture" in data:
            from capture_path import ContactPath

            if loop or n < 2:
                raise ValueError("Fit a continuous capture before authoring a loop")
            self.capture = ContactPath(data["capture"], n)
        self.role = role
        self.d = data
        self.at = vector(data.get("at", [0, 0, 0, 0]), 4, role + ".at")
        self.stage = frame(self.at[:3], rz(self.at[3]))
        self.loop = loop
        self.n = n
        self.lag = data.get("lag", {})
        fields(self.lag, CHANNELS, role + ".lag")
        for k, v in self.lag.items():
            if abs(number(v, k)) > n:
                raise ValueError(f"{role} lag exceeds the duration")
        self.fixed = {}
        feet = data.get("feet", {})
        if feet == "stand":
            feet = {"left_leg": [-0.54, 0], "right_leg": [0.54, 0]}
        fields(feet, LEGS, role + ".feet")
        for p, at in feet.items():
            if isinstance(at, dict):
                fields(at, "at out", p)
                loc = xyz_at(at.get("at"), p)
                angle = number(at.get("out", 0), p + ".out")
                if not 0 <= angle <= 45:
                    raise ValueError("Fixed leg spread must be between 0 and 45 degrees")
                turn = ry(angle * (-1 if p.startswith("right") else 1))
                # 'at' gives the sole centre in plan view and the floor elevation.
                fixed = frame(loc + turn[:, 2], turn)
                fixed[2, 3] += loc[2] - sole(fixed)
                self.fixed[p] = self.stage @ fixed
            else:
                self.fixed[p] = self.stage @ frame(xyz_at(at, p) + (0, 0, 1))
        self.plants = []
        self.rolling = set()
        self.pins = {integer(p, "pin", high=n) for p in data.get("pins", [])}
        for r in data.get("plants", []):
            fields(r, "part from to at yaw blend roll", role + ".plants")
            a, b = span(r, n, "plant")
            part = r.get("part")
            if part not in LEGS or part in feet:
                raise ValueError(
                    f"{role}: plant one leg without a permanent feet target for the same leg"
                )
            at = xyz_at(r.get("at"), "plant at")
            dest = self.stage @ frame(at + (0, 0, 1.0), rz(number(r.get("yaw", 0), "plant yaw")))
            fade = integer(r.get("blend", 2), "plant blend", 0, n)
            for p, lo, hi, _, old in self.plants:
                if p == part and not (
                    b < lo and b + fade <= lo - old or hi < a and hi + old <= a - fade
                ):
                    raise ValueError(f"{role}: overlapping {p} plants or blends, shorten the blend")
            roll = r.get("roll", False)
            if type(roll) is not bool:
                raise ValueError(f"{role}: plant roll must be true or false")
            if roll:
                self.rolling.add((part, a))
            self.plants.append((part, a, b, dest, fade))
            self.pins.update([a, b])
            if b < n:
                self.pins.add(b + 1)
        self.pins.update(anchors)
        self.pins.add(1)
        if not loop:
            self.pins.add(n)
        self.stride = None
        if "stride" in data:
            from stride import Footsteps, Stride

            if not isinstance(data["stride"], dict):
                raise ValueError(f"{role}: stride needs a speed or steps")
            self.stride = (
                Footsteps(data["stride"], n, loop, self)
                if "steps" in data["stride"]
                else Stride(data["stride"], n, fps, loop)
            )
            if self.fixed or self.plants:
                raise ValueError(f"{role}: stride controls both feet")
            self.pins.update(self.stride.pins)
        self.flights = []
        for jump in data.get("flights", []):
            fields(jump, "from to height", role + " flight")
            start, end = span(jump, n, "flight")
            rise = number(jump.get("height"), "apex above the end-to-end line")
            if end - start < 2 or rise <= 0:
                raise ValueError(
                    f"{role}: an airborne arc needs at least one free tick and positive height"
                )
            if (
                self.stride
                or self.fixed
                or any(lo < end and hi > start for _, lo, hi, _, _ in self.plants)
            ):
                raise ValueError(
                    f"{role}: release both legs during flight. Plant through launch or from landing."
                )
            if any(a < end and b > start for a, b, _ in self.flights):
                raise ValueError("Overlapping flights")
            self.flights.append((start, end, rise))
            self.pins.update((start, start + 1, round((start + end) / 2), end - 1, end))
        # A failed shoulder solve between two sound poses can be replaced
        # with a single interval of local translation. Keep all rotations.
        self.bridges = {}
        bridges = data.get("bridges", {})
        if not isinstance(bridges, dict):
            raise ValueError(f"{role}: index bridges by the start frame")
        for label, parts in bridges.items():
            start = keyframe(label, n - 1, role)
            if not isinstance(parts, list) or not parts or any(p not in PARTS[2:4] for p in parts):
                raise ValueError(f"{role}: a bridge needs one or both arm names")
            self.bridges[start] = set(parts)
        self.curves = {}
        keys = data.get("keys")
        if not isinstance(keys, dict) or not keys:
            raise ValueError(f"{role}: supply pose keys")
        linear = data.get("linear", [])
        if not isinstance(linear, list) or set(linear) - CHANNELS.keys():
            raise ValueError(f"{role}: unknown linear tracks")
        tracks = defaultdict(list)
        for label, row in keys.items():
            f = keyframe(label, n + int(loop), role)
            fields(row, CHANNELS, f"{role} frame {f}")
            for name, value in row.items():
                if self.stride and (
                    (name == "travel" and self.stride.speed is not None)
                    or name == "face"
                    or name.removesuffix("_shift") in LEGS
                ):
                    raise ValueError(
                        f"{role}: stride controls the legs and heading, a repeating stride also supplies travel"
                    )
                if name.endswith("_knee") and (
                    self.stride or name.split("_")[0] + "_leg" in self.fixed
                ):
                    raise ValueError(
                        f"{role}: a stride or fixed shoe owns that leg. Use {name} on a free leg"
                    )
                if name.endswith("_clearance"):
                    if self.stride or name.split("_")[0] + "_leg" in self.fixed:
                        raise ValueError(
                            f"{role}: set {name} only on a freely swinging leg outside stride control"
                        )
                    if number(value, name) < 0:
                        raise ValueError("Sole clearance is a minimum height above the stage")
                if name in self.fixed:
                    raise ValueError(
                        f"{role}: {name} is already fixed by feet, use plants for partial locks"
                    )
                if name.endswith("_shift") and name[:-6] in self.fixed:
                    raise ValueError(f"{role}: a fixed shoe cannot also shift")
                tracks[name].append((f, read_value(name, value, f"{role} {name} {f}")))
        self.keys = {int(label) for label in keys if int(label) <= n}
        if not tracks:
            raise ValueError(f"{role}: empty pose keys")
        for name, rows in tracks.items():
            self.curves[name] = Curve(rows, n if loop else None, name in linear)
        handles = data.get("tangents", {})
        fields(handles, self.curves, f"{role}.tangents")
        for name, keys in handles.items():
            if not isinstance(keys, dict) or not keys:
                raise ValueError(f"{role}: index tangents by the frame of each pose")
            shaped = {}
            for label, pair in keys.items():
                f = keyframe(label, n + int(loop), role)
                if f not in {t for t, _ in tracks[name]}:
                    raise ValueError(f"{role}: key {name} at {f} before shaping its tangent")
                fields(pair, "in out", f"{role}.{name} tangents")
                if not pair:
                    raise ValueError("Use in, out or both for a tangent")
                width = CHANNELS[name]
                shaped[f] = {
                    side: number(v, name) if width == 1 else vector(v, width, name)
                    for side, v in pair.items()
                }
            self.curves[name].tangents(shaped)
        if self.stride and self.stride.speed is None and "travel" not in self.curves:
            raise ValueError(f"{role}: supply travel keys for a sequence of steps")
        unused = set(self.lag).union(linear) - self.curves.keys()
        if unused:
            raise ValueError(f"{role}: missing tracks for {sorted(unused)}")

    def channels(self, f):
        d = {}
        for name, c in self.curves.items():
            t = delayed(
                f, self.lag.get(name, 0), self.pins | ({self.n + 1} if self.loop else set())
            )
            d[name] = c(t)
        return d

    def evaluate(self, f, values=None):
        blocks, origin = self.posed(f, values)
        for a, b, height in self.flights:
            if not a < f < b:
                continue
            u = (f - a) / (b - a)
            start, s0 = self.posed(a)
            end, s1 = self.posed(b)
            lift = Z * (height * 4 * u * (1 - u))
            delta = (1 - u) * centre(start) + u * centre(end) + lift - centre(blocks)
            for m in blocks.values():
                m[:3, 3] += delta
            origin[:3, 3] = (1 - u) * s0[:3, 3] + u * s1[:3, 3] + lift
        return blocks, origin

    def posed(self, f, values=None):
        from space import mix

        d = self.channels(f) if values is None else values
        travel = self.stride.origin(f) if self.stride else d.get("travel", (0, 0, 0))
        at = self.stage @ frame(travel)
        # The virtual loop endpoint inherits F1's planted targets in the next traversal.
        tick = f
        cycle = np.zeros(3)
        if self.loop and f >= self.n + 1 and not self.stride:
            tick = f - self.n
            first = self.channels(tick).get("travel", (0, 0, 0))
            cycle = self.stage[:3, :3] @ (np.asarray(travel) - first)
        origin = at @ frame((0, 0, 3))
        facing = at[:3, :3] @ rz(d.get("face", 0))
        hip = point(at, (*d.get("move", (0, 0)), d.get("hip", 2.0)))
        chest = facing @ rx(-d.get("lean", 0)) @ ry(-d.get("tilt", 0)) @ rz(d.get("twist", 0))
        mid = hip + Z * 0.15 + chest[:, 2] * 0.85
        torso = frame(mid, chest)
        if "look" in d:
            left, up, tilt = d["look"]
            head = facing @ rz(left) @ rx(up) @ ry(-tilt)
        else:
            head = chest
        blocks = {"torso": torso, "head": frame(mid + chest[:, 2] + 0.5 * head[:, 2], head)}
        for p in PARTS[2:]:
            if self.stride and p in LEGS:
                blocks[p] = self.stage @ self.stride.leg(
                    f, p, (*d.get("move", (0, 0)), d.get("hip", 2.0)) + np.asarray(travel)
                )
                continue
            if p in self.fixed:
                blocks[p] = self.fixed[p].copy()
                blocks[p][:3, 3] += cycle
                continue
            side = 1 if p.startswith("right") else -1
            swing, out, roll = d.get(p, (0, 0, 0))
            leg = p in LEGS
            rot = (facing if leg else chest) @ rx(swing) @ ry(-side * out) @ rz(-side * roll)
            if leg:
                joint = hip + facing[:, 0] * 0.5 * side
            else:
                # Rotate around the shoulder edge. Keep the block touching in forward and overhead arcs.
                joint = point(torso, (side, 0, 0.55)) + rot @ (0.5 * side, 0, 0.45)
            m = frame(joint - rot[:, 2], rot)
            if not leg:
                tie(torso, m, p)
            guide_name = p.split("_")[0] + ("_knee" if leg else "_elbow")
            if guide_name in d:
                guide_block(torso, m, p, facing if leg else chest, d[guide_name])
            if p + "_shift" in d:
                m[:3, 3] += facing @ d[p + "_shift"]
            if leg:
                key = p.split("_")[0] + "_clearance"
                # A grounded minimum ends at lift-off. During flight the
                # centre-of-mass correction moves the whole figure together.
                if key in d and not any(a < tick < b for a, b, _ in self.flights):
                    m[2, 3] += max(0.0, self.at[2] + d[key] - sole(m))
                for target, a, b, held, fade in self.plants:
                    if target != p:
                        continue
                    # A zero-frame plant still has a continuous departure and
                    # arrival during smooth flight. Without this, a free leg can
                    # jump to the planted transform at the exact contact tick.
                    width = fade
                    if not fade and any(lo < tick < hi for lo, hi, _ in self.flights):
                        width = 1
                    if (w := weight(tick, a, b, width)) <= 0:
                        continue
                    locked = frame(cycle) @ held
                    if (p, a) in self.rolling:
                        from sole_roll import tilted

                        locked = tilted(locked, hip)
                    m = mix(m, locked, w)
                    if w < 1 and ((p, a) in self.rolling or key in d):
                        m[2, 3] += max(0.0, self.at[2] - sole(m))
            blocks[p] = m
        return blocks, origin


def centre(row):
    # Constant block-volume weights give a trajectory proxy independent of costume detail.
    return (row["torso"][:3, 3] * 2 + sum(row[p][:3, 3] for p in PARTS[1:])) / 7


def tip(m, part):
    return point(m, (0.0, 0.0, -1.0)) if part in PARTS[2:] else m[:3, 3].copy()


def contact_point(row, actors, world):
    """Use the actual held prop transform when the point is on a tool."""
    offset = np.asarray(row.get("a_offset", (0, 0, 0)))
    if "via" in row:
        return point(world[row["via"]], offset)
    role, part = row["a"].split(".")
    m = actors[role][part]
    return tip(m, part) + m[:3, :3] @ offset


def contact_target(row, actors, world):
    if "at" in row:
        return xyz_at(row["at"], "contact point")
    owner, _, part = row["b"].partition(".")
    offset = vector(row.get("offset", [0, 0, 0]), 3, "contact offset")
    if part:
        m = actors[owner][part]
        return tip(m, part) + m[:3, :3] @ offset
    return point(world[owner], offset)


def pin_part(parts, part, goal, w):
    """Slide a posed arm to the exact endpoint. Large or impossible corrections stay visible to QA."""
    m = parts[part]
    correction = (goal - tip(m, part)) * w
    m[:3, 3] += correction
    return float(np.linalg.norm(correction))


def prop_matrix(row, actors):
    role, p = row["part"].split(".")
    m = actors[role][p]
    local = vector(row.get("offset", [0, 0, 0]), 3, "mount offset")
    rot = xyz(vector(row.get("rotate", [0, 0, 0]), 3, "mount rotation"))
    return frame(tip(m, p) + m[:3, :3] @ local, m[:3, :3] @ rot)
