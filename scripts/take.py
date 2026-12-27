"""Compile a complete action, then choose drawings. No scene, project or Studio dependencies."""

import json
import re
from pathlib import Path

import numpy as np

from body import Actor, contact_point, contact_target, pin_part, prop_matrix, tip
from space import (
    LEGS,
    PARTS,
    angle,
    camera,
    frame,
    grip_angles,
    inverse,
    mix,
    point,
    revolution,
    xyz,
)
from timing import Curve, clock, fields, integer, keyframe, number, span, vector, weight


def load(path):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"Duplicate JSON key {k!r}. Combine poses or cues on that frame.")
            d[k] = v
        return d

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def write(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def name(v):
    if not isinstance(v, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}", v):
        raise ValueError(f"Use an identifier with letters, digits and underscores for {v!r}")
    if v.casefold() in {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }:
        raise ValueError(f"Choose a portable name other than {v!r}")
    return v


def color(v):
    if not isinstance(v, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", v):
        raise ValueError(f"Use a six-digit hex colour, got {v}")
    return v


def series(keys, n, size, where, linear=False, loop=False):
    if not isinstance(keys, dict) or not keys:
        raise ValueError(f"{where}: missing keys")
    rows = [(keyframe(t, n + int(loop), where), vector(v, size, where)) for t, v in keys.items()]
    return Curve(rows, n if loop else None, linear)


def yes(value, where):
    if type(value) is not bool:
        raise ValueError(f"{where} must be true or false")
    return value


class Take:
    def __init__(self, data):
        fields(
            data,
            "name fps frames loop mode priority actors props shots events contacts pins timing cadence aspect beats notes stage source story checks visibility",
            "motion",
        )
        if not isinstance(data.get("source", {}), dict):
            raise ValueError("source should be an object from study, or omit it for an original")
        if not isinstance(data.get("notes", ""), str):
            raise ValueError("notes must be a string")
        for key in ("shots", "pins", "timing", "contacts", "beats", "visibility"):
            if key in data and not isinstance(data[key], list):
                raise ValueError(f"{key} should be a list")
        if "events" in data and not isinstance(data["events"], dict):
            raise ValueError("events should be keyed by frame")
        self.data = data
        self.name = name(data.get("name"))
        self.n = n = integer(data.get("frames"), "frames", 2)
        self.fps = integer(data.get("fps", 24), "fps", 1, 120)
        self.loop = yes(data.get("loop", False), "loop")
        self.duration = n / self.fps
        self.mode = data.get("mode", "both")
        if self.mode not in ("clip", "scene", "both"):
            raise ValueError("mode is clip, scene or both")
        self.priority = data.get("priority", "Action")
        if self.priority not in (
            "Idle",
            "Movement",
            "Action",
            "Action2",
            "Action3",
            "Action4",
            "Core",
        ):
            raise ValueError(f"Check priority {self.priority}")
        self.aspect = number(data.get("aspect", 16 / 9), "aspect")
        if not 0.25 <= self.aspect <= 4:
            raise ValueError("Use a width/height aspect ratio between .25 and 4")
        self.cadence = data.get("cadence", "mixed")
        self.spec = data.get("actors", {})
        if not isinstance(self.spec, dict) or not self.spec:
            raise ValueError("Add at least one actor with pose keys")
        self.props = data.get("props", {})
        if not isinstance(self.props, dict):
            raise ValueError("props must be a dictionary")
        if len(set(name(r).casefold() for r in [*self.spec, *self.props])) != len(self.spec) + len(
            self.props
        ):
            raise ValueError("Actors and props need distinct names")
        for role, actor in self.spec.items():
            if role == "kit":
                raise ValueError("Choose an actor name other than kit")
            if not isinstance(actor, dict):
                raise ValueError(f"{role}: actor must be an object")
            for k in ("color", "trim"):
                if k in actor:
                    color(actor[k])
            if actor.get("style", "rig") not in (
                "rig",
                "jacket",
                "plain",
                "hood",
                "robot",
            ):
                raise ValueError(f"{role}: style is rig, jacket, plain, hood or robot")
            mask = actor.get("mask", list(PARTS))
            if (
                not isinstance(mask, list)
                or not mask
                or set(mask) - set(PARTS)
                or len(set(mask)) != len(mask)
            ):
                raise ValueError(f"{role}: mask must list the animated parts")
        self.stage = data.get("stage", "ground")
        if self.stage not in ("studio", "dusk", "gallery", "plain", "ground", "void"):
            raise ValueError("stage is ground, void, studio, dusk, gallery or plain")
        self.shots = data.get("shots") or [
            {"frame": 1, "label": "Wide", "keys": {"1": [4, 10, 4.2, 0, 0, 2.5, 38, 0]}}
        ]
        self.anchors = {integer(x, "pin", high=n) for x in data.get("pins", [])}
        self.anchors.add(1)
        self.events = []
        self.contacts = data.get("contacts", [])
        self.beats = data.get("beats", [])
        self.camera = self.lenses()
        self.cuts = {s["frame"] for s in self.shots}
        self.anchors.update(self.cuts)
        for k, values in data.get("events", {}).items():
            f = keyframe(k, n, "events")
            for mark in values if isinstance(values, list) else [values]:
                if isinstance(mark, str):
                    mark = {"name": mark}
                fields(mark, "name value actor", "event")
                label = mark.get("name")
                if not isinstance(label, str) or not label.strip() or len(label) > 120:
                    raise ValueError("Name each event")
                actor = mark.get("actor")
                if actor is not None and actor not in self.spec:
                    raise ValueError(f"Unknown event actor {actor}")
                param = mark.get("value", "")
                if not isinstance(param, str):
                    raise ValueError("Event value must be a string")
                if any(ord(v) < 32 for v in label + param):
                    raise ValueError("Remove controls and line breaks from event names and values")
                if any(
                    x[:2] == (f, label) and (x[3] == actor or actor is None or x[3] is None)
                    for x in self.events
                ):
                    raise ValueError(f"Repeated event {label} on {f}")
                self.events.append((f, label, param, actor))
                self.anchors.add(f)
        self.events.sort(key=lambda e: e[0])
        self.check_design()
        self.actors = {
            role: Actor(role, d, n, self.loop, self.anchors, self.fps)
            for role, d in self.spec.items()
        }
        self.raw = {r: [] for r in self.spec}
        self.origins = {r: [] for r in self.spec}
        self.world = {p: [] for p in self.props}
        self.corrections = []
        for f in range(1, n + 1 + int(self.loop)):
            self.solve(f)
        self.projectiles()
        from framing import fit

        self.fitted = {}
        fit(self, True)
        self.select()
        fit(self)

    def lenses(self):
        cams = []
        self.lens_path = []
        for i, s in enumerate(self.shots):
            fields(s, "frame keys label linear fit margin locks tangents", "shot")
            first = integer(s.get("frame"), "shot start", high=self.n)
            if first != len(cams) + 1:
                raise ValueError(f"Shots must begin at 1 and run in order, check {first}")
            end = (
                integer(self.shots[i + 1]["frame"], "next shot", first + 1, self.n) - 1
                if i + 1 < len(self.shots)
                else self.n
            )
            c = series(
                s.get("keys"),
                end,
                8,
                f"lens {first}",
                yes(s.get("linear", False), "linear"),
            )
            # A move can already be under way at either side of a cut.
            # Explicit camera velocities override the default eased entry or exit.
            if "tangents" in s:
                if not isinstance(s["tangents"], dict) or not s["tangents"]:
                    raise ValueError("Index camera tangents by keyed frame")
                handles = {}
                for label, pair in s["tangents"].items():
                    f = keyframe(label, end, "lens tangent")
                    fields(pair, "in out", "lens tangent")
                    if not pair:
                        raise ValueError("Use in, out or both for a camera tangent")
                    handles[f] = {side: vector(v, 8, "lens tangent") for side, v in pair.items()}
                c.tangents(handles)
            if c.start != first:
                raise ValueError(f"Start the lens at the cut on {first}")
            for f in range(first, end + 1):
                v = c(f)
                if not 1 <= v[6] <= 120:
                    raise ValueError(f"Invalid vertical field of view at {f}")
                cams.append(camera(v))
                self.lens_path.append(c)
        return cams

    def part(self, ref, allow_prop=False):
        if not isinstance(ref, str):
            raise ValueError("Use Role.part or the name of a prop")
        if allow_prop and ref in self.props:
            return
        role, _, p = ref.partition(".")
        if role not in self.spec or p not in PARTS:
            raise ValueError(f"Unknown actor or body part {ref!r}")
        return role, p

    def boundary(self, a, b, release=False):
        self.anchors.update((a, b))
        if a > 1:
            self.anchors.add(a - 1)
        if b < self.n:
            self.anchors.add(b + 1)
        elif release:
            raise ValueError("Include at least one visible frame after release")

    def check_design(self):
        n = self.n
        for b in self.beats:
            fields(b, "frame read points tolerance visible event ref panel", "beat")
            f = integer(b.get("frame"), "beat", high=n)
            self.anchors.add(f)
            if not isinstance(b.get("read"), str) or not b.get("read", "").strip():
                raise ValueError("Describe what should read at each beat")
            if ("ref" in b or "panel" in b) and "source" not in self.data:
                raise ValueError("Use ref and panel only with a source study")
            if "event" in b and not any(v[0] == f and v[1] == b["event"] for v in self.events):
                raise ValueError(f"Missing event {b['event']} on beat {f}")
            if "ref" in b and "panel" in b:
                raise ValueError("Use one reference per beat, a frame or a panel")
            if not isinstance(b.get("visible", []), list):
                raise ValueError("Beat visible must be a list of body parts or prop names")
            if not isinstance(b.get("points", {}), dict):
                raise ValueError("Beat points must map names to [u,v] screen positions")
            for ref, uv in b.get("points", {}).items():
                self.part(ref, True)
                if any(x < 0 or x > 1 for x in vector(uv, 2, "screen point")):
                    raise ValueError("Use fractions from the top left for screen points")
            for ref in b.get("visible", []):
                self.part(ref, True)
            if not 0 < number(b.get("tolerance", 0.06), "screen tolerance") <= 0.5:
                raise ValueError("Set tolerance in frame heights, up to .5")
        self.free = {}
        self.holds = {}
        self.arcs = {}
        self.spins = {}
        self.arrivals = {}
        self.air = {}
        for label, p in self.props.items():
            fields(p, "color shape size keys mounts linear glow flights", "prop " + label)
            if p.get("shape", "box") not in ("box", "sphere", "cylinder"):
                raise ValueError("Use box, sphere or cylinder")
            if any(vector(p.get("size"), 3, "prop size") <= 0):
                raise ValueError("Prop size must be positive")
            color(p.get("color", "#fac55b"))
            yes(p.get("glow", False), "glow")
            if "keys" in p:
                self.free[label] = series(
                    p["keys"],
                    n,
                    6,
                    label,
                    yes(p.get("linear", False), "linear"),
                    self.loop,
                )
            covered = set()
            self.holds[label] = {}
            for mount in p.get("mounts", []):
                fields(mount, "part from to offset rotate", label + " mount")
                self.part(mount.get("part"))
                a, b = span(mount, n, label + " mount")
                occupied = set(range(a, b + 1))
                if occupied & covered:
                    raise ValueError(f"Overlapping owners of {label}")
                covered |= occupied
                self.boundary(a, b)
                for f in occupied:
                    self.holds[label][f] = mount
            self.air[label] = {}
            self.arcs[label] = []
            for row in p.get("flights", []):
                fields(row, "from to height turns spin", label + " flight")
                a, b = span(row, n, label + " flight")
                rise = number(row.get("height"), label + " flight height")
                turns = vector(row.get("turns", [0, 0, 0]), 3, label + " turns")
                if b - a < 2 or rise < 0:
                    raise ValueError(
                        f"{label}: use two or more intervals and a nonnegative flight height"
                    )
                if (turns != np.round(turns)).any() or np.linalg.norm(turns) * 360 / (b - a) > 120:
                    raise ValueError(
                        f"{label}: use full turns and leave enough drawings to see the spin"
                    )
                if any(lo < b and hi > a for lo, hi, _, _ in self.arcs[label]):
                    raise ValueError(f"Overlapping flights for {label}")
                if label not in self.free and (
                    a not in self.holds[label] or b not in self.holds[label]
                ):
                    raise ValueError(f"{label}: mount or key both ends of the flight")
                free = set(range(a + 1, b))
                if free & covered:
                    raise ValueError(f"{label}: a held object cannot fly")
                if free & {int(f) for f in p.get("keys", {})}:
                    raise ValueError(f"{label}: move the flight's interior keys to the ends")
                if "spin" in row:
                    if "turns" in row:
                        raise ValueError(f"{label}: choose world spin or local turns, not both")
                    spin = row["spin"]
                    fields(spin, "axis turns", label + " spin")
                    axis = vector(spin.get("axis"), 3, label + " spin axis")
                    length = np.linalg.norm(axis)
                    if not np.isfinite(length) or length < 1.0e-9:
                        raise ValueError(f"{label}: choose a nonzero spin axis in stage space")
                    count = number(spin.get("turns"), label + " spin turns")
                    if abs(count) * 360 / (b - a) > 120:
                        raise ValueError(f"{label}: leave enough drawings to read the spin")
                    self.spins[label, a] = (axis / length, count)
                    mount = self.holds[label].get(b)
                    if mount and "rotate" not in mount:
                        self.arrivals.setdefault(b, []).append((label, a, mount))
                self.arcs[label].append((a, b, rise, turns))
                self.air[label].update({f: 4 * rise / (b - a) ** 2 for f in range(a, b)})
                self.anchors.update([a, a + 1, round((a + b) / 2), b - 1, b])
                covered |= free
            if label not in self.free and len(covered) != n:
                raise ValueError(f"Key the free intervals of {label}")
        solved = set()
        for c in self.contacts:
            fields(
                c,
                "a via b at from to blend approach release offset a_offset solve tolerance visible event",
                "contact",
            )
            role, part = self.part(c.get("a"))
            if part not in PARTS[2:]:
                raise ValueError("Use a limb for the active side of contact")
            if ("b" in c) == ("at" in c):
                raise ValueError("Set one contact target, b or at")
            if "a_offset" in c:
                vector(c["a_offset"], 3, "limb contact offset")
            if "b" in c:
                self.part(c["b"], True)
                if c["b"] == c["a"]:
                    raise ValueError("Choose two distinct contact points")
            elif "offset" in c:
                raise ValueError("Offset needs a contact target named b")
            a, b = span(c, n, "contact")
            self.boundary(a, b, yes(c.get("release", False), "release"))
            if yes(c.get("approach", False), "approach") and a == 1:
                raise ValueError("Include the drawing before first contact to check approach")
            if "via" in c:
                prop = c["via"]
                if not isinstance(prop, str) or prop not in self.holds or prop == c.get("b"):
                    raise ValueError("Set via to a held prop distinct from the target")
                for f in range(a, b + 1):
                    if self.holds[prop].get(f, {}).get("part") != c["a"]:
                        raise ValueError(
                            f"{prop} must be mounted on {c['a']} throughout contact. Check F{f}."
                        )
                if np.any(
                    np.abs(c.get("a_offset", [0, 0, 0]))
                    > np.asarray(self.props[prop]["size"]) * 0.5 + 0.005
                ):
                    raise ValueError(
                        f"The contact point lies outside {prop}. Use a prop-local a_offset."
                    )
            yes(c.get("visible", True), "visible")
            if not 0 < number(c.get("tolerance", 0.045), "contact tolerance") <= 0.25:
                raise ValueError("Set contact tolerance in studs up to .25")
            if "event" in c and not any(
                e[1] == c["event"] and a <= e[0] <= b and e[3] in (None, role) for e in self.events
            ):
                raise ValueError(f"Event {c['event']} missing on {c['a']} contact {a}–{b}")
            if yes(c.get("solve", True), "solve"):
                for f in range(a, b + 1):
                    if (f, c["a"]) in solved:
                        raise ValueError(f"Conflicting targets for {c['a']} at {f}")
                    solved.add((f, c["a"]))
                    prop = c.get("b")
                    if any(lo < f < hi for lo, hi, _, _ in self.arcs.get(prop, [])):
                        raise ValueError(
                            "Split a flight at a solved contact or measure it with solve false"
                        )
                    if self.holds.get(prop, {}).get(f, {}).get("part") == c["a"]:
                        raise ValueError("Set solve to false when checking the owner's own mount")

    def solve(self, f):
        group = {}
        for r, actor in self.actors.items():
            body, origin = actor.evaluate(f)
            self.raw[r].append(body)
            self.origins[r].append(origin)
            group[r] = body
        tick = 1 if f > self.n else f
        # A new grip takes the orientation that actually arrived. Solve it once
        # in the receiver's local frame, before any lever or contact reads it.
        # Only the working mount changes. Preserve the source and the offset.
        for label, start, mount in self.arrivals.get(f, ()):
            role, part = mount["part"].split(".")
            arrival = revolution(*self.spins[label, start]) @ self.world[label][start - 1][:3, :3]
            local = group[role][part][:3, :3].T @ arrival
            grip = dict(mount, rotate=grip_angles(local))
            for held in range(f, mount.get("to", f) + 1):
                self.holds[label][held] = grip
        props = {}

        def mounted():
            for label, track in self.holds.items():
                if tick in track:
                    props[label] = prop_matrix(track[tick], group)

        for label, c in self.free.items():
            v = c(f)
            props[label] = frame(v[:3], xyz(v[3:]))
        mounted()
        for c in self.contacts:
            if not c.get("solve", True):
                continue
            if any(lo < tick < hi for lo, hi, _, _ in self.arcs.get(c.get("b"), [])):
                continue
            a, b = span(c, self.n, "contact")
            w = weight(tick, a, b, c.get("blend", 3))
            if w > 0:
                role, p = c["a"].split(".")
                if "via" in c and self.holds[c["via"]].get(tick, {}).get("part") != c["a"]:
                    continue
                target = (
                    tip(group[role][p], p)
                    + contact_target(c, group, props)
                    - contact_point(c, group, props)
                )
                distance = pin_part(group[role], p, target, w)
                if distance > 0.35:
                    self.corrections.append((tick, c["a"], distance))
                mounted()
        for label in self.props:
            self.world[label].append(props.get(label))

    def projectiles(self):
        for label, arcs in self.arcs.items():
            rows = self.world[label]
            for a, b, rise, turns in arcs:
                spin = self.spins.get((label, a))
                if spin:
                    launch = rows[a - 1][:3, :3]
                    arrival = revolution(*spin) @ launch
                    if angle(arrival, rows[b - 1]) > 0.0001:
                        raise ValueError(
                            f"{label}: world spin conflicts with the keyed rotation at F{b}. "
                            "Match the arrival or omit rotate on the receiving mount."
                        )
                for f in range(a + 1, b):
                    u = (f - a) / (b - a)
                    m = mix(rows[a - 1], rows[b - 1], u)
                    m[2, 3] += 4 * rise * u * (1 - u)
                    if spin:
                        m[:3, :3] = revolution(spin[0], u * spin[1]) @ launch
                    else:
                        m[:3, :3] = m[:3, :3] @ xyz(360 * u * turns)
                    rows[f - 1] = m
                if any(angle(rows[f - 1], rows[f]) > 155 for f in range(a, b)):
                    raise ValueError(
                        f"{label}: spin is ambiguous between drawings. Increase fps or reduce turns."
                    )

    def select(self):
        n = self.n
        self.sources, self.stepped, self.spans = {}, {}, {}
        self.poses = {}
        self.roots = {}
        for role, a in self.actors.items():
            style = a.d.get("cadence", "smooth" if a.stride else self.cadence)
            rows = a.d.get("timing", self.data.get("timing", []))
            src, step, spans = clock(
                self.raw[role][:n],
                self.camera,
                self.aspect,
                style,
                rows,
                a.pins | (a.keys if style == "mixed" and not rows else set()),
                role=role,
            )
            # A held local pose follows the descending root. Check the
            # complete descent: either foot can break the plane several
            # drawings before landing. Never change an explicit exposure.
            if style == "mixed" and a.flights:
                from space import sole

                z = self.origins[role]
                for start, landing, _ in a.flights:
                    for f in range(start, landing):
                        if not step[f - 1] or z[f][2, 3] >= z[f - 1][2, 3]:
                            continue
                        if any(lo <= f <= hi for lo, hi, _ in rows):
                            continue
                        k = src[f - 1] - 1
                        path = z[f] @ inverse(z[k])
                        shoe = min(sole(path @ self.raw[role][k][p]) for p in LEGS)
                        if shoe >= a.at[2] - 1.0e-4:
                            continue
                        # Limit a release to the unsafe interval. Continue an
                        # automatic multi-frame hold from its new drawing.
                        step[f - 1] = False
                        src[f - 1] = f
                        j = f
                        while j < n and src[j] < f + 1:
                            src[j] = f + 1
                            j += 1
            self.sources[role], self.stepped[role], self.spans[role] = src, step, spans
        # Take the union of drawing starts for everyone linked on this tick.
        # Resolve the whole group at once, so A touching B touching C works in any order.
        groups = {}
        for c in self.contacts:
            a, b = span(c, n, "contact")
            if a == b:
                continue
            target = c.get("b", "")
            lead = c["a"].split(".")[0]
            for f in range(a, b + 1):
                roles = {lead}
                owner = self.holds.get(target, {}).get(f)
                if owner or "." in target:
                    roles.add((owner["part"] if owner else target).split(".")[0])
                free = target in self.props and not owner
                if len(roles) == 1 and not free and owner:
                    continue
                line = groups.setdefault(f, [])
                # Unequal controller paths can drag a held contact off its target.
                if f < b:
                    shifts = [
                        self.origins[r][f][:3, 3] - self.origins[r][f - 1][:3, 3] for r in roles
                    ]
                    if not target:
                        shifts.append(np.zeros(3))
                    free |= any(np.linalg.norm(d - shifts[0]) > 1e-6 for d in shifts[1:])
                for linked, continuous in line.copy():
                    if roles & linked:
                        roles |= linked
                        free |= continuous
                        line.remove((linked, continuous))
                line.append((roles, free))
        for f, links in groups.items():
            i = f - 1
            for roles, continuous in links:
                fresh = i > 0 and any(not self.stepped[r][i - 1] for r in roles)
                s = f if continuous or fresh else max(self.sources[r][i] for r in roles)
                if i > 0:
                    s = max(s, max(self.sources[r][i - 1] for r in roles))
                stepped = not continuous and all(self.stepped[r][i] for r in roles)
                for r in roles:
                    self.sources[r][i] = s
                    self.stepped[r][i] = stepped
        for role, src in self.sources.items():
            starts = [i + 1 for i, t in enumerate(src) if i + 1 == t]
            self.spans[role] = [[x, y - x] for x, y in zip(starts, starts[1:] + [n + 1])]
            # Expose the local pose. Controller displacement has its own continuous clock.
            self.roots[role] = self.origins[role][:n]
            self.poses[role] = []
            for i, s in enumerate(src):
                row = self.raw[role][s - 1]
                if i + 1 != s and not np.array_equal(self.roots[role][i], self.roots[role][s - 1]):
                    advance = self.roots[role][i] @ inverse(self.roots[role][s - 1])
                    row = {k: advance @ m for k, m in row.items()}
                self.poses[role].append(row)
        self.objects = {}
        for label, values in self.world.items():
            dest = []
            for i in range(n):
                owner = self.holds[label].get(i + 1)
                if owner:
                    role = owner["part"].split(".")[0]
                    dest.append(prop_matrix(owner, {role: self.poses[role][i]}))
                else:
                    dest.append(values[i])
            self.objects[label] = dest

    def pose(self, ref, i, endpoint=True):
        owner, _, p = ref.partition(".")
        if not p:
            return point(self.objects[owner][i])
        m = self.poses[owner][i][p]
        return tip(m, p) if endpoint else point(m)

    def optical(self, i, sub):
        """A lens is continuous inside a shot even on a held character drawing."""
        if sub == 0 or i + 1 == self.n or i + 2 in self.cuts:
            return self.camera[i]
        if sub == 4:
            return self.camera[i + 1]
        if (i, sub) in getattr(self, "optics", {}):
            return self.optics[i, sub]
        c = self.lens_path[i]
        if not getattr(self, "edited", False) and c.start not in self.fitted:
            return camera(c(1 + i + sub * 0.25))
        a, x = self.camera[i]
        b, y = self.camera[i + 1]
        return mix(a, b, sub * 0.25), x + (y - x) * sub * 0.25

    def sample(self, t):
        """Fractional zero-based time for preview. Cuts never interpolate the lens."""
        i = max(0, min(self.n - 1, int(t)))
        j = (i + 1) % self.n if self.loop else min(self.n - 1, i + 1)
        u = max(0.0, min(1.0, t - i))
        lens, fov = self.camera[i]
        if j + 1 not in self.cuts and i != j:
            q = min(3, int(4 * u))
            lens, fov = self.optical(i, q)
            other, v = self.optical(i, q + 1)
            a = 4 * u - q
            lens, fov = mix(lens, other, a), fov + (v - fov) * a
        body = {}
        for r, parts in self.poses.items():
            root = self.roots[r][i]
            target = self.origins[r][-1] if not j and self.loop else self.roots[r][j]
            if self.stepped[r][i]:
                delta = mix(root, target, u) @ inverse(root)
                body[r] = {p: delta @ m for p, m in parts[i].items()}
            else:
                delta = target @ inverse(self.roots[r][j])
                left, right, q = parts[i], {p: delta @ parts[j][p] for p in PARTS}, u
                if i != j and u > 0:
                    k = min(3, int(u * 4))
                    if k > 0:
                        left = sub_pose(self, r, i, k / 4)[0]
                    if k < 3:
                        right = sub_pose(self, r, i, (k + 1) / 4)[0]
                    q = u * 4 - k
                body[r] = {p: mix(left[p], right[p], q) for p in PARTS}
        props = {}
        for p, values in self.objects.items():
            own = self.holds[p].get(i + 1)
            if i + 1 in self.air[p]:
                props[p] = mix(values[i], values[j], u)
                props[p][2, 3] += self.air[p][i + 1] * u * (1 - u)
            elif own and self.stepped[own["part"].split(".")[0]][i]:
                props[p] = prop_matrix(own, body)
            elif own and self.holds[p].get(j + 1, {}).get("part") == own["part"]:
                role, part = own["part"].split(".")
                a = inverse(self.poses[role][i][part]) @ values[i]
                b = inverse(self.poses[role][j][part]) @ values[j]
                props[p] = body[role][part] @ mix(a, b, u)
            else:
                props[p] = mix(values[i], values[j], u)
        return body, props, lens, fov


def sub_pose(t, r, i, u):
    """Evaluate a smooth interval before converting to C0 / C1 space."""
    a = t.actors[r]
    if i == t.n - 1 and not t.loop:
        return t.poses[r][i], t.roots[r][i]
    j = (i + 1) % t.n
    origin = t.roots[r][i]
    next_root = t.roots[r][j]
    if not j and t.loop:
        next_root = t.origins[r][t.n]
    root = mix(origin, next_root, u)
    # A smooth take is evaluated from authored channels, including their tangents.
    # Holds have already been excluded by the caller. Controller travel samples
    # retain their own clock. An edit supplies its actual evaluated subframes.
    fractional = getattr(t, "between", {}).get((r, i, round(4 * u)))
    if fractional is not None and abs(round(4 * u) - 4 * u) < 1e-6:
        matrices, actual_root = fractional
        if not a.stride:
            return matrices, actual_root
    if not getattr(t, "edited", False):
        if a.capture is None:
            matrix, _ = a.evaluate(i + 1 + u)
        else:
            matrix = a.capture.at(a, i, u)
        for part in a.bridges.get(i + 1, ()):
            # Preserve the shoulder's turn and move the block in chest space
            # between the two trusted endpoints. Use the same path on export.
            def offset(pose):
                return point(inverse(pose["torso"]), pose[part][:3, 3])

            loc = (1 - u) * offset(t.poses[r][i]) + u * offset(t.poses[r][j])
            matrix[part][:3, 3] = point(matrix["torso"], loc)
        # Reproduce only the contact correction on affected channels. Sampling
        # every part as a chord would flatten the swing of the free hand.
        affected = {
            c["a"].split(".")[1]
            for c in t.contacts
            if c["a"].startswith(r + ".") and c.get("solve", True)
        }
        if affected:
            old0, _ = a.evaluate(i + 1)
            old1, _ = a.evaluate(i + 2)
            for k in affected:
                start = t.poses[r][i][k] @ inverse(old0[k])
                end = next_root @ inverse(t.roots[r][j]) @ t.poses[r][j][k] @ inverse(old1[k])
                if not (
                    np.allclose(start, np.eye(4), atol=1e-7)
                    and np.allclose(end, np.eye(4), atol=1e-7)
                ):
                    matrix[k] = mix(start, end, u) @ matrix[k]
        # The named contact point, rather than the arm centre, must follow a
        # moving target. Retain both endpoint errors for authored solve=false.
        for c in t.contacts:
            if not c["a"].startswith(r + "."):
                continue
            lo, hi = span(c, t.n, "contact")
            if not lo <= i + 1 < hi:
                continue
            part = c["a"].split(".")[1]

            def at(row, idx):
                world = {}
                if "via" in c:
                    via = c["via"]
                    world[via] = prop_matrix(t.holds[via][idx + 1], {r: row})
                return contact_point(c, {r: row}, world)

            p0 = at(t.poses[r][i], i)
            p1 = at(t.poses[r][j], j)
            matrix[part][:3, 3] += (1 - u) * p0 + u * p1 - at(matrix, i)
        return matrix, root
    p, q = inverse(origin), inverse(t.roots[r][j])
    poses = {k: root @ mix(p @ t.poses[r][i][k], q @ t.poses[r][j][k], u) for k in PARTS}
    if fractional is not None:
        poses, root = dict(fractional[0]), fractional[1]
    if a.stride:
        # Preserve the supported path when an animator polishes a pose in Blender.
        # Blend each endpoint's edit relative to the procedural leg in root space.
        clean, base = a.evaluate(i + 1 + u)
        for leg in LEGS:
            old0 = inverse(t.origins[r][i]) @ t.raw[r][i][leg]
            old1 = inverse(t.origins[r][j]) @ t.raw[r][j][leg]
            adjust0 = p @ t.poses[r][i][leg] @ inverse(old0)
            adjust1 = q @ t.poses[r][j][leg] @ inverse(old1)
            poses[leg] = root @ mix(adjust0, adjust1, u) @ inverse(base) @ clean[leg]
    return poses, root
