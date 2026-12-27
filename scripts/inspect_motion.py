"""Find mistakes on the actual displayed drawings and return exact frame ranges."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from body import centre, contact_point, contact_target, tip
from space import (
    ARMS,
    LEGS,
    PARTS,
    SIZES,
    angle,
    corners,
    gap,
    inverse,
    point,
    project,
    relative,
    sole,
    surface,
)
from timing import span


def ranges(numbers):
    out = []
    for f in sorted(set(numbers)):
        if out and out[-1][1] + 1 == f:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def ray_hits(eye, target, m, size):
    # Transform a unit-parameter segment into a box. The endpoint itself is allowed to touch.
    p = m[:3, :3].T @ (eye - m[:3, 3])
    d = m[:3, :3].T @ (target - eye)
    h = size * 0.5
    out = np.abs(d) < 1e-10
    if np.any(out & (np.abs(p) > h)):
        return False
    d = np.where(out, 1e-15, d)
    a = (-h - p) / d
    b = (h - p) / d
    return max(0.0, float(np.max(np.minimum(a, b)))) < min(0.992, float(np.min(np.maximum(a, b))))


def visibility(t, ref, i, skip=(), location=None):
    m, fov = t.camera[i]
    if location is None:
        location = t.pose(ref, i)
    u, v, z = project(m, fov, t.aspect, location)
    if z < 0.1 or not (0 <= u <= 1 and 0 <= v <= 1):
        return "offscreen", u, v
    blockers = []
    for r, poses in t.poses.items():
        for k, b in poses[i].items():
            label = r + "." + k
            if label == ref or label in skip:
                continue
            if ray_hits(m[:3, 3], location, b, SIZES[k] * 0.97):
                blockers.append(label)
    for p, rows in t.objects.items():
        if p == ref or p in skip:
            continue
        if ray_hits(m[:3, 3], location, rows[i], np.asarray(t.props[p]["size"]) * 0.95):
            blockers.append(p)
    return (", ".join(blockers) if blockers else ""), u, v


class Report:
    def __init__(self):
        self.items = defaultdict(list)
        self.metrics = {}

    def add(self, kind, ref, f, why, hard=True):
        self.items[("error" if hard else "look", kind, ref, why)].append(int(f))

    def finish(self):
        entries = [
            dict(level=level, kind=kind, part=ref, frames=ranges(frames), detail=text)
            for (level, kind, ref, text), frames in self.items.items()
        ]
        return dict(
            errors=sum(e["level"] == "error" for e in entries),
            warnings=sum(e["level"] == "look" for e in entries),
            issues=sorted(
                entries,
                key=lambda x: (x["level"], x["frames"][0][0], x["part"], x["kind"], x["detail"]),
            ),
            metrics=self.metrics,
        )


def in_frame(t, i, matrix, size):
    """Conservative frustum test for close-ups where even the block centre is out of shot."""
    cam, fov = t.camera[i]
    x, y, z = ((corners(matrix, size) - cam[:3, 3]) @ cam[:3, :3]).T
    half = -z * np.tan(np.deg2rad(fov * 0.5))
    width = half * t.aspect
    return not (
        np.all(z > -0.05)
        or np.all(x > width)
        or np.all(x < -width)
        or np.all(y > half)
        or np.all(y < -half)
    )


def prop_bottom(desc, transform):
    """Lowest support of the rotated primitive, including a cylinder's circular rim."""
    extent = np.abs(transform[2, :3]) * np.asarray(desc["size"]) * 0.5
    if desc.get("shape") == "sphere":
        radius = np.linalg.norm(extent)
    elif desc.get("shape") == "cylinder":
        radius = np.linalg.norm(extent[:2]) + extent[2]
    else:
        radius = sum(extent)
    return transform[2, 3] - radius


def check_mask(t, r, report):
    mask = t.spec[r].get("mask")
    if t.mode == "scene" or not mask or len(mask) == len(PARTS):
        return
    # World motion can come entirely from an unexported parent or controller.
    rest = relative(t.poses[r][0], t.roots[r][0])
    changed = {}
    for i, (parts, root) in enumerate(zip(t.poses[r], t.roots[r]), 1):
        local = relative(parts, root)
        for p in PARTS:
            if p not in changed and np.max(np.abs(local[p] - rest[p])) > 0.0001:
                changed[p] = i
    if changed and not set(mask).intersection(changed):
        report.add(
            "mask",
            r,
            min(changed.values()),
            f"The gameplay mask keeps only static joints ({', '.join(mask)}). Check the moving joints ({', '.join(changed)}) or confirm a held layer.",
            False,
        )
    for c in t.contacts:
        role, part = t.part(c["a"])
        if role == r and part not in mask:
            report.add(
                "masked contact",
                c["a"],
                span(c, t.n, "contact")[0],
                "The gameplay mask excludes the acting limb. Confirm that the base track supplies this contact.",
                False,
            )


def body_check(t, r, report):
    a = t.actors[r]
    rows = t.poses[r]
    src = t.sources[r]

    def label(k):
        return r + "." + k

    ground = a.at[2]
    stale = 0
    floor_history = {p: [] for p in LEGS}
    largest = 0.0
    last_hip = None
    separation = 0.0
    moved = 0.0
    onscreen = []
    for i, row in enumerate(rows):
        f = i + 1
        if f in a.pins and src[i] != f:
            report.add("timing", r, f, "A protected pose was swallowed by a hold.")
        if src[i] > f or (i and src[i] < src[i - 1]):
            report.add("timing", r, f, "Pose time moved backwards or jumped ahead.")
        torso = row["torso"]
        inv = inverse(torso)
        cam, view = t.camera[i]
        uv = project(cam, view, t.aspect, [m[:3, 3] for m in row.values()])
        onscreen.append(
            bool(
                (
                    (uv[:, 2] > 0.1)
                    & (uv[:, 0] >= 0)
                    & (uv[:, 0] <= 1)
                    & (uv[:, 1] >= 0)
                    & (uv[:, 1] <= 1)
                ).any()
            )
        )
        if not onscreen[-1]:
            onscreen[-1] = any(in_frame(t, i, row[p], SIZES[p]) for p in PARTS)
        foot_z = []
        other_floor = False
        for p, m in row.items():
            if (
                not np.isfinite(m).all()
                or np.max(abs(m[:3, :3].T @ m[:3, :3] - np.eye(3))) > 2e-5
                or np.linalg.det(m[:3, :3]) < 0.99998
            ):
                report.add(
                    "shape",
                    label(p),
                    f,
                    "Use a rigid right-handed transform with native part sizes.",
                )
                continue
            if p != "torso":
                d = gap(torso, SIZES["torso"], m, SIZES[p])
                separation = max(separation, d)
                if d > 0.045:
                    report.add(
                        "joint",
                        label(p),
                        f,
                        "The block separates from the torso. Bring the support or shoulder closer.",
                        d > 0.085,
                    )
                if p in ARMS and d < -0.62:
                    report.add(
                        "buried",
                        label(p),
                        f,
                        "Deep inside the torso. Inspect the silhouette.",
                        False,
                    )
            bottom = sole(m) if p in PARTS[2:] else float(min(corners(m, SIZES[p])[:, 2]))
            if bottom < ground - 0.028:
                report.add(
                    "floor",
                    label(p),
                    f,
                    "Below the stage floor. Fix clearance or move the stage.",
                    bottom < ground - 0.075,
                )
            if p not in LEGS and abs(bottom - ground) <= 0.04:
                other_floor = True
            if p in LEGS:
                foot_z.append(bottom - ground)
                floor_history[p].append((bottom - ground, tip(m, p), m[2, 2]))
                h = point(inv, point(m, (0, 0, 1)))
                if (
                    abs(bottom - ground) < 0.04
                    and m[2, 2] > 0.94
                    and torso[2, 2] > 0.7
                    and (abs(h[0]) > 1.1 or abs(h[1]) > 0.64 or h[2] < -1.025)
                    and abs(h[2] + 1) < 0.45
                ):
                    report.add(
                        "hip",
                        label(p),
                        f,
                        "The top of a planted leg is exposed. Lower the hips, narrow the stance or adjust the torso angle.",
                        False,
                    )
        if a.stride:
            for p in LEGS:
                if a.stride.error(inverse(a.stage) @ row[p], f, p) > 0.018:
                    report.add(
                        "roll",
                        label(p),
                        f,
                        "Heel or toe slipped on support. Use smooth cadence or shorten the stance.",
                    )
        in_air = any(start < f < end for start, end, _ in a.flights)
        if in_air and min(foot_z) < -0.003:
            report.add(
                "early",
                r,
                f,
                "The shoe hits the floor inside an airborne interval. Adjust the height or pose.",
            )
        if min(foot_z) > 0.16 and not other_floor and not in_air and not a.stride:
            report.add(
                "support",
                r,
                f,
                "All blocks clear the floor. Check the support change, intended flight or raised surface.",
                False,
            )
        if gap(row[LEGS[0]], SIZES[LEGS[0]], row[LEGS[1]], SIZES[LEGS[1]]) < -0.22:
            report.add(
                "legs",
                r,
                f,
                "The leg blocks overlap. Inspect crossing or a deliberate crouch.",
                False,
            )
        for p, held in a.fixed.items():
            if np.linalg.norm(tip(row[p], p) - tip(held, p)) > 0.015 or angle(row[p], held) > 0.5:
                report.add("plant", label(p), f, "A fixed shoe moved before push-off.")
        for p, lo, hi, held, fade in a.plants:
            if not lo <= f <= hi:
                continue
            if (p, lo) in a.rolling:
                from sole_roll import slip

                if slip(row[p], held) > 0.018:
                    report.add("roll", label(p), f, "A loaded heel or toe left its floor print.")
            elif np.linalg.norm(tip(row[p], p) - tip(held, p)) > 0.015 or angle(row[p], held) > 0.5:
                report.add("plant", label(p), f, "A planted shoe moved or rotated.")
        if i:
            maximum = max(angle(rows[i - 1][p], m) for p, m in row.items())
            distance = max(np.linalg.norm(m[:3, 3] - rows[i - 1][p][:3, 3]) for p, m in row.items())
            moved = max(moved, distance, maximum * 0.01)
            largest = max(largest, maximum)
            if maximum > 77:
                report.add(
                    "flip",
                    r,
                    f,
                    "Large rotation between drawings. Inspect at speed or add a breakdown.",
                    maximum > 140,
                )
            if distance > 3.2:
                report.add(
                    "jump",
                    r,
                    f,
                    "Change of more than 3.2 studs in one tick. Inspect spacing.",
                    False,
                )
            if maximum < 0.025 and distance < 0.001:
                stale += 1
            else:
                stale = 0
            if stale >= max(5, round(t.fps * 0.28)):
                report.add(
                    "still", r, f, "Extended stillness. Check that the pose holds attention.", False
                )
            if last_hip is not None and src[i] != src[i - 1]:
                old = rows[last_hip]["torso"][:3, 3]
                mid = rows[i - 1]["torso"][:3, 3]
                d1, d2 = mid - old, torso[:3, 3] - mid
                if min(
                    np.linalg.norm(d1), np.linalg.norm(d2)
                ) > 0.21 and d1 @ d2 < -0.83 * np.linalg.norm(d1) * np.linalg.norm(d2):
                    report.add(
                        "pop",
                        r,
                        i,
                        "Torso reverses over one drawing. Check the arc against the action.",
                        False,
                    )
            if src[i] != src[i - 1]:
                last_hip = i - 1
    if moved < 0.001 and not a.d.get("mask"):
        report.add(
            "silent", r, 1, "The actor never moves. Check the role and the pose keys.", False
        )
    if not any(onscreen):
        report.add("missing", r, 1, "The actor never enters the shot. Check the lens or location.")
    for p, history in floor_history.items():
        start = None
        for i, (h, v, up) in enumerate(history):
            if abs(h) > 0.035 or up < 0.99:
                start = None
            elif start is None:
                start = i
            elif i - start >= 2 and np.linalg.norm(v - history[start][1]) > 0.10:
                report.add(
                    "slide",
                    label(p),
                    i + 1,
                    "Flat sole drifts in world space. Check weight or specify a plant.",
                    False,
                )
    for start, end, h in a.flights:
        # A held pose follows the descending controller right up to
        # the next drawing. At a release, sample the left-hand limit too.
        for f in range(start, end):
            phases = (0.25, 0.5, 0.75)
            if t.stepped[r][f - 1]:
                phases += (0.999999,)
            depths = dict.fromkeys(LEGS, 0.0)
            for u in phases:
                pose = t.sample(f - 1 + u)[0][r]
                for leg in LEGS:
                    depths[leg] = max(depths[leg], ground - sole(pose[leg]))
            for leg, depth in depths.items():
                if depth > 0.028:
                    report.add(
                        "between floor",
                        label(leg),
                        f,
                        "An airborne foot passes below the floor before the next drawing. Inspect the pose, controller and exposure.",
                        depth > 0.075,
                    )
        for f in (start, end):
            if min(floor_history[p][f - 1][0] for p in LEGS) > 0.05:
                report.add(
                    "float",
                    r,
                    f,
                    "A take-off or landing lacks support. Check the landing surface.",
                    False,
                )
        for f in range(start + 1, end):
            u = (src[f - 1] - start) / (end - start)
            expected = (
                centre(rows[start - 1]) * (1 - u)
                + centre(rows[end - 1]) * u
                + (0, 0, 4 * h * u * (1 - u))
            )
            # Compare to the same travel clock used for suppressed drawings in the export.
            expected += t.roots[r][f - 1][:3, 3] - t.roots[r][src[f - 1] - 1][:3, 3]
            if np.linalg.norm(centre(rows[f - 1]) - expected) > 0.08:
                report.add(
                    "arc",
                    r,
                    f,
                    "Body weight strays from the intended jump arc. Check contacts and edited poses.",
                    False,
                )
    if t.loop:
        begin = relative(t.poses[r][0], t.roots[r][0])
        if t.mode != "clip" and np.max(np.abs(t.origins[r][t.n] - t.roots[r][0])) > 0.001:
            report.add(
                "travel",
                r,
                t.n,
                "A looping scene would teleport back to the start. Use an in-place clip or close the world path.",
            )
        end = relative(t.raw[r][t.n], t.origins[r][t.n])
        if any(np.max(np.abs(begin[p] - end[p])) > 1e-4 for p in PARTS):
            report.add(
                "loop",
                r,
                t.n,
                "Loop closure differs in root space. Match the first pose at frames + 1.",
            )
        endjump = max(angle(rows[-1][p], t.raw[r][t.n][p]) for p in PARTS)
        if endjump > max(20, largest * 1.45):
            report.add("seam", r, t.n, "The seam is faster than the rest of the cycle.", False)
    # A wrist touching the torso can disguise an unsupported shoulder.
    # Flag this even for an older take with no explicit assembly rule. An
    # assembly commitment adds quarter-frame checks and hard limits.
    from rig_clearance import upper_gap, fraction, HALF

    torso_track = np.array([row["torso"] for row in rows])
    for part in PARTS[2:]:
        if part not in t.spec[r].get("mask", PARTS):
            continue
        track = np.array([row[part] for row in rows])
        separated = upper_gap(track, torso_track)
        buried = fraction(track, torso_track, HALF["torso"])
        for f in np.flatnonzero(separated > 0.075):
            report.add(
                "attachment",
                label(part),
                int(f + 1),
                "The upper half misses the torso. Inspect the joint from the side.",
                False,
            )
        for f in np.flatnonzero(buried > 0.30):
            report.add(
                "burial",
                label(part),
                int(f + 1),
                "Over 30% of the distal half is inside the torso. Inspect from two views.",
                False,
            )
    report.metrics[r] = dict(
        native=True,
        drawings=len(set(src)),
        maxTurn=round(float(largest), 3),
        maxJointGap=round(float(separation), 5),
        exposures={
            str(k): sum(1 for _, v in t.spans[r] if v == k)
            for k in sorted({v for _, v in t.spans[r]})
        },
    )
    return onscreen


def prop_gap(desc, transform, pose, part):
    size = np.asarray(desc["size"])
    d = surface(pose, SIZES[part], point(transform))
    if desc.get("shape") == "sphere" and max(size) - min(size) < 0.0001:
        return d - size[0] * 0.5
    if d > np.linalg.norm(size) * 0.5:
        return d - np.linalg.norm(size) * 0.5
    return gap(pose, SIZES[part], transform, size)


def free_edge(t, label, f, direction, report):
    # Using one point on the hand can miss a corner cutting through a rotating block.
    owner = t.holds[label].get(f)
    if not owner:
        return
    role, part = owner["part"].split(".")
    desc = t.props[label]
    for q in (0.125, 0.25, 0.5, 0.75, 1):
        actors, props, _, _ = t.sample(f - 1 + q * direction)
        d = prop_gap(desc, props[label], actors[role][part], part)
        if d < -0.025:
            issue = "early catch" if direction < 0 else "late release"
            report.add(
                issue,
                label + " / " + owner["part"],
                f + direction,
                "The moving prop intersects its grip outside the contact. Adjust the palm, spin or trajectory.",
                d < -0.05 and desc.get("shape") != "cylinder",
            )
            break


def intersections(t, report):
    """Catch crossed partners and buried props even when all the intended endpoints agree."""
    # R6 shoulders and hips overlap by design. Check other parts and separate actors.
    pairs = [(a, b) for a, b in combinations(PARTS[1:], 2) if not (a in LEGS and b in LEGS)]
    radii = {p: np.linalg.norm(SIZES[p]) * 0.5 for p in PARTS}

    def overlap(x, p, y, q, limit):
        if np.linalg.norm(x[:3, 3] - y[:3, 3]) > radii[p] + radii[q] - limit:
            return False
        return gap(x, SIZES[p], y, SIZES[q]) < -limit

    for i in range(t.n):
        for r, rows in t.poses.items():
            row = rows[i]
            for p, q in pairs:
                if overlap(row[p], p, row[q], q, 0.21):
                    report.add(
                        "overlap",
                        f"{r}.{p} / {q}",
                        i + 1,
                        "Blocks cross deeply. Inspect the path from two sides.",
                        False,
                    )
            for label, v in t.props.items():
                obj = t.objects[label][i]
                size = np.array(v["size"])
                radius = np.min(size) * 0.5
                limit = min(0.20, max(0.055, 0.55 * radius))
                for p, pose in row.items():
                    amount = prop_gap(v, obj, pose, p)
                    if amount < -limit:
                        report.add(
                            "prop",
                            f"{label} / {r}.{p}",
                            i + 1,
                            "The prop enters a body block. Check its grip or path.",
                            False,
                        )
        for a, b in combinations(t.spec, 2):
            left, right = t.poses[a][i], t.poses[b][i]
            if np.linalg.norm(left["torso"][:3, 3] - right["torso"][:3, 3]) > 9:
                continue
            for p, m in left.items():
                for q, n in right.items():
                    if overlap(m, p, n, q, 0.16):
                        report.add(
                            "partners",
                            f"{a}.{p} / {b}.{q}",
                            i + 1,
                            "Actor blocks intersect. Confirm the passage or stagger their depth.",
                            False,
                        )


def tool_penetrates(t, c, f):
    """A point can miss the target marker by going right through the target."""
    target = c.get("b")
    if not target or "via" not in c:
        return False
    actors, objects, _, _ = t.sample(f - 1)
    v = contact_point(c, actors, objects)
    if target in objects:
        p = t.props[target]
        size = np.array(p["size"])
        m = objects[target]
        if p.get("shape") == "sphere":
            return np.linalg.norm((inverse(m) @ np.append(v, 1))[:3] / (size * 0.5)) < 0.96
        if p.get("shape") == "cylinder":
            x, y, z = point(inverse(m), v) / (size * 0.5)
            return max(np.hypot(x, y), abs(z)) < 0.96
    else:
        role, k = target.split(".")
        m = actors[role][k]
        size = SIZES[k]
    return surface(m, size, v) < -0.018


def lens_clearance(t, report):
    """Check the camera against actor blocks and each actual prop, even in a cut-in."""
    from mechanics import near_lens

    eyes = np.asarray([m[:3, 3] for m, _ in t.camera])
    message = "The lens clips the subject. Move it clear and reframe with the field of view."

    def test(label, desc, pose, eye, f):
        size = np.asarray(desc["size"])
        local = pose[:3, :3].T @ (eye - pose[:3, 3])
        if desc.get("shape") == "sphere":
            distance = (np.linalg.norm(local / (size * 0.5)) - 1) * min(size) * 0.5
        elif desc.get("shape") == "cylinder":
            distance = max(np.linalg.norm(local[:2]) - size[0] * 0.5, abs(local[2]) - size[2] * 0.5)
        else:
            distance = surface(pose, size, eye)
        if distance < 0.05:
            report.add(
                "lens clearance",
                label,
                f,
                message,
                distance < 0.015 and label.split(".")[-1] != "head",
            )

    # Do not resample an entire long scene just to inspect one fast pass.
    probes = set()

    def check(label, desc, track):
        centres = np.asarray([pose[:3, 3] for pose in track])
        bound = np.linalg.norm(desc["size"]) * 0.5 + 0.05
        for i in np.flatnonzero(np.linalg.norm(centres - eyes, axis=1) < bound):
            test(label, desc, track[i], eyes[i], i + 1)
        for i, u in near_lens(eyes, centres, bound, t.cuts):
            probes.add((i, round(u, 5)))

    for role, rows in t.poses.items():
        for p in PARTS:
            check(role + "." + p, {"size": SIZES[p]}, [a[p] for a in rows])
    for name, desc in t.props.items():
        check(name, desc, t.objects[name])
    for i, u in probes:
        actors, props, cam, _ = t.sample(i + u)
        for r, row in actors.items():
            for p, m in row.items():
                test(r + "." + p, {"size": SIZES[p]}, m, cam[:3, 3], i + 1)
        for k, m in props.items():
            test(k, t.props[k], m, cam[:3, 3], i + 1)


def judge(t):
    from framing import required

    report = Report()
    lens_clearance(t, report)
    ground = min(a.at[2] for a in t.actors.values())
    if t.stage != "void":
        for i, (m, _) in enumerate(t.camera, 1):
            if m[2, 3] < ground:
                report.add(
                    "lens",
                    "camera",
                    i,
                    "The camera is below the preview floor. Raise the lens or use stage void.",
                    not getattr(t, "edited", False),
                )
    for i, shot in enumerate(t.shots):
        last = t.shots[i + 1]["frame"] - 1 if i + 1 < len(t.shots) else t.n
        if "source" in t.data and t.data["source"].get("use", "match") == "match":
            marks = defaultdict(set)
            for beat in t.beats:
                if shot["frame"] <= beat["frame"] <= last and "panel" not in beat:
                    for part in beat.get("points", {}):
                        marks[part].add(beat["frame"])
            if max(map(len, marks.values()), default=0) < min(2, last - shot["frame"] + 1):
                report.add(
                    "reference",
                    "camera",
                    shot["frame"],
                    f"Shot through F{last} lacks repeated measurements. Mark the same visible point at separate frames or inspect an unmeasurable shot by eye."
                    if last > shot["frame"]
                    else "Check the single-frame insert against the source.",
                    False,
                )
        for ref in shot.get("fit", []):
            for f in range(shot["frame"], last + 1):
                if required(t, ref, f - 1, shot.get("margin", 0.045)) > 1.0001:
                    report.add(
                        "bounds",
                        ref,
                        f,
                        "A required subject leaves its safe frame. Adjust the lens.",
                    )
    subjects = np.zeros(t.n, dtype=bool)
    for role in t.spec:
        subjects |= body_check(t, role, report)
        check_mask(t, role, report)
    for label, desc in t.props.items():
        for i, m in enumerate(t.objects[label]):
            if not subjects[i]:
                subjects[i] = in_frame(t, i, m, desc["size"])
            if t.stage != "void" and prop_bottom(desc, m) < ground - 0.028:
                report.add(
                    "prop floor",
                    label,
                    i + 1,
                    "The prop crosses the preview floor. Inspect the lowest edge, spin and contact height.",
                    False,
                )
    for i in np.flatnonzero(~subjects):
        report.add(
            "empty frame",
            "camera",
            i + 1,
            "All actors and props leave the frame. Check the shot, or confirm an intentional empty view.",
            False,
        )
    intersections(t, report)
    for f, ref, d in t.corrections:
        report.add(
            "reach",
            ref,
            f,
            "Large endpoint correction. Move the torso into reach or change the arm angle.",
            False,
        )
    for label, track in t.holds.items():
        for f, mount in track.items():
            a = {r: v[f - 1] for r, v in t.poses.items()}
            from body import prop_matrix

            if np.max(np.abs(t.objects[label][f - 1] - prop_matrix(mount, a))) > 1.0e-4:
                report.add(
                    "grip",
                    label,
                    f,
                    "Prop and hand disagree. Keep their drawings on the same clock.",
                )
        for i in range(1, t.n):
            if track.get(i) == track.get(i + 1) or i in t.air[label]:
                continue
            left, right = t.objects[label][i - 1 : i + 1]
            if np.linalg.norm(left[:3, 3] - right[:3, 3]) > 0.5 or angle(left, right) > 45:
                report.add(
                    "handoff",
                    label,
                    i + 1,
                    "Prop jumps as ownership changes. Inspect the last grip and first free frame.",
                    False,
                )
        for a, b, h, turns in t.arcs[label]:
            free_edge(t, label, a, 1, report)
            free_edge(t, label, b, -1, report)
            spin = t.spins.get((label, a))
            if spin:
                from space import revolution

                initial = t.objects[label][a - 1][:3, :3]
                for tick in range(a + 1, b + 1):
                    rotation = revolution(spin[0], spin[1] * (tick - a) / (b - a)) @ initial
                    if angle(rotation, t.objects[label][tick - 1]) > 0.1:
                        report.add(
                            "spin",
                            label,
                            tick,
                            "The free object deviates from its signed stage rotation. Check the release and catch.",
                        )
                        break
            for f in range(a + 1, b):
                u = (f - a) / (b - a)
                expect = (
                    t.pose(label, a - 1) * (1 - u)
                    + t.pose(label, b - 1) * u
                    + (0, 0, 4 * h * u * (1 - u))
                )
                if np.linalg.norm(t.pose(label, f - 1) - expect) > 0.025:
                    report.add(
                        "flight",
                        label,
                        f,
                        "Free flight departs from its grip-to-grip arc. Check endpoints after an edit.",
                    )
        if (
            t.loop
            and label in t.free
            and 1 not in track
            and np.max(abs(t.world[label][-1] - t.world[label][0])) > 0.001
        ):
            report.add("loop", label, t.n, "Close the free prop motion at the first drawing.")

    def visible(ref, f, skip=(), location=None):
        bad, u, v = visibility(t, ref, f - 1, skip, location)
        if bad == "offscreen":
            report.add("framing", ref, f, "Focal point leaves the shot.")
        elif bad:
            report.add("occlusion", ref, f, "Check the sightline past " + bad + ".", False)
        if (
            not bad
            and (ref in t.props or ref.endswith(".head"))
            and required(t, ref, f - 1, 0.005) > 1.02
        ):
            report.add(
                "edge",
                ref,
                f,
                "A subject centre is visible but its outer edge may be cropped.",
                False,
            )
        if not bad and abs(u - 0.5) * t.aspect > 2 / 3:
            report.add(
                "crop", ref, f, "The focal point would be cut off by a centred 4 to 3 crop.", False
            )

    for c in t.contacts:
        a, b = span(c, t.n, "contact")
        ref = c.get("via", c["a"])

        def contact(f):
            actors = {r: v[f - 1] for r, v in t.poses.items()}
            objects = {p: v[f - 1] for p, v in t.objects.items()}
            endpoint = contact_point(c, actors, objects)
            return endpoint, float(np.linalg.norm(endpoint - contact_target(c, actors, objects)))

        tol = c.get("tolerance", 0.045)
        for f in range(a, b + 1):
            endpoint, miss = contact(f)
            if miss > tol:
                report.add("miss", ref, f, "The specified endpoint misses the intended target.")
            if c.get("visible", True):
                visible(ref, f, (c.get("b"),), endpoint)
        for f in range(a, b):
            for u in (0.25, 0.5, 0.75, 0.875):
                actors, objects, _, _ = t.sample(f - 1 + u)
                drift = np.linalg.norm(
                    contact_point(c, actors, objects) - contact_target(c, actors, objects)
                )
                if drift > tol + 0.001:
                    report.add(
                        "contact drift",
                        ref,
                        f,
                        "The contact slips before the next drawing. Check rotation, root travel and exposure timing.",
                        drift > max(0.1, 2 * tol),
                    )
                    break
        if c.get("approach") and (
            contact(a - 1)[1] <= tol
            or any(tool_penetrates(t, c, a - u) for u in (1, 0.75, 0.5, 0.25, 0.125))
        ):
            report.add(
                "approach",
                ref,
                a - 1,
                "This drawing already touches. Delay contact or update the cue.",
            )
        if c.get("release") and (contact(b + 1)[1] <= tol or tool_penetrates(t, c, b + 1)):
            report.add(
                "release",
                ref,
                b + 1,
                "The endpoint is still touching after release. Separate on the first free frame.",
            )
    for b in t.beats:
        f = b["frame"]
        for ref in set(b.get("visible", [])) | set(b.get("points", {})):
            visible(ref, f)
            if ref in b.get("points", {}):
                m, v = t.camera[f - 1]
                actual = project(m, v, t.aspect, t.pose(ref, f - 1))[:2]
                if np.linalg.norm((actual - b["points"][ref]) * (t.aspect, 1)) > b.get(
                    "tolerance", 0.06
                ):
                    report.add(
                        "screen",
                        ref,
                        f,
                        "Screen position misses the measured target. Check the lens and pose.",
                    )
    from motion_review import review

    review(t, report)
    from scene_views import check as check_visibility

    presence = check_visibility(t, t.data.get("visibility", []))
    for entry in presence:
        for lo, hi in entry["failed"]:
            report.add(
                "visibility",
                entry["target"],
                lo,
                f"Expected {entry['state']} on F{lo}–{hi}. Check the shot, depth and actual render.",
            )
    result = report.finish()
    if presence:
        result["visibility"] = presence
    if getattr(report, "world", None):
        result["world"] = report.world
    result["screen"] = []
    for b in t.beats:
        i = b["frame"] - 1
        for ref, target in b.get("points", {}).items():
            uv = project(*t.camera[i], t.aspect, t.pose(ref, i))
            difference = np.linalg.norm((uv[:2] - target) * (t.aspect, 1))
            result["screen"].append(
                {
                    "frame": i + 1,
                    "part": ref,
                    "target": target,
                    "actual": uv[:2].round(6).tolist(),
                    "errorInFrameHeights": round(float(difference), 6),
                    "limit": b.get("tolerance", 0.06),
                }
            )
    result["fit"] = {str(k): v for k, v in t.fitted.items()}
    return result
