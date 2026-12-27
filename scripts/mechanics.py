"""Advisory checks on displayed R6 poses. All positions are world studs, Z up.

The six weights describe a visual proxy. Never use these as live assembly masses.
Compare the acting choice under the actual camera before changing a drawing.
"""

import numpy as np

PARTS = ("torso", "head", "right_arm", "left_arm", "right_leg", "left_leg")
MASS = dict(zip(PARTS, (0.48, 0.08, 0.055, 0.055, 0.165, 0.165)))


def direction_issue(forward, path, sense=1):
    """Test the first free travel and follow-through in the actor's horizontal frame."""
    axis = np.asarray(forward, float)[:, :2] * sense
    lengths = np.linalg.norm(axis, axis=1)
    if np.min(lengths) < 0.15:
        return int(np.argmin(lengths)), "the acting axis is vertical. Check facing in profile"
    axis /= lengths[:, None]
    p = np.asarray(path, float)[:, :2]
    delta = p - p[0]
    moving = np.flatnonzero(np.linalg.norm(delta, axis=1) > 0.035)
    if not len(moving):
        return 0, "there is no visible travel on the floor plane"
    i = moving[0]
    if delta[i] @ axis[0] < -0.005:
        return int(i), "the first movement goes the wrong way"
    if delta[-1] @ axis[0] <= 0.035:
        return len(delta) - 1, "the destination is on the wrong side of the actor"
    flip = np.flatnonzero(axis @ axis[0] <= 0)
    if len(flip):
        return int(flip[0]), "the actor turns away before follow-through ends"
    return None


def approach(limb, target, radius):
    """Test a cut just before impact with a round prop. Z down the limb toward -1.

    Extrapolate only the next drawing. Keep relative translation and angular
    velocity in world space, then measure the sphere against the *rotating*
    block. This diagnoses a miss. It never applies an impulse to a live prop.
    """
    limb, target = np.asarray(limb, float), np.asarray(target, float)
    if (
        len(limb) < 2
        or limb.shape[1:] != (4, 4)
        or target.shape != (len(limb), 3)
        or not np.isfinite(limb).all()
        or not np.isfinite(target).all()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Use at least two matching poses and a positive sphere radius")
    p = target - limb[:, :3, 3]
    r = limb[:, :3, :3]
    box = np.array([0.5, 0.5, 1.0])

    def gap(q):
        return np.linalg.norm(np.maximum(np.abs(q) - box, 0), axis=1) - radius

    now = gap(np.einsum("nji,nj->ni", r, p))
    delta = r[-2].T @ r[-1]
    axis = (delta - delta.T)[[2, 0, 1], [1, 2, 0]] * 0.5
    length = np.linalg.norm(axis)
    angle = np.arctan2(length, (np.trace(delta) - 1) / 2)
    if angle > np.pi - 1e-4:
        raise ValueError("Resolve the half-turn with a breakdown before the handoff")
    axis /= max(length, 1e-12)
    # Sample finely enough to notice fast projectiles that already clear
    # the other side by the next displayed frame.
    u = np.linspace(0, 1, 129)[:, None]
    q = (p[-1] + u * (p[-1] - p[-2])) @ r[-1]
    spin = np.cross(axis, q)
    q = q - np.sin(u * angle) * spin + (1 - np.cos(u * angle)) * np.cross(axis, spin)
    future = gap(q)
    hits = np.flatnonzero(future <= 0)
    k = int(hits[0]) if len(hits) else int(np.argmin(future))
    return now, float(future.min()), float(u[k, 0]), float(q[k, 2])


def handoff_issue(poses, points, radius):
    air, closest, when, end = approach(poses, points, radius)
    if air.min() <= 0.025:
        return "The prop already meets the block. Reserve contact for play or mark a hit."
    if air[-1] >= air[-2] or closest > 0:
        return f"The swing misses. Final gap {air[-1]:.3f} studs, nearest next frame {closest:.3f}. Check height and closing direction."
    if end > -0.55:
        return f"Predicted contact {when:.2f} frames later is above the hand or foot. Aim the distal end."
    return None


def neck_bend(chest, head):
    """Tilt between two up axes. A whole-body lean or a pure turn adds no bend."""
    a = chest[:, :3, 2]
    b = head[:, :3, 2]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))


def check_beats(checks, actors, targets, first=1, partial=False, radii=None, turns=None):
    """Optional story facts against measured transforms. Z up, local X right and Y forward."""
    if not isinstance(checks, list):
        raise ValueError("checks must be a list of story beats")
    if not checks:
        return []
    from action_rules import split, evaluate, failures

    physical, checks = split(checks)
    last = first + len(next(iter(actors.values()))["torso"]) - 1
    spheres = dict(targets)
    for name, rotation in (turns or {}).items():
        if name in spheres and any(
            r["kind"] == "spin" and r.get("target") == name for r in physical
        ):
            track = np.tile(np.eye(4), (last - first + 1, 1, 1))
            track[:, :3, 3] = spheres[name]
            track[:, :3, :3] = np.asarray(rotation).reshape(-1, 3, 3)
            spheres[name] = track
    issues = list(
        failures(
            evaluate(
                physical, actors, spheres, radii or {}, first=first, divisions=1, partial=partial
            )
        )
    )
    for rule in checks:
        allowed = {"role", "from", "to", "kind", "target", "limit"}
        if isinstance(rule, dict) and rule.get("kind") == "handoff":
            allowed = (allowed - {"limit"}) | {"part"}
        if not isinstance(rule, dict) or set(rule) - allowed:
            raise ValueError(
                "Use role, from, to, kind, target and either a handoff part or optional limit"
            )
        a, b, role, kind, target = (rule.get(k) for k in ("from", "to", "role", "kind", "target"))
        if type(a) is not int or type(b) is not int or a > b or a < 1:
            raise ValueError("Give each story check an inclusive frame range")
        if not (first <= a <= b <= last):
            if not partial:
                raise ValueError(f"Story check {a}-{b} is outside {first}-{last}")
            # A handoff or directional release needs its true endpoints.
            if b < first or a > last or kind in ("handoff", "back", "left", "right", "forward"):
                continue
            a, b = max(a, first), min(b, last)
        if not isinstance(role, str) or role not in actors:
            raise ValueError(f"Unknown actor in story check {role}")
        body = actors[role]
        frames = slice(a - first, b - first + 1)
        chest = body["torso"][frames]
        if kind == "neck":
            if target is not None:
                raise ValueError("Neck checks use limit in degrees with no separate target")
            values = neck_bend(chest, body["head"][frames])
            limit = rule.get("limit", 55)
            units = (
                "degrees of head tilt relative to the chest. Check the pivot and layered rotations"
            )
        elif kind in ("x", "y", "z"):
            if type(target) not in (float, int) or not np.isfinite(target):
                raise ValueError("An axis check needs a stage coordinate")
            values = np.abs(chest[:, "xyz".index(kind), 3] - target)
            limit = rule.get("limit", 0.25)
            units = "studs from the promised position"
        else:
            if isinstance(target, str) and target in targets:
                points = np.asarray(targets[target])[frames]
            elif isinstance(target, str) and "." in target:
                who, part = target.split(".", 1)
                if who not in actors or part not in PARTS:
                    raise ValueError(f"Unknown check target {target}")
                points = actors[who][part][frames, :3, 3]
            elif (
                isinstance(target, list)
                and len(target) == 3
                and all(type(v) in (int, float) and np.isfinite(v) for v in target)
            ):
                points = np.broadcast_to(target, (len(chest), 3))
            else:
                raise ValueError(f"Unknown check target {target}")
            if kind in ("back", "forward", "left", "right"):
                if a == b or isinstance(target, list) or "limit" in rule:
                    raise ValueError("Check direction across two or more frames of a moving target")
                axis = 0 if kind in ("left", "right") else 1
                sign = -1 if kind in ("back", "left") else 1
                issue = direction_issue(chest[:, :3, axis], points, sign)
                if issue:
                    issues.append(
                        (
                            role,
                            a + issue[0],
                            f"Expected {target} to move {kind}. {issue[1].capitalize()}.",
                            True,
                        )
                    )
                continue
            if kind == "handoff":
                part = rule.get("part")
                if (
                    part not in PARTS[2:]
                    or a == b
                    or not isinstance(target, str)
                    or target not in (radii or {})
                ):
                    raise ValueError(
                        "A handoff needs a named limb, a round prop and at least two frames"
                    )
                error = handoff_issue(body[part][frames], points, radii[target])
                if error:
                    issues.append((role, b, f"{part} to {target}. {error}", True))
                continue
            if kind != "gaze":
                raise ValueError(f"Unknown story check {kind}")
            head = body["head"][frames]
            ray = points - head[:, :3, 3]
            norm = np.linalg.norm(ray, axis=1)
            if np.any(norm < 1e-6):
                raise ValueError(f"Coincident gaze target at F{a + int(np.argmin(norm))}")
            cosine = np.sum(ray * head[:, :3, 1], axis=1) / norm
            values = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            limit = rule.get("limit", 30)
            units = f"degrees away from {target}. Check the face in the shot"
        if type(limit) not in (int, float) or not np.isfinite(limit) or limit < 0:
            raise ValueError("A check limit must be a non-negative number")
        i = int(np.argmax(values))
        if values[i] > limit:
            issues.append((role, a + i, f"{kind} at {values[i]:.2f} {units}.", kind != "gaze"))
    return issues


def mass_center(row):
    return sum(row[p][:3, 3] * w for p, w in MASS.items())


def spans(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return list(zip(edges[::2].tolist(), (edges[1::2] - 1).tolist()))


def distance(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def near_lens(eyes, centres, radius, cuts, first=1):
    """Closest approach within a tick in relative space, without blending cuts."""
    rel = np.asarray(centres) - np.asarray(eyes)
    if len(rel) < 2:
        return []
    d = np.diff(rel, axis=0)
    k = np.clip(-np.sum(rel[:-1] * d, axis=1) / np.maximum(1e-14, np.sum(d * d, axis=1)), 0, 1)
    distance = np.linalg.norm(rel[:-1] + d * k[:, None], axis=1)
    return [
        (int(i), float(k[i]))
        for i in np.flatnonzero(distance < radius)
        if 0 < k[i] < 1 and first + i + 1 not in cuts
    ]


def camera_check(cameras, cuts, start=1):
    """A new camera key alone does not stop a renderer sampling the old-to-new blend."""
    a = np.asarray(cameras)
    if len(a) < 2:
        return []
    step = distance(a[:, :3, 3])
    r = a[:, :3, :3]
    deg = np.degrees(np.arccos(np.clip((np.sum(r[:-1] * r[1:], axis=(1, 2)) - 1) / 2, -1, 1)))
    warnings = []
    for i in np.flatnonzero((deg > 45) | (step > 3.5)):
        f = int(i) + start + 1
        if f in cuts:
            continue
        near = [
            step[k]
            for k in range(max(0, i - 2), min(len(step), i + 3))
            if k != i and start + k + 1 not in cuts
        ]
        if (
            deg[i] > 80
            or step[i] > max(3.5, 5 * np.median(near or [0.0]))
            or (step[i] > 1 and deg[i] > 45)
        ):
            warnings.append(
                (
                    "cut",
                    f - 1,
                    f,
                    f"Lens travels {step[i]:.2f} studs and turns {deg[i]:.1f} degrees in one tick. Inspect the midpoint. Mark a cut if this is an edit.",
                )
            )
    return warnings


def progress_error(a, b):
    """Compare the fractional horizontal travel of two simultaneous free flights.
    No demand for similar speeds, distances, directions, start times or heights.
    """

    def along(p):
        v = p[-1, :2] - p[0, :2]
        if v @ v < 1.0:
            return None
        q = (p[:, :2] - p[0, :2]) @ v / (v @ v)
        if np.min(np.diff(q)) < -0.06:
            return None
        return q

    x, y = along(a), along(b)
    if x is None or y is None:
        return None
    return float(np.max(abs(x - y)))


def shoulder_seats(m):
    """How far a shoulder misses the upper half of the block, in torso space.
    The generous clearance allows an animator to slide a part around a bend.
    A forearm clipping the waist is not evidence of a seated shoulder.
    """
    chest = m["torso"]
    arm_stats = {}
    for name, side in (("right_arm", 1), ("left_arm", -1)):
        arm = m[name]
        anchor = chest[:, :3, :3] @ np.array([side, 0, 0.5]) + chest[:, :3, 3]
        local = np.einsum("nji,nj->ni", arm[:, :3, :3], anchor - arm[:, :3, 3])
        near = np.clip(local, [-0.5, -0.5, 0.08], [0.5, 0.5, 1])
        gap = np.linalg.norm(near - local, axis=1)
        end = np.linalg.norm(local - (0, 0, 1), axis=1)
        offset = arm[:, :3, 3] + arm[:, :3, 2] - chest[:, :3, 3]
        width = side * np.einsum("ij,ij->i", chest[:, :3, 0], offset)
        raised = np.einsum("ij,ij->i", chest[:, :3, 2], arm[:, :3, 2]) < -0.42
        arm_stats[name] = gap, end, width, raised
    return arm_stats


def analyze(poses, fps, cuts=(), start=1, floor=0.0, held=None, stride=None, free=None):
    """Measure a role independently of clothing and lens. Frame ranges are inclusive."""
    m = {p: np.asarray(poses[p], float) for p in PARTS}
    n = len(m["head"])
    weights = sum(m[p][:, :3, 3] * w for p, w in MASS.items())
    feet = np.stack(
        [
            m[p][:, 2, 3] - np.abs(m[p][:, 2, :3]) @ np.array([0.5, 0.5, 1]) - floor
            for p in PARTS[-2:]
        ],
        axis=1,
    )
    # A tiny clearance can be a rocking sole. A deeply buried leg is a separate check.
    down = (feet >= -0.11) & (feet <= 0.038)
    support = down[:, 0].astype(int) + 2 * down[:, 1].astype(int)
    heights = weights[:, 2] - floor
    held = np.zeros(n, bool) if held is None else np.asarray(held, bool)
    tips = {p: m[p][:, :3, 3] - m[p][:, :3, 2] for p in PARTS[2:]}
    issues = []

    def issue(kind, a, b, text):
        issues.append((kind, int(a + start), int(b + start), text))

    def continuous(a, b):
        return not held[a:b].any() and not any(start + a < c <= start + b for c in cuts)

    bend = neck_bend(m["torso"], m["head"])
    for a, b in spans(bend > 58):
        k = int(np.argmax(bend[a : b + 1])) + a
        issue(
            "neck",
            a,
            b,
            f"Head tilts {bend[k]:.1f}° relative to the chest at {start + k}. Check the profile, stacked look controls and whether the chest should lead the gaze.",
        )
    seats = shoulder_seats(m)
    for part, (gap, end, _, _) in seats.items():
        for a, b in spans((gap > 0.47) | ((gap > 0.26) & (end > 1.1))):
            worst = a + int(np.argmax(np.maximum(gap[a : b + 1] / 0.47, end[a : b + 1] / 1.1)))
            issue(
                "shoulder",
                a,
                b,
                f"At {start + worst} check the {part.replace('_', ' ')}. Shoulder clearance "
                f"{gap[worst]:.2f} stud, upper end {end[worst]:.2f} studs from the seam. "
                "Check the upper block from the side. Preserve the hand arc when reseating it.",
            )
    _, _, rw, right_up = seats["right_arm"]
    _, _, lw, left_up = seats["left_arm"]
    for a, b in spans(right_up & left_up & (rw > 1.36) & (lw > 1.36) & (rw + lw > 2.84)):
        issue(
            "shoulder",
            a,
            b,
            "Both raised arms start wide. Check their connection at the upper chest in silhouette.",
        )

    # Contiguous free samples give an impulse test even when no flight was declared.
    # Only test short coasts for uniform progress. A long cinematic speed ramp may
    # legitimately vary its spacing. Its shared clock is checked separately.
    # A roll or hand balance can transfer weight through a different block.
    # Find actual contact at the stage. Arm elevation alone is insufficient.
    other = np.stack(
        [
            m[name][:, 2, 3] - np.abs(m[name][:, 2, :3]) @ np.asarray(size) - floor
            for name, size in zip(
                PARTS[:4], [(1, 0.5, 1), (0.62, 0.60, 0.56), (0.5, 0.5, 1), (0.5, 0.5, 1)]
            )
        ],
        axis=1,
    )
    auxiliary = ((other >= -0.11) & (other <= 0.038)).any(axis=1)
    airborne = (feet.min(axis=1) > 0.038) & ~auxiliary
    flights = []
    for a, b in spans(airborne):
        lo, hi = max(0, a - 1), min(n - 1, b + 1)
        if b > a:
            flights.append([start + a, start + b])
        if free:
            for label, (points, loose) in free.items():
                # Compare only runs of adjacent free samples within a single shot.
                # Treat a cut as an edge break, preserving samples on both sides.
                active = np.asarray(loose, bool)[a : b + 1]
                edges = active[:-1] & active[1:] & ~held[a:b]
                for frame in cuts:
                    edge = frame - start - a - 1
                    if 0 <= edge < len(edges):
                        edges[edge] = False
                for u, v in spans(edges):
                    left, right = a + u, a + v + 1
                    if right - left < 5:
                        continue
                    diff = progress_error(weights[left : right + 1], points[left : right + 1])
                    if diff is not None and diff > 0.22:
                        issue(
                            "shared time",
                            left,
                            right,
                            f"Free body and {label} differ by {100 * diff:.0f}% of their travel. Compare their slow-motion timing.",
                        )
        if b - a < 1 or not continuous(lo, hi):
            continue
        path = weights[lo : hi + 1]
        flat = path[-1, :2] - path[0, :2]
        length = np.linalg.norm(flat)
        if a > 0 and b >= a + 2 and length > 0.38:
            v = (path[:, :2] - path[0, :2]) @ flat / length
            steps = np.diff(v)
            after = np.median(steps[1:3])
            if steps[0] < min(0.05, after * 0.18) and after > max(0.035, 2.15 / fps):
                issue(
                    "takeoff",
                    lo,
                    a + 2,
                    f"First free step {steps[0]:+.3f} stud, then {after:+.3f}. Check for a stall or reversal at push-off.",
                )
        if hi - lo >= 4 and hi - lo <= fps * 0.4 and a > 0 and b < n - 1 and length > 0.52:
            u = np.linspace(0, 1, len(path))
            error = np.linalg.norm(path[:, :2] - path[:1, :2] - u[:, None] * flat, axis=1)
            if error.max() > max(0.093, 0.038 * length):
                issue(
                    "air travel",
                    lo,
                    hi,
                    f"Body drifts {error.max():.2f} studs from a steady coast. Put acceleration over a support or confirm the speed change.",
                )
    # Detect a sustained gait from alternating weight, or use a declared stride.
    # Keep acting, crouches and a lone gesture out of the gait tests.
    intervals = [(a, int(support[a])) for x in (1, 2) for a, b in spans(support == x) if b >= a + 1]
    sides = [s for _, s in sorted(intervals)]
    changes = sum(x != y for x, y in zip(sides, sides[1:]))
    path = weights[-1, :2] - weights[0, :2]
    distance_xy = float(np.linalg.norm(path))
    stats = dict(flights=flights, weightRange=round(float(np.ptp(heights)), 4))
    if auxiliary.any():
        stats["otherSupport"] = [[int(start + a), int(start + b)] for a, b in spans(auxiliary)]
    # Alternating feet before and after a roll do not make the action a walk.
    # Explicit stride checks still run even if a pose goes upside down.
    upright = (m["torso"][:, 2, 2] > 0.36).mean() >= 0.90
    gait = changes >= 2 and upright and not np.any(auxiliary & (support == 0))
    if (stride or gait) and distance_xy > 0.65 and n >= 6:
        axis = path / distance_xy
        chest = m["torso"][:, :3, :3]
        wrists = tips["left_arm"] - tips["right_arm"]
        arms = wrists[:, :2] @ axis
        legs = (tips["left_leg"] - tips["right_leg"])[:, :2] @ axis
        swing = float(np.ptp(np.einsum("ij,ij->i", chest[:, :, 1], wrists)))
        turns = np.unwrap(np.arctan2(chest[:, 1, 0], chest[:, 0, 0]))
        turn = float(np.degrees(np.ptp(turns)))
        mode = "run" if airborne.mean() > 0.08 else "walk"
        stats.update(gait=mode, wristSwing=round(swing, 3), shoulderTurn=round(turn, 2))
        if swing < 0.34 or turn < 2.8:
            issue(
                "rigid gait",
                0,
                n - 1,
                f"Wrist difference spans {swing:.2f} studs and shoulders turn {turn:.1f} degrees. Check a locked chest or a deliberate carry.",
            )
        if np.ptp(arms) > 0.6 and np.ptp(legs) > 0.6 and np.corrcoef(arms, legs)[0, 1] > 0.55:
            issue(
                "same side",
                0,
                n - 1,
                "Arm and leg lead together on both sides. Compare the opposing drive in the R6 example.",
            )
        double = support == 3
        single = (support == 1) | (support == 2)
        # A long double-support rest after braking is not a walking transfer.
        if single.any():
            steps = np.flatnonzero(single)
            double[: max(0, int(steps[0]) - 1)] = False
            double[steps[-1] + 2 :] = False
        if single.any() and (airborne.any() if mode == "run" else double.any()):
            other = airborne if mode == "run" else double
            rise = float(
                (heights[other].mean() - heights[single].mean()) * (1 if mode == "run" else -1)
            )
            stats["supportContrast"] = round(rise, 4)
            if rise < 0.016:
                issue(
                    "weight",
                    0,
                    n - 1,
                    "Check compression on the planted leg and the rise in flight."
                    if mode == "run"
                    else "Check a lower weight transfer and a higher pass over one foot.",
                )
    stats["neckBendDegrees"] = round(float(np.max(bend)), 2)
    stats["shoulderClearance"] = {
        name: round(float(vals[0].max()), 4) for name, vals in seats.items()
    }
    trace = {"weight": weights, "height": heights, "support": support, "tips": tips}
    return stats, issues, trace


def chart(path, samples, fps, start, cuts=()):
    """Plot measured height and horizontal speed against support. No idealized curve."""
    import cv2

    n = len(samples["weight"])
    width = 1200
    page = np.full((338, width, 3), (39, 32, 26), np.uint8)
    ink = (238, 234, 220)
    grid = (78, 69, 60)

    def label(s, x, y, color=ink, sz=0.5):
        cv2.putText(page, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, sz, color, 1, cv2.LINE_AA)

    def x(k):
        return 158 + round(1018 * k / max(1, n - 1))

    label("R6   /   WEIGHT AND SUPPORT", 22, 28, (198, 224, 98), 0.61)
    label(f"{fps:g} fps       F{start} - {start + n - 1}", 949, 28)
    for i in range(0, n, max(1, int(np.ceil(n / 16)))):
        cv2.line(page, (x(i), 43), (x(i), 291), grid, 1)
        label(start + i, x(i) - 4, 60, ink, 0.42)
    for i in cuts:
        if start <= i < start + n:
            cv2.line(page, (x(i - start), 40), (x(i - start), 291), (60, 167, 246), 1)
    for k, side, tint in [
        (1, "Right foot", (109, 209, 67)),
        (2, "Left foot", (48, 184, 249)),
    ]:
        y = 252 + (k - 1) * 24
        label(side, 22, y + 10)
        for i, j in spans(samples["support"] & k > 0):
            cv2.rectangle(
                page,
                (max(155, (x(i - 1) + x(i)) // 2), y),
                (min(1181, (x(j) + x(j + 1)) // 2), y + 10),
                tint,
                -1,
            )
    speed = distance(samples["weight"][:, :2]) * fps
    for j, (title, unit, values, tint) in enumerate(
        (
            ("Body height", "studs", samples["height"], (184, 223, 67)),
            ("Ground speed", "studs/s", np.r_[speed[:1], speed], (231, 177, 114)),
        )
    ):
        if not len(values):
            continue
        y = 138 + j * 88
        lo, hi = np.min(values), np.max(values)
        label(title, 22, y - 34)
        label(f"{lo:.2f} - {hi:.2f}", 22, y - 13, tint, 0.43)
        label(unit, 22, y + 4, ink, 0.39)
        cv2.line(page, (153, y), (1182, y), grid, 1)
        pts = np.array(
            [(x(i), int(y - 60 * (v - lo) / max(0.04, hi - lo))) for i, v in enumerate(values)],
            np.int32,
        )
        cv2.polylines(page, [pts], False, tint, 2, cv2.LINE_AA)
    label(
        "Estimated from six blocks. Bars show a sole near the floor. Amber lines mark cuts. Check the side view.",
        22,
        321,
        ink,
        0.49,
    )
    if not cv2.imwrite(str(path), page):
        raise ValueError(f"Cannot write {path}")
