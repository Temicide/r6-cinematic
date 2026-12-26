"""Recover editable native R6 channels and the original lens from a measured Classic take.

Read numeric data only. Never load a donor scene, costume, executable, approvals or game events.
"""

import math
import numpy as np

from landmarks import CHAINS, angles as view_angles, vector
from retarget import angles, close_angle, length, spin

PARTS = ("torso", "head", *CHAINS)
Z = np.array([0.0, 0.0, 1.0])


def rotation(values, label):
    m = vector(values, {9}, label).reshape(3, 3)
    if np.linalg.norm(m.T @ m - np.eye(3)) > 0.005 or np.linalg.det(m) < 0.99:
        raise ValueError(f"{label} is not a rigid orientation")
    # Recorded matrix entries were rounded for JSON. Remove round-off scale.
    u, _, vt = np.linalg.svd(m)
    return u @ vt


def camera(cam, offset, last):
    v = vector(cam, {13}, "recorded camera")
    location = v[:3] - offset
    rotation_matrix = rotation(cam[3:12], "recorded lens")
    back = rotation_matrix[:, 2]
    z = Z if abs(back[2]) < 0.999999 else np.array([0.0, 1.0, 0.0])
    right = np.cross(z, back)
    right /= length(right)
    up = np.cross(back, right)
    bank = math.degrees(math.atan2(rotation_matrix[:, 0] @ up, rotation_matrix[:, 0] @ right))
    if last is not None:
        bank = close_angle(bank, last)
    fov = math.degrees(2 * math.atan(v[12] / 2))
    if not 1 <= fov <= 120:
        raise ValueError("Recorded camera needs vertical FOV in 1..120")
    return np.r_[location, location - 10 * back, fov, bank].round(7).tolist(), rotation_matrix


def estimate(parts, cam, camera_matrix, aspect):
    chest, t = parts["torso"]
    head, h = parts["head"]
    xyz = {
        "hip": chest - t[:, 2],
        "neck": chest + t[:, 2],
        "head": head,
        "crown": head + 0.56 * h[:, 2],
    }
    for part, (base, _, end) in CHAINS.items():
        centre, m = parts[part]
        xyz[base], xyz[end] = centre + m[:, 2], centre - m[:, 2]
    uv = {}
    for k, p in xyz.items():
        x, y, z = (p - cam[:3]) @ camera_matrix
        if z >= -0.01:
            continue
        height = -2 * z * math.tan(math.radians(cam[6] / 2))
        uv[k] = np.array([0.5 + x / (height * aspect), 0.5 - y / height])
    if not {"neck", "hip"} <= uv.keys():
        raise ValueError(
            "Recorded torso goes behind the lens. Use only the visible performance range."
        )
    return dict(
        uv=uv,
        xyz=xyz,
        angle=view_angles(camera_matrix[:, 2]),
        method="R6",
        rigid=set(CHAINS),
        parts=parts,
        camera=cam,
    )


def measure(plan, opts, marks, classic):
    from reference_block import read, frame

    if not plan["clip"] or any(k not in {"actions", "pins"} for k in marks):
        raise ValueError(
            "--recording needs a matching clip. Use only actions and pins alongside it."
        )
    if (
        opts.detector != "auto"
        or getattr(opts, "human_model", None)
        or opts.box not in ("0,0,1,1", ".02,.04,.98,.96")
        or opts.tripod
        or opts.view != "auto"
        or opts.support != "auto"
        or opts.assist
        or opts.track
        or opts.travel
        or opts.every != 1
    ):
        raise ValueError(
            "The recorded camera, support and time already exist. Remove detector options."
        )
    rec = read(opts.recording)
    roles = rec.get("roles", {})
    role = opts.source_role or (next(iter(roles)) if len(roles) == 1 else None)
    if not role or role not in roles:
        raise ValueError(f"Select --source-role from {list(roles)}")
    n = plan["frames"]
    first = opts.from_frame if opts.from_frame is not None else rec["first"]
    if not rec["first"] <= first <= rec["last"] - n + 1 or rec["fps"] != plan["fps"]:
        raise ValueError(
            "Recording must cover every frame at the delivery fps. Check --from-frame."
        )
    if abs(rec["wide"] - plan["aspect"]) > 0.01:
        raise ValueError("Match the recording's aspect without cropping the clip")
    start = first - rec["first"]
    cuts = sorted({1, *[c - first + 1 for c in rec["cuts"] if first < c < first + n]})
    if not isinstance(marks.get("pins", []), list):
        raise ValueError("pins must be an array")
    pins = {frame(x, n, "pin") for x in marks.get("pins", [])}
    pins.update(frame(x, n, "action") for x in marks.get("actions", {}))
    actor = roles[role]
    origin = np.zeros(3)
    if not classic:
        origin[:2] = vector(actor["torso"]["at"][start], {3}, "first torso")[:2]
        if "ground" in actor:
            origin[2] = actor["ground"][start]
    plan["origin"] = origin.tolist()
    plan["recording"] = dict(role=role, first=first, last=first + n - 1)
    observed = {}
    previous = None
    for f in range(1, n + 1):
        i = f - 1 + start
        parts = {}
        for part in PARTS:
            block = actor[part]
            label = f"F{first + f - 1} {role}.{part}"
            if "seen" in block and not block["seen"][i]:
                raise ValueError(
                    f"{label} inactive in this take. Choose a continuous visible span."
                )
            if "size" in block and not np.allclose(
                vector(block["size"][i], {3}, label), 1.0, atol=0.001
            ):
                raise ValueError(
                    f"{label} resized in recording. Recover native size in the source."
                )
            parts[part] = (
                vector(block["at"][i], {3}, label) - origin,
                rotation(block["turn"][i], label),
            )
        cam, axes = camera(rec["cam"][i], origin, None if f in cuts else previous)
        previous = cam[7]
        observed[f] = estimate(parts, cam, axes, rec["wide"])
    return observed, {}, cuts, pins, set(), {f: rec["wide"] for f in observed}


def unwrap(values, old, alternative):
    if old is None:
        return values
    return min((close_angle(x, old) for x in (values, alternative)), key=lambda x: length(x - old))


def axes(frame, previous):
    """Invert rx(-lean) ry(-tilt) rz(turn). Resume smoothly even just past vertical."""
    r = frame[:, 2]
    lean = math.degrees(math.atan2(r[1], r[2]))
    tilt = -math.degrees(math.asin(np.clip(r[0], -1, 1)))
    if math.hypot(r[1], r[2]) < 1e-5:
        lean = 0 if previous is None else previous[0]
    rest = (spin(0, -lean) @ spin(1, -tilt)).T @ frame
    twist = math.degrees(math.atan2(rest[1, 0], rest[0, 0]))
    return unwrap(np.array([lean, tilt, twist]), previous, [lean + 180, 180 - tilt, twist + 180])


def gaze(rotation, previous):
    forward = rotation[:, 1]
    turn = math.degrees(math.atan2(-forward[0], forward[1]))
    pitch = math.degrees(math.asin(np.clip(forward[2], -1, 1)))
    if math.hypot(forward[0], forward[1]) < 1e-5:
        turn = 0 if previous is None else previous[0]
    rest = (spin(2, turn) @ spin(0, pitch)).T @ rotation
    tilt = math.degrees(math.atan2(rest[2, 0], rest[0, 0]))
    return unwrap(np.array([turn, pitch, tilt]), previous, [turn + 180, 180 - pitch, tilt + 180])


def limb(rotation, side, previous):
    swing, out = angles(-rotation[:, 2], side, None if previous is None else previous[:2])
    rest = (spin(0, swing) @ spin(1, -side * out)).T @ rotation
    roll = -side * math.degrees(math.atan2(rest[1, 0], rest[0, 0]))
    if previous is not None:
        roll = close_angle(roll, previous[2])
    return np.array([swing, out, roll])


def channels(observed, classic):
    """Pick a continuous Euler branch for editing. Preserve each original drawing and axial roll."""
    last = {}
    result = {}
    for f, d in sorted(observed.items()):
        p = d["parts"]
        m, t = p["torso"]
        body = axes(t, last.get("body"))
        head = gaze(p["head"][1], last.get("head"))
        last.update(body=body, head=head)
        h = 0.825 if classic else 0.85
        hip = m - h * t[:, 2] - (1 - h) * Z
        row = dict(zip(("lean", "tilt", "twist"), body.round(6).tolist()))
        row["look"] = head.round(6).tolist()
        row["hip"] = round(float(hip[2]), 6)
        row["move" if classic else "travel"] = (
            (hip[:2] if classic else hip * [1, 1, 0]).round(6).tolist()
        )
        for part in CHAINS:
            centre, axis = p[part]
            if not classic and part.endswith("_arm"):
                axis = t.T @ axis
            turn = limb(axis, 1 if part.startswith("right") else -1, last.get(part))
            last[part] = turn
            if classic:
                mid = centre - hip * [1, 1, 0]
                row[part] = dict(
                    mid=mid.round(6).tolist(),
                    low=turn[:2].round(6).tolist(),
                    roll=round(float(turn[2]), 6),
                )
            else:
                row[part] = turn.round(6).tolist()
        result[str(f)] = row
    if not classic:
        from body import Actor

        # Solve translation after the portable rig's shoulder pivot and attachment constraint.
        actor = Actor("Source", {"keys": result}, len(result), False, [])
        for f, d in sorted(observed.items()):
            posed, _ = actor.posed(f)
            for part in CHAINS:
                delta = d["parts"][part][0] - posed[part][:3, 3]
                result[str(f)][part + "_shift"] = delta.round(6).tolist()
    return (
        result,
        {},
        [
            "Transferred only the six native blocks and lens. Rebuild any prop contacts, audio or game cues from the agreed story."
        ],
    )
