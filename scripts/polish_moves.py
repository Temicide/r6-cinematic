"""Local editing tools for sparse R6 channels. All frame indices here start at zero."""

from copy import deepcopy
import numpy as np
from played_arc import LIMBS, SIDE, length


def derivative(c, t, side):
    """Read original incoming/outgoing velocities, even at an inserted breakdown."""
    if c is None or t < c.t[0] or t > c.t[-1]:
        return np.zeros(3 if c is None else c.v.shape[1])
    idx = int(np.searchsorted(c.t, t))
    if c.t[idx] == t:
        return (c.incoming if side == "in" else c.outgoing)[idx].copy()
    h = c.t[idx] - c.t[idx - 1]
    u = (t - c.t[idx - 1]) / h
    return (
        (c.v[idx] - c.v[idx - 1]) * 6 * u * (1 - u) / h
        + c.outgoing[idx - 1] * (1 - 4 * u + 3 * u * u)
        + c.incoming[idx] * (3 * u * u - 2 * u)
    )


def put(data, actor, key, changes):
    """Split the original cubic exactly. Fade the correction to zero at its neighbours."""
    c = actor.curves.get(key)
    n = actor.n
    if c and (c.period or c.linear):
        raise ValueError(f"Protect linear and cycling keys on {key}")
    if not changes:
        return
    width = c.v.shape[1] if c else np.asarray(next(iter(changes.values()))).size

    def value_of(x):
        v = np.asarray(x).reshape(width).round(9)
        return float(v[0]) if width == 1 else v.tolist()

    rows = data["keys"]
    handles = data.setdefault("tangents", {}).setdefault(key, {})
    keys = {frame + k for frame in changes for k in (-1, 0, 1) if 1 <= frame + k <= n}
    if c:
        # Pin both original tangents of any neighbour whose adjacent key changes.
        for f in tuple(keys):
            idx = int(np.searchsorted(c.t, f))
            keys.update(int(x) for x in c.t[max(0, idx - 1) : idx + 2])
    for f in sorted(keys):
        raw = c(f) if c else np.zeros(width)
        entry = rows.setdefault(str(f), {})
        if f in changes or key not in entry:
            entry[key] = value_of(raw + changes.get(f, 0.0))
        tangent = {side: derivative(c, f, side) if c else np.zeros(width) for side in ("in", "out")}
        if f in changes:
            # A bounded tangent on the delta, with zero velocity at a reversal.
            a = changes[f] - changes.get(f - 1, 0.0)
            b = changes.get(f + 1, 0.0) - changes[f]
            slope = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=a * b > 0)
            for side in tangent:
                tangent[side] += slope
        handles[str(f)] = {side: value_of(value) for side, value in tangent.items()}


def angle_move(b, i, j, xy, kind):
    """Damped screen-space inverse, restricted to two rotations and a small offset."""
    lens = b.lens[i, :3, :2]
    target = xy * b.scale[i, j]
    height = max(b.height[i], 0.02)
    target *= min(1.0, 0.19 / max(1.0e-8, length(target)), 0.115 * height / max(1.0e-8, length(xy)))
    d = -b.p[i, j + 2, :3, 2]
    # Recover the unrolled local yaw axis from the played direction, even
    # when the arm is keyed on another branch of the Euler angles.
    torso = np.eye(3) if kind == "classic" or j >= 2 else b.p[i, 0, :3, :3]
    local = d @ torso
    co = max(1.0e-6, float(np.hypot(local[1], local[2])))
    axis = torso @ np.array([0.0, -local[2] / co, local[1] / co])
    reach = 1.15 if j < 2 else 1.55
    basis = np.column_stack((np.cross(torso[:, 0], d), np.cross(-axis * SIDE[j], d)))
    jac = reach * lens.T @ basis
    angle = jac.T @ np.linalg.solve(jac @ jac.T + np.identity(2) * 0.2, target)
    angle = np.clip(angle, -0.113, 0.113)
    residual = target - jac @ angle
    return np.r_[np.rad2deg(angle), lens @ residual]


def fault_map(b):
    """Exclude unobserved limbs, protected exposures and probable detector outliers."""
    r = b.refs
    valid = r.seen & ~r.lock
    valid[:, 2:] &= b.sole[:: b.grid, 4:] >= 0.025
    valid[r.air] = False
    jitter = np.pad(b.acc, [(1, 1), (0, 0)])
    quality = b.distance / np.maximum(b.height[:, None], 0.065)
    # Exclude nearly correct endpoints and gross misassignments. Large changes
    # require identity or depth evidence, not an arm stretched towards a pixel.
    stable = quality < 0.67
    if len(valid) > 2:
        src = length(np.diff(r.target, 2, axis=0))
        stable[1:-1] &= ~(r.bends & (src > np.maximum(0.12, 0.5 * b.height[1:-1, None])))
    valid &= stable & (quality > 0.045) & (b.distance > 0.009)
    priority = (b.distance + 0.42 * jitter) * np.array([1.65, 1.65, 1.0, 1.0])
    return valid, priority


def toward_joint(b, i, j):
    """Move a separated arm in depth first. Recompute separation as the contact face changes."""
    from seating import projections, HALF, CHEST

    trunk, arm = b.p[i, 0], b.p[i, j + 2]
    direction = b.ends[i, j] - b.lens[i, :3, 3]
    direction /= max(1.0e-8, length(direction))
    delta = np.zeros(3)
    moved = arm[:3, 3]
    radius = arm[:3, :3]
    body = (trunk[:3, 3], trunk[:3, :3])
    for _ in range(10):
        distances, axes = projections(body, CHEST, (moved + delta, radius), HALF)
        k = int(np.argmax(distances))
        if distances[k] < -0.005:
            return delta
        n = axes[k]
        target = distances[k] + 0.015
        den = np.dot(direction, n)
        along = target / max(abs(den), 1e-8)
        # For a shallow angle, a small shift in the picture is preferable
        # to pushing the arm a whole stud towards the camera.
        part = min(0.26, along)
        shift = -direction * np.sign(den) * part
        delta += shift - n * (target + shift @ n)
        if length(delta) > 0.34:
            return None
    return None


def reseat(b, source, explored):
    r = b.refs
    gaps = b.gaps[:: b.grid, :2]
    for q in np.argsort(-gaps.ravel()):
        i, j = map(int, np.unravel_index(q, gaps.shape))
        if gaps[i, j] <= 0.045:
            break
        a = int(r.exposure[i])
        z = next((end for first, end in r.sheets if first == a), a + 1)
        tag = ("seat", a, j)
        if tag in explored or r.lock[a:z, j].any():
            continue
        if source.classic and not any(LIMBS[j] in row for row in source.plan["rows"].values()):
            continue
        move = toward_joint(b, i, j)
        if move is not None:
            yield tag, {(k, j): move for k in range(a, z)}


def suggestions(b, source, mode, explored, learned=None):
    """Highest-priority contiguous ranges. Try an independent fallback after a veto."""
    r = b.refs
    valid, priority = fault_map(b)
    if mode == "m12":
        confidence, offset = learned(b)
        valid &= (
            (confidence > learned.threshold)
            & (np.sum(offset * b.error, axis=2) < 0)
            & (length(offset) / b.height[:, None] > 0.014)
        )
        priority *= confidence
    else:
        # Filter the *error*, keeping the underlying strike, turn or catch intact.
        offset = -b.error.copy()
        if len(offset) > 2:
            use = r.bends[:, :, None] & (~r.lock[1:-1, :, None])
            filtered = -0.24 * b.error[:-2] - 0.52 * b.error[1:-1] - 0.24 * b.error[2:]
            offset[1:-1] = np.where(use, 0.35 * offset[1:-1] + 0.65 * filtered, offset[1:-1])
    if mode == "agent":
        yield from reseat(b, source, explored)
    if mode == "agent" and not source.classic:
        gap = b.gaps[:, :2]
        for idx, j in zip(*np.nonzero(gap > 0.038)):
            i, sub = divmod(int(idx), b.grid)
            part = LIMBS[j]
            tag = ("bridge", int(i), int(j))
            if not sub or tag in explored or r.cut[i + 1] or r.hold[i + 1]:
                continue
            if max(gap[i * b.grid, j], gap[(i + 1) * b.grid, j]) > 0.012:
                continue
            if part in source.plan["actors"][source.role].get("bridges", {}).get(str(i + 1), []):
                continue
            yield tag, {(i, int(j)): None}
    grouped = {}
    for a, z in r.sheets:
        for j in range(4):
            can_edit = bool(valid[a:z, j].all())
            if can_edit:
                # The source might pan between two exposures. Use the median
                # correction, with no new in-between on a stepped curve.
                move = np.median(offset[a:z, j], axis=0)
                if (offset[a:z, j] @ move > 0).all():
                    grouped[a, j] = (z, move)
                else:
                    can_edit = False
            valid[a:z, j] = False
            valid[a, j] = can_edit
    for q in np.argsort(-priority.ravel()):
        i, j = map(int, np.unravel_index(q, priority.shape))
        if not valid[i, j] or any((mode, z, j) in explored for z in range(i - 2, i + 3)):
            continue
        if (i, j) in grouped:
            end, move = grouped[i, j]
            yield (mode, i, j), {(z, j): move * 0.63 for z in range(i, end)}
            continue
        changes = {}
        reach = range(max(1, i - 2), min(i + 3, r.n - 1))
        for k in reach:
            if (k, j) in grouped or not valid[min(i, k) : max(i, k) + 1, j].all():
                continue
            if np.dot(offset[i, j], offset[k, j]) < 0:
                continue
            w = (0.68, 0.49, 0.26)[abs(k - i)]
            value = offset[k, j] * w
            if length(value) > 0.001:
                changes[k, j] = value
        if changes:
            yield (mode, i, j), changes


def apply(project, plan, b, tag, moves, gain=1.0):
    data = deepcopy(plan)
    if tag[0] == "bridge":
        _, i, j = tag
        data["actors"][project.role].setdefault("bridges", {}).setdefault(str(i + 1), []).append(
            LIMBS[j]
        )
        return data
    groups = {}
    if not project.classic:
        from take import Take

        actor = Take(plan).actors[project.role]
    for (i, j), xy in moves.items():
        f = i + 1
        part = LIMBS[j]
        if tag[0] == "seat":
            delta = np.r_[0.0, 0.0, xy] * gain
            if not project.classic:
                groups.setdefault(part + "_shift", {})[f] = delta[2:]
                continue
        else:
            delta = angle_move(b, i, j, xy, "classic" if project.classic else "portable") * gain
        if project.classic:
            row = data.setdefault("repairs", {}).setdefault(f, {})
            prev = np.asarray(row.get(part, [0.0] * 5))
            delta[1] *= branch(b, i, j, True, plan)
            row[part] = (prev + delta).round(7).tolist()
        else:
            delta[1] *= branch(b, i, j, False, plan, actor)
            groups.setdefault(part, {})[f] = np.r_[delta[:2], 0.0]
            groups.setdefault(part + "_shift", {})[f] = delta[2:]
    for channel, changes in groups.items():
        put(data["actors"][project.role], actor, channel, changes)
    return data


def branch(b, i, j, classic, plan, actor=None):
    """A 180 degree decomposition reverses the local lateral derivative."""
    if classic:
        rows = plan["rows"]
        key = min((k for k, v in rows.items() if LIMBS[j] in v), key=lambda k: abs(int(k) - 1 - i))
        spread = rows[key][LIMBS[j]]["low"][1]
    else:
        spread = actor.channels(i + 1).get(LIMBS[j], [0, 0, 0])[1]
    return -1 if np.cos(np.radians(spread)) < 0 else 1
