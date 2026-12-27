"""Judge proposed keys in Blender playback. Detector disagreement goes back to visual review."""

import numpy as np

from played_arc import LIMBS, length, screen


def marks(b, goals):
    distances = []
    for (f, part), (aim, weight) in goals.items():
        i = f - 1
        if part == "head":
            xy = screen(b.p[i : i + 1, 1:2, :3, 3], b.lens[i : i + 1], b.fov[i : i + 1])[0][0, 0]
        elif part in ("hip", "neck"):
            xy = b.trunk[i, int(part == "neck")]
        else:
            xy = b.xy[i, LIMBS.index(part)]
        distances.append(float(length(xy - aim)))
    return np.asarray(distances)


def grade(b, goals):
    d = marks(b, goals)
    return dict(
        error=float(np.average(d, weights=[w for _, w in goals.values()])) if goals else None,
        distances=d.tolist(),
        motion_errors=b.issues,
        playback=b.summary(),
    )


def movement(base, trial, keys):
    tick = base.grid
    delta = abs(base.world - trial.world).max((2, 3))
    allow = np.zeros(len(delta), bool)
    for f in keys:
        index = tick * (f - 1)
        allow[max(0, index - tick + 1) : index + tick] = True
    return delta, allow


def compare(a, b, detail, keys, protected, goals):
    """Check each proposal against the same source, including subframes on both sides."""
    d, allow = movement(a, b, keys)
    every = slice(None, None, a.grid)
    detail["outside"] = float(d[~allow].max(initial=0.0))
    detail["changed_frames"] = (np.flatnonzero(d[every].max(1) > 1.5e-4) + 1).tolist()
    checks = []

    def test(condition, reason):
        if condition:
            checks.append(reason)

    test(detail["outside"] > 1.5e-4, "Changed motion outside the keyed intervals")
    ids = np.array(sorted(protected), int) - 1
    test(np.any(d[every][ids] > 1.5e-4), "Anchor moved")
    test(
        np.any(abs(a.all_lens - b.all_lens) > 1.0e-5)
        or np.any(abs(a.all_fov - b.all_fov) > 1.0e-4),
        "Camera moved",
    )
    test(b.issues > a.issues, "New motion errors")
    test(np.any(b.gaps > np.maximum(0.035, a.gaps + 0.001)), "Detached block")
    test(np.any(b.gaps < np.minimum(-0.59, a.gaps - 0.005)), "Buried block")
    test(np.any(b.overlap > np.maximum(0.16, a.overlap + 0.003)), "New intersection")
    test(np.any(b.sole < np.minimum(-0.022, a.sole - 0.001)), "Floor penetration")
    test(np.any(b.turn > np.maximum(0.48, a.turn + 0.028)), "New abrupt rotation")
    test(np.any(b.speed > np.maximum(0.58, a.speed + 0.025)), "New abrupt translation")
    test(any(x > y + 0.001 for x, y in zip(b.slide, a.slide)), "Plant moved")
    test(any(x > max(y + 0.0001, 0.00015) for x, y in zip(b.held, a.held)), "Exposure drift")
    old, new = a.sole[every, 4:], b.sole[every, 4:]
    test(
        np.any(((old < 0.025) != (new < 0.025)) & (abs(old - new) > 0.002)),
        "Contact or flight timing changed",
    )
    test(
        np.any(d[every, 4:][(old < 0.025) | a.refs.support[:, 2:]] > 1.5e-4),
        "Supporting foot moved",
    )
    for j, s, e in a.refs.contacts:
        test(
            np.any(d[s * a.grid : (e - 1) * a.grid + 1, 2 + j] > 1.5e-4),
            "Contact changed between keys",
        )
    # Only replace a detector coordinate when an animator has explicitly
    # supplied the image mark. Never let a 3D guess rewrite the reference.
    target = a.refs.target.copy()
    seen = a.refs.seen.copy()
    revised = np.zeros_like(seen)
    for (f, part), (aim, _) in goals.items():
        if part not in LIMBS:
            continue
        j = LIMBS.index(part)
        target[f - 1, j] = aim
        seen[f - 1, j] = revised[f - 1, j] = True

    def diagnostics(t):
        delta = t.xy - target
        dist = length(delta)
        adjacent = seen[1:] & seen[:-1] & ~a.refs.cut[1:, None]
        smooth = adjacent[1:] & adjacent[:-1] & ~a.refs.hold[1:-1, None] & ~a.refs.hold[2:, None]
        arc = np.minimum(0.25, length(np.diff(delta, n=2, axis=0)))
        swaps = np.zeros((t.count, 2), bool)
        for j, k in [(0, 1), (2, 3)]:
            reverse = length(t.xy[:, j] - target[:, k]) + length(t.xy[:, k] - target[:, j])
            far = length(target[:, j] - target[:, k]) > 0.08
            swaps[:, j // 2] = (
                seen[:, j] & seen[:, k] & far & (reverse + 0.08 < dist[:, j] + dist[:, k])
            )
        return dist, arc[smooth].sum(), swaps

    before, jitter, swaps = diagnostics(a)
    after, noise, flips = diagnostics(b)
    test(np.any(flips & ~swaps), "New side exchange")
    test(noise > jitter + 0.045, "Added oscillation in the played arc")
    test(np.any((after > before + 0.026) & seen & ~revised), "Lost another visible point")
    good = (before < 0.009) & seen & ~revised
    test(np.any((after > before + 0.015) & good), "Disturbed an accurate tip")
    test(np.any(marks(b, goals) > marks(a, goals) + 0.0025), "Lost a stated goal")
    detail["reference_delta"] = float((after - before)[seen].sum())
    detail["arc_delta"] = float(noise - jitter)
    test(detail["reference_delta"] > 0.015, "Worsened the visible motion")
    for start in (0, 2):
        diff = (after - before)[:, start : start + 2][seen[:, start : start + 2]]
        test(diff.sum() > 0.025, "Worsened a limb group")
    return list(dict.fromkeys(checks))
