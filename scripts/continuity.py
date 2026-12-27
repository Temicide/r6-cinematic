"""Resolve short limb identity swaps with the neighbouring drawings within a shot."""

import numpy as np

from landmarks import CHAINS


def relabel(data, part):
    """Exchange the two chains past their sockets. Preserve every measured pixel."""
    a = CHAINS["right_" + part]
    b = CHAINS["left_" + part]
    # Attach the observed bend and tip to the other socket. Preserve apparent
    # limb depth relative to the shoulder or hip on human depth estimates.
    for key in ("uv", "xyz", "confidence", "uncertainty"):
        p = data.get(key, {})
        if key == "xyz" and all(k in p for k in (a[0], b[0])) and not data["rigid"]:
            from landmarks import projected

            yaw, pitch = data["angle"]
            rad = np.deg2rad(pitch)
            back = projected(yaw)[1] * np.cos(rad) + np.array([0, 0, np.sin(rad)])
            delta = back * (back @ (p[a[0]] - p[b[0]]))
        else:
            delta = 0
        for r, other in zip(a[1:], b[1:]):
            right = p.pop(r, None)
            left = p.pop(other, None)
            if right is not None:
                p[other] = right - delta
            if left is not None:
                p[r] = left + delta
    data.setdefault("reassigned", []).append(part)


def choose(rows, ticks, part, aspect, fps):
    """Two-state sequence fit. Prefer the detector unless continuity strongly favours a swap."""
    right, left = (CHAINS[s + "_" + part] for s in ("right", "left"))
    if len(ticks) < 3:
        return []
    scale = np.array([aspect, 1])
    unit = max(
        0.055,
        np.median(
            [np.linalg.norm((rows[f]["uv"]["neck"] - rows[f]["uv"]["hip"]) * scale) for f in ticks]
        ),
    )
    has = []
    alternatives = []
    for f in ticks:
        d = rows[f]
        p = d["uv"]
        mid = (p["neck"] + p["hip"]) * 0.5
        chain = np.array(
            [
                [(p[name] - mid) * scale / unit if name in p else [np.nan, np.nan] for name in ch]
                for ch in (right, left)
            ]
        )
        allowed = (
            0 < len(has) < len(ticks) - 1
            and d["method"] in ("r6", "2d", "3d")
            and not (d.get("detector") == "stride" and part == "arm")
            and all(k in p for k in (right[0], left[0], right[-1], left[-1]))
        )
        has.append((0, 1) if allowed else (0,))
        alternatives.append([chain, chain[::-1]])

    def feature_cost(i, s):
        if not s:
            return 0.0
        # Keep the socket where it was observed. Opposite tips may be close
        # in screen space but unreachable without changing that attachment.
        a, b = alternatives[i]
        extension = np.linalg.norm(b[:, 2] - a[:, 0], axis=1)
        limit = 1.45 if rows[ticks[i]]["rigid"] else 2.25
        return 0.10 + np.sum(np.maximum(0, extension - limit) ** 2) * 4

    def continuity(i, a, b, c):
        interval = ticks[i] - ticks[i - 1]
        delta = alternatives[i][c][:, 1:] - alternatives[i - 1][b][:, 1:]
        speed = delta / interval
        factor = np.clip(fps / 24, 0.65, 2)
        weights = np.array([0.46, 1.0])
        cost = 0.30 * (b != c)
        # When a guide was never seen it contributes nothing on either path.
        cost += 1.15 * np.nansum(
            np.minimum(3, (np.linalg.norm(speed, axis=-1) * factor) ** 2) * weights
        )
        if i >= 2:
            prior = (alternatives[i - 1][b][:, 1:] - alternatives[i - 2][a][:, 1:]) / (
                ticks[i - 1] - ticks[i - 2]
            )
            accel = (speed - prior) * factor
            cost += 0.48 * np.nansum(np.minimum(3, np.linalg.norm(accel, axis=-1) ** 2) * weights)
        return cost

    costs = {(0, s): feature_cost(0, s) for s in has[0]}
    predecessors = []
    for i in range(1, len(ticks)):
        new = {}
        links = {}
        for (a, b), total in costs.items():
            for c in has[i]:
                value = total + continuity(i, a, b, c) + feature_cost(i, c)
                if value < new.get((b, c), np.inf):
                    links[b, c] = a
                    new[b, c] = value
        costs = new
        predecessors.append(links)
    b, c = min(costs, key=costs.get)
    states = [c]
    for links in reversed(predecessors):
        b, c = links[b, c], b
        states.append(c)
    return [f for f, s in zip(ticks, reversed(states)) if s]


def brief_swaps(rows, group, changes, part, fps):
    """A smoother arc alone cannot overturn an entire observed step or swing."""
    if not changes:
        return []
    accepted = []
    marked = set(changes)
    runs = []
    run = []
    for f in group:
        if f in marked:
            run.append(f)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    for run in runs:
        # Human 2-D labels can carry a real crossing through a held drawing.
        # Preserve a sustained assignment and expose the disputed interval.
        if run[-1] - run[0] + 1 > max(3, round(0.20 * fps)) and all(
            rows[f].get("method") == "2d" for f in run
        ):
            for f in run:
                rows[f].setdefault("identity_review", []).append(part)
        else:
            accepted.extend(run)
    return accepted


def reconcile(rows, cuts, aspect, fps):
    """No assumptions across a hard cut, manual edit or long gap."""
    for start, end in zip(cuts, [*cuts[1:], float("inf")]):
        ticks = [f for f in sorted(rows) if start <= f < end]
        split = (
            [0]
            + [
                i
                for i in range(1, len(ticks))
                if ticks[i] - ticks[i - 1] > max(2, fps * 0.12)
                or rows[ticks[i]]["method"] in ("marks", "track", "R6")
                or rows[ticks[i - 1]]["method"] in ("marks", "track", "R6")
            ]
            + [len(ticks)]
        )
        for a, b in zip(split, split[1:]):
            group = ticks[a:b]
            if not group or all(rows[f]["method"] not in ("2d", "3d", "r6") for f in group):
                continue
            for part in ("arm", "leg"):
                changes = choose(rows, group, part, aspect, fps)
                for f in brief_swaps(rows, group, changes, part, fps):
                    relabel(rows[f], part)


def confirm_legs(rows, cuts, aspect, fps, holds):
    """Revisit only a disputed stretch of widely separated ankles.

    Require two simultaneous, implausible jumps into *and* out of the
    assignment. Both original screen positions must continue through both
    boundaries under the opposite assignment. A real pass, a held drawing,
    a gap or a cut still goes to review.
    """
    from capture_support import intervals, norm

    if not rows or fps < 20:
        return
    order = sorted(rows)
    disputed = ["leg" in rows[f].get("identity_review", ()) for f in order]
    for a, b in intervals(disputed):
        if a < 2 or b + 2 > len(order) or b - a > round(0.50 * fps):
            continue
        ticks = order[a - 2 : b + 2]
        if ticks[-1] - ticks[0] + 1 != len(ticks) or any(ticks[0] < c <= ticks[-1] for c in cuts):
            continue
        if any(lo <= ticks[-1] and hi >= ticks[0] for lo, hi in holds):
            continue
        data = [rows[f] for f in ticks]
        if any(
            x.get("corrected")
            or x.get("method") != "2d"
            or x.get("detector") != "rtmw"
            or x.get("rigid")
            or "leg" in x.get("reassigned", ())
            for x in data
        ):
            continue
        names = ("right_ankle", "left_ankle", "hip", "neck", "right_knee", "left_knee")
        points = np.array([[x["uv"].get(k, [np.nan, np.nan]) for k in names] for x in data]) * [
            aspect,
            1,
        ]
        if not np.isfinite(points[:, :4]).all():
            continue
        height = np.median(norm(points[:, 2] - points[:, 3]))
        if height < 0.07:
            continue
        points /= height
        feet = points[:, :2]
        if np.min(norm(feet[:, 0] - feet[:, 1])) < 0.56:
            continue
        if np.max(norm(np.diff(points[:, 2:4], axis=0))) > 0.27:
            continue
        # Compare both boundaries and every intervening ankle velocity.
        prior = points[[1, -3]]
        after = points[[2, -2]]
        if np.min(norm(after[:, :2] - prior[:, :2])) < 0.67:
            continue
        track = feet.copy()
        track[2:-2] = track[2:-2, ::-1].copy()
        jump = norm(np.diff(track, axis=0))
        if jump.max() > 0.32 or jump[[1, -2]].max() > 0.20:
            continue
        # At least one boundary should independently reconnect both
        # corresponding knees too. Concealed knees cannot vote.
        delta = norm(after[:, 4:] - prior[:, 4:])
        other = norm(after[:, 4:] - prior[:, 5:3:-1])
        if not ((other.max(1) < 0.24) & (delta.min(1) > 0.32)).any():
            continue
        for f in order[a:b]:
            row = rows[f]
            relabel(row, "leg")
            row["identity_review"].remove("leg")
            if not row["identity_review"]:
                del row["identity_review"]
