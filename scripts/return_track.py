"""Reject a short switch to an existing bystander inside a continuous view."""

import cv2
import numpy as np
from source_follow import picture, region
from source_index import camera

NAMES = ("neck", "hip")


def centre(row):
    return (row["neck"] + row["hip"]) * 0.5


def intervals(order, rows):
    """A large jump away and back in the same shot warrants an image check."""
    if len(order) < 6 or any(b - a != 1 for a, b in zip(order, order[1:])):
        return
    f0, f1 = order[0], order[-1]
    seen = [f for f in order if f in rows]
    if len(seen) < 5:
        return
    scale = np.array([rows[seen[0]][1], 1.0])
    line = {f: centre(rows[f][0]) * scale for f in seen}
    size = {f: np.linalg.norm((rows[f][0]["neck"] - rows[f][0]["hip"]) * scale) for f in seen}
    end = f0
    for f in seen:
        a = f - 1
        if a <= end or a - 1 not in line or a not in line or f >= f1 - 1:
            continue
        height = np.median([size[a - 1], size[a]])
        delta = line[f] - line[a]
        jump = np.linalg.norm(delta)
        if jump < max(0.20, 1.4 * height) or np.linalg.norm(line[a] - line[a - 1]) > 0.92 * height:
            continue
        # A lasting change of shot cannot be repaired from a single old box.
        for b in range(f + 1, min(f + 7, f1)):
            if b not in line or b + 1 not in line:
                continue
            if np.linalg.norm(line[b] - line[a]) > min(1.18 * height, 0.52 * jump):
                continue
            if (
                np.linalg.norm(line[b] - line[b + 1]) > 0.79 * height
                or not 0.50 * height < size[b] < 1.67 * height
            ):
                continue
            if any(
                np.linalg.norm(line[k] - line[f]) > 0.75 * height for k in range(f, b) if k in line
            ):
                break
            yield a, b, height, scale
            end = b
            break


def continuous(paths, a, row, size, scale):
    """Require the other torso to be visible before the jump, with a persistent background."""
    prev, now = [cv2.cvtColor(picture(paths[f]), cv2.COLOR_BGR2GRAY) for f in (a, a + 1)]
    if prev.shape != now.shape:
        return False
    mapping = camera(prev, now)
    if not mapping or mapping["inliers"] < 18 or mapping["fit"] < 0.71 or mapping["cells"] < 6:
        return False
    if (
        not 0.94 < mapping["scale"] < 1.06
        or max(map(abs, mapping["shift"])) > 0.085
        or abs(mapping["roll"]) > 4.5
    ):
        return False
    h, w = now.shape
    warp = cv2.warpAffine(prev, np.array(mapping["affine"]), (w, h))
    half = np.array([0.30, 0.65]) * size / scale
    c = centre(row)
    rect = np.clip(np.r_[c - half, c + half], 0, 1)
    old, new = region(warp, rect), region(now, rect)
    if min(new.shape) < 10 or min(old.std(), new.std()) < 12:
        return False
    delta = cv2.absdiff(old, new)
    return bool(np.mean(delta > 24) < 0.18 and np.mean(delta) < 14)


def windows(a, b, height, scale, rows, box):
    """Two different crops on the continuing side of the jump. Stay within the user's box."""
    original = centre(rows[a][0])
    other = centre(rows[a + 1][0])
    axis = int(np.argmax(abs((original - other) * scale)))
    sign = 1 if original[axis] > other[axis] else -1
    edge = axis if sign > 0 else axis + 2
    limit = height / scale[axis]
    margin = sign * (original[axis] - other[axis]) / limit
    if margin < 1.35:
        return
    for amount in (0.22, 0.45):
        cut = other[axis] + sign * limit * min(max(amount * margin, 0.49), margin - 0.67)
        rect = np.array(box, dtype=float)
        rect[edge] = cut
        if (
            not box[axis] < cut < box[axis + 2]
            or np.min((rect[2:] - rect[:2]) * scale) < 0.61 * height
        ):
            return
        for j in (a, b):
            p = centre(rows[j][0])
            if (p[axis] - cut) * sign < 0.38 * limit:
                return
        yield rect.tolist()


def agree(first, second, scale, height):
    if not all(k in w for k in NAMES for w in (first, second)):
        return False
    if any(np.linalg.norm((first[k] - second[k]) * scale) > 0.19 * height for k in NAMES):
        return False
    # A pair of hip votes alone does not establish the actor.
    joints = set(first) & set(second) - set(NAMES)
    same = [np.linalg.norm((first[k] - second[k]) * scale) < 0.26 * height for k in joints]
    return len(same) >= 3 and np.mean(same) >= 0.65


def restore(net, paths, order, box, rows, predict):
    """Return only confirmed replacements. Unknown frames remain unmeasured."""
    result = {}
    for a, b, size, scale in intervals(order, rows):
        if not continuous(paths, a, rows[a + 1][0], size, scale):
            continue
        for f in range(a + 1, b):
            result[f] = None
        crops = list(windows(a, b, size, scale, rows, box))
        if (
            len(crops) != 2
            or np.linalg.norm((np.array(crops[1]) - crops[0]) * np.tile(scale, 2)) < 0.16 * size
        ):
            continue
        trial = []
        missing = list(range(a + 1, b))
        for rect in crops:
            weak = {}
            picked = {f: (uv, aspect) for f, uv, aspect in predict(net, paths, missing, rect, weak)}
            trial.append((picked, weak))
        accepted = {}
        for f in missing:
            if not all(f in pair[0] for pair in trial):
                continue
            u, aspect = trial[0][0][f]
            v, _ = trial[1][0][f]
            if not agree(u, v, scale, size):
                continue
            center = centre(u)
            if not all(np.all(center >= c[:2]) and np.all(center <= c[2:]) for c in crops):
                continue
            if (
                not max(0.055, 0.42 * size)
                < np.linalg.norm((u["neck"] - u["hip"]) * scale)
                < 1.67 * size
            ):
                continue

            def near(k):
                return np.linalg.norm((centre(rows[k][0]) - center) * scale)

            if min(near(a), near(b)) > 1.20 * size or near(a + 1) < 1.20 * size:
                continue
            # Never import an unsupported extremity just because the torso matched.
            kept = {
                k: p
                for k, p in u.items()
                if k in v and np.linalg.norm((p - v[k]) * scale) < 0.26 * size
            }
            wrists = {k: p for k, p in trial[0][1].get(f, {}).items() if k in kept}
            accepted[f] = (crops[0], (kept, aspect), wrists)
        # Reject a splice that introduces another actor jump, even if both
        # crops picked the same third character.
        keys = [a, *accepted, b]
        line = [
            centre(rows[f][0] if f in rows and f in (a, b) else accepted[f][1][0]) * scale
            for f in keys
        ]
        stride = np.linalg.norm(np.diff(line, axis=0), axis=1) / np.diff(keys)
        if len(accepted) >= 0.6 * len(missing) and max(stride) < 1.02 * size:
            result.update(accepted)
    return result
