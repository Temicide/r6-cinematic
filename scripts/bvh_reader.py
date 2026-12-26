"""Read a local humanoid BVH as numbers. Keep hierarchy, rotation order and source time."""

from dataclasses import dataclass
from pathlib import Path
import math
import re
import numpy as np


NAMES = (
    "hip neck head right_shoulder right_elbow right_wrist left_shoulder left_elbow left_wrist "
    "right_hip right_knee right_ankle left_hip left_knee left_ankle right_toe left_toe"
).split()
ALIASES = {
    "head": ("head", "head1", "headtop"),
    "shoulder": ("arm", "upperarm", "uparm", "humerus", "shoulder"),
    "elbow": ("forearm", "lowerarm", "elbow", "ulna", "radius"),
    "wrist": ("hand", "wrist", "palm"),
    "hip": ("upleg", "thigh", "upperleg", "femur", "hip"),
    "knee": ("leg", "shin", "calf", "lowerleg", "knee", "tibia"),
    "ankle": ("foot", "ankle"),
    "toe": ("toebase", "toe", "toes", "ball"),
}
WORDS = {a + k for a in "XYZ" for k in ("position", "rotation")}
LIMIT = 128 * 1024**2


@dataclass
class Joint:
    name: str
    parent: int
    offset: np.ndarray
    channels: list
    column: int


@dataclass
class Recording:
    joints: list
    values: np.ndarray
    period: float

    def identify(self, mapping=None):
        """Resolve joints by complete names. Stop on ambiguity instead of guessing a side."""
        mapping = {} if mapping is None else mapping
        if not isinstance(mapping, dict) or set(mapping) - set(NAMES[2:]):
            raise ValueError("Map head and named limb joints only")
        names = {joint.name: i for i, joint in enumerate(self.joints)}
        clean = {}
        for name, i in names.items():
            stem = re.sub("[^a-z0-9]", "", name.rsplit(":", 1)[-1].lower())
            clean.setdefault(stem, []).append(i)

        def find(key):
            if key in mapping:
                name = mapping[key]
                if not isinstance(name, str) or name not in names:
                    raise ValueError(f"Missing mapped BVH joint {key}")
                return names[name]
            side, _, part = key.rpartition("_")
            for alias in ALIASES[part]:
                choices = (
                    (side + alias, side[:1] + alias, alias + side[:1], alias + side)
                    if side
                    else (alias,)
                )
                for stem in choices:
                    found = clean.get(stem, [])
                    if len(found) == 1:
                        return found[0]
                    if len(found) > 1:
                        raise ValueError(f"Specify a unique joint for {key} with --map")
            if part == "toe":
                return None
            raise ValueError(f"No BVH joint for {key}. Use --map with the exact bone name.")

        selected = {name: find(name) for name in NAMES[2:]}
        used = [i for i in selected.values() if i is not None]
        if len(set(used)) != len(used):
            raise ValueError("One BVH joint cannot represent two different body landmarks")

        def descends(child, parent):
            while child >= 0:
                if child == parent:
                    return True
                child = self.joints[child].parent
            return False

        for side in ("right_", "left_"):
            for a, b in (
                ("shoulder", "elbow"),
                ("elbow", "wrist"),
                ("hip", "knee"),
                ("knee", "ankle"),
                ("ankle", "toe"),
            ):
                if selected[side + b] is not None and not descends(
                    selected[side + b], selected[side + a]
                ):
                    raise ValueError(f"Check BVH hierarchy from {side + a} to {side + b}")
        return selected

    def world(self, selected, samples):
        """Evaluate each channel in declared order, including animated child translations."""
        frames = np.asarray(samples, dtype=np.int64)
        if (
            frames.ndim != 1
            or not len(frames)
            or frames.min() < 0
            or frames.max() >= len(self.values)
        ):
            raise ValueError("Invalid source frame index")
        needed = set()
        for i in selected.values():
            while i is not None and i >= 0 and i not in needed:
                needed.add(i)
                i = self.joints[i].parent
        result = {}
        axes = "XYZ"
        for i in sorted(needed):
            j = self.joints[i]
            if j.parent < 0:
                r = np.broadcast_to(np.eye(3), (len(frames), 3, 3)).copy()
                p = np.broadcast_to(j.offset, (len(frames), 3)).copy()
            else:
                base, orient = result[j.parent]
                p = base + orient @ j.offset
                r = orient.copy()
            for k, chan in enumerate(j.channels):
                v = self.values[frames, j.column + k]
                a = axes.index(chan[0])
                if chan.endswith("position"):
                    p += v[:, None] * r[:, :, a]
                else:
                    u = (a + 1) % 3
                    w = (a + 2) % 3
                    rad = np.deg2rad(v[:, None])
                    c, s = np.cos(rad), np.sin(rad)
                    x, y = r[:, :, u].copy(), r[:, :, w].copy()
                    r[:, :, u] = c * x + s * y
                    r[:, :, w] = c * y - s * x
            result[i] = p, r
        return {name: result[i] for name, i in selected.items() if i is not None}

    def sample(self, fps=24, first=None, last=None, mapping=None, up="y", drop_setup=True):
        """Sample cartesian joints on the delivery clock without interpolating wrapped angles."""
        if not np.isfinite(fps) or not 1 <= fps <= 240 or up not in ("y", "z"):
            raise ValueError("Use 1 to 240 fps and Y or Z up")
        selected = self.identify(mapping)
        n = len(self.values)
        if first is None and drop_setup and n >= 5:
            initial = self.world(selected, np.arange(5))
            first = 2 if setup_pose(initial, up) else 1
        first = 1 if first is None else first
        last = n if last is None else last
        if not 1 <= first < last <= n:
            raise ValueError("Choose an inclusive source range of two or more BVH frames")
        duration = (last - first) * self.period
        count = max(2, 1 + round(fps * duration))
        if count > 72000:
            raise ValueError("Select a shorter part of this recording with --first and --last")
        t = np.linspace(first - 1, last - 1, count)
        lo = np.floor(t).astype(int)
        hi = np.minimum(lo + 1, last - 1)
        needed = np.unique(np.r_[lo, hi])
        p = np.zeros((count, len(NAMES), 3))
        head_basis = np.zeros((count, 3, 3))
        matrix = (
            np.array([[-1.0, 0, 0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) if up == "y" else np.eye(3)
        )
        world = {}
        # Bound temporary memory even on a long file with extra twist bones.
        chunk = max(8, 240000 // len(self.joints))
        for i in range(0, len(needed), chunk):
            positions = self.world(selected, needed[i : i + chunk])
            for name, (v, r) in positions.items():
                world.setdefault(name, []).append(v)
                world.setdefault("_r_" + name, []).append(r)
        a, b = np.searchsorted(needed, lo), np.searchsorted(needed, hi)
        u = (t - lo)[:, None]
        for j, name in enumerate(NAMES[2:], 2):
            if name not in world:
                continue
            value = np.concatenate(world[name])
            p[:, j] = ((1 - u) * value[a] + u * value[b]) @ matrix.T
        rotation = np.full((count, len(NAMES), 3, 3), np.nan)
        for j, name in enumerate(NAMES[2:], 2):
            if name not in world:
                continue
            r = np.concatenate(world["_r_" + name])
            # Nearest orthonormal basis after sub-sample interpolation.
            raw = matrix @ ((1 - u[:, :, None]) * r[a] + u[:, :, None] * r[b]) @ matrix.T
            left, scale, right = np.linalg.svd(raw)
            if np.any(scale[:, -1] < 1e-6):
                raise ValueError("Ambiguous half turn between source samples")
            rotation[:, j] = left @ right
        head_basis[:] = rotation[:, 2]
        p[:, 0] = 0.5 * (p[:, 9] + p[:, 12])
        p[:, 1] = 0.5 * (p[:, 3] + p[:, 6])
        for j in (15, 16):
            if NAMES[j] not in world:
                p[:, j] = p[:, 11 if j == 15 else 14]
        h = np.linalg.norm(p[:, 1] - p[:, 0], axis=-1)
        size = float(np.median(h))
        if not np.isfinite(p).all() or size < 1e-6 or np.any(h < 0.16 * size):
            raise ValueError("Collapsed hip or shoulder centre. Check the bone map.")
        for i, j in [
            (3, 6),
            (9, 12),
            (3, 4),
            (4, 5),
            (6, 7),
            (7, 8),
            (9, 10),
            (10, 11),
            (12, 13),
            (13, 14),
        ]:
            span = np.linalg.norm(p[:, i] - p[:, j], axis=-1) / size
            if np.min(span) < 0.018 or np.max(span) > 3.8:
                raise ValueError(f"Unusable span from {NAMES[i]} to {NAMES[j]}")
        return Samples(
            p,
            head_basis,
            float(fps),
            first,
            last,
            self.period,
            size,
            {k: self.joints[i].name for k, i in selected.items() if i is not None},
            rotation,
        )


@dataclass
class Samples:
    xyz: np.ndarray
    head: np.ndarray
    fps: float
    first: int
    last: int
    period: float
    torso: float
    names: dict
    rotations: np.ndarray | None = None


def setup_pose(initial, up):
    """Only remove an isolated calibration T with a discontinuous change on the next sample."""
    index = 1 if up == "y" else 2
    arms = []
    for side in ("left_", "right_"):
        a, b, c = (initial[side + j][0] for j in ("shoulder", "elbow", "wrist"))
        span = np.linalg.norm(c - a, axis=1)
        if span[0] < 1e-6 or abs((c - a)[0, index]) > 0.23 * span[0]:
            return False
        if span[0] < 0.975 * (np.linalg.norm(c[0] - b[0]) + np.linalg.norm(a[0] - b[0])):
            return False
        arms.append((c - a) / span[0])
    shift = np.linalg.norm(np.diff(np.stack(arms, 1), axis=0), axis=-1)
    return bool(np.min(shift[0]) > 0.30 and np.max(shift[1:]) < 0.23)


def decode(raw):
    if not isinstance(raw, bytes) or len(raw) > LIMIT:
        raise ValueError("Use a local BVH of at most 128 MiB")
    match = re.search(rb"(?im)^\s*MOTION\s*$", raw[: 1024 * 1024])
    if not match:
        raise ValueError("Missing BVH MOTION header")
    tokens = iter(re.findall(r"[{}]|[^{}\s]+", raw[: match.start()].decode("utf-8-sig")))
    joints = []
    names = set()
    width = 0

    def token(expected=None):
        t = next(tokens, None)
        if t is None or expected is not None and t != expected:
            raise ValueError(f"Invalid BVH hierarchy. Expected {expected or 'a joint field'}")
        return t

    def offset():
        token("OFFSET")
        q = np.array([float(token()) for _ in range(3)])
        if not np.isfinite(q).all() or max(abs(q)) > 1e8:
            raise ValueError("Invalid BVH offset")
        return q

    def joint(parent, depth):
        nonlocal width
        if depth > 96 or len(joints) >= 1024:
            raise ValueError("BVH skeleton is too large")
        name = token()
        if name in names or name in "{}" or len(name) > 256:
            raise ValueError("Invalid or repeated BVH joint")
        names.add(name)
        token("{")
        pos = offset()
        token("CHANNELS")
        n = int(token())
        if not 0 <= n <= 6:
            raise ValueError("Invalid BVH channel count")
        keys = [token() for _ in range(n)]
        if len(set(keys)) != n or set(keys) - WORDS:
            raise ValueError("Invalid or repeated BVH channel")
        idx = len(joints)
        joints.append(Joint(name, parent, pos, keys, width))
        width += n
        while True:
            kind = token()
            if kind == "}":
                return
            if kind == "JOINT":
                joint(idx, depth + 1)
            elif kind == "End":
                token("Site")
                token("{")
                offset()
                token("}")
            else:
                raise ValueError("Expected BVH JOINT, End Site or closing brace")

    token("HIERARCHY")
    token("ROOT")
    joint(-1, 0)
    if next(tokens, None) is not None or not width:
        raise ValueError("Use one rooted BVH skeleton")
    headers = re.match(
        rb"\s*Frames\s*:\s*([0-9]+)\s+Frame\s+Time\s*:\s*([0-9.\-+eE]+)[ \t]*\r?\n",
        raw[match.end() :],
        re.I,
    )
    if not headers:
        raise ValueError("Missing BVH frame count or frame time")
    n = int(headers[1])
    period = float(headers[2])
    if (
        n < 2
        or n > 1000000
        or n * width > 26000000
        or not math.isfinite(period)
        or not 0.0001 <= period <= 2
    ):
        raise ValueError("Invalid BVH time or motion size")
    data = raw[match.end() + headers.end() :].splitlines()
    values = np.empty((n, width))
    i = 0
    for line in data:
        if not line.strip():
            continue
        if i >= n or len(line) > 500000 or len(line.split()) != width:
            raise ValueError("BVH frame width or count changed")
        try:
            values[i] = np.array(line.split(), dtype=np.float64)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid number in BVH frame {i + 1}") from exc
        i += 1
    if i != n or not np.isfinite(values).all() or np.max(np.abs(values)) > 1e8:
        raise ValueError("BVH frames are missing, nonfinite or out of range")
    return Recording(joints, values, period)


def read(path):
    f = Path(path)
    if not f.is_file() or f.stat().st_size > LIMIT:
        raise ValueError("Use a BVH file up to 128 MiB")
    return decode(f.read_bytes())
