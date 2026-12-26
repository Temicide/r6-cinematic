"""Measure joints in the reference camera and in Blender's stage coordinates."""

from __future__ import annotations
import numpy as np
from itertools import product

LIMBS = ("right_arm", "left_arm", "right_leg", "left_leg")
TIPS = ("right_wrist", "left_wrist", "right_ankle", "left_ankle")
SIDE = np.array([1.0, -1.0, 1.0, -1.0])
HALVES = np.array([[1.0, 0.5, 1.0], [0.62, 0.60, 0.56]] + [[0.5, 0.5, 1.0]] * 4)
SIGNS = np.array(list(product([-1, 1], repeat=3)), float)


def length(v):
    return np.linalg.norm(v, axis=-1)


def screen(position, lens, fov):
    """Project to picture heights measured from the optical axis, positive Y up."""
    v = (position - lens[:, None, :3, 3]) @ lens[:, :3, :3]
    size = -2.0 * v[..., 2:3] * np.tan(0.5 * np.radians(fov))[:, None, None]
    if np.any(size < 0.01):
        raise ValueError("The camera crossed the actor")
    return v[..., :2] / size, size[..., 0]


def clearance(a, b, left, right):
    """Vectorized signed separation of oriented boxes at every sample."""
    u, v = a[:, :3, :3], b[:, :3, :3]
    n = np.cross(u.transpose(0, 2, 1)[:, :, None, :], v.transpose(0, 2, 1)[:, None, :, :]).reshape(
        len(a), 9, 3
    )
    dist = length(n)
    n = n / np.maximum(dist[:, :, None], 1.0e-8)
    axes = np.concatenate([u.transpose(0, 2, 1), v.transpose(0, 2, 1), n], axis=1)
    separation = np.abs(np.sum(axes * (a[:, :3, 3] - b[:, :3, 3])[:, None, :], 2))
    reach = np.abs(axes @ u) @ left + np.abs(axes @ v) @ right
    values = separation - reach
    values[:, 6:] = np.where(dist > 1.0e-6, values[:, 6:], -np.inf)
    return values.max(1)


def spans(mask):
    on = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [[int(i) + 1, int(j)] for i, j in on.reshape(-1, 2)]


class Evidence:
    def __init__(self, info, report, n, aspect, fps, events=()):
        self.n = n
        self.aspect = aspect
        self.fps = fps
        self.cuts = set(info["cuts"]) | {1}
        self.cut = np.isin(np.arange(1, n + 1), list(self.cuts))
        self.target = np.zeros((n, 4, 2))
        self.seen = np.zeros((n, 4), bool)
        self.trunk = np.zeros((n, 2, 2))
        self.measured = np.zeros(n, bool)
        self.hold = np.zeros(n, bool)
        self.lock = np.zeros((n, 4), bool)
        self.support = np.zeros_like(self.lock)
        self.air = np.zeros(n, bool)
        self.contacts = []
        self.r6 = np.zeros(n, bool)
        self.guard = set(info.get("pins", [])) | set(events) | self.cuts | {n}
        factor = np.array([aspect, -1.0]) * np.array(info.get("canvas", [1, 1]))
        for key, d in info["frames"].items():
            i = int(key) - 1
            if not 0 <= i < n:
                raise ValueError("Observation outside playback")
            if d.get("corrected") or d["method"] == "marks":
                self.guard.add(i + 1)
            self.r6[i] = d.get("detector") in (
                "r6",
                "stride",
                "uniform",
                "wide",
                "estimator",
                "sport",
            )
            uv = d["uv"]
            if not {"neck", "hip"} <= uv.keys():
                continue
            self.measured[i] = True
            self.trunk[i] = (np.array([uv["hip"], uv["neck"]]) - 0.5) * factor
            for j, k in enumerate(TIPS):
                if k not in uv or k in d.get("discounted", {}):
                    continue
                self.target[i, j] = (np.asarray(uv[k]) - 0.5) * factor
                self.seen[i, j] = True
        self.exposure = np.arange(n)
        self.sheets = []
        for a, b in info.get("holds", []):
            self.hold[a:b] = True
            self.exposure[a - 1 : b] = a - 1
            self.sheets.append((a - 1, b))

        for q in report.get("plants", []):
            j = LIMBS.index(q["part"])
            a, b = q["from"], q["to"]
            self.support[a - 1 : b, j] = True
            self.lock[max(0, a - 2) : min(n, b + 1), j] = True
            self.contacts.append((j, a - 1, b))
        if report.get("support") == "stand":
            self.lock[:, 2:] = True
            self.support[:, 2:] = True
            self.contacts.extend([(j, 0, n) for j in (2, 3)])
        for q in report.get("flights", []):
            a, b = q["from"], q["to"]
            self.guard.update([a, a + 1, (a + b) // 2, b - 1, b])
            self.air[a : b - 1] = True
        for f in self.guard:
            if 1 <= f <= n:
                self.lock[f - 1] = True
        self.lock[np.maximum(0, np.flatnonzero(self.cut) - 1)] = True
        self.lock[~self.measured] = True
        self.valid = self.seen[1:] & self.seen[:-1] & ~self.cut[1:, None]
        self.bends = (
            self.valid[1:] & self.valid[:-1] & ~self.hold[1:-1, None] & ~self.hold[2:, None]
        )
        # A fast accent recorded on both sides of the drawing is deliberate.
        delta = np.diff(self.target, axis=0)
        fast = length(delta) > 0.12
        reversals = np.sum(delta[1:] * delta[:-1], axis=2) < -0.001
        self.lock[1:-1] |= self.bends & (
            (fast[:-1] & fast[1:]) | (reversals & (fast[:-1] | fast[1:]))
        )
        for a, b in self.sheets:
            # Adjust one exposure only as a unit. Respect a correction, fast
            # reversal or support on any of its ticks. Remove camera translation
            # before checking if the source actually shows one drawing.
            relative = self.target[a:b] - self.trunk[a:b].mean(1, keepdims=True)
            varying = length(np.ptp(relative, axis=0)) > 0.032
            self.lock[a:b] = self.lock[a:b].any(0) | ~self.seen[a:b].all(0) | varying
        self.visible = max(1, int(self.seen.sum()))


class Playback:
    def __init__(self, sampled, refs):
        self.refs = refs
        self.count = refs.n
        self.grid = int(sampled["divisions"])
        self.world = sampled["poses"]
        self.all_lens = sampled["lens"]
        self.all_fov = sampled["fov"]
        if self.grid != 4 or any(
            not np.isfinite(a).all() for a in (self.world, self.all_lens, self.all_fov)
        ):
            raise ValueError("Expected finite quarter-frame playback")
        sl = slice(None, None, self.grid)
        self.p = self.world[sl]
        self.lens = sampled["lens"][sl]
        self.fov = sampled["fov"][sl]
        if (
            self.world.shape != ((refs.n - 1) * self.grid + 1, 6, 4, 4)
            or abs(float(sampled["fps"]) - refs.fps) > 0.001
        ):
            raise ValueError("Changed pose count or delivery clock")
        if abs(float(sampled["aspect"]) - refs.aspect) > 0.006:
            raise ValueError("Changed camera aspect")
        self.ends = self.p[:, 2:, :3, 3] - self.p[:, 2:, :3, 2]
        self.xy, self.scale = screen(self.ends, self.lens, self.fov)
        mid = self.p[:, 0, :3, 3]
        axis = self.p[:, 0, :3, 2]
        self.trunk, _ = screen(np.stack((mid - axis, mid + axis), 1), self.lens, self.fov)
        self.height = np.maximum(length(self.trunk[:, 1] - self.trunk[:, 0]), 0.055)
        self.error = np.where(refs.seen[:, :, None], self.xy - refs.target, 0.0)
        self.distance = length(self.error)
        self.acc = np.where(
            refs.bends, np.minimum(0.25, length(np.diff(self.error, n=2, axis=0))), 0.0
        )
        self.swaps = np.zeros((self.count, 2), bool)
        for j, k in [(0, 1), (2, 3)]:
            ref = refs.target
            gap = length(ref[:, j] - ref[:, k])
            inverse = length(self.xy[:, j] - ref[:, k]) + length(self.xy[:, k] - ref[:, j])
            self.swaps[:, j // 2] = (
                refs.seen[:, j]
                & refs.seen[:, k]
                & (gap > 0.08)
                & (inverse + 0.08 < self.distance[:, j] + self.distance[:, k])
            )
        body = self.world
        # Test actual between-frame joint separation, silhouette and contact.
        self.gaps = np.stack(
            [clearance(body[:, 0], body[:, j], HALVES[0], HALVES[j]) for j in range(2, 6)], axis=1
        )
        pairs = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5), (2, 5), (3, 4))
        self.overlap = np.stack(
            [-clearance(body[:, a], body[:, b], HALVES[a], HALVES[b]) for a, b in pairs], 1
        )
        self.sole = body[..., 2, 3] - (np.abs(body[..., 2, :3]) * HALVES[None]).sum(2)
        self.slide = []
        for j, a, b in refs.contacts:
            shoe = body[a * self.grid : (b - 1) * self.grid + 1, j + 2]
            tip = shoe[:, :3, 3] - shoe[:, :3, 2]
            edge = np.where(shoe[:, 2, 1] < 0, 0.5, -0.5)
            contact = tip + edge[:, None] * (shoe[:, :3, 1] - [0, 1, 0])
            self.slide.append(float(length(np.ptp(contact, axis=0))))
        self.held = []
        for a, b in refs.sheets:
            m = body[a * self.grid : (b - 1) * self.grid + 1]
            self.held.append(float(np.max(abs(m - m[0]))))
        self.angles = body[:, 2:, :3, :3]
        d = np.sum(self.angles[1:] * self.angles[:-1], axis=(2, 3))
        self.turn = np.arccos(np.clip(0.5 * (d - 1), -1, 1))
        self.velocity = np.diff(body[:, 2:, :3, 3] - body[:, 2:, :3, 2], axis=0)
        self.speed = length(self.velocity)
        faults = np.maximum(0, self.gaps - 0.028) + np.maximum(0, -self.gaps - 0.53)
        floor = np.maximum(0, -self.sole - 0.018)
        self.geometry = float(faults.sum() + floor.sum() + np.maximum(0, self.overlap - 0.18).sum())
        self.score = float(
            (self.distance.sum() + 0.24 * self.acc.sum() + 0.22 * self.swaps.sum()) / refs.visible
            + 0.003 * self.geometry / len(body)
        )

    def summary(self):
        refs = self.refs

        def mean(a, valid):
            return float(a[valid].mean()) if valid.any() else None

        return dict(
            score=self.score,
            wrist=mean(self.distance[:, :2], refs.seen[:, :2]),
            foot=mean(self.distance[:, 2:], refs.seen[:, 2:]),
            jitter=mean(self.acc, refs.bends),
            side_swaps=int(self.swaps.sum()),
            max_gap=float(self.gaps.max()),
            peak_overlap=float(self.overlap.max()),
            worst_floor=float(self.sole.min()),
            slide=self.slide,
            held_error=max(self.held, default=0.0),
            quarter_frames=len(self.world),
        )


def reject(base, trial, edits):
    """Return the first failed contract. An unchanged or worse take cannot win."""
    r = base.refs
    if not np.isfinite(trial.score):
        return "Invalid candidate"
    if trial.score >= base.score - 1.0e-7:
        return "No measurable gain"
    if np.any(trial.swaps & ~base.swaps):
        return "New side exchange"
    for a, b in ((0, 2), (2, 4)):
        if trial.distance[:, a:b].sum() > base.distance[:, a:b].sum() + 0.0002:
            return "Worse limb path"
    if np.any(trial.distance > base.distance + 0.012):
        return "New missed drawing"
    if trial.acc.sum() > base.acc.sum() + 0.012:
        return "Additional jitter"
    if np.any(trial.gaps > np.maximum(0.035, base.gaps + 0.001)):
        return "Detached block"
    if np.any(trial.gaps < np.minimum(-0.59, base.gaps - 0.005)):
        return "Buried block"
    if np.any(trial.overlap > np.maximum(0.16, base.overlap + 0.003)):
        return "New intersection"
    if np.any(trial.sole < np.minimum(-0.022, base.sole - 0.001)):
        return "Floor penetration"
    if any(x > y + 0.001 for x, y in zip(trial.slide, base.slide)):
        return "Plant moved"
    if np.any(trial.turn > np.maximum(0.48, base.turn + 0.028)):
        return "New fast rotation"
    if np.any(trial.speed > np.maximum(0.48, base.speed + 0.025)):
        return "New fast step"
    if (
        np.max(abs(trial.all_lens - base.all_lens)) > 1.0e-5
        or np.max(abs(trial.all_fov - base.all_fov)) > 1.0e-4
    ):
        return "Lens changed"
    if any(x > max(y + 0.0001, 0.00015) for x, y in zip(trial.held, base.held)):
        return "Exposure drift"
    old_floor = base.sole[:: base.grid, 4:]
    new_floor = trial.sole[:: base.grid, 4:]
    if np.any(((new_floor < 0.025) != (old_floor < 0.025)) & (abs(old_floor - new_floor) > 0.002)):
        return "Contact frame moved"
    delta = np.max(abs(base.world - trial.world), axis=(2, 3))
    if np.max(delta[:, :2]) > 0.00015:
        return "Torso or head changed"
    if np.any(delta[:: base.grid, 2:][r.lock] > 0.00015):
        return "Protected pose moved"
    if np.any(delta[:: base.grid, 4:][old_floor < 0.025] > 0.00015):
        return "Supporting foot moved"
    allowed = np.zeros_like(delta[:, 2:], dtype=bool)
    for f, j in edits:
        a = max(0, f - 3) * base.grid
        b = min(r.n - 1, f + 3) * base.grid
        allowed[a : b + 1, j] = True
    if np.any(delta[:, 2:][~allowed] > 0.00015):
        return "Unrelated curve moved"
    good = (base.distance < 0.009) & r.seen
    if np.any(trial.distance[good] > base.distance[good] + 0.001):
        return "Good point degraded"
    return None
