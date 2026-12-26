"""Sparse keys, smooth overlap and a fixed-length exposure sheet. Authoring starts at 1."""

import math

import numpy as np

from space import PARTS, angle, point, project


def integer(n, where, low=1, high=None):
    if type(n) is not int or n < low or (high is not None and n > high):
        raise ValueError(f"{where}: expected integer {low}..{high or 'end'}, got {n!r}")
    return n


def number(v, where):
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError(f"{where}: expected a finite number, got {v!r}")
    return float(v)


def vector(v, n, where):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"{where}: need {n} numbers, got {v!r}")
    return np.array([number(x, where) for x in v])


def fields(data, allowed, where):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a JSON object")
    extra = set(data) - set(allowed.split() if isinstance(allowed, str) else allowed)
    if extra:
        raise ValueError(f"{where}: unknown field(s) {', '.join(sorted(extra))}")


def keyframe(text, last, where):
    if not isinstance(text, str) or not text.isdecimal() or text != str(int(text)):
        raise ValueError(f'{where}: key names are frames, e.g. "12"')
    return integer(int(text), where, high=last)


def span(d, count, where):
    a = integer(d.get("from", 1), where, high=count)
    return a, integer(d.get("to", a), where, a, count)


def smooth(u):
    t = max(0.0, min(1.0, u))
    return t * t * (3.0 - 2.0 * t)


def weight(f, a, b, blend):
    width = number(blend, "blend")
    if width < 0:
        raise ValueError("blend must be at least zero")
    if a <= f <= b:
        return 1.0
    return smooth(1 - max(a - f, f - b) / width) if width else 0.0


def delayed(t, delay, pins):
    """Ease delays out at anchors. Fade radius keeps the clock locally monotone."""
    if not delay:
        return t
    nearest = min(abs(t - p) for p in pins)
    return t - delay * smooth(nearest / max(4.0, abs(delay) * 2.0))


class Curve:
    """Componentwise cubic Hermite. Sign changes stop the tangent, so a key can't overshoot."""

    def __init__(self, rows, period=None, linear=False):
        rows = sorted(rows, key=lambda r: r[0])
        if not rows:
            raise ValueError("A curve needs a key")
        self.linear = linear
        self.period = period
        times = np.array([t for t, _ in rows], dtype=float)
        v = np.asarray([np.atleast_1d(x) for _, x in rows], dtype=float)
        self.scalar = np.ndim(rows[0][1]) == 0
        if not np.isfinite(v).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Use distinct frame numbers and finite keys")
        if period and len(times) > 1:
            if times[-1] - times[0] == period:
                # Explicit closure allows continuous rotations through 360 degrees.
                h1 = times[-1] - times[-2]
                h2 = times[1] - times[0]
                times = np.r_[times[0] - h1, times, times[-1] + h2]
                v = np.vstack([v[0] + v[-2] - v[-1], v, v[-1] + v[1] - v[0]])
            else:
                times = np.r_[times[-2:] - period, times, times[:2] + period]
                v = np.vstack([v[-2:], v, v[:2]])
        self.start = rows[0][0]
        self.last = rows[-1][0]
        self.t, self.v = times, v
        self.m = np.zeros_like(v)
        self.incoming = self.outgoing = self.m
        if len(times) < 2:
            return
        h = np.diff(times)[:, None]
        d = np.diff(v, axis=0) / h
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        denom = w1 * d[1:] + w2 * d[:-1]
        np.divide((w1 + w2) * d[:-1] * d[1:], denom, out=self.m[1:-1], where=d[:-1] * d[1:] > 0)
        if not period:
            # Ease away from and into rest at the unshared ends of a curve.
            self.m[0] = 0
            self.m[-1] = 0

    def tangents(self, handles):
        """Optional incoming/outgoing velocities in channel units per frame."""
        if self.linear:
            raise ValueError("Use tangents on curved channels only")
        self.incoming, self.outgoing = self.m.copy(), self.m.copy()
        for at, pair in handles.items():
            if not np.any(self.t == at):
                raise ValueError(f"Missing keyed point at {at} for tangent")
            match = self.t == at if not self.period else (self.t - at) % self.period == 0
            for side, value in pair.items():
                target = self.incoming if side == "in" else self.outgoing
                target[match] = value

    def __call__(self, t):
        if self.period and (t < self.start or t > self.last):
            t = (t - self.start) % self.period + self.start
        if t <= self.t[0] or len(self.t) == 1:
            v = self.v[0]
        elif t >= self.t[-1]:
            v = self.v[-1]
        else:
            i = int(np.searchsorted(self.t, t, side="right")) - 1
            h = self.t[i + 1] - self.t[i]
            u = (t - self.t[i]) / h
            a, b = self.v[i : i + 2]
            if self.linear:
                v = a + (b - a) * u
            else:
                v = (
                    a
                    + (b - a) * smooth(u)
                    + h * u * (1 - u) * ((1 - u) * self.outgoing[i] - u * self.incoming[i + 1])
                )
        return float(v[0]) if self.scalar else v.copy()


def clock(motion, cameras, aspect, style, overrides, anchors, *, role):
    """Allocate 1/2/3-tick exposures with a continuous lens and pinned changes of state."""
    count = len(motion)
    if style not in ("smooth", "mixed", "ones", "twos", "threes"):
        raise ValueError("cadence is smooth, mixed, ones, twos or threes")
    visible_motion = np.zeros(count)
    turns = np.zeros(count)
    for i, (prev, now) in enumerate(zip(motion, motion[1:])):
        lens, fov = cameras[i]

        def samples(row):
            return [
                point(row[p], (0, 0, -1) if p.endswith(("arm", "leg")) else (0, 0, 0))
                for p in PARTS
            ]

        a = project(lens, fov, aspect, samples(prev))
        b = project(lens, fov, aspect, samples(now))
        seen = (a[:, 2] > 0.15) & (b[:, 2] > 0.15)
        if seen.any():
            visible_motion[i] = np.max(
                np.linalg.norm((b[seen, :2] - a[seen, :2]) * (aspect, 1), axis=1)
            )
        turns[i] = max(angle(prev[p], now[p]) for p in PARTS)
    # Use a common lens for both poses. A camera cut by itself must not speed up an actor.
    fixed = {}
    reserved = set(anchors) | {1, count + 1}
    for row in overrides:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("timing rows are [first,last,exposure or list]")
        lo, hi, sheet = row
        integer(lo, "first exposure", high=count)
        integer(hi, "last exposure", lo, count)
        reserved.update((lo, hi + 1))
        if type(sheet) is int:
            integer(sheet, "exposure", high=3)
            for f in range(lo, hi + 1):
                if f in fixed:
                    raise ValueError(f"{role}: overlapping exposures on {f}")
                fixed[f] = sheet
        else:
            if not isinstance(sheet, list) or not sheet:
                raise ValueError("timing list needs exposure lengths")
            f = lo
            for n in sheet:
                integer(n, "exposure length", high=count)
                reserved.add(f)
                for tick in range(f, f + n):
                    if tick in fixed:
                        raise ValueError(f"{role}: overlapping exposures on {tick}")
                    fixed[tick] = n
                f += n
            if f != hi + 1:
                raise ValueError(f"{role}: {lo}–{hi} needs {hi - lo + 1} ticks, list has {f - lo}")
    source = []
    stepped = []
    spans = []
    limits = {"ones": 1, "twos": 2, "threes": 3, "smooth": 1}
    end = count + 1
    next_boundary = [end] * (count + 1)
    for f in range(count, 0, -1):
        next_boundary[f] = end
        if f in reserved:
            end = f
    f = 1
    while f <= count:
        if f in fixed:
            n = fixed[f]
        elif style in limits:
            n = limits[style]
        else:
            n = 1
            for k in (3, 2):
                if f + k - 1 > count:
                    continue
                d = slice(f - 1, min(count, f + k - 1))
                # Preserve fast sweeps on ones. Longer exposures are for quieter poses.
                if visible_motion[d].sum() < (0.032 if k == 3 else 0.055) and turns[d].sum() < (
                    10 if k == 3 else 17
                ):
                    n = k
                    break
        n = min(n, next_boundary[f] - f)
        source.extend([f] * n)
        stepped.extend([style != "smooth" or f in fixed] * n)
        spans.append([f, n])
        f += n
    if any(source[f - 1] != f for f in anchors):
        raise ValueError(f"{role}: a protected drawing was lost")
    return source, stepped, spans
