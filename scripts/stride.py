"""Rolling heel and toe support for cyclic strides or individually staged footsteps."""

import math

import numpy as np

from sole_roll import pitch
from space import frame, point, rx
from timing import Curve, fields, integer, number, smooth


def rocker(center, d):
    theta = pitch(d)
    edge = math.copysign(0.5, -d)
    pivot = np.array((0, edge, 0))
    rot = rx(theta)
    return frame(center + pivot - rot @ (pivot - (0, 0, 1)), rot)


class Stride:
    def __init__(self, desc, n, fps, loop):
        fields(desc, "speed stance first lead width lift sweep recovery", "stride")
        if not loop:
            raise ValueError(
                "A stride describes one repeating two-step cycle. Use stride.steps or plants for one-off steps"
            )
        self.speed = number(desc.get("speed"), "stride speed")
        if not self.speed > 0:
            raise ValueError("Set stride speed to positive studs per second")
        self.n = n
        self.step = n / 2
        self.unit = self.speed / fps
        self.stance = number(desc.get("stance"), "stance duration in ticks")
        if not 0 < self.stance < n:
            raise ValueError(
                "Set the number of supported ticks per leg between zero and the cycle length"
            )
        self.lead = desc.get("lead", "right")
        if self.lead not in ("right", "left"):
            raise ValueError("Stride lead is right or left")
        self.first = integer(desc.get("first", 1), "stride first", 1, n)
        self.width = number(desc.get("width", 0.54), "stride half width")
        self.lift = number(desc.get("lift", 0.20), "stride sole lift")
        self.sweep = number(desc.get("sweep", 12), "stride sweep")
        if not 0 <= self.lift < 1.2 or not 0.35 <= self.width <= 1.1 or not 0 <= self.sweep <= 40:
            raise ValueError("Check lift, width or sweep against stock R6 dimensions")
        self.recovery = number(desc.get("recovery", 0), "free knee travel")
        if not 0 <= self.recovery <= 0.8:
            raise ValueError("Free knee travel is zero to .8 studs")
        self.offset = self.stance * self.unit / 2
        edge = pitch(self.offset)
        # Ease out of toe-off, delay the passing pose, then reach with the heel.
        self.air = Curve(
            [
                (0, [-edge, 0]),
                (0.23, [-min(78, edge + 1.35 * self.sweep), 0.48]),
                (0.54, [-3.0, 1.0]),
                (0.81, [min(75, edge + self.sweep * 0.88), 0.56]),
                (1, [edge, 0]),
            ]
        )
        if self.recovery:
            # Delay the shin, fold the heel up, then release it ahead of the knee.
            # The knee moves forward before the foot reaches the passing position.
            self.air = Curve(
                [
                    (0, [-edge, 0.0, 0.0]),
                    (0.18, [-min(78, edge + 1.45 * self.sweep), 0.36, 0.14]),
                    (0.34, [-min(70, edge + 0.9 * self.sweep), 0.82, 0.65]),
                    (0.50, [-min(27, 9 + self.sweep * 0.74), 1.0, 1.0]),
                    (0.64, [edge * 0.33, 0.8, 0.8]),
                    (0.79, [min(75, edge + 0.87 * self.sweep), 0.47, 0.32]),
                    (0.92, [edge + 0.39 * self.sweep, 0.12, 0.055]),
                    (1, [edge, 0.0, 0.0]),
                ]
            )
            if self.stance < self.step:
                # In the R6 profile the trailing block folds almost horizontal
                # before sweeping through. Let the knee change direction first.
                self.air = Curve(
                    [
                        (0, [-edge, 0.0, 0.0]),
                        (0.125, [-min(64, edge + self.sweep), 0.32, 0.045]),
                        (0.275, [-min(82, edge + 1.8 * self.sweep), 0.68, 0.20]),
                        (0.395, [-min(71, edge + 1.57 * self.sweep), 0.90, 0.55]),
                        (0.51, [-min(41, edge + 0.45 * self.sweep), 1.0, 0.90]),
                        (0.64, [edge * 0.04, 0.93, 1.0]),
                        (0.77, [min(59, edge + 0.12 * self.sweep), 0.66, 0.60]),
                        (0.87, [min(70, edge + 0.51 * self.sweep), 0.32, 0.17]),
                        (1, [edge, 0.0, 0.0]),
                    ]
                )
        self.pins = {1}
        for f in range(1, n + 1):
            for side in ("left", "right"):
                u = self.phase(f, side)
                if u < 1 or abs(u - self.stance) < 0.5001:
                    self.pins.add(f)

    def phase(self, f, part):
        return (f - self.first - (0 if part.startswith(self.lead) else self.step)) % self.n

    def origin(self, f):
        return (0, (f - 1) * self.unit, 0)

    def sole_center(self, f, p):
        y = (f - 1 - self.phase(f, p)) * self.unit + self.offset
        return np.array((self.width if p.startswith("right") else -self.width, y, 0))

    def leg(self, f, p, hip):
        u = self.phase(f, p)
        if u <= self.stance:
            at = self.sole_center(f, p)
            return rocker(at, at[1] - hip[1])
        t = (u - self.stance) / (self.n - self.stance)
        theta, lift, *knee = self.air(t)
        side = 1 if p.startswith("right") else -1
        rot = rx(theta)
        base = hip + np.array((side * 0.5, 0.0, 0.0)) - rot[:, 2]
        base[0] = self.width * side + hip[0] * lift * 0.5
        heel_distance = rot[2, 2] + abs(rot[2, 1]) * 0.5
        z = heel_distance + self.lift * lift
        ease = smooth(min(t, 1 - t) * 4)
        base[2] = z + (max(z, base[2]) - z) * ease
        if self.recovery:
            # Translate the free block in actor space. Keep the toe clear as the
            # passing knee leads. Both terms vanish at the two planted anchors.
            drive = self.recovery * knee[0]
            base[1] += drive
            base[2] += drive * (0.52 if self.stance < self.step else 0.28)
        return frame(base, rot)

    def error(self, m, f, p):
        if self.phase(f, p) > self.stance:
            return 0.0
        target = self.sole_center(f, p)
        edge = 0.5 if m[2, 1] < 0 else -0.5
        return float(np.linalg.norm(point(m, (0, edge, -1)) - target - (0, edge, 0)))


class Footsteps:
    """A finite series of heel strikes and toe-offs, including acceleration and stopping."""

    speed = None

    def __init__(self, desc, n, loop, actor):
        from space import LEGS
        from timing import span, vector

        fields(desc, "steps lift sweep recovery settle", "stride")
        if loop:
            raise ValueError("For a repeating walk, use a stride with speed and stance")
        self.actor, self.n = actor, n
        self.pins = set()
        self.lift = number(desc.get("lift", 0.14), "sole lift")
        self.sweep = number(desc.get("sweep", 8), "swing")
        self.recovery = number(desc.get("recovery", 0), "free knee travel")
        if not 0 <= self.recovery <= 0.8:
            raise ValueError("Free knee travel is zero to .8 studs")
        if not 0 <= self.lift < 1.2 or not 0 <= self.sweep <= 40:
            raise ValueError("Check lift and swing against the block length")
        self.support = {k: [] for k in LEGS}
        self.swings = {}
        if not isinstance(desc["steps"], list):
            raise ValueError("Set stride.steps to a list of rolling supports")
        for row in desc["steps"]:
            fields(row, "part from to at", "step")
            foot = row.get("part")
            if foot not in self.support:
                raise ValueError("Set the step part to left_leg or right_leg")
            a, b = span(row, n, "step")
            x, y = vector(row.get("at"), 2, "step sole [x,y] in the actor's starting axes")
            self.support[foot].append((a, b, np.array([x, y, 0.0])))
            self.pins.update((a, b))
        for part, steps in self.support.items():
            steps.sort(key=lambda s: s[0])
            if not steps or steps[0][0] != 1 or steps[-1][1] != n:
                raise ValueError(
                    f"Include the starting and landing contacts for {part}, covering the first and final ticks"
                )
            if any(c <= b + 1 for (_, b, _), (c, _, _) in zip(steps, steps[1:])):
                raise ValueError(f"Leave at least one free drawing between {part} supports")

        # Only the end of an explicitly settled walk may stop following the
        # pelvis. A rolling step still owns both swing endpoints and pivots.
        self.landed = max(rows[-1][0] for rows in self.support.values())
        self.settle = integer(desc.get("settle", 0), "stride.settle", 0, n - self.landed)
        if self.settle:
            self.pins.add(self.landed + self.settle)

    def origin(self, f):
        # Runtime controllers receive the measured root path once per tick.
        i = min(self.n, max(1, int(f)))
        a = self.actor.channels(i).get("travel", np.zeros(3))
        if i == self.n or f == i:
            return a
        b = self.actor.channels(i + 1).get("travel", np.zeros(3))
        return a + (b - a) * (f - i)

    def segment(self, f, p):
        f = min(f, self.n)
        for i, (a, b, v) in enumerate(self.support[p]):
            if a <= f <= b:
                return v, None
            if f < a:
                _, lo, old = self.support[p][i - 1]
                return None, (lo, a, old, v)
        raise ValueError(f"Missing step for {p} at {f}")

    def leg(self, f, p, hip):
        at, free = self.segment(f, p)
        if at is not None:
            reach = at[1] - hip[1]
            if self.settle and f > self.landed:
                reach *= 1 - smooth((f - self.landed) / self.settle)
            return rocker(at, reach)
        lo, hi, old, new = free
        u = (f - lo) / (hi - lo)
        if (p, lo) not in self.swings:

            def end_angle(contact, tick):
                d = self.actor.channels(tick)
                return pitch(contact[1] - self.origin(tick)[1] - d.get("move", (0, 0))[1])

            first, last = end_angle(old, lo), end_angle(new, hi)
            direction = 1 if new[1] >= old[1] else -1
            over = self.sweep * direction * min(1.0, abs(new[1] - old[1]) * 0.55)
            self.swings[p, lo] = Curve(
                [
                    (0, [first, 0]),
                    (0.21, [first - over, 0.53]),
                    (0.52, [0.18 * (first + last), 1]),
                    (0.86, [last + 0.35 * over, 0.34]),
                    (1, [last, 0]),
                ]
            )
        theta, h = self.swings[p, lo](u)
        r = rx(theta)
        x = old[0] + (new[0] - old[0]) * smooth(u)
        sole = r[2, 2] + abs(r[2, 1]) * 0.5 + self.lift * h
        ease = smooth(min(u, 1 - u) * 4)
        z = sole + max(0, hip[2] - r[2, 2] - sole) * ease
        # Late knee drive works during short braking and backward steps too.
        # Fade it with stride length and preserve both end constraints.
        reach = float(np.clip((new[1] - old[1]) * 0.45, -1, 1))
        drive = self.recovery * reach * 16 * (u * (1 - u)) ** 2
        return frame((x, hip[1] - r[1, 2] + drive, z + abs(drive) * 0.28), r)

    def error(self, m, f, p):
        at, _ = self.segment(f, p)
        if at is None:
            return 0.0
        edge = 0.5 if m[2, 1] < 0 else -0.5
        return float(np.linalg.norm(point(m, (0, edge, -1)) - at - (0, edge, 0)))
