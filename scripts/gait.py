"""Editable, controller-matched R6 strides. Angles and translations are independent."""

from pathlib import Path
import math

import numpy as np

from body import Actor
from mechanics import mass_center
from timing import number, integer


def _round(x):
    return float(round(float(x), 5))


def _dims(run, speed, fps, count):
    if count is None:
        # Match the tempo to the stride length. At high speed take shorter
        # stances instead of stretching the blocks.
        nominal = 4 * (speed / 16) ** 0.34 if run else 2 * (speed / 4) ** 0.30
        seconds = min(0.365 if run else 0.72, max(0.16 if run else 0.30, nominal / speed))
        count = 2 * max(4, round(seconds * fps))
    integer(count, "cycle length", 8)
    if count % 2:
        raise ValueError("Choose an even cycle so both contacts land on delivery frames")
    step = count // 2
    if run:
        stance = max(2, min(step - 2, round(step * 0.54), int(2.48 * fps / speed)))
    else:
        stance = step + max(1, round(step * 0.18))
    reach = stance * speed / (2 * fps)
    if reach > 1.46:
        raise ValueError(
            "This step overreaches on stock legs. Shorten the cycle, use a run for fast travel or slow the controller."
        )
    return step, stance, reach


def target_curve(run, u, stance, step, unit, reach):
    """Height relative to ground contact and travel relative to a uniform controller."""
    if not run:
        z = (
            0.084
            * min(1.25, reach / 0.98)
            * (-math.cos(2 * math.pi * (u - (stance - step) / 2) / step))
        )
        y = -0.025 * math.sin(2 * math.pi * u / step)
        return z, y
    air = step - stance
    h = min(0.19, 0.124 * reach)
    v = 4 * h / air
    brake = 0.14
    cruise = step * unit / (step - brake * stance * 0.5)
    if u <= stance:
        z = -v * stance / math.pi * math.sin(math.pi * u / stance)
        ground = u * (1 - brake * 0.5) + brake * stance * math.sin(2 * math.pi * u / stance) / (
            4 * math.pi
        )
    else:
        w = (u - stance) / air
        z = 4 * h * w * (1 - w)
        ground = u - stance * 0.5 * brake
    return z, cruise * ground - u * unit


def gait(kind, speed=None, fps=24, frames=None, lead="right", name=None, role="Runner"):
    """Return ordinary motion.json data. No additional runtime or rig controls."""
    if kind not in ("run", "walk") or lead not in ("left", "right"):
        raise ValueError("Choose walk or run and a leading side")
    run = kind == "run"
    integer(fps, "gait fps", 8, 120)
    speed = number(speed if speed is not None else (16 if run else 4), "speed")
    if speed <= 0:
        raise ValueError("Use a positive speed")
    step, stance, reach = _dims(run, speed, fps, frames)
    n = 2 * step
    direction = 1 if lead == "right" else -1
    keys = {}
    stride = dict(
        speed=speed,
        stance=stance,
        lead=lead,
        width=0.56 if run else 0.55,
        sweep=27 if run else 9,
        lift=0.32 if run else 0.13,
        recovery=0.605 if run else 0.215,
    )
    actor = dict(stride=stride, keys=keys, style="rig")
    unit = speed / fps
    # Shoulders counter the legs. The elbow leads the forearm in the reversal.
    # Keep the head directed down the route. Add small, independent head roll.
    heights = []
    offsets = []
    for j in range(n):
        phase = math.pi * j / step
        w = direction * math.cos(phase - 0.11)
        lateral = direction * math.cos(phase - math.pi * stance / (2 * step))
        turn = direction * math.cos(phase + 0.26)
        if run:
            turn = math.sin(1.41 * turn) / math.sin(1.41)
        dz, dy = target_curve(run, j % step, stance, step, unit, reach)
        heights.append(dz)
        offsets.append(dy)
        level = math.cos(2 * phase - math.pi * stance / step)
        pose = dict(
            hip=1.88 + dz,
            move=[_round((0.076 if run else 0.135) * lateral), 0.0],
            lean=_round((17.5 if run else 4) + (3.9 if run else -1.8) * level),
            twist=_round((-24.5 if run else -12.2) * turn),
            tilt=_round((-6.5 if run else -3.9) * lateral),
            look=[
                _round(2.1 * w),
                _round((-5.2 if run else -0.6) - 0.86 * math.cos(2 * phase - 0.85)),
                _round(-1.25 * lateral),
            ],
        )
        for side, s in (("left", 1), ("right", -1)):
            fwd = s * direction * math.cos(phase - 0.25)
            high = s * direction * math.cos(phase + 0.10)
            if run:
                # Expose the wide R6 drawing, sweep through the narrow pose.
                accent = min(1.47, 0.65 + (step - 4) * 0.41)
                fwd = math.sin(accent * fwd) / math.sin(accent)
                high = math.sin(1.32 * high) / math.sin(1.32)
                lower = 39 + 82 * fwd + 5 * level
                upper = -5 + 61 * high
                spread = 19 - 5 * fwd
                roll = 4 - 5 * fwd
                elbow = 25 - 2 * high
                arm = 0.52 + 0.045 * fwd
            else:
                lower = 11 + 31 * fwd + 2 * level
                upper = 2 + 25 * high
                spread = 7 - 3 * fwd
                roll = -4 * fwd
                elbow = 8 + 1.8 * high
                arm = 0.62 + 0.08 * fwd
            pose[side + "_arm"] = list(map(_round, (lower, spread, roll)))
            pose[side + "_elbow"] = list(map(_round, (upper, elbow, arm)))
        keys[str(j + 1)] = pose
    # Balance the mass of the swinging limbs before assigning any camera. A
    # per-key correction preserves heel and toe constraints and leaves editable
    # hip and forward values. Only the horizontal/vertical corrections are fitted.
    y0 = None
    for _ in range(8):
        a = Actor(role, actor, n, True, {1}, fps)
        measured = np.asarray([mass_center(a.posed(f)[0]) for f in range(1, n + 1)])
        yc = measured[:, 1] - np.arange(n) * unit
        if y0 is None:
            y0 = float(np.mean(yc))
            base = float(np.mean(measured[:, 2] - heights))
        # Put the flat-foot transition on an exact half tick. Otherwise linear
        # sampling across the change of rocker edge makes a tiny vertical hop.
        y0 -= float(a.channels(1 + stance * 0.5)["move"][1]) * 0.78
        for j, row in enumerate(keys.values()):
            row["move"][1] = _round(
                np.clip(row["move"][1] + (y0 + offsets[j] - yc[j]) * 1.04, -0.24, 0.24)
            )
            row["hip"] = _round(
                np.clip(row["hip"] + (base + heights[j] - measured[j, 2]) * 1.18, 1.54, 2.16)
            )
    length = n * unit
    actor["at"] = [_round(length / 2), 0, 0, 90]

    def camera_at(t):
        x = length / 2 - t * unit
        return [_round(x - 3.6), 10.3, 3.26, _round(x - 0.22), 0, 2.52, 34, 0]

    other = "left" if lead == "right" else "right"
    return dict(
        name=name or ("Drive" if run else "Stride"),
        mode="clip",
        loop=True,
        fps=fps,
        frames=n,
        priority="Movement",
        stage="ground",
        cadence="smooth",
        actors={role: actor},
        shots=[
            dict(
                frame=1,
                label="Tracking",
                linear=True,
                keys={"1": camera_at(0), str(n): camera_at(n - 1)},
            )
        ],
        events={
            str(t + 1): dict(name="Step", value=which.title())
            for t, which in ((0, lead), (step, other))
        },
        beats=[
            dict(
                frame=t + 1,
                event="Step",
                read=f"The {which} foot takes weight as the opposite arm leads.",
            )
            for t, which in ((0, lead), (step, other))
        ],
        notes=f"Controller supplies {speed:g} studs per second. Match the observed contact, arm path and intent before shipping. "
        + (
            "Compress on support. Lift the trailing heel and lead the passing foot with the knee. Carry the body through flight."
            if run
            else "Transfer the weight during double support. Rise over the supporting leg. Check the chest against the free arm."
        ),
    )


def prepare(opts):
    from take import Take, write
    from inspect_motion import judge

    import story

    dest = Path(opts.folder).absolute()
    story.fresh(dest)
    story.init(dest)
    story.require(dest)
    data = gait(opts.kind, opts.speed, opts.fps, opts.frames, opts.lead, opts.name, opts.role)
    data["story"] = True
    t = Take(data)
    result = judge(t)
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "motion.json", data)
    print(
        "Staged",
        dest / "motion.json",
        f"{t.n} ticks, {t.duration:g} seconds. Review contact, passing, flight and wrap.",
    )
    if result["issues"]:
        from pipeline import explain

        explain(result)
    if result["errors"]:
        raise ValueError("Revise this draft or shorten the cycle before export")
