"""Randomised locomotion poses. All parts are independent analytic boxes."""

import numpy as np


def action(rng, n):
    from drawings import spin, poses

    def noise(scale):
        return rng.normal(0, scale, n)

    def between(a, b):
        return rng.uniform(a, b, n)

    def axis(a):
        return a[:, None]

    # Choose a random point in an asymmetric cycle. A high knee, a
    # trailing shoe and a leading wrist reach their extremes at different
    # times. There are no motion files or action-specific keyframes.
    phase = between(-np.pi, np.pi)
    pace = between(0, 1)
    drive = np.sin(phase)
    forward = between(-1, 12) + pace * between(5, 22) + noise(4)
    turn = -drive * (between(6, 21) + pace * between(0, 16)) + noise(6)
    bank = noise(5) - np.cos(phase) * between(-8, 7)
    chest = spin(0, -forward) @ spin(1, -bank) @ spin(2, turn)
    head = (
        spin(2, 0.3 * turn + noise(11))
        @ spin(0, -forward * between(-0.2, 0.75) + noise(7))
        @ spin(1, noise(5))
    )
    axes = [chest, head]
    pos = [np.zeros((n, 3)), chest[:, :, 2] + 0.5 * head[:, :, 2]]
    # The arms can lead, trail or move together with the leg on
    # the same side. Do not use a particular gait as a label for identity.
    wave = phase + noise(0.34)
    swing = between(15, 52) + pace * between(22, 58)
    forward_arm = between(-3, 15) + pace * between(11, 43)
    for side in (1, -1):
        theta = -side * np.sin(wave + noise(0.16)) * swing + forward_arm + noise(6)
        # Allow a separate reach on either side during starts and turns.
        theta = np.where(rng.random(n) < 0.09, between(-93, 151), theta)
        out = between(-2, 14) + noise(6) + pace * 4
        roll = noise(12)
        arm = chest @ spin(0, theta) @ spin(1, -side * out) @ spin(2, side * roll)
        upper = chest @ spin(0, theta - between(4, 86) * pace) @ spin(1, -side * (out + noise(5)))
        centre = chest @ [side, 0, 0.55] + arm @ [0.5 * side, 0, -0.55]
        # Foreshortening is a rigid translation rather than a second bone.
        centre += axis(between(0.0, 0.85)) * (arm[:, :, 2] - upper[:, :, 2])
        centre += axis(between(0.0, 0.34)) * (chest @ [side, 0, 0] - arm @ [side, 0, 0])
        centre += rng.normal(0, 0.08, (n, 3))
        pos.append(centre)
        axes.append(arm)
    leg_phase = phase + (rng.random(n) < 0.34) * np.pi
    leg_phase = np.where(rng.random(n) < 0.11, between(-np.pi, np.pi), leg_phase)
    lag = between(-0.34, 0.48)
    stride = between(14, 36) + pace * between(11, 32)
    for side in (1, -1):
        w = leg_phase - lag + noise(0.16)
        push = np.clip(side * np.cos(w), 0, 1)
        behind = np.clip(-side * np.sin(w), 0, 1)
        theta = (
            side * np.sin(w) * stride
            - pace * behind * between(8, 37)
            - pace * push * between(5, 29)
            + noise(5)
        )
        theta = np.clip(theta, -97.0, 73.0)
        out = noise(3) + between(-3, 7)
        leg = spin(2, noise(6)) @ spin(0, theta) @ spin(1, -side * out)
        hip = -(chest[:, :, 2] * 0.85 + np.array([0, 0, 0.15]))
        centre = hip + axis(between(0.47, 0.67)) * [side, 0, 0] - leg[:, :, 2]
        centre[:, 1] += push * (0.07 + pace * between(0.06, 0.73))
        centre[:, 2] += push * pace * between(0.01, 0.38) + between(-0.025, 0.14)
        centre += rng.normal(0, 0.06, (n, 3))
        pos.append(centre)
        axes.append(leg)
    p = np.stack(pos, axis=1)
    m = np.stack(axes, axis=1)
    # Keep nonlocomotion distractors so the reader can see a subsequent
    # swing or a pause without forcing the limbs back into opposition.
    other = rng.random(n) < 0.12
    if other.any():
        p[other], m[other] = poses(rng, int(other.sum()), False)
    return p, m
