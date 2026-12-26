"""Find a single clear review angle when a recording has no camera of its own."""

import numpy as np

from capture_support import norm, unit
from played_arc import HALVES, LIMBS
from capture_rig import PARTS


def candidates(poses, source, contacts):
    """Reward readable endpoints, changes of support and travel across the stage.

    Treat an arm behind the torso differently from a deliberate overlap in
    front. All frames share a lens. The actor is free to turn away.
    """
    total = len(source)
    # Keep the cost of testing a long take bounded. Include short contacts,
    # direction changes and the extremes of airborne and inverted movement.
    changes = np.flatnonzero(np.any(np.diff(contacts >= 0.999, axis=0), axis=1))
    changes = changes[np.linspace(0, len(changes) - 1, min(40, len(changes)), dtype=int)]
    frames = np.unique(
        np.r_[
            np.linspace(0, total - 1, min(total, 120), dtype=int),
            changes,
            changes + 1,
            np.argmax(source[:, 0, 2]),
            np.argmin(source[:, 1, 2] - source[:, 0, 2]),
        ]
    )
    parts = ("torso", "head", *LIMBS)
    c, r = (
        np.stack([[poses[i + 1]["parts"][key][j] for key in parts] for i in frames])
        for j in range(2)
    )
    # Trace sightlines from the acting ends back to the camera against all
    # other oriented boxes. For selection only, keep parallel sightlines.
    tip = c[:, 2:] - r[:, 2:, :, 2] * 0.86
    origin = np.concatenate([tip, c[:, 1:2]], axis=1)
    start = np.einsum("nqbi,nbij->nqbj", origin[:, :, None] - c[:, None], r)
    mask = np.array([2, 3, 4, 5, 1])[:, None] != np.arange(6)
    weight = np.column_stack(
        [1.0 + contacts[frames, PARTS.index(k)] for k in LIMBS] + [np.ones(len(frames)) * 1.4]
    )
    weight[:, :2] *= 1.35
    weight[:, :4] += np.clip(norm(np.diff(tip, axis=0, prepend=tip[:1])), 0.0, 1.0)
    axis = r[:, 0, :, 2]
    forward = r[:, 0, :, 1]
    motion = np.diff(source[frames, 0, :2], axis=0)
    travel = max(1.0, float(np.sum(norm(motion))))
    joints = source[frames][:, [5, 8, 11, 14]]
    pairs = np.concatenate([tip[:, ::2] - tip[:, 1::2], joints[:, ::2] - joints[:, 1::2]], axis=1)
    magnitude = norm(pairs)
    pairs = unit(pairs)
    active = magnitude > 0.24
    # Project the acting ends relative to the hips. In a kick, a camera
    # down the leg can hide the entire backswing even if the tip is visible.
    local = np.concatenate((joints, tip), axis=1) - source[frames, 0:1]
    step = max(1, min(len(frames) - 1, round(len(frames) / 13)))
    gesture = local[step:] - local[:-step]
    across = norm(gesture)
    energy = np.sum(across**2)
    distance = min(1.0, norm(motion.sum(0)) / 2.8)
    for degrees in range(-180, 180, 10):
        yaw = np.radians(degrees)
        eye = unit(np.array([np.sin(yaw), np.cos(yaw), 0.14]))
        right = unit(np.cross([0.0, 0.0, 1.0], eye))
        direction = (eye @ r)[:, None]
        safe = np.where(np.abs(direction) < 1.0e-7, 1.0e-7, direction)
        x = (-HALVES - start) / safe
        y = (HALVES - start) / safe
        far, near = np.min(np.maximum(x, y), axis=-1), np.max(np.minimum(x, y), axis=-1)
        occluded = np.any((far > np.maximum(near, 0.025)) & mask, axis=-1)
        loss = np.sum(weight * occluded) / np.sum(weight)
        readable = np.sqrt(np.maximum(0.0, 1.0 - (pairs @ eye) ** 2))
        split = np.sum(np.clip(0.79 - readable, 0.0, 1.0) * active) / max(1, int(np.sum(active)))
        travel_visible = abs(motion @ right[:2]).sum() / travel
        sideways = np.maximum(0.0, abs(axis @ eye) - 0.80)
        # Preserve face visibility where possible. Avoid aiming directly
        # down the spine in a roll, even for a short part of the recording.
        face = np.clip(forward @ eye, -0.5, 0.72).mean()
        penalty = 0.62 * loss + 0.48 * split - 0.15 * travel_visible - 0.14 * face
        penalty += 0.6 * sideways.mean() + 0.37 * sideways.max()
        penalty += 0.48 * distance * max(0.0, 0.74 - travel_visible)
        hidden = float(np.sum((gesture @ eye) ** 2) / max(4.0, energy))
        penalty += 0.19 * hidden
        penalty += 0.03 * (1 - np.cos(yaw))
        yield dict(
            yaw=float(degrees),
            cost=float(penalty),
            occlusion=float(loss),
            lateral=float(travel_visible),
            crowding=float(split),
            facing=float(face),
            foreshortening=hidden,
        )


def choose(poses, source, contacts):
    return min(
        candidates(poses, source, contacts), key=lambda d: (d["cost"], abs(d["yaw"]), -d["yaw"])
    )
