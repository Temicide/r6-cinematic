"""M12 features in the reference camera. Positive Y is up. One unit is one projected torso."""

import numpy as np


WIDTH = 23
WINDOW = 17


def parts(tip, pivot, peer, ref, seen, side, leg, support, hold, lock, up):
    """Input dimensions are batch by time by channel. Keep the reference mask explicit."""
    residual = np.where(seen[..., None], ref - tip[..., :2], 0.0)
    speed = np.diff(tip, axis=-2, prepend=tip[..., :1, :])
    acc = np.diff(speed, axis=-2, prepend=speed[..., :1, :])
    types = np.stack(np.broadcast_arrays(seen, side, leg, support, hold, lock), axis=-1)
    x = np.concatenate(
        (tip, pivot, peer[..., :2], residual, speed, acc, types, up[..., 0:1]), axis=-1
    )
    if x.shape[-1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("Invalid repair measurements")
    return x.clip(-4, 4).astype(np.float32)


def project(point, lens, fov):
    v = (point - lens[..., None, :3, 3]) @ lens[..., :3, :3]
    scale = np.maximum(0.01, -2 * v[..., 2:] * np.tan(0.5 * np.radians(fov))[..., None, None])
    return v[..., :2] / scale, v[..., 2:]


def camera_features(torso, limb, peer, lens, fov):
    """Extract tip and shoulder/knee signals in the played camera."""
    mid = torso[..., :3, 3]
    axis = torso[..., :3, 2]
    block = limb[..., :3, 3]
    end = limb[..., :3, 2]
    points = np.stack(
        [mid - axis, mid + axis, block - end, block + end, peer[..., :3, 3] - peer[..., :3, 2]],
        axis=-2,
    )
    xy, depth = project(points, lens, fov)
    centre = (xy[..., 0, :] + xy[..., 1, :]) * 0.5
    height = np.maximum(np.linalg.norm(xy[..., 1, :] - xy[..., 0, :], axis=-1), 0.055)
    local = np.concatenate(
        (
            (xy - centre[..., None, :]) / height[..., None, None],
            0.5 * (depth - 0.5 * (depth[..., :1, :] + depth[..., 1:2, :])),
        ),
        axis=-1,
    )
    return local[..., 2, :], local[..., 3, :], local[..., 4, :], local[..., 1, :], centre, height


def input_windows(b):
    """Keep windows inside a single cut even when several shots share a study."""
    r = b.refs
    cursor = np.arange(r.n)
    before = np.maximum.accumulate(np.where(r.cut, cursor, 0))
    after = np.minimum.accumulate(np.where(np.r_[r.cut[1:], True], cursor, r.n - 1)[::-1])[::-1]
    frames = (cursor[:, None] + np.arange(WINDOW) - WINDOW // 2).clip(
        before[:, None], after[:, None]
    )
    packs = []
    for j in range(4):
        tip, pivot, peer, up, c, h = camera_features(
            b.p[:, 0], b.p[:, j + 2], b.p[:, (j ^ 1) + 2], b.lens, b.fov
        )
        target = (r.target[:, j] - c) / h[:, None]
        hold = r.hold | np.r_[r.hold[1:], False]
        packs.append(
            parts(
                tip[frames],
                pivot[frames],
                peer[frames],
                target[frames],
                r.seen[frames, j],
                1 - 2 * (j % 2),
                j // 2,
                r.support[frames, j],
                hold[frames],
                r.lock[frames, j],
                up[frames],
            )
        )
    return np.concatenate(packs, axis=0)
