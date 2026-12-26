"""Procedural projections of the six analytical review boxes for landmark training.

No game, rig or media files are read. The random views include overlapping limbs,
high hands, running, low stances, bends and variations in framing and contrast.
"""

from itertools import product

import cv2
import numpy as np

EDGE = 96
NAMES = (
    "hip",
    "neck",
    "head",
    "right_shoulder",
    "right_wrist",
    "left_shoulder",
    "left_wrist",
    "right_hip",
    "right_ankle",
    "left_hip",
    "left_ankle",
)
K = len(NAMES)
XYZ = np.asarray(list(product([-1.0, 1.0], repeat=3)))
HALF = np.array([[1, 0.5, 1], [0.62, 0.60, 0.56]] + [[0.5, 0.5, 1]] * 4)
FACES = np.array(
    [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
)
# BGR. Axis pairs for the six faces of a block.
PALETTE = np.array(
    [[2, 183, 246], [87, 183, 2], [189, 116, 0], [26, 35, 226], [2, 136, 246], [255, 162, 0]]
)
Z = np.array([0.0, 0.0, 1.0])


def spin(axis, degrees):
    angle = np.deg2rad(degrees)
    m = np.tile(np.eye(3), (len(angle), 1, 1))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m[:, i, i] = m[:, j, j] = np.cos(angle)
    m[:, j, i] = np.sin(angle)
    m[:, i, j] = -m[:, j, i]
    return m


def poses(rng, n, varied=False):
    def normal(sigma):
        return rng.normal(0, sigma, n)

    phase = rng.uniform(-1, 1, n)
    action = rng.integers(0, 5, n)
    run = action == 0
    rest = action == 1
    twist = normal(15) + np.where(run, phase * 19, 0.0)
    lean = normal(12) + np.where(run, 19, np.where(action == 2, 23, 3))
    tilt = normal(10)
    if varied:
        # Change the line of action, including frames near the apex of a flip.
        inverted = rng.random(n) < 0.085
        lean += np.where(inverted, rng.uniform(55, 305, n), normal(7))
        tilt += normal(5)
    chest = spin(0, -lean) @ spin(1, -tilt) @ spin(2, twist)
    head = (
        spin(2, twist * 0.55 + normal(17))
        @ spin(0, -lean * 0.5 + normal(10))
        @ spin(1, -tilt * 0.6 + normal(8))
    )
    sport = varied == "uniform"
    if sport:
        run = rng.random(n) < 0.44
        rest = rng.random(n) < 0.22
        lean = normal(13) + np.where(run, 16, 6)
        tilt = normal(10)
        twist = normal(16) + np.where(run, phase * 16, 0)
        chest = spin(0, -lean) @ spin(1, -tilt) @ spin(2, twist)
        head = spin(2, twist * 0.6 + normal(16)) @ spin(0, normal(24) + 6) @ spin(1, normal(11))
        inverted = np.zeros(n, bool)
        same = rng.random(n) < 0.33
        common = rng.uniform(-105, 165, n)
    axes = [chest, head]
    positions = [np.zeros((n, 3)), chest[:, :, 2] + 0.5 * head[:, :, 2]]
    for side in (1, -1):
        swing = np.where(
            run, -side * phase * 74 + 18, np.where(rest, normal(12), rng.uniform(-95, 187, n))
        )
        out = np.where(run | rest, 12 + normal(12), rng.uniform(-23, 85, n))
        if sport:
            swing = np.where(same, common + normal(12), swing)
            out = np.where(same, 8 + normal(12), out)
        roll = normal(18 if not sport else 8)
        arm = chest @ spin(0, swing) @ spin(1, -out * side) @ spin(2, roll * side)
        socket = chest @ [side, 0, 0.55]
        # Slide a single rigid block to suggest an elbow.
        centre = socket + arm @ [0.5 * side, 0, -0.55]
        centre += (chest @ [0.36 * side, 0, 0.22] - arm @ [0.36 * side, 0, 0.22]) * rng.uniform(
            0.0, 0.85, (n, 1)
        )
        if sport:
            # Shift from a chest-local palm pivot towards a square upper end.
            loose = chest @ [1.5 * side, 0, 1.0] - arm[:, :, 2]
            centre = 0.45 * centre + 0.55 * loose
        centre += rng.normal(0, 0.095, (n, 3))
        axes.append(arm)
        positions.append(centre)
    for side in (1, -1):
        swing = np.where(run, side * phase * 59 - 14, np.where(rest, normal(6), normal(34)))
        outward = np.where(rest, normal(3), normal(12) + 9)
        if varied:
            swing += np.where(inverted, -lean, 0)
        leg = spin(2, normal(12)) @ spin(0, swing) @ spin(1, -side * outward)
        knee = spin(0, swing + np.where(run, 46, np.where(rest, 3, rng.uniform(2, 56, n)))) @ spin(
            1, -side * outward
        )
        hip = -chest[:, :, 2] + np.array([0.52 * side, 0, 0])
        centre = hip - leg[:, :, 2] * 0.56 - knee[:, :, 2] * 0.44
        centre += rng.normal(0, 0.065, (n, 3))
        axes.append(leg)
        positions.append(centre)
    return np.stack(positions, axis=1), np.stack(axes, axis=1)


def project(rng, n, varied=False):
    if varied == "stride":
        from running import action

        p, m = action(rng, n)
    else:
        p, m = poses(rng, n, varied)
    # The camera quadrant is an optional input, not the exact lens.
    quadrant = rng.choice([0, 90, 180, -90], n, p=[0.42, 0.2, 0.19, 0.19])
    yaw = np.deg2rad(quadrant + rng.uniform(-47, 47, n))
    pitch = np.deg2rad(rng.uniform(-19, 42, n))
    if varied:
        pitch = np.deg2rad(rng.uniform(-29, 56, n))
        if varied == "uniform":
            yaw = np.deg2rad(quadrant + rng.uniform(-60, 60, n))
            pitch = np.deg2rad(rng.uniform(-15, 49, n))
    if varied == "stride":
        quadrant = rng.choice([0, 90, 180, -90], n, p=[0.10, 0.42, 0.06, 0.42])
        yaw = np.deg2rad(
            quadrant + np.where(rng.random(n) < 0.25, rng.normal(0, 7, n), rng.uniform(-48, 48, n))
        )
        pitch = np.deg2rad(rng.uniform(-14, 28, n))
    distance = rng.uniform(7.5, 26, n)
    back = np.stack([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)], 1)
    right = np.stack([-np.cos(yaw), np.sin(yaw), np.zeros(n)], 1)
    up = np.cross(back, right)
    axes = np.stack([right, up, back], 2)
    if varied:
        axes = axes @ spin(2, rng.normal(0, 3.6 if varied == "stride" else 6, n))
    landmarks = np.stack(
        [
            -m[:, 0, :, 2],
            m[:, 0, :, 2],
            p[:, 1],
            *(p[:, j] + k * m[:, j, :, 2] for j in range(2, 6) for k in (1, -1)),
        ],
        axis=1,
    )
    corners = p[:, :, None, :] + (XYZ[None, None, :, :] * HALF[None, :, None, :]) @ m.transpose(
        0, 1, 3, 2
    )
    camera = np.concatenate([corners.reshape(n, -1, 3), landmarks], 1) @ axes
    proj = camera[:, :, :2] * [1, -1] / (distance[:, None, None] - camera[:, :, 2:])
    lo = proj[:, :48].min(axis=1)
    hi = proj[:, :48].max(axis=1)
    size = rng.uniform(0.48, 1.02, n)
    if varied:
        # The actor can step outside the image. The loss ignores missing targets.
        size = rng.uniform(0.47, 1.24, n)
    centre = (lo + hi) * 0.5
    jitter = rng.uniform(-1, 1, (n, 2)) * np.maximum(0.03, 0.46 - 0.48 * size[:, None])
    if varied:
        jitter += rng.normal(0, 0.066, (n, 2))
        if varied in ("uniform", "stride"):
            size = rng.uniform(0.48, 1.06, n)
            jitter = rng.uniform(-1, 1, (n, 2)) * np.maximum(0.045, 0.48 - 0.46 * size[:, None])
    scale = size / np.max(hi - lo, axis=1)
    proj = (proj - centre[:, None, :]) * scale[:, None, None] + 0.5 + jitter[:, None, :]
    q = proj[:, :48].reshape(n, 6, 8, 2)
    ds = (camera[:, 48:, 2] - camera[:, 48:49, 2]) * 0.5
    target = np.concatenate([proj[:, 48:], ds[..., None]], axis=2)
    clues = np.stack([np.sin(np.deg2rad(quadrant)), np.cos(np.deg2rad(quadrant))], axis=1)
    clues[rng.random(n) < 0.35] = 0.0
    # Back-facing surfaces are culled using their distance from the camera.
    eye = (back * distance[:, None])[:, None, :]
    signs = ((eye - p)[..., None, :] @ m).squeeze(-2)
    pairs = np.stack([-signs, signs], axis=3).reshape(n, 6, 6)
    visible = pairs > np.repeat(HALF, 2, axis=1)
    corners = camera[:, :48].reshape(n, 6, 8, 3)
    depth = corners[:, :, FACES, 2].mean(axis=3)
    order = np.argsort(np.where(visible, depth, np.inf).reshape(n, -1), axis=1)
    return q, target, back, clues, order, visible.sum(axis=(1, 2))


def draw(rng, n, varied=False):
    pts, landmarks, view, clues, order, count = project(rng, n, varied)
    xy = np.rint(pts * EDGE * 4).astype(np.int32)
    bg = rng.integers(10, 246, (n, 1, 1, 3), dtype=np.uint8)
    images = np.broadcast_to(bg, (n, EDGE, EDGE, 3)).copy()
    shades = rng.integers(30, 244, (n, 6, 1, 3))
    shades[:, 1] = rng.integers(80, 246, (n, 1, 3))
    shades[:, 3] = shades[:, 2]
    shades[:, 5] = shades[:, 4]
    mask = rng.random(n) < (0.9 if varied == "stride" else 0.64)
    colours = np.tile(shades, (1, 1, 6, 1))
    colours[mask, 2:] = PALETTE
    colours[mask, 0] = PALETTE
    if varied:
        uniform = rng.random(n) < (0.30 if varied == "stride" else 0.66)
        base = rng.integers(13, 216, (n, 1, 1, 3))
        dark = rng.random(n) < 0.5
        base[dark] = rng.integers(9, 62, (dark.sum(), 1, 1, 3))
        colours[uniform] = base[uniform]
        colours[uniform, 1] = shades[uniform, 1]
        trousers = uniform & (rng.random(n) < 0.45)
        colours[trousers, 4:] = shades[trousers, 4:]
        caps = uniform & (rng.random(n) < 0.83)
        shoes = rng.integers(118, 255, (n, 1, 3)).repeat(2, axis=1)
        shoes[:] = shoes.mean(axis=2, keepdims=True)
        # Vertex pairs 0/1, 2/3, 4/5, 6/7 are lower and upper on each edge.
        length = rng.uniform(0.12, 0.29, (n, 6, 1, 1))
        ends = xy.copy()
        ends[:, :, 1::2] = np.rint(xy[:, :, ::2] * (1 - length) + xy[:, :, 1::2] * length)
        hands = np.repeat(shades[:, 1], 2, axis=1)
        tint = np.concatenate([hands, shoes], axis=1)
        tints = np.clip(tint[:, :, None, :] * rng.uniform(0.63, 1.06, (n, 4, 6, 1)), 0, 255).astype(
            "i"
        )
        # Rough hair and side tufts share the head's colour family. These
        # are only 2D distractors on a synthetic image.
        hair = rng.integers(9, 253, (n, 3)).tolist()
        adorn = rng.random(n) < (0.32 if varied == "stride" else 0.58)
        contour = rng.uniform(0.72, 1.35, (n, 8, 1))
        top = xy[:, 1, 1::2].mean(axis=1, keepdims=True)
        tuft = np.rint(top + contour * (xy[:, 1] - top) * [1.23, 0.67]).astype("i")
    if varied == "uniform":
        # Face, hands and shoes vary independently of the shirt and ground.
        # Two similar dark sleeves can overlap both the torso and the shorts.
        uniform = rng.random(n) < 0.93
        skin = np.clip(
            np.array([162, 192, 224]) + rng.normal(0, 31, (n, 1)) + rng.normal(0, 9, (n, 3)),
            28,
            255,
        )
        grey = rng.integers(7, 68, (n, 1, 1, 1))
        jersey = np.clip(grey + rng.normal(0, 8, (n, 1, 1, 3)), 5, 255)
        bright = rng.random(n) < 0.26
        jersey[bright] = rng.integers(25, 211, (bright.sum(), 1, 1, 3))
        colours[uniform] = jersey[uniform]
        pants = uniform & (rng.random(n) < 0.35)
        colours[pants, 4:] = rng.integers(10, 82, (pants.sum(), 1, 1, 3))
        colours[uniform, 1] = skin[uniform, None, :]
        tint[:, :2] = skin[:, None, :]
        caps = uniform & (rng.random(n) < 0.94)
        length = rng.uniform(0.05, 0.19, (n, 6, 1, 1))
        length[:, 4:] = rng.uniform(0.11, 0.32, (n, 2, 1, 1))
        ends[:, :, 1::2] = np.rint(xy[:, :, ::2] * (1 - length) + xy[:, :, 1::2] * length)
        tints = np.clip(tint[:, :, None, :] * rng.uniform(0.58, 1.1, (n, 4, 6, 1)), 0, 255).astype(
            "i"
        )
        shade = rng.choice([23, 80, 173, 234], (n, 1))
        hair = np.clip(shade + rng.normal(0, 18, (n, 3)), 4, 253).astype(int).tolist()
        adorn = rng.random(n) < 0.92
    colours = np.clip(
        colours * rng.uniform(0.48, 1.09, (n, 6, 6, 1)) + rng.normal(0, 11, (n, 1, 1, 3)), 0, 255
    ).astype("int32")
    scribbles = rng.integers(0, EDGE, (n, 16, 2)).tolist()
    line_colours = (
        np.clip(bg.astype(float) + rng.normal(0, 43, (n, 8, 1, 3)), 0, 255)
        .astype(int)
        .reshape(n, 8, 3)
        .tolist()
    )
    positive = rng.random(n) > 0.055
    for i, image in enumerate(images):
        for j in range(rng.integers(0, 9)):
            a, b = scribbles[i][j * 2 : j * 2 + 2]
            cv2.line(image, a, b, line_colours[i][j], int(rng.choice([1, 2, 5, 8])))
        if varied and rng.random() < 0.45:
            a, b = scribbles[i][:2]
            cv2.line(image, a, b, line_colours[i][1], int(rng.integers(14, 57)))
            cv2.line(image, a, b, line_colours[i][3], 1)
        if not positive[i]:
            for j in range(rng.integers(0, 6)):
                a, b = scribbles[i][j * 2 : j * 2 + 2]
                cv2.rectangle(image, a, b, line_colours[i][j], -1)
            continue
        edge = rng.random() > (0.82 if varied == "uniform" else 0.46)
        for ident in order[i, : count[i]]:
            part, face = divmod(ident, 6)
            q = xy[i, part, FACES[face]]
            color = colours[i, part, face].tolist()
            cv2.fillConvexPoly(image, q, color, cv2.LINE_AA, 2)
            if varied and caps[i] and part >= 2 and face != 5:
                cv2.fillConvexPoly(
                    image,
                    ends[i, part, FACES[face]],
                    tints[i, part - 2, face].tolist(),
                    cv2.LINE_AA,
                    2,
                )
            if varied and part == 1 and adorn[i]:
                cv2.fillConvexPoly(image, cv2.convexHull(tuft[i]), hair[i], cv2.LINE_AA, 2)
            if edge:
                cv2.polylines(image, [q], True, [int(c * 0.63) for c in color], 1, cv2.LINE_AA, 2)
        if rng.random() < 0.35:
            cv2.GaussianBlur(image, (3, 3), 0.8, dst=image)
    if varied:
        # Scatter contrast and texture even on very dark clothes.
        noise = rng.normal(0, 3.8, (n, EDGE, EDGE, 1)).astype("i")
        images = np.clip(images + noise, 0, 255).astype("uint8")
    return images, landmarks.astype("f"), view.astype("f"), clues.astype("f"), positive.astype("f")
