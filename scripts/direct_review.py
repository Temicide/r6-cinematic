"""Matched playback plates from scene matrices, with an optional articulated side view."""

import os
import shutil
import subprocess

import cv2
import numpy as np
from motion_evidence import LINES
from review_arc import picture, blocks
from played_arc import HALVES, SIGNS

BG = (29, 24, 21)
WHITE = (240, 240, 236)
RIGHT = (87, 116, 239)
LEFT = (199, 204, 67)


def note(img, s, xy=(14, 22), color=WHITE, size=0.5):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def draw(img, points, scale, origin, depth=None):
    ok = np.isfinite(points).all(1)
    coords = (
        np.clip(np.where(ok[:, None], points, 0) * scale + origin, -30000, 30000)
        .round()
        .astype(np.int32)
    )
    right = {3, 4, 5, 9, 10, 11, 15, 17, 19}
    left = {6, 7, 8, 12, 13, 14, 16, 18, 20}

    def color(j):
        return RIGHT if j in right else LEFT if j in left else WHITE

    order = (
        LINES
        if depth is None
        else sorted(LINES, key=lambda p: float(np.nan_to_num(depth[list(p)]).sum()))
    )
    for a, e in order:
        if not (ok[a] and ok[e]):
            continue
        col = color(e) if a not in right | left or color(a) == color(e) else WHITE
        cv2.line(img, coords[a], coords[e], BG, 6, cv2.LINE_AA)
        cv2.line(img, coords[a], coords[e], col, 3, cv2.LINE_AA)
    for idx in np.flatnonzero(ok):
        cv2.circle(img, coords[idx], 4, BG, -1, cv2.LINE_AA)
        cv2.circle(img, coords[idx], 3, color(idx), -1, cv2.LINE_AA)


def profile(track, playback):
    """A second, true orthogonal view. Fit both skeletons with one fixed scale."""
    world = track.arrays["guide_world"]
    back = playback.lens[0, :3, 2].copy()
    back[2] = 0.0
    back /= max(1.0e-6, np.linalg.norm(back))
    z = np.array([0.0, 0.0, 1.0])
    basis = np.stack([back, z, np.cross(back, z)], axis=1)
    # Follow only horizontal travel. A jump or height change must stay visible.
    anchor = world[:, 0].copy()
    anchor[:, 2] = 0.0
    points = (world - anchor[:, None]) @ basis
    p = playback.p
    corners = (
        (SIGNS[None] * HALVES[:, None]) @ p[:, :, :3, :3].swapaxes(2, 3)
        + p[:, :, None, :3, 3]
        - anchor[:, None, None]
    ) @ basis
    cloud = np.concatenate([points.reshape(-1, 3), corners.reshape(-1, 3)])
    lo, hi = np.nanmin(cloud, axis=0), np.nanmax(cloud, axis=0)
    floor = track.details["capture"]["ground"] is not None
    if floor:
        lo[1] = min(0.0, lo[1])
    centre = (lo + hi)[:2] * 0.5
    size = np.maximum(hi[:2] - lo[:2], 0.1)

    def paint(img, i):
        h, w = img.shape[:2]
        scale = np.array([1.0, -1.0]) * 0.88 * min(w * 0.5 / size[0], h / size[1])
        base = [w * 0.25, h * 0.5] - centre * scale
        if floor:
            y = round(base[1])
            cv2.line(img, (0, y), (w - 1, y), (87, 74, 65), 1, cv2.LINE_AA)
        cv2.line(img, (w // 2, 0), (w // 2, h - 1), (56, 46, 38), 1, cv2.LINE_AA)
        draw(img, points[i, :, :2], scale, base, points[i, :, 2])
        pixel = corners[i, :, :, :2] * scale + base + [w * 0.5, 0.0]
        blocks(img, pixel.round().astype(np.int32), -corners[i, :, :, 2])

    return paint


def compose(folder, track, a, b, i, h=314, side=None):
    aspect = a.refs.aspect
    w = max(100, round(h * aspect / 2) * 2)
    if w > 1640:
        raise ValueError("Choose a narrower review camera")

    def blank():
        return np.full((h, w, 3), BG, np.uint8)

    frame = i + 1
    source = blank()
    src = folder / "ref" / f"{frame:04d}.jpg"
    img = cv2.imread(str(src)) if src.is_file() and src.resolve().is_relative_to(folder) else None
    if img is not None:
        ih, iw = img.shape[:2]
        scale = min(w / iw, h / ih)
        dw, dh = max(1, round(iw * scale)), max(1, round(ih * scale))
        x, y = (w - dw) // 2, (h - dh) // 2
        source[y : y + dh, x : x + dw] = cv2.resize(
            img, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        )
    else:
        note(source, "No source image")
    t = track.arrays
    guide = track.details["guide"]
    plane = blank()
    if guide == "bvh":
        (side or profile(track, b))(plane, i)
        label = "Side view     /     BVH and R6"
    elif guide == "off":
        draw(plane, t["image"][i], [h, -h], [w * 0.5, h * 0.5])
        label = "Image points"
    else:
        if t["valid"][i, 0]:
            draw(
                plane,
                t["guide_projected"][i],
                [h, -h],
                [w * 0.5, h * 0.5],
                t["guide_relative"][i, :, 2],
            )
            # A small, matched-scale profile separates apparent height from depth.
            right = w >= h
            dim = int(min(h, w) * 0.35)
            tile = np.full((dim, dim, 3), (44, 38, 32), np.uint8)
            v = t["guide_relative"][i]
            draw(tile, v[:, [2, 1]], [dim * 0.94, -dim * 0.94], [dim * 0.5, dim * 0.5], v[:, 0])
            note(tile, "Z / Y", (4, 13), size=0.32)
            x = 0 if right and t["guide_projected"][i, 0, 0] >= 0 else w - dim
            # Put the profile in a free corner only.
            joints = t["guide_projected"][i] * [h, -h] + [w * 0.5, h * 0.5]
            if not np.any(
                (joints[:, 0] >= x - 8)
                & (joints[:, 0] <= x + dim + 8)
                & (joints[:, 1] >= h - dim - 8)
            ):
                plane[-dim:, x : x + dim] = tile
        else:
            note(plane, "Guide unavailable")
        label = guide.upper() + " estimate"

    def plate(x, title):
        canvas = np.full((h + 34, w, 3), BG, np.uint8)
        canvas[34:] = x
        note(canvas, title, size=min(0.53, (w - 16) / max(1, len(title)) / 20))
        return canvas

    original = picture(a, i, w, h, annotate=False)
    if a is b:
        played = picture(a, i, w, h)
        subtitle = "Observed target residual"
    else:
        played = picture(b, i, w, h, annotate=False)
        subtitle = "Candidate"
    panels = np.vstack(
        (
            np.hstack((plate(source, "Reference"), plate(plane, label))),
            np.hstack((plate(original, "Blender playback"), plate(played, subtitle))),
        )
    )
    info = np.full((40, 2 * w, 3), BG, np.uint8)
    mark = "  HOLD" if t["hold"][i] else "  CUT" if t["cut"][i] else ""
    note(info, f"F{frame:04d}  {t['time'][i]:.3f}s{mark}", (14, 26), size=0.49)
    if w > 248:
        note(info, "Actor right", (w + 14, 26), RIGHT)
        note(info, "Actor left", (w + 125, 26), LEFT)
    return np.vstack((info, panels))


def review(folder, out, track, a, b, frames, movie):
    """Stream a constant-rate movie without buffering the entire performance."""
    required = set(frames)
    if not required:
        required = {1, (a.count + 1) // 2, a.count}
    if any(type(f) is not int or not 1 <= f <= a.count for f in required):
        raise ValueError("Choose review frames on the playback clock")
    process = None
    side = profile(track, b) if track.details["guide"] == "bvh" else None
    try:
        for f in range(1, a.count + 1) if movie else sorted(required):
            image = compose(folder, track, a, b, f - 1, side=side)
            if f in required:
                if not cv2.imwrite(
                    str(out / f"f{f:04d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 96]
                ):
                    raise OSError("Cannot write review image")
            if movie:
                if process is None:
                    binary = shutil.which(os.environ.get("FFMPEG") or "ffmpeg")
                    if not binary:
                        raise ValueError("Install FFmpeg or omit --movie")
                    h, w = image.shape[:2]
                    cmd = [
                        binary,
                        "-v",
                        "error",
                        "-n",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "bgr24",
                        "-s",
                        f"{w}x{h}",
                        "-r",
                        str(a.refs.fps),
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "2",
                        "-crf",
                        "16",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(out / "review.mp4"),
                    ]
                    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                process.stdin.write(image.tobytes())
        if process:
            process.stdin.close()
            if process.wait(timeout=90):
                raise ValueError("FFmpeg could not encode the review")
    finally:
        if process and process.poll() is None:
            process.kill()
            process.wait()
    return sorted(required)
