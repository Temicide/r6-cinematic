"""Synchronized shot, reference and alternate-view plates for a visual motion pass."""

from pathlib import Path
import os
import shutil
import subprocess
import re
import hashlib
import json

import cv2
import numpy as np

from played_arc import HALVES
from reference_block import write

HERE = Path(__file__).resolve().parent
DARK = (28, 24, 21)
PALE = (243, 240, 231)
TEAL = (204, 201, 95)
ORANGE = (94, 162, 247)


def spans(n, cuts, specs, frames, fps):
    """Preserve every consecutive drawing in each requested inspection range."""
    starts = sorted(set(cuts) | {1, n + 1})
    result = set()
    if specs:
        for spec in specs:
            match = re.fullmatch(r"([1-9][0-9]{0,6})-([1-9][0-9]{0,6})", spec)
            if match is None:
                raise ValueError("Write an inclusive frame range like 16-25")
            a, b = map(int, match.groups())
            if not 1 <= a <= b <= n:
                raise ValueError("Range outside this take")
            if any(a < c <= b for c in starts):
                raise ValueError("Review each side of a cut separately")
            result.add((a, b))
    else:
        pad = max(2, round(0.14 * fps))
        for f in sorted(set(frames)) or [1]:
            if not 1 <= f <= n:
                raise ValueError("Choose frames on the playback clock")
            lo = max(s for s in starts if s <= f)
            hi = min(s for s in starts if s > f) - 1
            result.add((max(lo, f - pad), min(hi, f + pad)))
    # Merge overlapping ranges in the same shot. Touching ranges across
    # a cut never share interpolation or presentation time.
    windows = []
    for a, b in sorted(result):
        if windows and a <= windows[-1][1]:
            windows[-1][1] = max(b, windows[-1][1])
        else:
            windows.append([a, b])
    return windows


def camera(b, other, focus):
    """Fit both takes into a common, stationary side view, anchored in stage space."""
    d = b.all_lens[focus[0], :3, 0].copy()
    d[2] = 0
    if np.linalg.norm(d) < 0.02:
        d = np.array([1.0, 0.0, 0.0])
    d /= np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, d)
    d = (d + 0.14 * z) / np.sqrt(1 + 0.14**2)
    rotation = np.column_stack([x, np.cross(d, x), d])
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for t in [b] if b is other else [b, other]:
        for start in range(0, len(focus), 128):
            world = t.world[focus[start : start + 128]]
            positions = world[:, :, :3, 3] @ rotation
            extents = np.einsum(
                "ji,mjik->mjk", HALVES, np.abs(world[:, :, :3, :3].swapaxes(-1, -2) @ rotation)
            )
            lo = np.minimum(lo, (positions - extents).min((0, 1)))
            hi = np.maximum(hi, (positions + extents).max((0, 1)))
    aspect = b.refs.aspect
    extent = hi - lo
    width = 1.15 * max(extent[0], extent[1] * aspect) / min(1.0, aspect)
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = rotation @ ((lo + hi) * 0.5) + d * (extent[2] + 15.0)
    return m.tolist(), float(width)


def render(project, take, focus, view, width):
    """Only open a fresh output of this run's own Blender probe."""
    path = take.folder
    if not take.blend.is_file() or take.blend.parent != path or take.blend.is_symlink():
        raise ValueError("Render the fresh Blender probe")
    request = dict(
        frames=take.count,
        role=project.role,
        classic=project.classic,
        side_camera=view,
        side_width=width,
        focus=focus,
    )
    write(path / "watch.json", request)
    cmd = [
        project.cmd[0],
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        str(take.blend),
        "--python-exit-code",
        "1",
        "--python",
        str(HERE / "watch_blender.py"),
        "--",
        str(path),
    ]
    logfile = path / "plates.log"
    with logfile.open("wb") as log:
        done = subprocess.run(
            cmd, stdout=log, stderr=log, timeout=180 + take.count + 2 * len(focus), cwd=HERE
        )
    if done.returncode:
        raise ValueError(
            "Blender could not verify the rendered pass. "
            + logfile.read_text(errors="replace")[-900:]
        )
    return path / "plates"


def label(tile, s, colour=PALE):
    top = np.full((32, tile.shape[1], 3), DARK, np.uint8)
    size = min(0.50, (tile.shape[1] - 18) / max(1, cv2.getTextSize(s, 0, 1.0, 1)[0][0]))
    cv2.putText(top, s, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)
    return np.vstack([top, tile])


def read_frame(file, w, h, reference=False):
    canvas = np.full((h, w, 3), DARK, np.uint8)
    if reference and not file.is_file():
        cv2.putText(canvas, "No source frame", (14, h // 2), 0, 0.5, ORANGE, 1, cv2.LINE_AA)
        return canvas
    image = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Missing or unreadable picture {file.name}")
    y, x = image.shape[:2]
    scale = min(h / y, w / x)
    dw, dh = max(1, round(x * scale)), max(1, round(y * scale))
    cx, cy = (w - dw) // 2, (h - dh) // 2
    canvas[cy : cy + dh, cx : cx + dw] = cv2.resize(
        image, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )
    return canvas


def encode(path, rate, rows):
    binary = shutil.which(os.environ.get("FFMPEG") or "ffmpeg")
    if not binary:
        raise ValueError("Install FFmpeg to render the synchronized movies")
    proc = None
    try:
        count = 0
        for frame in rows:
            if proc is None:
                h, w = frame.shape[:2]
                if h % 2 or w % 2:
                    raise ValueError("Use even dimensions for a review movie")
                cmd = [
                    binary,
                    "-nostdin",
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
                    str(rate),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-crf",
                    "17",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(path),
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            proc.stdin.write(frame.tobytes())
            count += 1
        if proc is None:
            raise ValueError("Missing review frames")
        proc.stdin.close()
        if proc.wait(timeout=90):
            raise RuntimeError("FFmpeg could not write the review")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    cap = cv2.VideoCapture(str(path))
    try:
        if (
            not cap.isOpened()
            or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count
            or abs(cap.get(cv2.CAP_PROP_FPS) - rate) > 0.01
        ):
            raise ValueError("Encoded clock differs from the measured take")
    finally:
        cap.release()
    return count


def still(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError("Could not write a review strip")


def signature(folder):
    """Bind editorial choices to the actual pictures and their timing table."""
    files = {}
    for file in sorted(folder.iterdir()):
        if file.is_symlink() or not file.is_file():
            raise ValueError("Use regular files in a watch packet")
        with file.open("rb") as stream:
            digest = hashlib.sha256()
            for part in iter(lambda: stream.read(1 << 20), b""):
                digest.update(part)
            files[file.name] = digest.hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf8")).hexdigest()


def skeleton_view(track, f, w, h, side=None):
    """Show the exact evidence on the delivery clock, including gaps and uncertainty."""
    from direct_review import draw, note

    tile = np.full((h, w, 3), DARK, np.uint8)
    mode = track.details["guide"]
    raw = track.arrays
    title = "BVH capture" if mode == "bvh" else mode.upper() + " estimate"
    if not raw["valid"][f, 0]:
        note(tile, "No reliable guide")
    elif side is not None:
        axis, width = side
        m = np.asarray(axis)
        xyz = (raw["guide_world"][f] - m[:3, 3]) @ m[:3, :3]
        draw(tile, xyz[:, :2], np.array([1, -1]) * max(w, h) / width, [w / 2, h / 2], xyz[:, 2])
    else:
        draw(
            tile, raw["guide_projected"][f], [h, -h], [w / 2, h / 2], raw["guide_relative"][f, :, 2]
        )
    return label(tile, f"{title}    {'side    ' if side else ''}F{f + 1}")


def watch(project, out, original, candidate, windows, source, track):
    """Render continuous playback and ordered close reads. Do not generate missing video."""
    folder = out / "watch"
    folder.mkdir()
    focus = sorted({tick for a, b in windows for tick in range(4 * (a - 1), 4 * (b - 1) + 1)})
    axis, extent = camera(original, candidate, focus)
    roots = [render(project, original, focus, axis, extent)]
    if candidate is not original:
        roots.append(render(project, candidate, focus, axis, extent))
    mode = track.details["guide"]
    # BVH already has a matched rendering of the recorded joints as its source.
    extra = mode not in ("off", "bvh")
    cols = len(roots) + 1 + int(extra)
    n = original.count
    rate = original.refs.fps
    aspect = original.refs.aspect
    w = 2 * round(min(1740 / cols, 394 * aspect) / 2)
    h = 2 * round(w / (2 * aspect))
    if w < 64 or h < 64:
        raise ValueError("Make a less extreme crop for visual review")
    missing = [
        f for f in range(1, n + 1) if not (project.folder / "ref" / f"{f:04d}.jpg").is_file()
    ]
    info = dict(
        source=source,
        evidence=mode,
        guide_frames=track.details["guide_frames"],
        draft_and_revision=len(roots) > 1,
        source_kind="recorded skeleton" if mode == "bvh" else "reference pictures",
        fps=rate,
        frames=n,
        windows=[],
        missing=missing,
        side_camera=axis,
        side_width=extent,
        colour=dict(right="warm red arm and orange leg", left="teal arm and green leg"),
        timing="One source exposure per frame. Quarter speed holds the last available source exposure within that frame. No invented intermediate source pictures.",
        views="R6 shots are Workbench renders of the reloaded Blender scene. Side is a second fixed orthographic camera.",
    )

    def pictures(tick, slow=False):
        f, sub = divmod(tick, 4)
        when = f + 1
        code = f"F{when}" + (f".{25 * sub:02d}" if sub else "")
        src = project.folder / "ref" / f"{when:04d}.jpg"
        if src.is_symlink() or not src.resolve().is_relative_to(project.folder):
            raise ValueError("Use source frames inside the study")
        raw = read_frame(src, w, h, True)
        title = "Recorded BVH" if mode == "bvh" else "Source"
        source = label(raw, f"{title}   F{when}    {f / rate:.3f} s" + ("    held" if sub else ""))
        columns = [source]
        if extra:
            columns.append(skeleton_view(track, f, w, h))
        for j, root in enumerate(roots):
            shot = read_frame(root / f"shot-{tick:06d}.png", w, h)
            title = "Draft" if j == 0 else "Revision"
            columns.append(label(shot, f"{title}    {code}", PALE if j == 0 else TEAL))
        stage = np.hstack(columns)
        if not slow:
            return stage
        guide = np.full_like(source, DARK)
        for k, msg in enumerate(
            [
                "Quarter speed",
                "Fixed side camera",
                "Red arm    actor right",
                "Teal arm    actor left",
                "Source held between frames",
            ]
        ):
            size = min(0.53, (w - 18) / max(1, cv2.getTextSize(msg, 0, 1, 1)[0][0]))
            cv2.putText(
                guide,
                msg,
                (10, round((h + 32) * (k + 1) / 6)),
                0,
                size,
                [PALE, PALE, ORANGE, TEAL, PALE][k],
                1,
                cv2.LINE_AA,
            )
        row = [guide] if mode != "bvh" else []
        if mode != "off":
            row.append(skeleton_view(track, f, w, h, (axis, extent)))
        for j, root in enumerate(roots):
            side = read_frame(root / f"side-{tick:06d}.png", w, h)
            row.append(
                label(
                    side,
                    ("Draft" if j == 0 else "Revision") + "    side    " + code,
                    PALE if j == 0 else TEAL,
                )
            )
        return np.vstack([stage, np.hstack(row)])

    def sheets(ticks, prefix, side=False):
        # Images read across time, with one row for each comparison.
        # Thin overview pages preserve context. A beat always gets every frame.
        per = 6
        files = []
        for i in range(0, len(ticks), per):
            group = ticks[i : i + per]
            cells = []
            for tick in group:
                image = pictures(tick, side)
                columns = list(np.hsplit(image[: h + 32], cols))
                if side:
                    columns += list(np.hsplit(image[h + 32 :], cols))[0 if mode == "bvh" else 1 :]
                image = np.vstack(columns)
                size = min(330, w)
                cells.append(
                    cv2.resize(
                        image,
                        (size, round(size * image.shape[0] / w)),
                        interpolation=cv2.INTER_AREA,
                    )
                )
            name = f"{prefix}-{1 + i // per:03d}.jpg"
            still(folder / name, np.hstack(cells))
            files.append(dict(file=name, frames=[v // 4 + 1 for v in group]))
        return files

    info["replay"] = dict(
        file="replay.mp4",
        count=encode(folder / "replay.mp4", rate, (pictures(f * 4) for f in range(n))),
    )
    # Include both sides of each cut, even when a shot is shorter than one stride.
    picks = set(range(0, n, max(1, round(rate / 5)))) | {0, n - 1}
    for c in original.refs.cuts:
        picks.update([c - 1, max(0, c - 2)])
    info["overview"] = sheets([int(t) * 4 for t in sorted(picks)], "overview")
    for i, (a, b) in enumerate(windows, 1):
        prefix = f"beat-{i:02d}"
        ticks = range(4 * (a - 1), 4 * (b - 1) + 1)
        name = prefix + ".mp4"
        count = encode(folder / name, rate, (pictures(tick, True) for tick in ticks))
        info["windows"].append(
            dict(first=a, last=b, file=name, count=count, plates=sheets(ticks[::4], prefix, True))
        )
    write(folder / "timing.json", info)
    return signature(folder)
