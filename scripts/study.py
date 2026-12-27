"""Prepare local reference media on one delivery clock, without touching its original."""

import json
import math
import shutil
import subprocess
import wave
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def probe(path):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,width,height,avg_frame_rate,duration:stream_side_data=rotation",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    streams = info.get("streams", [])
    video = next((x for x in streams if x["codec_type"] == "video"), None)
    if not video:
        raise ValueError("No video stream in reference")
    duration = video.get("duration") or info.get("format", {}).get("duration")
    return (
        float(duration) if duration else None,
        video,
        any(x["codec_type"] == "audio" for x in streams),
    )


def delivery_rate(opts):
    if opts.fps is not None:
        return opts.fps
    if not (opts.clip and opts.use == "match"):
        return 24
    _, stream, _ = probe(Path(opts.clip).resolve(strict=True))
    try:
        rate = float(Fraction(stream.get("avg_frame_rate", "0/1")))
    except (ValueError, ZeroDivisionError):
        return 24
    # Preserve every tick at conventional rates, including 24000/1001 and 60000/1001.
    nearest = round(rate)
    if 1 <= nearest <= 120 and abs(nearest - rate) <= max(0.1, rate * 0.002):
        return nearest
    print(
        f"Variable or unusual source rate {rate:.3f}. Sampling at 24 fps. Use --fps for a finer clock."
    )
    return 24


def accents(path, folder, frames, fps):
    """RMS with short-time spectral flux for optional local timing. No beats are forced."""
    with wave.open(str(path), "rb") as audio:
        rate = audio.getframerate()
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").reshape(
            -1, audio.getnchannels()
        )
    signal = samples.astype(np.float32) / 32768.0
    # Choose one channel with the most energy. Opposite-phase channels would cancel in a mono mix.
    sound = signal[:, int(np.argmax(np.sum(signal**2, axis=0)))]
    hop = round(rate * 0.005)
    size = round(rate * 0.025)
    win = np.hanning(size)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(sound, (size // 2, size // 2)), size)[
        ::hop
    ]
    previous = np.zeros(size // 2 + 1)
    differences = []
    for k in range(0, len(window), 512):
        values = np.log1p(np.abs(np.fft.rfft(window[k : k + 512] * win, axis=1)))
        dif = np.diff(values, axis=0, prepend=previous[None, :])
        differences.extend(np.sqrt(np.sum(np.maximum(dif, 0) ** 2, axis=1)))
        previous = values[-1]
    flux = np.array(differences)
    peak = max(float(flux.max()), 1e-5)
    dark = max(peak * 0.065, 0.35)
    peaks = []
    for i, v in enumerate(flux):
        if v < dark or v < np.max(flux[max(0, i - 5) : i + 6]):
            continue
        floor = float(np.median(flux[max(0, i - 36) : i + 37]))
        if v < floor * 2.7:
            continue
        if peaks and i - peaks[-1] < 14:
            if v <= flux[peaks[-1]]:
                continue
            peaks.pop()
        peaks.append(i)
    cues = []
    for i in peaks:
        time = i * hop / rate
        if time >= frames / fps - 0.008:
            continue
        f = min(frames, 1 + int(time * fps + 0.5))
        if cues and cues[-1]["frame"] == f:
            continue
        cues.append(
            {"frame": f, "seconds": round(time, 4), "strength": round(float(flux[i] / peak), 4)}
        )
    ticks = np.round(np.arange(frames + 1) * rate / fps).astype(int)
    levels = [
        round(float(np.sqrt(np.mean(sound[a:b] ** 2))), 4) if b > a else 0.0
        for a, b in zip(ticks, ticks[1:])
    ]
    write(
        folder / "out" / "accents.json",
        {"fps": fps, "frames": frames, "level": levels, "candidates": cues},
    )
    print("Possible sound accents. Confirm by ear:", [c["frame"] for c in cues[:24]])


def extract(path, folder, fps, start, end, crop, audio):
    duration, video, has_audio = probe(path)
    end = duration if end is None else end
    if (
        end is None
        or not math.isfinite(end)
        or not 0 <= start < end
        or (duration and end > duration + 0.001)
    ):
        raise ValueError(
            f"Use --start and --end within the clip ({duration} seconds), end exclusive"
        )
    count = math.floor((end - start) * fps + 0.5)
    if count < 1:
        raise ValueError("The selected span is shorter than half a delivery frame")
    filters = []
    if crop:
        x, y, w, h = map(int, crop.split(","))
        width, height = video["width"], video["height"]
        if any(
            abs(item.get("rotation", 0)) % 180 == 90 for item in video.get("side_data_list", [])
        ):
            width, height = height, width
        if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
            raise ValueError(
                f"Use --crop x,y,width,height inside the {width}×{height} displayed picture"
            )
        filters.append(f"crop={w}:{h}:{x}:{y}:exact=1")
    # Preserve presentation time, including VFR and a late first audio packet.
    # No per-shot seeks or rounded shot lengths. tpad extends a short picture tail.
    filters += [
        f"setpts=PTS-{start}/TB",
        f"fps=fps={fps}:start_time=0:round=near",
        "tpad=stop_mode=clone:stop=-1",
    ]
    ref = folder / "ref"
    ref.mkdir()
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path)]
    subprocess.run(
        cmd
        + [
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            ",".join(filters),
            "-frames:v",
            str(count),
            "-q:v",
            "2",
            "-start_number",
            "1",
            str(ref / "%04d.jpg"),
        ],
        check=True,
    )
    if not (ref / f"{count:04d}.jpg").exists():
        raise ValueError(
            "Could not decode the requested range. Check start, end and first video stream"
        )
    if audio and has_audio:
        sound = folder / "refs" / "timing.wav"
        af = f"asetpts=PTS-{start}/TB,aresample=48000:async=1:first_pts=0,apad,atrim=duration={count / fps}"
        subprocess.run(
            cmd + ["-map", "0:a:0", "-af", af, "-ac", "2", "-c:a", "pcm_s16le", str(sound)],
            check=True,
        )
    return {
        "file": path.name,
        "start": start,
        "end": end,
        "crop": crop,
        "fps": fps,
        "frames": count,
        "input_rate": video.get("avg_frame_rate"),
        "audio_present": has_audio,
    }


def index(folder, src):
    """Suggest boundaries from adjacent frames. Flash frames and pans still need an eye."""
    fps, count = src["fps"], src["frames"]
    last, previous, change, palette = None, None, [0.0], [0.0]
    recent, inserts = [], set()
    breadth = [0.0]
    for f in range(1, count + 1):
        a = cv2.imread(str(folder / "ref" / f"{f:04d}.jpg"), cv2.IMREAD_REDUCED_COLOR_4)
        if a is None:
            raise ValueError(f"Unreadable frame {f}")
        small = cv2.resize(a, (96, 54), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        if last is not None:
            palette.append(cv2.compareHist(hist, previous, cv2.HISTCMP_BHATTACHARYYA))
            diff = cv2.absdiff(small, last)
            change.append(float(diff.mean()))
            # A new angle in the same room can keep nearly the entire palette.
            # Ignore the border and ask how much even the quietest column changed.
            core = np.minimum(diff[5:-5, 8:-8].mean(axis=2) / 16.0, 1.0)
            breadth.append(float(core.reshape(44, 8, 10).mean(axis=(0, 2)).min()))
        # A one- or two-frame flash can suppress its own exit in local peak detection.
        # Require a return to a similar composition before splitting both edges.
        for length in (1, 2):
            if len(recent) <= length:
                continue
            edge = min(change[-1], change[-1 - length])
            if (
                edge > 38
                and min(palette[-1], palette[-1 - length]) > 0.4
                and cv2.absdiff(recent[-1 - length], small).mean() < edge * 0.35
            ):
                inserts.update((f - length, f))
        recent = (recent + [small])[-3:]
        last, previous = small, hist
    # A pan can change every pixel. Prefer isolated jumps in composition
    # and palette over peaks in sustained fast motion. Preserve the raw scores.
    cuts = []
    angles = []
    for i in range(1, count):
        nearby = change[max(0, i - 4) : i + 5]
        contrast = change[i] / (1 + np.median(nearby))
        # Cutting wider on the same set changes less of the palette. Only accept
        # this weaker color signal when the image jump stands out locally.
        different_set = palette[i] >= 0.30 and contrast >= 1.55
        peak = change[i] == max(change[max(0, i - 2) : i + 3])
        broad = peak and breadth[i] > 0.30 and palette[i] >= 0.08
        spread = breadth[i] / (0.04 + np.median(breadth[max(0, i - 4) : i + 5]))
        if broad and contrast > 1.4 and change[i] > 8:
            angles.append(i + 1)
        new_view = contrast >= 3 and (palette[i] >= 0.18 or (broad and spread >= 2.5))
        if change[i] < (14 if new_view else 24) or not (different_set or new_view):
            continue
        if palette[i] == max(palette[max(0, i - 2) : i + 3]) and palette[i] > palette[i - 1]:
            cuts.append(i + 1)
    cuts = sorted(set(cuts) | inserts)
    from source_index import insert_edges

    rescued = insert_edges(change, palette, cuts, fps)
    cuts = sorted(set(cuts) | set(rescued))
    # Include both sides of abrupt motion near a stronger peak without creating spurious camera cuts.
    rapid = {i + 1 for i in range(1, count) if palette[i] > 0.4 and change[i] > 38} - set(cuts)
    out = folder / "out"
    out.mkdir(exist_ok=True)
    angles = sorted(set(angles) - set(cuts) - rapid)
    if angles:
        views = []
        for f in angles:
            for step in (-2, -1, 0, 1):
                tick = min(count, max(1, f + step))
                label = f"F{tick:04d}" + ("   ANGLE OR MOTION?" if step == 0 else "")
                views.append((folder / "ref" / f"{tick:04d}.jpg", label, step == 0))
        pages(out, "angles", views)
        print("Inspect out/angles-*.jpg for possible same-set cuts or fast moves:", angles[:24])
    edges = set(cuts) | rapid | set(angles)
    selected = set(range(1, count + 1, max(1, fps // 6))) | {count, *edges, *(c - 1 for c in edges)}
    items = []
    for f in sorted(selected):
        note = "  CUT?" if f in cuts else "  FAST" if f in rapid else ""
        if f in angles:
            note = "  ANGLE?"
        label = f"{f:04d}    {src['start'] + (f - 1) / fps:.3f}s" + note
        items.append((folder / "ref" / f"{f:04d}.jpg", label, f in cuts))
    pages(out, "source", items)
    write(
        out / "changes.json",
        {
            "candidates": cuts,
            "insert_edges": rescued,
            "rapid": sorted(rapid),
            "check_angles": angles,
            "palette": [round(x, 3) for x in palette],
            "change_by_frame_from_1": [round(x, 2) for x in change],
        },
    )
    return cuts


def pages(out, stem, items):
    out.mkdir(exist_ok=True)
    page = np.zeros((5 * 202, 4 * 320, 3), np.uint8)
    for n, (path, label, highlight) in enumerate(items):
        a = cv2.imread(str(path))
        if a is None:
            raise ValueError(f"Unreadable study {path}")
        h, w = a.shape[:2]
        scale = min(320 / w, 180 / h)
        a = cv2.resize(
            a, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
        y, x = (n % 20 // 4) * 202, (n % 4) * 320
        top, left = y + (180 - a.shape[0]) // 2, x + (320 - a.shape[1]) // 2
        page[top : top + a.shape[0], left : left + a.shape[1]] = a
        cv2.putText(
            page,
            label,
            (x + 8, y + 196),
            0,
            0.5,
            (52, 213, 255) if highlight else (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if n % 20 == 19 or n == len(items) - 1:
            if not cv2.imwrite(str(out / f"{stem}-{1 + n // 20:02d}.jpg"), page[: y + 202]):
                raise OSError("Cannot save source index")
            page.fill(0)


def stills(folder, files):
    """Keep panels in the supplied order. A panel has no implicit duration."""
    from PIL import Image, ImageOps

    result, items = [], []
    for i, file in enumerate(files, 1):
        path = Path(file).resolve(strict=True)
        name = f"refs/study-{i:03d}.png"
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"{path.name}: use --clip for motion or supply individual stills")
            oriented = ImageOps.exif_transpose(image)
            color = oriented.convert("RGBA")
            panel = Image.new("RGB", color.size, (245, 245, 245))
            panel.paste(color, mask=color.getchannel("A"))
            panel.save(folder / name)
        items.append((folder / name, f"STUDY   {i:03d}", False))
        result.append(dict(file=path.name, panel=name))
    pages(folder / "out", "studies", items)
    return result


def jitter(previous, now, roi):
    """Estimate camera translation, roll and zoom from background points. Flag weak fits."""
    h, w = previous.shape
    left, t, r, b = roi
    mask = np.full_like(previous, 255)
    mask[t:b, left:r] = 0
    fit = None
    n = 0
    mode = "none"
    # Prefer background features. A broad ROI or a plain set may leave too few.
    # A weaker whole-picture fit is useful for pans but cannot identify what moved.
    for mask, kind in ((mask, "background"), (None, "global")):
        pts = cv2.goodFeaturesToTrack(previous, 250, 0.003, 4, mask=mask, blockSize=5)
        if pts is None or len(pts) < 8:
            continue
        win = dict(winSize=(15, 15), maxLevel=2)
        other, ok, err = cv2.calcOpticalFlowPyrLK(previous, now, pts, None, **win)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(now, previous, other, None, **win)
        good = (
            (ok.ravel() > 0)
            & (ok2.ravel() > 0)
            & (err.ravel() < 19)
            & (np.linalg.norm(back - pts, axis=(1, 2)) < 1.2)
        )
        if good.sum() < 8:
            continue
        m, inliers = cv2.estimateAffinePartial2D(pts[good], other[good], ransacReprojThreshold=0.82)
        if m is None or inliers is None:
            continue
        n = int(inliers.sum())
        use = pts[good].reshape(-1, 2)[inliers.ravel() == 1]
        if (
            n >= 8
            and n / good.sum() > (0.50 if kind == "background" else 0.32)
            and np.ptp(use[:, 0]) > w * 0.26
            and np.ptp(use[:, 1]) > h * 0.18
            and 0.85 < np.linalg.norm(m[0, :2]) < 1.2
        ):
            fit = m
            mode = kind
            break
    before = (
        cv2.warpAffine(previous, fit, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if fit is not None
        else previous
    )
    delta = cv2.absdiff(before, now)
    diff = delta[t:b, left:r]
    # A travelling subject can leave the measuring box. Avoid crediting empty scenery as a hold.
    across = delta.copy()
    across[t:b, left:r] = 0
    edge = max(float(np.mean(across > 16)) * 100, 0.0)
    tiles = cv2.resize((delta > 16).astype("float32"), (12, 7), interpolation=cv2.INTER_AREA)
    active = float(tiles.max()) * 100.0
    return dict(
        aligned=fit is not None,
        fit=mode,
        points=n,
        change=round(float(diff.mean()), 3),
        percent=round(100 * float(np.mean(diff > 16)), 2),
        outside=round(edge, 2),
        peak=round(active, 2),
        move=fit.round(4).tolist() if fit is not None else None,
    )


def exposures(folder, count, cuts, box):
    # Actor area may change with a cut. A weak background makes repeat detection only a hint.
    w, h = 384, 216
    left, t, r, b = box
    if not (0 <= left < r <= 1 and 0 <= t < b <= 1 and min(r - left, b - t) > 0.025):
        raise ValueError("Use --box left,top,right,bottom in fractions of the picture")
    region = (round(left * w), round(t * h), round(r * w), round(b * h))
    previous = None
    rows = []
    starts = []
    for f in range(1, count + 1):
        file = folder / "ref" / f"{f:04d}.jpg"
        g = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"Bad reference frame {f}")
        img = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
        if previous is None or f in cuts:
            row = {"new": True, "cut": True}
        else:
            row = jitter(previous, img, region)
            # Is the subject still even after compensating for a moving camera?
            changed = row["change"] > 2.35 or row["percent"] > 2.45
            row["check_region"] = not changed and row["outside"] > 0.2 and row["peak"] > 12.0
            row["new"] = changed or row["peak"] > 12.0
            row["ambiguous"] = (
                row["check_region"]
                or (6.0 < row["peak"] < 15.0)
                or (not row["new"] and row["fit"] != "background" and row["outside"] > 0.06)
            )
        if row["new"]:
            starts.append(f)
        previous = img
        rows.append(row)
    groups = [[a, b - a] for a, b in zip(starts, starts[1:] + [count + 1])]
    uncertain = [i + 1 for i, r in enumerate(rows) if r.get("check_region")]
    if uncertain:
        print("Movement outside region. Check before copying holds, starting at", uncertain[:12])
    write(folder / "out" / "timing-suggestion.json", [[1, count, [n for _, n in groups]]])
    write(
        folder / "out" / "spacing.json",
        {"region": box, "estimated": groups, "check_region": uncertain, "frames": rows},
    )
    return groups


def vision(folder, every, local):
    """Use only when requested for body landmarks. Leave video, faces and metadata on device."""
    swift = shutil.which("swiftc")
    if not swift or __import__("sys").platform != "darwin":
        return "Skipped local Vision analysis. Use the source sheets."
    if every < 1:
        raise ValueError("Use --vision with a positive sampling interval")
    compiled = folder / ".landmarks"
    try:
        subprocess.run(
            [swift, "-O", str(Path(__file__).with_name("vision.swift")), "-o", str(compiled)],
            check=True,
            capture_output=True,
            timeout=120,
        )
        found = json.loads(
            subprocess.check_output(
                [str(compiled), str(folder / local), str(every)], stderr=subprocess.PIPE
            )
        )
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        tail = (getattr(exc, "stderr", b"") or b"").decode("utf-8", errors="replace")[-240:]
        return "Local landmark pass unavailable. Use the source sheets. " + tail
    finally:
        compiled.unlink(missing_ok=True)
    images = sorted(
        (folder / local).glob("*.jpg" if local == "ref" else "*.png"),
        key=lambda p: int(p.stem.split("-")[-1]),
    )
    output = folder / "out" / "traces"
    output.mkdir()
    skeleton = []
    for side in ("right", "left"):
        for chain in (["neck", "shoulder", "elbow", "wrist"], ["hip", "knee", "ankle"]):
            refs = [side + "_" + x if x != "neck" else x for x in chain]
            skeleton.extend([(u, v, side) for u, v in zip(refs, refs[1:])])
        skeleton.append(("hip", side + "_hip", side))
    skeleton.extend([("hip", "neck", "mid"), ("neck", "nose", "mid")])
    shades = {"right": (100, 237, 105), "left": (99, 136, 255), "mid": (252, 250, 250)}
    items = []
    for row in found:
        if not row["people"]:
            continue
        f = row["frame"]
        img = cv2.imread(str(images[f - 1]))
        height, width = img.shape[:2]
        scale = min(1.0, 900 / max(height, width))
        img = cv2.resize(img, None, fx=scale, fy=scale)
        for p in row["people"]:
            screen = {
                k: (round(m[0] * img.shape[1]), round(m[1] * img.shape[0])) for k, m in p.items()
            }
            for a, b, side in skeleton:
                if a in p and b in p:
                    cv2.line(img, screen[a], screen[b], shades[side], 3, cv2.LINE_AA)
            for pos in screen.values():
                cv2.circle(img, pos, 3, (22, 24, 32), -1, cv2.LINE_AA)
        file = output / f"{f:04d}.jpg"
        cv2.imwrite(str(file), img)
        items.append((file, f"F{f:04d}    {len(row['people'])} pose(s)", False))
    if items:
        pages(folder / "out", "pose", items)
    if not items:
        write(folder / "out" / "poses.json", found)
        return "No reliable human landmarks here. Read the silhouette and mark block endpoints on the source frames."
    write(folder / "out" / "poses.json", found)
    return f"Local landmarks on {len(items)} of {len(found)} frames. Check body left, occlusions and swaps by eye."


def prepare(opts):
    from take import name

    import story

    dest = Path(opts.folder).absolute()
    story.fresh(dest)
    if not opts.clip and not opts.stills:
        raise ValueError("Add --clip or --stills. Use an example for an original idea.")
    if not opts.clip and (opts.crop or opts.start or opts.end is not None or opts.audio):
        raise ValueError("Timing, crop and audio require a clip")
    fps = delivery_rate(opts)
    if not opts.clip and opts.use == "match":
        opts.use = "study"
    if not 1 <= fps <= 120:
        raise ValueError("Choose an integer fps in 1..120")
    if opts.frames is not None and opts.clip:
        raise ValueError("Video duration comes from the clip range")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / dest.name
        (folder / "refs").mkdir(parents=True)
        from reference_block import box_arg

        region = getattr(opts, "box", "0,0,1,1")
        box = box_arg(region)
        source = {"fps": fps, "stills": [], "actor_region": region}
        name(opts.name)
        count = 48 if opts.frames is None else opts.frames
        cuts = []
        if opts.clip:
            src = extract(
                Path(opts.clip).resolve(strict=True),
                folder,
                fps,
                opts.start,
                opts.end,
                opts.crop,
                opts.audio,
            )
            count = src["frames"]
            if count < 2:
                raise ValueError("Choose two or more delivery frames, or supply a still instead")
            cuts = index(folder, src)
            groups = exposures(folder, count, cuts, box)
            source.update(clip=src, frames=count, cuts=cuts)
            if opts.audio and src["audio_present"]:
                source["audio"] = "refs/timing.wav"
                accents(folder / source["audio"], folder, count, fps)
            print(f"Read {count} frames on one {fps} fps clock. Suggested cuts {cuts}.")
            print(
                "Inspect out/source-*.jpg, adjacent ref/ frames and out/spacing.json. Candidate drawings:",
                len(groups),
            )
            if opts.audio and not src["audio_present"]:
                print("No audio stream in the source.")
        if opts.stills:
            source["stills"] = stills(folder, opts.stills)
            print("Read out/studies-*.jpg in order. Time the untimed panels in the motion plan.")
        if opts.vision is not None:
            print(vision(folder, opts.vision, "ref" if opts.clip else "refs"))
        if count < 2:
            raise ValueError("A motion needs at least two frames")
        image = cv2.imread(
            str(folder / ("ref/0001.jpg" if opts.clip else source["stills"][0]["panel"]))
        )
        h, w = image.shape[:2]
        aspect = w / h
        if aspect < 0.25 or aspect > 4:
            print("Reference is a strip. Choose a suitable picture aspect in the plan.")
            aspect = 16 / 9
        source["picture"] = [w, h]
        write(folder / "study.json", source)
        plan = {
            "name": opts.name,
            "mode": opts.mode,
            "fps": fps,
            "frames": count,
            "aspect": aspect,
            "cadence": "mixed",
            "story": True,
            "source": {"file": "study.json", "use": opts.use if opts.clip else "study"},
            "notes": "",
            "actors": {"Lead": {"keys": {"1": {}, str(count): {}}}},
            "shots": [
                {"frame": f, "label": "", "keys": {str(f): [4, 10, 4.2, 0, 0, 2.5, 38, 0]}}
                for f in [1, *cuts]
            ],
            "beats": [],
            "events": {},
        }
        write(folder / "motion.json", plan)
        story.commit(folder, dest)
    print(
        "Study an R6 animator first for block poses, offsets and timing. Use real footage second for support and momentum. Record the observed beat and the adaptation in notes."
    )
    if getattr(opts, "block", False):
        return
    print(
        f"Agree STORY.md before posing the measured action in {dest / 'motion.json'}. Use build to inspect and export."
    )


def reference(folder, t):
    from take import load
    from timing import fields

    info = t.data.get("source")
    if info is None:
        return None
    fields(info, "file use cut_note", "source")
    use = info.get("use", "match")
    if use not in ("match", "study"):
        raise ValueError("Use match for shot timing or study for movement guidance")
    file = (folder / info.get("file", "study.json")).resolve(strict=True)
    src = load(file)
    if not t.data.get("notes", "").strip():
        raise ValueError(
            "Record the reference time or panel, what you saw and the posing decision in notes."
        )
    if not t.beats:
        raise ValueError("Include the key reference beats in the plan for comparison.")
    if use == "match":
        if "clip" not in src:
            raise ValueError("A still has no recorded time. Use study.")
        if src["frames"] != t.n or src["fps"] != t.fps:
            raise ValueError("Delivery duration or fps drifted from the measured reference.")
        if set(src["cuts"]) | {1} != t.cuts and not info.get("cut_note", "").strip():
            raise ValueError(
                "Recheck shot boundaries and explain corrected cut candidates in source.cut_note."
            )
    missing = []
    if "clip" in src:
        missing += [
            str(f)
            for f in range(1, src["frames"] + 1)
            if not (file.parent / "ref" / f"{f:04d}.jpg").is_file()
        ]
    missing += [
        i["panel"] for i in src.get("stills", []) if not (file.parent / i["panel"]).is_file()
    ]
    if use == "study" and not any("ref" in b or "panel" in b for b in t.beats):
        raise ValueError(
            "Link at least one observed beat to a source ref frame or panel for comparison."
        )
    for b in t.beats:
        f = b.get("ref")
        s = b.get("panel")
        if f is not None and (type(f) is not int or not 1 <= f <= src.get("frames", 0)):
            raise ValueError("Beat ref needs an existing reference frame")
        if s is not None and (type(s) is not int or not 1 <= s <= len(src.get("stills", []))):
            raise ValueError("Beat panel needs a supplied still number")
        if use == "match" and (f is not None and f != b["frame"]):
            raise ValueError("A match beat uses the same delivery and source frame")
    if src.get("audio") and not (file.parent / src["audio"]).is_file():
        missing.append(src["audio"])
    if missing:
        raise ValueError("Missing source frames or panels " + ", ".join(missing[:8]))
    return file.parent, src
