"""Break down a clip before posing. Keep detected regions separate from directed actions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import hashlib
import html
import json

import cv2
import numpy as np

from reference_block import read, write, local
from scene_views import ranges
from scene_sources import observations_by_role, STATES
from source_follow import follow, overlap, reconcile
from source_index import Readers, scan, trajectories, background_runs
from timing import integer
from watch_views import encode, read_frame, label, still


def story_ticks(root, shots):
    """Align only explicit, agreed drawing numbers. A story range need not be a cut."""
    import re
    import story

    try:
        body = story.require(root, required=False)
    except ValueError:
        # Source analysis can precede agreement. Blocking still checks the story independently.
        return
    if not body:
        return
    # Do not copy comments, decision text or the agreement response. Only
    # carry a standalone shot direction with exact matching bounds.
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    token = re.compile(r"(?<!\w)F(\d{1,7})(?!\w)(?:\s*(?:–|—|-|to)\s*F?(\d{1,7})(?!\w))?", re.I)
    ticks = set()
    phrases = {}
    for line in body.splitlines():
        line = line.lstrip(" \t-*•")
        for hit in token.finditer(line):
            start = int(hit[1])
            end = int(hit[2] or start)
            if not 1 <= start <= end <= shots[-1]["end"]:
                continue
            ticks.update([start, end])
            if hit.start() or not hit[2]:
                continue
            phrase = line[hit.end() :].lstrip(" \t.:–—-")
            if 0 < len(phrase) <= 1800:
                phrases.setdefault((start, end), []).append(phrase)
    for shot in shots:
        a, b = shot["frame"], shot["end"]
        shot["story_frames"] = sorted(f for f in ticks if a <= f <= b)
        lines = phrases.get((a, b), [])
        if len(lines) == 1:
            shot["direction"] = lines[0]


def direction(shots, seed):
    """An editable starting point for the animator. No detector guess becomes a role or beat."""
    from copy import deepcopy

    board = deepcopy(seed) if seed is not None else {}
    for key in ("actors", "props"):
        board.setdefault(key, {})
    for key in ("marks", "beats"):
        board.setdefault(key, [])
    original = {s["frame"]: s for s in board.get("shots", [])}
    result = []
    for shot in shots:
        f = shot["frame"]
        row = original.get(f, dict(frame=f, cast={}))
        if "direction" in shot:
            row.setdefault("read", shot["direction"])
        if "keys" not in row:
            row.setdefault("aim", {})
        result.append(row)
    board["shots"] = result
    return board


def recovery(folder, out, cuts, n):
    """Save the same source-clock starting point when a single-body attempt misses a shot."""
    shots = partition(n, sorted({1, *cuts}), [])
    story_ticks(folder, shots)
    write(out / "direction.json", direction(shots, None))


def metadata(root):
    if (root / "study.json").is_file():
        guide = read(local(root, "study.json"))
        if "clip" not in guide:
            raise ValueError("Break down a clip with consecutive reference frames")
        n = guide["frames"]
        cuts = guide.get("cuts", [])
        source = "study.json"
    else:
        guide = read(local(root, "plan.json"))
        if not guide.get("source"):
            raise ValueError("Use a clip from the original study")
        n = guide["source"]["frames"]
        cuts = [s["first"] for s in guide["shots"]]
        source = "plan.json"
    n = integer(n, "frame count", 2, 1000000)
    fps = integer(guide["fps"], "fps", 1, 120)
    cuts = sorted({1, *[integer(f, "cut", 1, n) for f in cuts]})
    return n, fps, cuts, source


def partition(n, cuts, roles, seeds=None):
    expected = [{"frame": f} for f in cuts] if seeds is None else seeds
    if not isinstance(expected, list) or not all(isinstance(s, dict) for s in expected):
        raise ValueError("Use a list of shot starts")
    first = [integer(s.get("frame"), "shot", 1, n) for s in expected]
    if not first or first[0] != 1 or first != sorted(set(first)):
        raise ValueError("Start the shot ledger on frame one, in increasing order")
    result = []
    for s, last in zip(expected, [k - 1 for k in first[1:]] + [n]):
        cast = s.get("cast", {})
        if (
            not isinstance(cast, dict)
            or set(cast) - set(roles)
            or any(not isinstance(v, str) or v not in STATES for v in cast.values())
        ):
            raise ValueError("Use known subjects and shot visibility categories")
        result.append(
            dict(frame=s["frame"], end=last, cast={k: cast.get(k, "partial") for k in roles})
        )
    return result


def seeded(paths, fps, detected, seeds):
    n = len(paths)
    if seeds is None:
        return partition(n, detected, []), {}, {}
    from scene_plan import roles

    people = roles(seeds)
    props = list(seeds.get("props", {}))
    shots = partition(n, detected, [*people, *props], seeds.get("shots"))
    if detected != [s["frame"] for s in shots] and not (
        isinstance(seeds.get("cut_note"), str) and seeds["cut_note"].strip()
    ):
        raise ValueError("Explain changes to automatic cuts in cut_note")
    marks = observations_by_role(seeds, shots, people, props, n, paths)
    for s in shots:
        hidden = {}
        for row in marks:
            f = row["frame"]
            if s["frame"] <= f <= s["end"]:
                for k in row.get("hidden", []):
                    hidden.setdefault(row["who"] + "." + k, []).append(f)
        s["hidden"] = {key: ranges(ticks) for key, ticks in hidden.items()}
    confirmed = {}
    for s in shots:
        a, b = s["frame"], s["end"]
        failures = {}
        track_by_role = {}
        omitted = {}
        conflicts = {}
        modes = {}
        same = {f: paths[f] for f in range(a, b + 1)}
        for role in [*people, *props]:
            obs = {m["frame"]: m for m in marks if m["who"] == role and a <= m["frame"] <= b}
            kind = "actor" if role in people else "prop"
            key = "box"
            if kind == "actor" and not any("box" in v for v in obs.values()):
                key = "head_box"
                kind = "face"
            blocked = set()
            for f, v in obs.items():
                hidden = set(v.get("hidden", [])) | set(v.get("inferred", {}))
                if hidden & (
                    {"hip", "neck"}
                    if kind == "actor"
                    else {"head"}
                    if kind == "face"
                    else {"centre"}
                ):
                    blocked.add(f)
            known = {f: v[key] for f, v in obs.items() if key in v and f not in blocked}
            derived = set()
            if not known and role in people and kind == "face":
                from landmarks import centre

                for f, v in obs.items():
                    hidden = set(v.get("hidden", [])) | set(v.get("inferred", {}))
                    if {"hip", "neck"} & hidden:
                        continue
                    uv = centre({k: np.array(q[:2]) for k, q in v.get("seen", {}).items()})
                    if "hip" not in uv or "neck" not in uv:
                        continue
                    if kind == "face":
                        kind = "actor"
                        blocked = {
                            i
                            for i, r in obs.items()
                            if (set(r.get("hidden", [])) | set(r.get("inferred", {})))
                            & {"hip", "neck"}
                        }
                    if f in blocked:
                        continue
                    sample = cv2.imread(str(paths[f]), cv2.IMREAD_GRAYSCALE)
                    if sample is None:
                        raise ValueError(f"Missing source frame {f}")
                    aspect = sample.shape[1] / sample.shape[0]
                    delta = np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1])
                    if delta < 0.045:
                        continue
                    mid = 0.5 * (uv["neck"] + uv["hip"])
                    extent = delta * np.array([1.03 / aspect, 1.39])
                    known[f] = np.clip(np.r_[mid - extent, mid + extent], 0, 1).tolist()
                    derived.add(f)
            if not known:
                if s["cast"][role] not in ("out", "hidden"):
                    failures[role] = [[a, b]]
                continue
            if kind == "actor":
                conflicts[role] = {}
            track_by_role[role], omitted[role] = follow(
                same, known, fps, blocked, conflicts=conflicts.get(role)
            )
            modes[role] = kind, derived
        actor_tracks = {k: track_by_role[k] for k in conflicts}
        reconcile(actor_tracks, omitted, conflicts)
        track_by_role.update(actor_tracks)
        for role, tracked in track_by_role.items():
            kind, derived = modes[role]
            failures[role] = ranges(list(omitted[role]))
            for f, m in tracked.items():
                if f in derived:
                    m.update(basis="torso estimate")
                confirmed.setdefault(f, {})[role] = dict(kind=kind, **m)
        s["unresolved"] = failures
    # Keep both candidates for the director. One occluded actor must not
    # silently take ownership of the other actor's crop.
    for frame in confirmed.values():
        actors = [k for k in frame if k in people]
        for i, role in enumerate(actors):
            for other in actors[i + 1 :]:
                if overlap(frame[role]["box"], frame[other]["box"]) > 0.46:
                    frame[role].setdefault("crowded", []).append(other)
                    frame[other].setdefault("crowded", []).append(role)
    return shots, confirmed, {k: "actor" if k in people else "prop" for k in [*people, *props]}


def annotate(image, info, subjects, w, h):
    ih, iw = image.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    a = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    for mark in info["proposals"]:
        if (
            mark["kind"] not in ("person", "face", "eye", "round detail", "inset", "ball")
            and len(info["proposals"]) > 5
        ):
            continue
        if mark["kind"] in ("foreground", "person", "face", "round detail", "ball") and any(
            overlap(mark["box"], v["box"]) > 0.66 for v in info["tracks"].values()
        ):
            continue
        paint(a, mark["box"], mark["kind"] + "?", (179, 183, 184), 1)
    colours = ((147, 225, 91), (61, 189, 255), (205, 122, 233), (252, 230, 137))
    for k, v in info["tracks"].items():
        tone = (
            (82, 93, 255) if v.get("crowded") else colours[list(subjects).index(k) % len(colours)]
        )
        paint(a, v["box"], k + (" *" if v["basis"] == "anchor" else " ?"), tone, 2)
    tile = np.full((h, w, 3), 22, np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    tile[y : y + nh, x : x + nw] = a
    state = "repeat?" if info.get("repeat") else "read" if info["read"] else "motion"
    if info.get("withheld"):
        state = "hidden  " + ", ".join(info["withheld"])
    return label(tile, "F" + str(info["frame"]) + "   " + state)


def paint(a, box, title, tone, weight):
    h, w = a.shape[:2]
    x, y, u, v = np.rint(np.asarray(box) * [w, h, w, h]).astype(int)
    cv2.rectangle(a, (x, y), (u, v), tone, weight, cv2.LINE_AA)
    width = cv2.getTextSize(title, 0, 0.42, 1)[0][0]
    place = (max(2, min(x, w - width - 2)), max(13, y - 4))
    for color, line in [((13, 14, 13), 3), (tone, 1)]:
        cv2.putText(a, title, place, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, line, cv2.LINE_AA)


def describe(rows, shot, subjects, fps):
    a, b = shot["frame"], shot["end"]
    items = [rows[f] for f in range(a, b + 1)]
    looked = [v for v in items if v["read"]]
    kinds = {}
    for q in looked:
        for obj in q["proposals"]:
            kinds.setdefault(obj["kind"], set()).add(q["frame"])
    people = [sum(mark["kind"] == "person" for mark in q["proposals"]) for q in looked]
    peak = max(people, default=0)
    large = sum(
        any(
            p["kind"] in ("face", "eye") and p["box"][3] - p["box"][1] > 0.3
            for p in row["proposals"]
        )
        for row in looked
    )
    objects = {k for k in kinds if k not in ("person", "face", "eye", "inset", "foreground")}
    regions = [sum(p["kind"] == "foreground" for p in row["proposals"]) for row in looked]
    cropping = sum(
        any(
            p["kind"] == "foreground"
            and (p["box"][3] - p["box"][1]) > 0.47
            and (min(p["box"][:2]) < 0.02 or max(p["box"][2:]) > 0.98)
            for p in row["proposals"]
        )
        for row in looked
    )
    objects = {
        k
        for k in objects
        if any(
            p["kind"] == k and max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]) > 0.21
            for row in looked
            for p in row["proposals"]
        )
    }
    cast = {}
    for who in subjects:
        ticks = [k for k in items if who in k["tracks"]]
        if not ticks:
            continue
        cast[who] = dict(
            basis=subjects[who],
            anchors=[q["frame"] for q in ticks if q["tracks"][who]["basis"] == "anchor"],
            coverage=ranges([q["frame"] for q in ticks]),
            crowded=ranges([q["frame"] for q in ticks if q["tracks"][who].get("crowded")]),
        )
    people_tracked = [k for k in cast if subjects[k] == "actor"]
    objects_tracked = [k for k in cast if subjects[k] == "prop"]
    if len(people_tracked) > 1 or (
        peak >= 2 and sum(v >= 2 for v in people) >= min(2, len(looked))
    ):
        kind = "several people"
    elif (large and large >= 0.32 * len(looked)) or any(
        shot["cast"][k] == "face" for k in people_tracked
    ):
        kind = "close detail"
    elif peak or people_tracked:
        clipped = sum(
            any(
                m["kind"] == "person" and (m["box"][3] > 0.988 or m["box"][1] < 0.012)
                for m in e["proposals"]
            )
            for e in looked
        )
        kind = "cropped person" if clipped > 0.35 * len(looked) else "person"
    elif sum(k >= 2 for k in regions) >= max(1, len(looked) * 0.4):
        kind = "several foreground regions"
    elif objects_tracked or any(len(kinds[k]) >= min(2, len(looked)) for k in objects):
        kind = "possible object insert"
    elif cropping > 0.4 * len(looked):
        kind = "close crop"
    else:
        kind = "unresolved detail"
    inset = len(kinds.get("inset", ())) >= max(2, len(looked) * 0.5)
    if inset:
        kind += " with possible inset"
    holds = [[f - 1, k] for f, k in ranges([row["frame"] for row in items if row.get("repeat")])]
    # Go back to the neighbouring frames even for the largest abrupt motion.
    peaks = sorted([q for q in items if q.get("residual", 0) > 2.3], key=lambda q: -q["residual"])
    beats = []
    for q in peaks:
        f = q["frame"]
        if all(abs(f - k) > max(2, round(0.18 * fps)) for k in beats):
            beats.append(f)
        if len(beats) >= max(2, round((b - a) / fps)):
            break
    shifts = [v["background"] for v in items if v["background"]]
    bg = dict(measured=len(shifts), transitions=b - a, runs=background_runs(items))
    if shifts:
        bg.update(
            median_shift=np.median([c["shift"] for c in shifts], axis=0).round(6).tolist(),
            median_scale=round(float(np.median([c["scale"] for c in shifts])), 6),
            median_roll=round(float(np.median([c["roll"] for c in shifts])), 5),
        )
    shot.update(
        proposal=kind,
        local_reads=len(looked),
        peak_people=peak,
        regions={k: ranges(list(v)) for k, v in kinds.items()},
        subjects=cast,
        repeated=holds,
        beats=sorted(beats),
        camera=bg,
    )
    review = [a, b, (a + b) // 2, *beats[:2], *shot.get("story_frames", [])]
    for first, last in sorted(holds, key=lambda p: p[0] - p[1])[:2]:
        if last - first >= 2:
            review.extend([first, last])
    for who in cast:
        review.extend(cast[who]["anchors"][:2])
        for lo, hi in cast[who]["crowded"][:1]:
            review.extend([lo, hi])
    for intervals in shot.get("hidden", {}).values():
        for first, last in intervals:
            review.extend([first, last])
    return sorted(set(review))


def media(folder, paths, rows, shots, subjects, fps, movie):
    def annotated(f, w, h):
        img = cv2.imread(str(paths[f]))
        if img is None:
            raise ValueError("A study frame is missing")
        return annotate(img, rows[f], subjects, w, h)

    title = "Source breakdown"
    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>"
        + title
        + "</title><style>body{background:#161b1f;color:#eef2ee;font:16px/1.5 system-ui;margin:4% auto;max-width:1300px;padding:0 4%}img,video{width:100%;height:auto}h2{color:#78d7c7}p{max-width:76ch}</style>",
        "<h1>"
        + title
        + "</h1><p>Inspect the unmarked reference first. A star marks a supplied box. Question marks denote estimates. Red overlaps need a second look. A missing box leaves the subject unresolved. Tags describe crops and never assign an action or a contact.</p>",
    ]
    page.append(
        '<p>Use <a style="color:#78d7c7" href="direction.json">direction.json</a> as a working copy. Read the story and confirm the cast, action and camera for each shot. Only a written story range that matches a shot exactly can supply its reading.</p>'
    )
    if movie:

        def paired(f):
            title = f"Source   F{f}   {(f - 1) / fps:.3f} s"
            return np.hstack([label(read_frame(paths[f], 640, 360), title), annotated(f, 640, 360)])

        n = encode(folder / "sequence.mp4", fps, (paired(f) for f in paths))
        if n != len(paths):
            raise ValueError("Incomplete source review")
        page.append('<video src="sequence.mp4" controls muted playsinline></video>')
    for i, s in enumerate(shots):
        a, b = s["frame"], s["end"]
        views = describe(rows, s, subjects, fps)
        header = f"{a}–{b} · {s['proposal']}?"
        page.append("<h2>" + html.escape(header) + "</h2>")
        page.append("<p>Check " + html.escape(", ".join("F" + str(f) for f in views)) + ".</p>")
        if "direction" in s:
            page.append("<p>Story · " + html.escape(s["direction"]) + "</p>")
        if s.get("story_frames"):
            page.append(
                "<p>Story timing · " + ", ".join(f"F{f}" for f in s["story_frames"]) + "</p>"
            )
        measured = s["camera"]
        if b > a:
            text = f"Background motion measured on {measured['measured']} of {b - a} transitions."
            if len(measured["runs"]) == 1 and measured["measured"] == b - a:
                run = measured["runs"][0]
                x, y = run["shift"]
                text += f" Image drift {x:+.1%} across and {y:+.1%} down. Scale {run['scale']:.3f}×. Roll {run['roll']:+.1f}°."
            page.append("<p>" + html.escape(text) + "</p>")
        for name, spans in s.get("hidden", {}).items():
            dates = ", ".join(f"F{a}–{b}" if a != b else f"F{a}" for a, b in spans)
            page.append(f"<p>Withhold {html.escape(name)} for {dates}.</p>")
        for role in s.get("unresolved", {}):
            if role not in s["subjects"]:
                page.append(
                    "<p>" + html.escape(role) + " needs visual identification in this shot.</p>"
                )
        for role, q in s["subjects"].items():

            def spans(pairs):
                return ", ".join(f"F{i}–{j}" if i != j else f"F{i}" for i, j in pairs)

            text = role + " visible crop estimates " + spans(q["coverage"])
            if q["crowded"]:
                text += ". Check identity at " + spans(q["crowded"])
            if s["unresolved"].get(role):
                text += ". No reliable crop at " + spans(s["unresolved"][role])
            page.append("<p>" + html.escape(text) + ".</p>")
        # Preserve a contiguous strip on both sides of every cut along with
        # motion peaks. This makes flashes and inserts visible in context.
        ticks = {q for f in views for q in range(max(a, f - 1), min(b, f + 1) + 1)}
        ticks.update(range(max(1, a - 2), min(len(paths), a + 2) + 1))
        ticks.update(range(max(1, b - 2), min(len(paths), b + 2) + 1))
        order = sorted(ticks)
        for j in range(0, len(order), 5):
            selected = order[j : j + 5]
            chunks = []
            for f in selected:
                unmarked = label(read_frame(paths[f], 320, 180), f"F{f}    {(f - 1) / fps:.3f} s")
                chunks.append(np.vstack([unmarked, annotated(f, 320, 180)]))
            name = f"shot-{i + 1:03d}-{j // 5 + 1:02d}.jpg"
            still(folder / name, np.hstack(chunks))
            page.append(
                f'<img loading="lazy" style="max-width:{320 * len(chunks)}px" src="{name}" alt="Source frames {selected[0]} to {selected[-1]}">'
            )
        s["strip_frames"] = order
    (folder / "index.html").write_text("\n".join(page) + "\n</html>", encoding="utf8")


def stamp(files):
    h = hashlib.sha256()
    for i, f in enumerate(files):
        h.update(i.to_bytes(8, "big"))
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def inspect_source(opts):
    root = Path(opts.folder).resolve(strict=True)
    n, fps, detected, which = metadata(root)
    dst = Path(opts.out).absolute()
    if (
        dst.exists()
        or dst.is_symlink()
        or root == dst.resolve()
        or dst.resolve().is_relative_to(root / "ref")
    ):
        raise ValueError("Choose a fresh breakdown folder outside the reference frames")
    paths = {f: local(root, f"ref/{f:04d}.jpg") for f in range(1, n + 1)}
    inputs = [local(root, which), *paths.values()]
    if (root / "STORY.md").is_file() and not (root / "STORY.md").is_symlink():
        inputs.append(root / "STORY.md")
    if opts.seeds:
        inputs.append(Path(opts.seeds).resolve(strict=True))
    token = stamp(inputs)
    seed = read(opts.seeds) if opts.seeds else None
    if opts.seeds and not isinstance(seed, dict):
        raise ValueError("Supply a cast and marks for named tracking")
    every = integer(
        opts.every if opts.every is not None else min(n, max(1, round(fps / 7))), "every", 1, n
    )
    shots, tracks, subjects = seeded(paths, fps, detected, seed)
    story_ticks(root, shots)
    cuts = [s["frame"] for s in shots]
    readers = Readers(opts.readers == "auto")
    rows = scan(paths, cuts, readers, every, tracks)
    trajectories(rows, cuts, fps)
    for s in shots:
        for key, spans in s.get("hidden", {}).items():
            for a, b in spans:
                for f in range(a, b + 1):
                    rows[f].setdefault("withheld", []).append(key)
    dst.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dst.parent, prefix=".breakdown-") as tmp:
        out = Path(tmp) / "source"
        out.mkdir()
        media(out, paths, rows, shots, subjects, fps, opts.movie)
        write(out / "direction.json", direction(shots, seed))
        with (out / "frames.jsonl").open("x") as f:
            for row in rows.values():
                f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        write(
            out / "breakdown.json",
            dict(
                source=token,
                frames=n,
                fps=fps,
                detected=detected,
                cuts=cuts,
                roles=subjects,
                shots=shots,
                notes=readers.notes,
                caution="Shot types, repeating pictures and image motion are proposals. Check the identity, action, support and depth in the reference.",
            ),
        )
        if stamp(inputs) != token:
            raise ValueError("The source changed during inspection")
        if dst.exists() or dst.is_symlink():
            raise ValueError("Preserving existing work")
        out.rename(dst)
    print(f"Source review on {n} frames at {fps} fps. Inspect {dst / 'index.html'}")
    for s in shots[:12]:
        print(f"F{s['frame']}-{s['end']}  {s['proposal']}?  Check transitions {s['beats'][:6]}")
    print(
        "Complete the working copy in direction.json. Confirm the visible actors, object and action. Leave hidden joints unmeasured."
    )
    return 0


def automatic(opts):
    """Give the animator shot evidence before a possible missing-torso failure."""
    requested = getattr(opts, "breakdown", False)
    if not getattr(opts, "clip", None):
        if requested:
            raise ValueError("Use --breakdown with a clip")
        return
    folder = Path(opts.folder).resolve(strict=True)
    if not requested and (getattr(opts, "scene", None) or len(metadata(folder)[2]) == 1):
        return
    options = SimpleNamespace(
        folder=folder,
        out=folder / "out/source-review",
        seeds=getattr(opts, "scene", None) if requested else None,
        every=None,
        readers="auto",
        movie=requested,
    )
    if requested:
        inspect_source(options)
        return
    try:
        inspect_source(options)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print("Use the original frames to check shot changes.", exc)
