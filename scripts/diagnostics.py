"""Fast silent playblasts, comparisons and path checks. All images use the take's camera clock."""

import subprocess

import cv2
import numpy as np

from body import prop_matrix, tip
from space import ARMS, LEGS, PARTS, SIZES, camera, corners, frame, point, project
from take import write
from native import FACES as RIG_FACES

INK = (39, 33, 27)
PALE = (242, 239, 225)
MINT = (201, 227, 68)
GOLD = (64, 194, 255)
PAPER = (218, 226, 225)
DIM = (158, 153, 137)
TRACKS = ((73, 163, 242), (216, 194, 50), (102, 112, 246), (90, 194, 107))
FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
NORMAL = ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))


def pad(a, w, h):
    ah, aw = a.shape[:2]
    d = min(w / aw, h / ah)
    width, height = max(1, round(aw * d)), max(1, round(ah * d))
    x, y = (w - width) // 2, (h - height) // 2
    b = blank(w, h)
    b[y : y + height, x : x + width] = cv2.resize(
        a, (width, height), interpolation=cv2.INTER_AREA if d < 1 else cv2.INTER_LINEAR
    )
    return b


def blank(w, h, c=INK):
    a = np.empty((h, w, 3), np.uint8)
    a[:] = c
    return a


def color(s):
    return tuple(int(s[j : j + 2], 16) for j in (5, 3, 1))


def text(a, s, x, y, c=PALE, sz=0.48, thick=1):
    cv2.putText(
        a,
        str(s).encode("ascii", "replace").decode(),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        sz,
        c,
        thick,
        cv2.LINE_AA,
    )


def line(a, b, c, shade, width=1):
    cv2.line(a, tuple(b), tuple(c), shade, width, cv2.LINE_AA)


def dimensions(aspect, edge):
    return (
        (edge, max(2, round(edge / aspect / 2) * 2))
        if aspect >= 1
        else (max(2, round(edge * aspect / 2) * 2), edge)
    )


class Projector:
    def __init__(self, cam, view, w, h):
        self.cam = cam
        self.fov = view
        self.w, self.h = w, h
        self.eye = cam[:3, 3]
        self.faces = []

    def points(self, q):
        return np.clip(np.round(q[..., :2] * (self.w, self.h)), -50000, 50000).astype(np.int32)

    def project(self, v):
        return project(self.cam, self.fov, self.w / self.h, v)

    def box(self, m, size, tint, shape="box"):
        verts = corners(m, size)
        q = self.project(verts)
        if q[:, 2].max() <= 0.06:
            return
        xy = self.points(q)
        if shape == "sphere":
            valid = xy[q[:, 2] > 0.03]
            hull = cv2.convexHull(valid)
            x, y, w, h = cv2.boundingRect(hull)
            self.faces.append(
                (
                    float(q[:, 2].mean()),
                    tint,
                    ((x + w // 2, y + h // 2), (max(1, int(w * 0.44)), max(1, int(h * 0.44)))),
                )
            )
            return
        for ids, (axis, sign) in zip(FACES, NORMAL):
            n = sign * m[:3, axis]
            if (self.eye - verts[ids[0]]) @ n <= 0:
                continue
            sel = list(ids)
            projected = q[sel]
            if projected[:, 2].min() <= 0.03:
                continue
            gain = 0.79 + 0.21 * (n @ np.array([0.36, 0.53, 0.77]))
            shade = color(RIG_FACES[axis * 2 + (sign > 0)]) if tint is None else tint
            ink = tuple(min(255, max(0, int(k * gain + 6))) for k in shade)
            self.faces.append((float(q[sel, 2].mean()), ink, xy[sel]))

    def paint(self, silhouette, grid, floor):
        a = blank(self.w, self.h, (246, 246, 240) if silhouette else PAPER)
        if grid and not silhouette:
            focus = self.eye - self.cam[:3, 2] * 8
            x, y = 2 * (int(focus[0]) // 2), 2 * (int(focus[1]) // 2)
            pairs = []
            for i in range(-18, 19, 2):
                pairs.append(((x + i, y - 20, floor), (x + i, y + 20, floor)))
                pairs.append(((x - 20, y + i, floor), (x + 20, y + i, floor)))
            s = np.array(pairs, dtype=float)
            z = self.project(s)[:, :, 2]
            for k, edge in zip(*np.where(z <= 0.1)):
                if z[k, 1 - edge] <= 0.1:
                    continue
                t = (0.1 - z[k, edge]) / (z[k, 1 - edge] - z[k, edge])
                s[k, edge] += (s[k, 1 - edge] - s[k, edge]) * t
            v = self.project(s)
            for b, c in self.points(v[np.min(v[:, :, 2], axis=1) > 0.08]):
                line(a, b, c, (199, 210, 207))
        for _, ink, p in sorted(self.faces, key=lambda k: -k[0]):
            if silhouette:
                ink = INK
            if isinstance(p, tuple):
                cv2.ellipse(a, *p, 0, 0, 360, ink, -1, cv2.LINE_AA)
            else:
                cv2.fillConvexPoly(a, p, ink, cv2.LINE_AA)
                if not silhouette:
                    cv2.polylines(a, [p], True, tuple(int(k * 0.58) for k in ink), 1, cv2.LINE_AA)
        return a


def draw(t, rec, i, size, kind="final", view=None, silhouette=False, focus=None):
    lens, fov = view if view else t.camera[i]
    screen = Projector(lens, fov, *size)
    bodies = {}
    for r, a in t.actors.items():
        if focus and r != focus:
            continue
        if kind == "blocked":
            start = max(v for v in (a.keys | a.pins) if v <= i + 1)
            poses = t.raw[r][start - 1]
        else:
            poses = t.raw[r][i] if kind == "smooth" else t.poses[r][i]
        bodies[r] = poses
        style = rec["actors"][r]
        tint = color(style["color"])
        badge = color(style["trim"])
        for p, m in poses.items():
            if style["style"] == "rig":
                screen.box(m, SIZES[p], (154, 154, 154) if p == "head" else None)
                continue
            shade = (
                (72, 59, 46)
                if p in LEGS
                else (badge if style["style"] in {"robot", "plain"} else (120, 166, 227))
                if p == "head"
                else tint
            )
            screen.box(m, SIZES[p], shade)
            if silhouette:
                continue
            if p in ARMS:
                screen.box(m @ frame((0, 0, -0.58)), (1.03, 1.03, 0.22), badge)
            elif p == "head":
                for s in [-1, 1]:
                    screen.box(m @ frame((s * 0.20, 0.61, 0.035)), (0.102, 0.064, 0.18), INK)
            elif p in LEGS:
                screen.box(m @ frame((0, 0.01, -0.91)), (1.02, 1.04, 0.13), PALE)
    for p, a in t.props.items():
        hold = t.holds[p].get(i + 1)
        if focus and (not hold or hold["part"].split(".")[0] != focus):
            continue
        m = (
            t.objects[p][i]
            if kind == "final"
            else prop_matrix(hold, bodies)
            if hold
            else t.world[p][i]
        )
        screen.box(m, a["size"], color(a.get("color", "#fac55b")), a.get("shape"))
    return screen.paint(silhouette, True, min(a.at[2] for a in t.actors.values()))


class Movie:
    def __init__(self, path, size, fps):
        self.path = path
        w, h = size
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def add(self, a):
        self.process.stdin.write(np.ascontiguousarray(a).tobytes())

    def close(self):
        self.process.stdin.close()
        if self.process.wait():
            raise ValueError("Could not encode " + self.path.name)


def image(path, a):
    if not cv2.imwrite(str(path), a):
        raise ValueError("Cannot save " + str(path))


def guide(t, stats):
    selected = {1, t.n}
    selected.update(t.anchors)
    for role, act in t.actors.items():
        selected.update(act.pins)
        selected.update(act.keys)
    for f in t.cuts:
        if f > 1:
            selected.add(f - 1)
    for e in stats["issues"]:
        for a, b in e["frames"]:
            selected.update((a, b))
    for a, b in zip(sorted(t.cuts), sorted(t.cuts)[1:] + [t.n + 1]):
        if b - a >= 4:
            selected.add((a + b - 1) // 2)
        selected.update(range(a, b, max(t.fps // 3, 2)))
    return sorted(selected)


def board(folder, base, names, frames, fn, height, across=3):
    for k in range(0, len(frames), height):
        page = []
        for slot, f in enumerate(frames[k : k + height]):
            row = fn(f)
            if not slot:
                w = row.shape[1]
                header = blank(w, 30)
                for name, x in names:
                    text(header, name, x + 9, 20, MINT, 0.46)
                page.append(header)
            page.append(row)
        image(folder / (base + f"-{k // height + 1:02d}.jpg"), np.vstack(page))


def record_paths(folder, t):
    summary = {
        "fps": t.fps,
        "display": t.spans,
        "motion": {},
        "protected": sorted(t.anchors),
        "cuts": sorted(t.cuts),
    }
    for role, rows in t.poses.items():
        channels = {"head": [], "torso": [], **{p: [] for p in PARTS[2:]}}
        for i, row in enumerate(rows):
            for p in PARTS:
                v = tip(row[p], p)
                uv = project(*t.camera[i], t.aspect, v)
                channels[p].append({"world": v.round(4).tolist(), "screen": uv.round(4).tolist()})
        summary["motion"][role] = channels
    write(folder / "timing.json", summary)
    for role, rows in t.poses.items():
        for k in range(0, t.n, 96):
            start = k + 1
            stop = min(k + 96, t.n)
            page = blank(1350, 480)
            text(
                page,
                f"{role}    |    {start:03} - {stop:03}   /   {t.fps} fps",
                22,
                37,
                PALE,
                0.80,
                2,
            )
            text(page, "1 tick", 832, 36, MINT, 0.60)
            text(page, "2 ticks", 954, 36, GOLD, 0.60)
            text(page, "3 or more", 1090, 36, (187, 155, 217), 0.6)
            width = 1170 / (stop - k)

            def x(i):
                return 150 + round((i - k) * width)

            for f, n in t.spans[role]:
                if f + n <= start or f > stop:
                    continue
                a, b = x(max(k, f - 1)), x(min(stop, f + n - 1))
                cv2.rectangle(
                    page, (a, 72), (b - 2, 94), (MINT, GOLD, (187, 155, 217))[min(3, n) - 1], -1
                )
                if b - a > 28:
                    text(page, f, a + 3, 88, INK, 0.38)
            text(page, "Drawing", 20, 89)
            ticks = np.arange(k, stop)
            for i in ticks:
                a = x(i)
                if i + 1 in t.anchors or i % max(1, t.fps // 4) == 0:
                    line(page, (a, 101), (a, 429), GOLD if i + 1 in t.cuts else (78, 68, 55))
                if i % (max(1, round(32 / width))) == 0:
                    text(page, i + 1, a, 119, PALE, 0.38)
            for j, p in enumerate(("right_arm", "left_arm", "right_leg", "left_leg", "torso")):
                y = 173 + 56 * j
                text(page, p.replace("_", " "), 21, y - 9, PALE, 0.47)
                line(page, (150, y), (1320, y), (78, 68, 55))
                curves = []
                for data in (t.raw[role], rows):
                    v = np.array([tip(a[p], p) for a in data[: t.n]])
                    curves.append(np.linalg.norm(np.diff(v, axis=0, prepend=v[:1]), axis=1)[ticks])
                m = max(float(np.max(curves)), 0.01)
                for layer, q in enumerate(curves):
                    pts = np.array(
                        [(x(i) + width * 0.45, y - 36 * a / m) for a, i in zip(q, ticks)], np.int32
                    )
                    cv2.polylines(
                        page,
                        [pts],
                        False,
                        DIM if not layer else TRACKS[j % 4],
                        1 if not layer else 2,
                        cv2.LINE_AA,
                    )
                text(page, f"{m:.2f}", 92, y - 9, DIM, 0.37)
            text(
                page,
                "Tip distance per tick in studs. Each row scales to its peak. Grey = continuous. Colour = exposed. Gold line = cut.",
                20,
                458,
                PALE,
                0.5,
            )
            image(folder / f"spacing-{role}-{k // 96 + 1:02}.png", page)


def pair(a, label):
    bar = blank(a.shape[1], 28)
    text(bar, label, 9, 20, PALE, 0.46)
    return np.vstack((a, bar))


def ref_for(t, source, f, video=False):
    if not source:
        return
    root, src = source
    beat = next((b for b in t.beats if b["frame"] == f and ("panel" in b or "ref" in b)), {})
    if "panel" in beat and not video:
        i = beat["panel"]
        return root / src["stills"][i - 1]["panel"], f"PANEL {i}"
    if "clip" not in src:
        return
    if t.data["source"].get("use", "match") == "match":
        i = f
    elif "ref" in beat:
        i = beat["ref"]
    else:
        return
    return root / "ref" / f"{i:04}.jpg", f"REF {i:04}"


def mark_targets(stats, f, a, b):
    for match in stats["screen"]:
        if match["frame"] != f:
            continue
        for img in (a, b):
            h, w = img.shape[:2]
            x, y = map(round, np.array(match["target"]) * (w, h))
            cv2.drawMarker(img, (x, y), INK, cv2.MARKER_CROSS, max(14, h // 24), 5, cv2.LINE_AA)
            cv2.drawMarker(img, (x, y), GOLD, cv2.MARKER_CROSS, max(14, h // 24), 2, cv2.LINE_AA)
        end = tuple(np.clip(np.rint(np.array(match["actual"]) * (w, h)), -50000, 50000).astype(int))
        line(b, (x, y), end, MINT, 2)
        cv2.circle(b, end, max(5, h // 56), INK, 4, cv2.LINE_AA)
        cv2.circle(b, end, max(5, h // 56), MINT, 2, cv2.LINE_AA)
    return a, b


def arcs(folder, t, rec):
    """Where the audience sees each endpoint. Never draw lines between different shots."""
    cuts = sorted(t.cuts) + [t.n + 1]
    spans = []
    length = max(12, min(48, t.fps))
    for start, end in zip(cuts, cuts[1:]):
        for f in range(start, end, length):
            spans.append((f, min(f + length - 1, end - 1)))
    size = dimensions(t.aspect, 460 if t.aspect >= 1 else 388)
    w, h = size
    cell = max(303, w)

    # Track the working tip, which can swing much further than a held prop's centre.
    tips = {c["via"]: c["a_offset"] for c in t.contacts if "via" in c and "a_offset" in c}

    def path(img, ref, lo, hi, ink):
        prev = None
        for f in range(lo, hi + 1):
            xyz = point(t.objects[ref][f - 1], tips[ref]) if ref in tips else t.pose(ref, f - 1)
            u, v, z = project(*t.camera[f - 1], t.aspect, xyz)
            if z <= 0.05 or max(abs(u), abs(v)) > 4:
                prev = None
                continue
            cur = (round(w * u), round(h * v))
            if prev:
                line(img, prev, cur, INK, 4)
                line(img, prev, cur, ink, 2)
            prev = cur
            if f in (lo, hi) or f in t.anchors:
                cv2.circle(img, cur, 6, INK, -1, cv2.LINE_AA)
                cv2.circle(img, cur, 4, GOLD if f in t.anchors else ink, -1, cv2.LINE_AA)
                if f == hi:
                    cv2.circle(img, cur, 2, INK, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, cur, 2, INK, -1, cv2.LINE_AA)

    for role in t.actors:

        def row(interval):
            lo, hi = interval
            base = draw(t, rec, (lo + hi) // 2 - 1, size, silhouette=True)
            ghost = cv2.addWeighted(base, 0.19, blank(w, h, (224, 233, 232)), 0.81, 0.0)
            panels = []
            for targets in (
                (role + ".right_arm", role + ".left_arm"),
                (role + ".right_leg", role + ".left_leg"),
                (role + ".torso", *tips, *(p for p in t.props if p not in tips)),
            ):
                pane = ghost.copy()
                for j, ref in enumerate(targets):
                    path(pane, ref, lo, hi, TRACKS[j % 4])
                header = blank(cell, 28)
                text(header, f"F{lo} - {hi}", 8, 19, PALE, 0.46)
                for j, name in enumerate(targets[:2]):
                    text(
                        header,
                        name[:8] + " tip"
                        if name in tips
                        else name.split(".")[-1].replace("_", " ")[:12],
                        109 + j * (cell - 111) // 2,
                        19,
                        TRACKS[j],
                        0.46,
                    )
                panels.append(np.vstack((header, pad(pane, cell, h))))
            return np.hstack(panels)

        board(
            folder,
            "arcs-" + role,
            [
                (role + "   /   SCREEN PATHS", 0),
                ("GOLD = PROTECTED", cell),
                ("RING = END", cell * 2),
            ],
            spans,
            row,
            4 if h < 300 else 3,
        )


def make(folder, t, rec, stats, source=None, encode=True, rendered=None):
    folder.mkdir(exist_ok=True)
    from motion_review import review

    record_paths(folder, t)
    review(t, folder=folder)
    frames = guide(t, stats)

    def views(f, actor):
        i = f - 1
        center = t.poses[actor][i]["torso"][:3, 3] + (0, 0, -0.25)
        origin = t.actors[actor].stage

        def inspect(delta):
            cam = camera(np.r_[center + origin[:3, :3] @ delta, center, 38.0, 0.0])
            return draw(t, rec, i, (width, height), view=cam, focus=actor)

        side = inspect((10, 0, 0.3))
        back = inspect((-4, -9, 1.5))
        tag = blank(74, height)
        text(tag, f"F{f:03}", 9, 27, MINT, 0.49)
        if f in t.cuts:
            text(tag, "CUT", 9, 47, GOLD, 0.45)
        if f in t.anchors:
            text(tag, "PIN", 9, 68, PALE, 0.41)
        return tag, side, back

    def row(f):
        i = f - 1
        tag, side, back = views(f, next(iter(t.actors)))
        show = draw(t, rec, i, dimensions(t.aspect, 400))
        if rendered:
            show = cv2.imread(str(rendered / f"{f:04}.png"))
        return np.hstack(
            (
                tag,
                pad(show, width, height),
                pad(draw(t, rec, i, dimensions(t.aspect, 400), silhouette=True), width, height),
                side,
                back,
            )
        )

    width, height = (315, 179) if t.aspect >= 1 else (235, 298)
    board(
        folder,
        "poses",
        [
            ("F", 0),
            ("BEAUTY" if rendered else "FINAL LENS", 74),
            ("SILHOUETTE", 74 + width),
            ("SIDE", 74 + 2 * width),
            ("GAME VIEW", 74 + 3 * width),
        ],
        frames,
        row,
        5 if height > 200 else 7,
    )
    for role in list(t.actors)[1:]:
        board(
            folder,
            "poses-" + role,
            [("F", 0), (role + " / SIDE", 74), ("GAME VIEW", 74 + width)],
            frames,
            lambda f: np.hstack(views(f, role)),
            5 if height > 200 else 7,
        )
    arcs(folder, t, rec)
    compare = [f for f in frames if ref_for(t, source, f)]

    def ref_row(f):
        path, label = ref_for(t, source, f)
        a = cv2.imread(str(path))
        b = draw(t, rec, f - 1, dimensions(t.aspect, 550))
        if rendered:
            b = cv2.imread(str(rendered / f"{f:04}.png"))
        a, b = mark_targets(stats, f, a, b)
        return np.hstack((pair(pad(a, 524, 295), label), pair(pad(b, 524, 295), f"POSE {f:04}")))

    if compare:
        board(folder, "compare", [("REFERENCE", 0), ("DELIVERY", 524)], compare, ref_row, 4)
    if source:
        from tracking import trace

        tracked = trace(t, source)
        if tracked:
            write(folder / "tracking.json", tracked)
            peaks = tracked["peaks"]

            def tracked_row(peak):
                f = peak["frame"]
                root, _ = source
                a = cv2.imread(str(root / "ref" / f"{f:04}.jpg"))
                b = (
                    cv2.imread(str(rendered / f"{f:04}.png"))
                    if rendered
                    else draw(t, rec, f - 1, dimensions(t.aspect, 550))
                )
                a, b = mark_targets({"screen": [peak]}, f, a, b)
                left = f"F{f:04}  {peak['part']}   estimated"
                right = f"F{f:04}  offset {100 * peak['errorInFrameHeights']:.1f}% of height"
                return np.hstack((pair(pad(a, 524, 295), left), pair(pad(b, 524, 295), right)))

            if peaks:
                board(
                    folder,
                    "tracked",
                    [("ESTIMATE / CHECK BY EYE", 0), ("DELIVERY", 524)],
                    peaks[:12],
                    tracked_row,
                    4,
                )
            hits = [
                f"{p['part']} F{p['frame']}" for p in peaks if p["errorInFrameHeights"] > p["limit"]
            ]
            print(
                "Between measured points:",
                len(tracked["samples"]),
                "estimates,",
                len(tracked["skipped"]),
                "intervals skipped.",
            )
            if hits:
                print(
                    "Compare suspected path differences by eye before changing the pose:",
                    ", ".join(hits[:12]),
                )
    if source:
        from reference_errors import portable

        portable(source, t, folder)
    if not encode:
        return
    w, h = dimensions(t.aspect, 720)
    src_ok = bool(source and t.data["source"].get("use", "match") == "match")
    play = Movie(folder / "playblast.mp4", (w, h), t.fps)
    wide = t.aspect < 1.55
    # Vertical pairing lets both widescreen views keep their native aspect.
    size = (w * 2, h + 28) if wide else (w, 2 * (h + 28))

    def split(a, b):
        return np.hstack((a, b)) if wide else np.vstack((a, b))

    comp = Movie(folder / "timing.mp4", size, t.fps)
    study = Movie(folder / "reference.mp4", size, t.fps) if src_ok else None
    blocked = Movie(folder / "blocking.mp4", (w, h), t.fps)
    try:
        for i in range(t.n):
            f = i + 1
            a = draw(t, rec, i, (w, h))
            b = draw(t, rec, i, (w, h), "smooth")
            c = draw(t, rec, i, (w, h), "blocked")
            play.add(a)
            blocked.add(c)
            tag = "  ".join(r[:10] + " " + str(t.sources[r][i]) for r in t.spec)
            held = pair(a, f"F{f:04}    EXPOSED    " + tag)
            comp.add(split(pair(b, f"F{f:04}    CONTINUOUS"), held))
            if study:
                file, label = ref_for(t, source, f, video=True)
                d = pad(cv2.imread(str(file)), w, h)
                if rendered:
                    held = pair(
                        pad(cv2.imread(str(rendered / f"{f:04}.png")), w, h), f"DELIVERY    F{f:04}"
                    )
                study.add(split(pair(d, label), held))
    finally:
        for p in (play, comp, study, blocked):
            if p:
                p.close()
