"""Synchronized source, cast and two fixed Blender views on the original clock."""

import html
import math
import cv2
import numpy as np

from reference_block import write
from space import PARTS, SIGN, SIZES, frame, project
from watch_views import label, read_frame, still, encode, signature, spans, ORANGE, TEAL, DARK


def windows(t, specs, extra):
    keys = {row["frame"] for row in t.data.get("beats", [])} | set(extra or ())
    keys.update(f for f, *_ in t.events)
    for c in t.contacts:
        keys.update((c.get("from", 1), c.get("to", c.get("from", 1))))
    if not specs:
        for a, b in zip(sorted(t.cuts), [*sorted(t.cuts)[1:], t.n + 1]):
            if not any(a <= f < b for f in keys):
                keys.add((a + b - 1) // 2)
    return [list(p) for p in spans(t.n, t.cuts, specs, keys, t.fps)]


def ticks(t, lo, hi):
    # Keep the last drawing on screen for its full display time. Never
    # interpolate the source into another exposure or into a different shot.
    return [min(4 * t.n - 4, i) for i in range(4 * (lo - 1), 4 * hi)]


def profile(cast, front):
    """Prefer a profile. Move it slightly when actors would exactly hide one another."""
    best = None
    d = front.copy()
    d[2] = 0
    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 0.1 else np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    for shift in (0, 15, -15, 24, -24, 33, -33, 42, -42):
        r = math.radians(shift)
        back = d * math.cos(r) + np.cross(up, d) * math.sin(r)
        x = np.cross(up, back)
        back = (back + 0.10 * up) / math.sqrt(1.01)
        rot = np.column_stack([x, np.cross(back, x), back])
        q = np.asarray(cast) @ rot[:, :2]
        lo, hi = np.min(q, axis=2), np.max(q, axis=2)
        area = np.prod(hi - lo, axis=-1)
        cost = 0.0
        for j in range(1, len(cast[0])):
            overlap = np.maximum(
                0.0,
                np.minimum(hi[:, j : j + 1], hi[:, :j]) - np.maximum(lo[:, j : j + 1], lo[:, :j]),
            )
            ratio = np.prod(overlap, axis=2) / np.minimum(area[:, j : j + 1], area[:, :j])
            cost += float(np.mean(ratio) + 0.35 * np.max(ratio))
        penalty = cost + abs(shift) / 145.0
        if best is None or penalty < best[0]:
            best = (penalty, rot)
    return best[1]


def setup(t, clips):
    focus = sorted(set(i for a, b in clips for i in ticks(t, a, b)))
    limits = []
    cast = []
    for i in sorted({q // 4 for q in focus}):
        group = []
        for role in t.spec:
            body = []
            for k in PARTS:
                m = t.poses[role][i][k]
                body.extend(m[:3, 3] + SIGN * (SIZES[k] * 0.5) @ m[:3, :3].T)
            limits.extend(body)
            group.append(body)
        cast.append(group)
        for name in t.props:
            m = t.objects[name][i]
            limits.extend(m[:3, 3] + SIGN * (np.asarray(t.props[name]["size"]) * 0.5) @ m[:3, :3].T)
    centre = (np.max(limits, axis=0) + np.min(limits, axis=0)) * 0.5
    views = {}
    for name, axes in (
        ("side", profile(cast, t.camera[focus[0] // 4][0][:3, 0])),
        ("top", np.eye(3)),
    ):
        r = np.asarray(axes)
        extent = np.ptp(np.asarray(limits) @ r, axis=0)
        size = 1.22 * max(4.0, extent[0], extent[1] * t.aspect) / min(1, t.aspect)
        mat = frame(centre + r[:, 2] * max(12, 2 * extent[2]), r)
        views[name] = dict(matrix=mat.tolist(), size=float(size))
    return views, focus


def project_points(view, tick, points, data, views):
    aspect = float(data["aspect"])
    if view == "shot":
        return project(data["lens"][tick], data["fov"][tick], aspect, points)
    camera = views[view]
    mat = np.array(camera["matrix"])
    p = (points - mat[:3, 3]) @ mat[:3, :3]
    w = camera["size"] * min(1.0, aspect)
    return np.column_stack([0.5 + p[:, 0] / w, 0.5 - p[:, 1] * aspect / w, -p[:, 2]])


def guide(tile, p, tick, view, views):
    """The portable .blend has empty prop controls. Show a labelled x-ray outline only."""
    if p.classic:
        return
    h, w = tile.shape[:2]
    for name, prop in p.take.props.items():
        m = p.data["prop." + name][tick]
        half = np.asarray(prop["size"]) * 0.5
        # Use a silhouette sampled on the evaluated sphere or the eight box corners.
        surface = SIGN
        if prop["shape"] == "sphere":
            u, v = np.meshgrid(
                np.linspace(0, 2 * math.pi, 22), np.linspace(-math.pi / 2, math.pi / 2, 12)
            )
            surface = np.column_stack(
                [
                    (np.cos(u) * np.cos(v)).ravel(),
                    (np.sin(u) * np.cos(v)).ravel(),
                    np.sin(v).ravel(),
                ]
            )
        points = np.vstack([np.zeros(3), [0, 1, 0], surface]) * half
        projected = project_points(view, tick, m[:3, 3] + points @ m[:3, :3].T, p.data, views)
        if np.min(projected[:, 2]) < 0.05:
            continue
        xy = projected[:, :2] * [w, h]
        if not np.isfinite(xy).all() or abs(xy).max() > 1.0e6:
            continue
        x, y = xy[0]
        points = np.rint(xy).astype(np.int32)
        hull = cv2.convexHull(points[2:])
        cv2.polylines(tile, [hull], True, ORANGE, 2, cv2.LINE_AA)
        cv2.line(tile, tuple(points[0]), tuple(points[1]), ORANGE, 2, cv2.LINE_AA)
        if 0 <= x < w and 0 <= y < h:
            cv2.putText(
                tile,
                name + " guide",
                (min(int(x) + 4, max(0, w - 85)), max(14, int(y) - 8)),
                0,
                0.38,
                ORANGE,
                1,
                cv2.LINE_AA,
            )


def detail_crop(p, q, who, w, h):
    raw = read_frame(p.folder / "plates" / f"shot-{q:06d}.png", w, h)
    parts = p.data["actor." + who][q]
    xyz = np.vstack(
        [m[:3, 3] + SIGN * (SIZES[k] * 0.5) @ m[:3, :3].T for m, k in zip(parts, PARTS)]
    )
    uv = project(p.data["lens"][q], p.data["fov"][q], float(p.data["aspect"]), xyz)
    vis = uv[uv[:, 2] > 0.05, :2]
    if not len(vis):
        return label(np.full_like(raw, DARK), f"{p.title}   {who} outside lens")
    lo = np.clip(np.min(vis, axis=0), 0, 1)
    hi = np.clip(np.max(vis, axis=0), 0, 1)
    if np.any(hi <= lo):
        return label(np.full_like(raw, DARK), f"{p.title}   {who} outside picture")
    factor = float(min(3.0, 0.94 / max(hi - lo)))
    # A lens crop shows which part changed. It never enters the measurements.
    mid = (lo + hi) * 0.5
    transform = np.array(
        [[factor, 0, w * (0.5 - factor * mid[0])], [0, factor, h * (0.5 - factor * mid[1])]]
    )
    tile = cv2.warpAffine(raw, transform, (w, h), borderValue=DARK)
    return label(tile, f"{p.title}   {who}   lens detail   F{q / 4 + 1:g}")


def page(path, names, actors, props, classic):
    # The page runs locally. No reference paths, scripts, tracking or remote dependencies.
    cards = []
    for title, name in names:
        cards.append(
            f'<section><h2>{html.escape(title)}</h2><video preload="metadata" controls playsinline muted src="{html.escape(name)}"></video></section>'
        )
    cast = ", ".join(html.escape(k) for k in actors)
    note = (
        "Orange wire outlines show prop guides through surfaces." if props and not classic else ""
    )
    (path / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Scene review</title><style>body{max-width:1220px;margin:4vw auto;padding:0 3vw;background:#121820;color:#edf5f4;font:16px/1.5 system-ui}"
        "h1{font-size:32px}h2{font-size:19px;color:#77ded0}video{width:100%;border-radius:8px;max-height:85vh;background:#0b121b}section{margin:2em auto 4em}</style>"
        "<h1>Scene review</h1><p>"
        + cast
        + "</p><p>The source holds on its recorded drawings. The lens shows the original rig. In the alternate views red marks each right arm and teal marks the left. "
        + note
        + " Check the original rig in Blender for surface detail and lighting.</p>"
        + '<p>The short lines in profile show the stage plane at each low block. Check the actual support, any steps and intended airtime against the reference. <a href="support.json" style="color:#77ded0">Inspect the measured intervals</a>.</p>'
        + "".join(cards)
        + "</html>",
        encoding="utf8",
    )


def make(out, group, refs, clips, views, token):
    from watch_focus import support_record, support_notes
    from watch_views import stage_guide

    output = out / "watch"
    output.mkdir()
    main = group[0]
    t = main.take

    def plane(p, who):
        return float(p.take.actors[who].at[2])

    support_notes(
        output,
        {
            p.title: {
                r: support_record(p.data["actor." + r], plane(p, r), p.take.cuts)
                for r in p.take.spec
            }
            for p in group
        },
        t.fps,
    )
    w = 2 * round(min(600.0, 364 * t.aspect) / 2)
    h = 2 * round(w / (2 * t.aspect))
    if min(w, h) < 32:
        raise ValueError("Use a readable aspect for scene review")
    # List the exposure actually available at each frame. Panels retain their
    # original frame number so an invented interval cannot count as evidence.
    available = sorted(refs)

    def reference(tick):
        f = tick // 4 + 1
        i = int(np.searchsorted(available, f, side="right")) - 1
        if i < 0:
            return label(np.full((h, w, 3), DARK, np.uint8), f"No source before F{available[0]}")
        at = available[i]
        return label(
            read_frame(refs[at], w, h),
            f"Source   F{at}"
            + ("   held" if tick % 4 or at != f else "")
            + f"    {(at - 1) / t.fps:.3f} s",
        )

    def shot(p, k, q):
        raw = read_frame(p.folder / "plates" / f"{k}-{q:06d}.png", w, h)
        guide(raw, p, q, k, views)
        name = {"shot": "Lens", "side": "Profile", "top": "Overhead"}[k]
        marks = ""
        if k == "side":
            readouts = []
            for r in p.take.spec:
                z = plane(p, r)
                block = p.data["actor." + r][q]
                text = stage_guide(raw, block, z, views[k]["matrix"], views[k]["size"], t.aspect)
                readouts.append(f"{r}  {text}")
            if len("   ".join(readouts)) <= max(40, w / 9):
                marks = "    " + "   ".join(readouts)
            else:
                marks = "    Actor planes    studs"
        return label(
            raw, f"{p.title}    {name}    F{1 + q / 4:g}" + marks, TEAL if p is main else ORANGE
        )

    def synced(q):
        return np.hstack([reference(q), *[shot(p, "shot", q) for p in group]])

    def detail(q):
        if len(group) == 1:
            return np.vstack([synced(q), np.hstack([shot(main, v, q) for v in ("side", "top")])])
        # Preserve the same actor scale in the two alternate views.
        return np.vstack(
            [
                synced(q),
                *[
                    np.hstack(
                        [
                            detail_crop(item, q, group[-1].who, w, h),
                            *[shot(p, v, q) for p in group],
                        ]
                    )
                    for item, v in zip(group, ("side", "top"))
                ],
            ]
        )

    native = encode(output / "realtime.mp4", t.fps, (synced(4 * i) for i in range(t.n)))
    if native != t.n:
        raise ValueError("Incomplete scene review")
    names = [(f"Full sequence at {t.fps} fps", "realtime.mp4")]
    entries = []
    for i, (lo, hi) in enumerate(clips, 1):
        stem = f"detail-{i:03d}-F{lo}-{hi}"
        sequence = ticks(t, lo, hi)
        filename = stem + ".mp4"
        count = encode(output / filename, t.fps, (detail(q) for q in sequence))
        if count != len(sequence):
            raise ValueError("Missing quarter-speed pictures")
        names.append((f"Frames {lo} to {hi} at quarter speed", filename))
        entries.append(dict(first=lo, last=hi, ticks=sequence, file=filename))
        for start in range(lo, hi + 1, 5):
            qs = [4 * (f - 1) for f in range(start, min(hi + 1, start + 5))]

            def strip(rows, tag):
                r = np.vstack([np.hstack(row) for row in rows])
                scale = min(1.0, (480 * len(qs)) / r.shape[1])
                if scale < 1:
                    r = cv2.resize(r, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                still(output / f"{stem}-{tag}-{start:05d}.jpg", r)

            strip(
                [[reference(q) for q in qs]] + [[shot(p, "shot", q) for q in qs] for p in group],
                "lens",
            )
            strip([[shot(p, v, q) for q in qs] for v in ("side", "top") for p in group], "world")
    page(output, names, t.spec, t.props, main.classic)
    write(
        output / "timing.json",
        dict(
            source=token,
            frames=t.n,
            fps=t.fps,
            cuts=sorted(t.cuts),
            subjects=list(t.spec),
            support="support.json",
            references=available,
            clips=entries,
            views=views,
            note="Ticks start at zero and each spans one quarter of one frame. A source or final exposure is held until the next drawing.",
        ),
    )
    return signature(output)
