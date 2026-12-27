"""Bind a visual diagnosis and a keep or rollback decision to specific Blender pictures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import numpy as np

from direct_keys import fields, text
from reference_block import local, read, write
from retake import sha
from watch_views import signature


def match(folder, name, played):
    with (
        np.load(local(folder, name), allow_pickle=False) as older,
        np.load(played.folder / "played.npz", allow_pickle=False) as current,
    ):
        if set(older.files) != set(current.files):
            raise ValueError("Playback channels changed. Inspect this source again.")
        for k in older.files:
            x, y = older[k], current[k]
            tol = {"poses": 0.00015, "lens": 1e-5, "fov": 1e-4}.get(k, 1e-7)
            if x.shape != y.shape or not np.allclose(x, y, atol=tol, rtol=0):
                raise ValueError(f"Playback differs from the reviewed {k}. Inspect it again.")


def coverage(folder, timing, report):
    """Require all exposures in order, with original rate and three intervening samples."""
    import cv2

    folder = Path(folder).resolve(strict=True)
    n, fps = timing.get("frames"), timing.get("fps")
    if type(n) is not int or n < 1 or type(fps) not in (float, int) or not 0 < fps <= 1000:
        raise ValueError("Invalid delivery clock")
    if timing.get("evidence", report.get("guide")) != report.get("guide"):
        raise ValueError("The guide changed")
    if timing.get("draft_and_revision", bool(report.get("candidate"))) != bool(
        report.get("candidate")
    ):
        raise ValueError("The two playback views do not match the comparison")
    missing = timing.get("missing")
    if (
        not isinstance(missing, list)
        or any(type(i) is not int or not 1 <= i <= n for i in missing)
        or missing != sorted(set(missing))
    ):
        raise ValueError("Missing exposure list is invalid")
    from watch_focus import check_support

    files = {"timing.json"}
    if check_support(folder, timing, [report.get("role")], bool(report.get("candidate"))):
        files.add("support.json")

    def plates(items, prefix):
        result = []
        for i, page in enumerate(items, 1):
            name = f"{prefix}-{i:03d}.jpg"
            frames = page["frames"]
            if (
                page["file"] != name
                or not 1 <= len(frames) <= 6
                or any(type(f) is not int or not 1 <= f <= n for f in frames)
                or cv2.imread(str(local(folder, name))) is None
            ):
                raise ValueError("Incomplete or unreadable sequence")
            files.add(name)
            result.extend(frames)
        return result

    def movie(desc, name, expected):
        if desc["file"] != name or desc["count"] != expected:
            raise ValueError("Unexpected number of pictures")
        files.add(name)
        cap = cv2.VideoCapture(str(local(folder, name)))
        try:
            if (
                not cap.isOpened()
                or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected
                or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01
            ):
                raise ValueError("The movie clock changed")
        finally:
            cap.release()

    movie(timing["replay"], "replay.mp4", n)
    wide = plates(timing["overview"], "overview")
    if not wide or wide[0] != 1 or wide[-1] != n or sorted(set(wide)) != wide:
        raise ValueError("The overview must span the take in order")
    last = 0
    for i, window in enumerate(timing["windows"], 1):
        a, b = window["first"], window["last"]
        name = f"beat-{i:02d}"
        if type(a) is not int or type(b) is not int or not last < a <= b <= n:
            raise ValueError("Use separate consecutive beat windows")
        movie(window, name + ".mp4", 4 * (b - a) + 1)
        if plates(window["plates"], name) != list(range(a, b + 1)):
            raise ValueError("The frame strip missed or repeated an exposure")
        last = b
    if not last or files != {p.name for p in folder.iterdir()}:
        raise ValueError("Use the complete original watch folder")


def packet(where, source, digest, compare):
    if not where:
        raise ValueError("Use --review with the previously inspected --watch folder")
    folder = Path(where).resolve(strict=True)
    report = read(local(folder, "report.json"))
    timing = read(local(folder, "watch/timing.json"))
    if report.get("source") != source or timing.get("source") != source:
        raise ValueError("Review the current draft before editing")
    if not digest or digest != report.get("watch") or digest != signature(folder / "watch"):
        raise ValueError("The pictures or timing changed after review")
    if bool(report.get("trials")) != compare:
        raise ValueError("Use a draft review to propose and a comparison to decide")
    try:
        coverage(folder / "watch", timing, report)
    except (KeyError, TypeError, IndexError, FileNotFoundError) as err:
        raise ValueError("Review the complete replay and a consecutive beat") from err
    return folder, report, timing


def require_review(where, note, source, before, guide):
    folder, report, time = packet(where, source, note["watch"], False)
    if report["guide"] != guide:
        raise ValueError("Review and revise with the same guide")
    if time["frames"] != before.count or abs(time["fps"] - before.refs.fps) > 1e-6:
        raise ValueError("Review the matching source clock")
    a, e = int(note["from"]), int(note["to"])
    if not any(s["first"] <= a and e <= s["last"] for s in time["windows"]):
        raise ValueError("Inspect the whole proposed change with --watch --beats first")
    if any(a <= f <= e for f in time["missing"]):
        raise ValueError("Supply the missing source exposures before visual direction")
    match(folder, "before.npz", before)


def stamp(folder, report):
    """Do not open an edited .blend or execute any script from a review folder."""
    folder = Path(folder).resolve(strict=True)
    keys = ["direction.json", "before.npz"]
    if report.get("candidate"):
        keys.append("candidate.npz")
    files = {k: sha(local(folder, k)) for k in keys}
    record = {k: report[k] for k in ("watch", "source", "candidate", "trials")}
    blob = json.dumps([record, files], sort_keys=True, allow_nan=False)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


def decide(opts, p, dest, src, info):
    from direct_take import token, retain
    from direct_keys import apply, validate
    from direct_checks import compare
    from watch_motion import audit, shape

    if (
        opts.plan
        or opts.at
        or opts.movie
        or opts.watch
        or opts.beats
        or opts.box
        or opts.guide != "off"
    ):
        raise ValueError("Decide on an existing comparison without new rendering or plan options")
    decision = fields(
        read(opts.decision),
        "source watch comparison choice at_speed sequence verdict",
        "decision",
    )
    for k in ("at_speed", "sequence", "verdict"):
        text(decision.get(k), k)
    if decision.get("source") != src or decision.get("choice") not in ("draft", "revision"):
        raise ValueError("Choose draft or revision for the reviewed source")
    folder, report, timing = packet(opts.review, src, decision.get("watch"), True)
    key = stamp(folder, report)
    if key != decision.get("comparison") or key != report.get("comparison"):
        raise ValueError("Review and decide on the unchanged comparison")
    d = read(local(folder, "direction.json"))
    if "visual" not in d:
        raise ValueError("Expected a visual comparison")
    note = d["visual"]
    if not any(s["first"] <= note["from"] and note["to"] <= s["last"] for s in timing["windows"]):
        raise ValueError("The revision needs the whole edited interval")
    if any(note["from"] <= f <= note["to"] for f in timing["missing"]):
        raise ValueError("Inspect every revised exposure")
    if timing["frames"] != p.refs.n or abs(timing["fps"] - p.refs.fps) > 1.0e-6:
        raise ValueError("Choose a review on the delivery clock")
    use = decision["choice"] == "revision"
    if use and (not report["candidate"] or report["trials"][0]["rejected"]):
        raise ValueError("A rejected trial cannot replace the draft")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".decide-") as tmp:
        root = Path(tmp)
        retained = base = p.probe(root / "draft", p.plan)
        match(folder, "before.npz", base)
        plan = p.plan
        protected, goals, checked = validate(d, src, info, base)
        if use:
            edits = checked[0][2]
            plan = shape(p, apply(p, edits), edits, d)
            retained = p.probe(root / "chosen", plan)
            match(folder, "candidate.npz", retained)
            detail = {}
            errors = compare(base, retained, detail, edits, protected, goals)
            errors += audit(base, retained, d["visual"], detail)
            if errors or sha(retained.folder / p.file) != report["candidate"]:
                raise ValueError("Recreated take failed playback or no longer matches the proposal")
        out = root / "review"
        out.mkdir()
        retain(out / "take", p, retained, plan)
        write(out / "direction.json", d)
        write(out / "decision.json", decision)
        log = dict(
            source=src,
            choice=decision["choice"],
            comparison=key,
            watch=report["watch"],
            kept_sha256=sha(out / "take" / p.file),
            result=retained.summary(),
            needs_studio=True,
        )
        write(out / "report.json", log)
        if (
            token(p) != src
            or stamp(folder, report) != key
            or signature(folder / "watch") != report["watch"]
        ):
            raise ValueError("Source or comparison changed during selection")
        if dest.exists() or dest.is_symlink():
            raise ValueError("Choice output already exists")
        out.rename(dest)
    print(
        f"Kept the {decision['choice']} in {dest / 'take'}. Complete build, play and Studio checks before delivery."
    )
    return 0
