"""Feed exposed poses to the shared motion checks, independent of rendering."""

from pathlib import Path
import numpy as np
from mechanics import PARTS, analyze, camera_check, chart, check_beats


def review(t, report=None, folder=None):
    import optics

    cameras, fovs = zip(*t.camera)
    lens = optics.trace(cameras, fovs, t.cuts)
    if folder:
        optics.sheet(folder, lens, 1, t.fps)
    if report is not None:
        if any("locks" in s for s in t.shots):
            dense = [t.optical(i, q) for i in range(t.n - 1) for q in range(4)] + [t.camera[-1]]
            for at, message in optics.locked_errors(t.shots, *zip(*dense), samples=4):
                report.add("camera lock", "camera", at, message, True)
        from action_rules import split, planned, failures

        rules, checks = split(t.data.get("checks", []))
        if rules:
            results = planned(t)
            report.world = results
            for role, frame, why, hard in failures(results):
                report.add("world", role, frame, why, hard)
        if checks:
            actors = {
                name: {p: np.array([row[p] for row in rows]) for p in PARTS}
                for name, rows in t.poses.items()
            }
            targets = {name: np.asarray(poses)[:, :3, 3] for name, poses in t.objects.items()}
            targets["camera"] = np.asarray([m[:3, 3] for m, _ in t.camera])
            radii = {
                name: p["size"][0] * 0.5
                for name, p in t.props.items()
                if p.get("shape") == "sphere" and np.ptp(p["size"]) < 1e-6
            }
            for role, frame, why, error in check_beats(checks, actors, targets, radii=radii):
                report.add("story" if error else "gaze", role, frame, why, error)
        for kind, a, b, why in camera_check(cameras, t.cuts) + lens[1]:
            report.add(kind, "camera", b, why, False)
    free = {
        label: (
            np.asarray(poses)[:, :3, 3],
            [f in t.air[label] or f - 1 in t.air[label] for f in range(1, t.n + 1)],
        )
        for label, poses in t.objects.items()
        if t.air[label]
    }
    for name, rows in t.poses.items():
        actor = t.actors[name]
        if set(t.spec[name].get("mask", PARTS)) != set(PARTS):
            continue
        poses = {p: np.array([row[p] for row in rows]) for p in PARTS}
        stats, issues, trace = analyze(
            poses,
            t.fps,
            t.cuts,
            floor=actor.at[2],
            held=t.stepped[name],
            stride=actor.stride,
            free=free,
        )
        if report is not None:
            report.metrics[name]["mechanics"] = stats
            for kind, a, b, why in issues:
                for f in range(a, b + 1):
                    report.add(kind, name, f, why, False)
        if folder and (actor.stride or stats["flights"] or "gait" in stats):
            chart(Path(folder) / f"weight-{name}.png", trace, t.fps, 1, t.cuts)
