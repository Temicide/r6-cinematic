"""Improve a freshly blocked take by replaying bounded edits in separate Blender processes."""

from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import shutil
import subprocess
import time

import numpy as np

from played_arc import Evidence, LIMBS, Playback, reject, spans


HERE = Path(__file__).resolve().parent


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Project:
    """Only probe a freshly generated scene matching the same local numeric controls."""

    def __init__(self, folder, scene=None):
        self.folder = folder.resolve()
        self.classic = scene is not None
        info = read(folder / "observations/points.json")
        report = read(folder / "observations/report.json")
        self.role = report["role"]
        if info["role"] != self.role or info.get("recording"):
            raise ValueError("Use measured blocking of a single actor")
        if self.classic:
            import candidate
            from r6 import binary

            self.file = "scene.py"
            self.plan = scene
            n, fps, aspect = scene["n"], scene["fps"], 16 / 9
            events = {int(f) for f, _ in scene["events"]}
            if candidate.script(**scene) != (folder / self.file).read_text(encoding="utf8"):
                raise ValueError("Keep the authored Classic scene")
            self.cmd = [
                binary("BLENDER"),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                str((self.folder / "cast.blend").resolve(strict=True)),
                "--python-exit-code",
                "1",
            ]
        else:
            from pipeline import isolated
            from take import Take

            self.file = "motion.json"
            self.plan = read(folder / self.file)
            t = Take(self.plan)
            if list(t.actors) != [self.role] or t.loop or t.actors[self.role].lag:
                raise ValueError("Use a single, measured source timeline")
            n, fps, aspect = t.n, t.fps, t.aspect
            events = {int(f) for f in self.plan.get("events", {})}
            events.update(int(b["frame"]) for b in self.plan.get("beats", []) if b.get("points"))
            self.cmd = isolated()
        self.refs = Evidence(info, report, n, aspect, fps, events)
        self.source = sha(self.folder / self.file)
        self.pin_notes = info.get("holds", [])

    def probe(self, folder, plan):
        folder.mkdir()
        if self.classic:
            import candidate

            (folder / self.file).write_text(candidate.script(**plan), encoding="utf8")
            issues = 0
            blend = folder / "played.blend"
        else:
            from take import Take
            from deliver import record
            from inspect_motion import judge

            t = Take(plan)
            issues = judge(t)["errors"]
            write(folder / self.file, plan)
            write(folder / "tracks.json", record(t))
            blend = folder / (t.name + ".blend")
        write(folder / "probe.json", dict(role=self.role, frames=self.refs.n, classic=self.classic))
        cmd = [*self.cmd, "--python", str(HERE / "playback_probe.py"), "--", str(folder)]
        log = folder / "blender.log"
        with log.open("wb") as out:
            process = subprocess.run(cmd, cwd=folder, stdout=out, stderr=out, timeout=900)
        if process.returncode or not blend.is_file() or not (folder / "played.npz").is_file():
            raise ValueError(
                "Blender could not sample the candidate\n" + log.read_text(errors="replace")[-1500:]
            )
        with np.load(folder / "played.npz", allow_pickle=False) as sampled:
            result = Playback(sampled, self.refs)
        result.plane = 0.0 if self.classic else float(t.actors[self.role].at[2])
        result.issues = issues
        result.folder = folder
        result.blend = blend
        return result


def diagnosis(b):
    from polish_moves import fault_map

    valid, _ = fault_map(b)

    def item(j):
        trouble = np.maximum(0, b.gaps[:, j] - 0.035)
        return dict(
            unreliable_or_held=spans(~b.refs.seen[:, j] | b.refs.lock[:, j]),
            suspect=spans(valid[:, j]),
            worst_distance=float(b.distance[:, j].max()),
            detached_at=(np.flatnonzero(trouble > 0) / b.grid + 1).tolist(),
            protected=spans(b.refs.lock[:, j]),
        )

    return {key: item(j) for j, key in enumerate(LIMBS)}


def refine(project, mode="agent", rounds=6, learned=None, box=(0.0, 0.0, 1.0, 1.0)):
    """Run on the temporary blocked candidate. Do not replace the original on disk until verified."""
    from polish_moves import apply, suggestions
    from review_arc import compare

    if mode not in ("agent", "m12", "both") or type(rounds) is not int or not 1 <= rounds <= 24:
        raise ValueError("Choose agent, m12 or both with 1 to 24 rounds")
    if mode != "agent" and learned is None:
        raise ValueError("M12 needs a verified local model")
    folder = project.folder
    root = folder / "refinement"
    if root.exists() or root.is_symlink():
        raise ValueError("Preserve the existing refinement journal")
    start = time.monotonic()
    cross = None
    if mode in ("agent", "both"):
        from alternate_view import Check

        cross = Check(folder, box)
    with TemporaryDirectory(dir=folder, prefix=".replay-") as temp:
        work = Path(temp)
        log = work / "result"
        log.mkdir()
        plan = project.plan
        base = best = project.probe(work / "initial", plan)
        if not np.isfinite(base.score):
            raise ValueError("Cannot score the original")
        report = dict(
            mode=mode,
            provenance="automatic proposals, paired Blender playback",
            source_sha256=project.source,
            observations_sha256=sha(folder / "observations/points.json"),
            role=project.role,
            held=project.pin_notes,
            original=base.summary(),
            findings=diagnosis(base),
            trials=[],
            accepted=0,
        )
        edits = set()
        for step in ["m12", "agent"] if mode == "both" else [mode]:
            tried = set()
            for _ in range(rounds):
                point = next(suggestions(best, project, step, tried, learned), None)
                if point is None:
                    break
                tag, changes = point
                kind, i, j = tag
                tried.add(tag)
                since = time.monotonic()
                key = str(len(report["trials"]) + 1)
                detail = dict(
                    method=kind,
                    part=LIMBS[j],
                    frames=[
                        min(k for k, _ in changes) + 1,
                        max(k for k, _ in changes) + (2 if kind == "bridge" else 1),
                    ],
                    peak=i + 1,
                    previous=best.score,
                    accepted=False,
                )
                report["trials"].append(detail)
                try:
                    candidate = apply(project, plan, best, tag, changes)
                    trial = project.probe(work / key, candidate)
                    detail["measured"] = trial.summary()
                    reason = reject(best, trial, changes)
                    if trial.issues > best.issues or trial.issues > base.issues:
                        reason = "New motion errors"
                    all_edits = edits | set(changes)
                    if not reason:
                        reason = reject(base, trial, all_edits)
                    if not reason and cross:
                        reason = cross.veto(best, trial, changes, detail)
                    if not reason:
                        plan, best = candidate, trial
                        edits = all_edits
                        report["accepted"] += 1
                        detail["accepted"] = True
                    else:
                        detail["rejected"] = reason
                except (ValueError, ArithmeticError) as exc:
                    detail["rejected"] = str(exc)[-520:]
                detail["seconds"] = round(time.monotonic() - since, 4)
        if cross:
            report["second_view_frames"] = len(cross.cache)
            if cross.reason:
                report["second_view_note"] = cross.reason
            if cross.cache:
                write(log / "second-view.json", cross.cache)
        if not project.classic:
            report["initial_errors"] = base.issues
            report["remaining_errors"] = best.issues
        report["best"] = best.summary()
        report["remaining"] = diagnosis(best)
        report["best_sha256"] = (
            sha(best.folder / project.file) if best is not base else project.source
        )
        report["comparison"] = compare(folder, log, base, best, report)
        shutil.copyfile(folder / project.file, log / ("before-" + project.file))
        shutil.copyfile(base.folder / "played.npz", log / "before.npz")
        shutil.copyfile(best.folder / "played.npz", log / "after.npz")
        shutil.copyfile(best.blend, log / "best.blend")
        report["seconds"] = round(time.monotonic() - start, 4)
        write(log / "report.json", report)
        if sha(folder / project.file) != project.source:
            raise ValueError("Keep the new edits made during playback")
        log.rename(root)
        if best is not base:
            os.replace(best.folder / project.file, folder / project.file)
            project.plan = plan
        return report


def finish(folder, opts, plan, observed, notes):
    """A missing Blender dependency can never erase a valid source solve."""
    mode = getattr(opts, "refinement", "auto")
    if mode == "off":
        return
    auto = mode == "auto"
    if auto:
        if (
            opts.recording
            or getattr(opts, "fast", False)
            or not plan["clip"]
            or not (opts.build or getattr(opts, "render", False))
            or len(observed) < 4
            or not any(d["method"] == "2d" for d in observed.values())
        ):
            return
        mode = "agent"
    if opts.recording or getattr(opts, "fast", False):
        raise ValueError("Playback refinement needs a measured source and a Blender build")
    try:
        project = Project(folder, plan.get("editable"))
        reader = None
        if mode in ("both", "m12"):
            from repair_net import Reader

            reader = Reader()
        from reference_block import box_arg

        report = refine(project, mode, getattr(opts, "rounds", 6), reader, box_arg(opts.box))
        if project.classic:
            plan["editable"] = project.plan
        notes.append(
            f"Playback retained {report['accepted']} of {len(report['trials'])} proposed edits. Review refinement/report.json and the matched frames."
        )
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        if not auto:
            raise ValueError(f"Could not complete playback refinement. {exc}") from exc
        notes.append(
            "Preserved the measured take. Playback refinement unavailable. " + str(exc)[-450:]
        )
