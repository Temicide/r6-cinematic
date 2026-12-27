"""Self-contained regression exercises. No game project, credentials or network required."""
# ruff: noqa: E402
# Resolve sibling modules in the isolated Blender or test process before importing them.

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
import numpy as np
from PIL import Image

from deliver import check_clip, check_kit, record, sha, stage
from fit_points import fit, mismatch
from inspect_motion import judge
from pipeline import guard, isolated, picture_check, plan, verify
from space import (
    LABEL,
    angle,
    frame,
    inverse,
    pack,
    point,
    project,
    relative,
    roblox,
)
from take import Take, load, write
from timing import Curve
from tracking import trace

BLENDER = "--blender" in sys.argv
MEDIA = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
LUNE = shutil.which("lune")


def example(name):
    return load(ROOT / "examples" / (name + ".json"))


def simple(n=12):
    return {
        "name": "Hello",
        "fps": 24,
        "frames": n,
        "actors": {
            "Lead": {
                "feet": "stand",
                "keys": {
                    "1": {"right_arm": [5, 6], "hip": 1.9},
                    str(n): {"right_arm": [93, 22]},
                },
            }
        },
        "beats": [{"frame": 3, "read": "The right arm begins to rise."}],
        "events": {"3": {"name": "Raise", "value": "Right"}},
    }


def fixture_story(folder, action="A steps forward and returns to rest."):
    import story

    f = story.init(folder)
    f.write_text("# Test\n\n## Story\n\n" + action + "\n")
    story.record(folder, "Private test reply")


def invoke(root, *args, fail=None):
    p = subprocess.run(
        [sys.executable, str(SCRIPTS / "r6.py"), *map(str, args)],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if (
        fail is None
        and p.returncode
        or fail is not None
        and (p.returncode == 0 or fail not in p.stdout)
    ):
        raise AssertionError(f"r6.py {args} -> {p.returncode}\n{p.stdout[-1500:]}")
    return p.stdout


def run_luau(t, folder, oracle_file):
    if not LUNE:
        return
    oracle = {
        "mode": t.mode,
        "loop": t.loop,
        "name": t.name,
        "samples": [],
        "paths": {},
    }
    if t.mode != "clip":
        for i in range(t.n):
            for u in (0, 0.5, 0.875):
                a, p, m, v = t.sample(i + u)
                oracle["samples"].append(
                    dict(
                        time=(i + u) / t.fps,
                        tick=i + 1,
                        actors={
                            r: {LABEL[k]: pack(roblox(x)) for k, x in row.items()}
                            for r, row in a.items()
                        },
                        props={r: pack(roblox(x)) for r, x in p.items()},
                        lens=pack(roblox(m, True)),
                        fov=v,
                    )
                )
    meta = load(folder / "exports.json")
    if t.mode != "scene":
        for r in t.spec:
            ref = inverse(t.roots[r][0])
            roots = t.roots[r] + ([t.origins[r][-1]] if t.loop else [])
            grips = []
            for prop, owners in t.holds.items():
                for i in range(t.n):
                    own = owners.get(i + 1)
                    if not own or own["part"].split(".")[0] != r:
                        grips.append([prop, i / t.fps])
                        continue
                    k = own["part"].split(".")[1]
                    other = owners.get((i + 1) % t.n + 1)
                    for u in (0, 0.5):
                        if u and (
                            i + 1 in t.air[prop]
                            or (
                                not t.stepped[r][i]
                                and (i < t.n - 1 or t.loop)
                                and (not other or own["part"] != other["part"])
                            )
                        ):
                            grips.append([prop, (i + u) / t.fps])
                        else:
                            actors, props, _, _ = t.sample(i + u)
                            grips.append(
                                [
                                    prop,
                                    (i + u) / t.fps,
                                    LABEL[k],
                                    pack(roblox(inverse(actors[r][k]) @ props[prop])),
                                ]
                            )
            oracle["paths"][r] = {
                "grips": grips,
                "keys": meta[r]["keyframes"],
                "samples": [pack(roblox(ref @ o)) for o in roots],
            }
    write(oracle_file, oracle)
    subprocess.run(
        [LUNE, "run", HERE / "player.luau", folder / meta["kit"], oracle_file],
        cwd=oracle_file.parent,
        check=True,
    )


def issues(t):
    return {a["kind"] for a in judge(t)["issues"]}


class Portable(unittest.TestCase):
    def test_published_endpoint_counts(self):
        """Reconstruct the denominators from each excerpt, including partly visible frames."""
        import re

        text = (ROOT / "references/human-benchmark.md").read_text(encoding="utf8")
        table = text.split("| Excerpt | Frames |", 1)[1].split("\n\n", 1)[0]
        rows = []
        for line in table.splitlines()[2:]:
            frames, torso, active, wrists, ankles, ends = row = [
                int(v) for v in line.strip("|").split("|")[1:]
            ]
            self.assertLessEqual(active, torso)
            self.assertLessEqual(torso, frames)
            self.assertEqual(wrists + ankles, ends)
            self.assertLessEqual(ends, 4 * active)
            rows.append(row)
        self.assertEqual(len(rows), 5)
        n, t, a, w, f, total = [sum(col) for col in zip(*rows)]
        for phrase in (
            f"{n} frames.",
            f"torso on {t} frames",
            f"{a} frames have at least one",
            f"{w} wrist and {f} ankle",
            f"{total} visible endpoints",
        ):
            self.assertIn(phrase, text)
        denominators = re.findall(
            r"(?:rose to |measured [0-9]+/[0-9]+ frames, )[0-9]+/([0-9]+)", text
        )
        self.assertEqual(denominators, [str(total)] * 2)

    @unittest.skipUnless(BLENDER, "use --blender to check rollback and anchor preservation")
    def test_edits_only_the_detached_arm_and_keeps_previous_take(self):
        from retake import Project, refine
        from played_arc import Playback, reject

        with tempfile.TemporaryDirectory() as x:
            folder = Path(x)
            data = simple(11)
            data["actors"]["Lead"]["keys"] = {
                "1": {"hip": 1.94, "right_arm": [0, 0, 0], "right_arm_shift": [0, 0, 0]},
                "4": {"right_arm_shift": [0, 0, 0]},
                "5": {"right_arm_shift": [0.18, 0, 0]},
                "6": {"right_arm_shift": [0, 0, 0]},
                "11": {"right_arm": [0, 0, 0]},
            }
            o = folder / "observations"
            o.mkdir()
            write(folder / "motion.json", data)
            write(
                o / "points.json",
                dict(
                    role="Lead",
                    cuts=[1],
                    pins=[3, 10],
                    frames={
                        str(f): dict(method="2d", uv={"neck": [0.5, 0.34], "hip": [0.5, 0.57]})
                        for f in range(1, 12)
                    },
                ),
            )
            write(o / "report.json", dict(role="Lead", support="stand"))
            p = Project(folder)
            result = refine(p, "agent", 3)
            r = folder / "refinement"
            self.assertEqual(result["initial_errors"], 1)
            self.assertEqual(result["remaining_errors"], 0)
            self.assertEqual(result["accepted"], 1)
            self.assertTrue((r / "best.blend").is_file())
            self.assertEqual(load(r / "before-motion.json"), data)
            self.assertLess(result["best"]["max_gap"], 0.001)
            with np.load(r / "before.npz") as before, np.load(r / "after.npz") as after:
                a, b = Playback(before, p.refs), Playback(after, p.refs)
                np.testing.assert_allclose(
                    a.world[:, [0, 1, 3, 4, 5]], b.world[:, [0, 1, 3, 4, 5]], atol=1.0e-5
                )
                np.testing.assert_allclose(a.p[[0, 2, 9, 10]], b.p[[0, 2, 9, 10]], atol=1.0e-5)
                edits = {(4, 0)}
                self.assertIsNone(reject(a, b, edits))
                b.world[0, 2, 0, 3] += 0.02
                self.assertEqual(reject(a, b, edits), "Protected pose moved")
                b.world[0, 2, 0, 3] -= 0.02
                b.all_lens[1, 1, 3] += 0.03
                self.assertEqual(reject(a, b, edits), "Lens changed")
            with self.assertRaisesRegex(ValueError, "journal"):
                refine(p, "agent", 3)

    @unittest.skipUnless(BLENDER, "use --blender for end-to-end art direction")
    def test_direct_replays_and_keeps_the_untouched_take(self):
        from direct_take import load as project, token
        from played_arc import Playback

        with tempfile.TemporaryDirectory() as x:
            root = Path(x)
            src = root / "start"
            o = src / "observations"
            o.mkdir(parents=True)
            fixture_story(src, "Keep both feet still as the right arm drops.")
            plan = simple(8)
            plan["actors"]["Lead"]["keys"] = {
                "1": {"hip": 1.94, "right_arm": [0, 0, 0], "right_arm_shift": [0, 0, 0]},
                "4": {"right_arm_shift": [0, 0, 0]},
                "5": {"right_arm_shift": [0.18, 0, 0]},
                "6": {"right_arm_shift": [0, 0, 0]},
                "8": {"right_arm": [0, 0, 0]},
            }
            write(src / "motion.json", plan)
            write(
                o / "points.json",
                dict(
                    role="Lead",
                    cuts=[1],
                    pins=[2],
                    frames={
                        str(f): dict(method="2d", uv={"neck": [0.5, 0.34], "hip": [0.5, 0.57]})
                        for f in range(1, 9)
                    },
                ),
            )
            write(o / "report.json", dict(role="Lead", support="stand"))
            p = project(src, False)
            invoke(root, "direct", src, "--out", "inspect", "--at", 5)
            review = root / "inspect"
            self.assertEqual(load(review / "index.json")["source"], token(p))
            from pose_reader import rows

            seq = list(rows(review, 4, 6, ["right_arm"]))
            self.assertEqual([s["frame"] for s in seq], [4, 5, 6])
            self.assertIsNone(seq[1]["parts"]["right_arm"]["guide_uv"])
            self.assertEqual(set(seq[0]["parts"]), {"right_arm"})
            self.assertGreater(
                seq[1]["parts"]["right_arm"]["seat"][0],
                seq[0]["parts"]["right_arm"]["seat"][0] + 0.1,
            )
            with self.assertRaises(ValueError):
                list(rows(review, 0, 8, None))
            with np.load(review / "before.npz", allow_pickle=False) as raw:
                a = Playback(raw, p.refs)
            with np.load(review / "trajectory.npz", allow_pickle=False) as motion:
                self.assertFalse(motion["valid"].any())
                self.assertEqual(motion["played"].shape, (8, 6, 4, 4))
                self.assertTrue(np.isnan(motion["guide_world"]).all())
            aim = a.xy[3, 0] / [p.refs.aspect, -1.0] + 0.5
            block = a.p[3, 2]
            chest = a.p[3, 0]
            seat = chest[:3, :3].T @ (block[:3, 3] + block[:3, 2] - chest[:3, 3])
            trial = dict(
                name="Return to socket",
                reason="The shoulder pulls apart during the recovery.",
                keys={
                    "5": dict(
                        lean=0.0,
                        right_arm=dict(seat=seat.tolist(), direction=(-block[:3, 2]).tolist()),
                    )
                },
            )
            bad = json.loads(json.dumps(trial))
            bad["keys"]["5"]["right_arm"]["seat"][0] += 0.6
            d = dict(
                source=token(p),
                intent="The arm settles while the feet stay planted.",
                protect=[4, 6],
                goals=[dict(frame=5, part="right_arm", at=aim.tolist())],
                trials=[bad, trial],
            )
            write(root / "choose.json", d)
            invoke(root, "direct", src, "--out", "review", "--plan", "choose.json")
            out = root / "review"
            result = load(out / "report.json")
            self.assertEqual(result["selected"], 2, result["trials"])
            self.assertIn("Detached block", result["trials"][0]["rejected"])
            self.assertLess(result["kept"]["error"], 0.0001)
            self.assertEqual(result["trials"][1]["changed_frames"], [5])
            self.assertEqual(load(src / "motion.json"), plan)
            self.assertTrue((out / "take/best.blend").is_file())
            if MEDIA:
                import cv2
                from watch_choice import packet, coverage, stamp

                # A moving dot represents the independent fixture exposure.
                (src / "ref").mkdir()
                for i in range(1, 9):
                    tile = np.zeros((200, 300, 3), np.uint8)
                    cv2.circle(tile, (20 * i, 64), 10, (220, 175, 102), -1)
                    self.assertTrue(cv2.imwrite(str(src / "ref" / f"{i:04d}.jpg"), tile))
                invoke(root, "direct", src, "--out", "watch", "--watch", "--beats", "3-7")
                w = root / "watch"
                first = load(w / "report.json")
                self.assertNotEqual(first["source"], d["source"])
                _, _, clock = packet(w, first["source"], first["watch"], False)
                self.assertEqual(clock["windows"][0]["count"], 17)
                self.assertEqual(clock["windows"][0]["plates"][0]["frames"], [3, 4, 5, 6, 7])
                for where, wrong in (("count", 16), ("file", "replay.mp4")):
                    bad_clock = copy.deepcopy(clock)
                    bad_clock["windows"][0][where] = wrong
                    with self.assertRaises(ValueError):
                        coverage(w / "watch", bad_clock, first)
                bad_clock = copy.deepcopy(clock)
                bad_clock["windows"][0]["plates"][0]["frames"][3] = 3
                with self.assertRaises(ValueError):
                    coverage(w / "watch", bad_clock, first)

                def visual_plan(item):
                    revision = copy.deepcopy(item)
                    del revision["keys"]["5"]["lean"]
                    return dict(
                        d,
                        source=first["source"],
                        trials=[revision],
                        visual=dict(
                            watch=first["watch"],
                            reference="The hand falls straight down.",
                            problem="On frame five the shoulder skips sideways.",
                            expected="Keep the shoulder in place and let the arm settle.",
                            anchors=[
                                dict(frame=4, reason="Starts at the socket."),
                                dict(frame=6, reason="Rest is correct."),
                            ],
                            uncertain=[],
                            channels=["right_arm"],
                            **{"from": 4, "to": 6},
                        ),
                    )

                write(root / "plan.json", visual_plan(trial))
                args = ["direct", src, "--review", w, "--watch", "--beats", "3-7"]
                invoke(root, *args, "--out", "show", "--plan", "plan.json")
                q = root / "show"
                comparison = load(q / "report.json")
                self.assertTrue(comparison["candidate"], comparison["trials"])
                self.assertEqual(stamp(q, comparison), comparison["comparison"])
                self.assertFalse((q / "take").exists())
                key = {k: comparison[k] for k in ["source", "comparison", "watch"]}
                decision = dict(
                    key,
                    choice="revision",
                    at_speed="The shoulder stays seated.",
                    sequence="Frames four through six keep the wrist underneath.",
                    verdict="The unwanted lateral skip is gone.",
                )
                choose = ["direct", src, "--review", q]
                write(root / "keep.json", decision)
                invoke(root, *choose, "--decision", "keep.json", "--out", "accepted")
                self.assertEqual(
                    load(root / "accepted/report.json")["kept_sha256"], comparison["candidate"]
                )
                write(
                    root / "decline.json",
                    dict(decision, choice="draft", verdict="Preserve the original."),
                )
                invoke(root, *choose, "--decision", "decline.json", "--out", "back")
                self.assertEqual(load(root / "back/take/motion.json"), plan)
                self.assertEqual(load(src / "motion.json"), plan)
                sheet = q / "watch" / "beat-01-001.jpg"
                sheet.write_bytes(sheet.read_bytes() + b"moved")
                invoke(
                    root,
                    *choose,
                    "--decision",
                    "keep.json",
                    "--out",
                    "stale",
                    fail="changed after review",
                )
                self.assertFalse((root / "stale").exists())
                write(root / "reject.json", visual_plan(bad))
                invoke(root, *args, "--out", "reject", "--plan", "reject.json")
                rejected = load(root / "reject/report.json")
                self.assertFalse(rejected["candidate"])
                write(root / "forced.json", dict(decision, **{k: rejected[k] for k in key}))
                invoke(
                    root,
                    "direct",
                    src,
                    "--review",
                    "reject",
                    "--decision",
                    "forced.json",
                    "--out",
                    "forced",
                    fail="rejected trial",
                )
                self.assertFalse((root / "forced").exists())
            self.assertNotEqual(token(project(out / "take", False)), d["source"])
            invoke(
                root,
                "direct",
                out / "take",
                "--out",
                "bad",
                "--plan",
                "choose.json",
                fail="Stale direction",
            )
            self.assertFalse((root / "bad").exists())
            invoke(root, "direct", src, "--out", "review", fail="new review folder")

    def test_split_stance_matches_the_replayed_feet(self):
        from body import Actor
        from seating import classic_pose

        feet = {
            "left_leg": {"at": [-1.46, 0], "out": 27},
            "right_leg": {"at": [1.46, 0], "out": 27},
        }
        actor = Actor("Lead", dict(keys={"1": {"hip": 1.85}}, feet=feet), 4, False, [])
        stock = classic_pose(dict(hip=1.85, lean=0, tilt=0, twist=0), feet)
        for part, held in actor.fixed.items():
            np.testing.assert_allclose(held[:3, 3], stock[part][0])
            np.testing.assert_allclose(held[:3, :3], stock[part][1])
        feet["left_leg"]["out"] = 78
        with self.assertRaisesRegex(ValueError, "spread"):
            Actor("Lead", dict(keys={"1": {"hip": 1.85}}, feet=feet), 4, False, [])

    def test_scores_consider_only_visible_pairs_and_the_original_clock(self):
        from measure_playback import project_take, score, NAMES
        from volleyball import labels, CASES

        actual = Take(simple())
        h = 900
        size = [round(h * actual.aspect), h]
        pts = project_take(actual, "Lead")
        data = dict(
            picture=size,
            fps=actual.fps,
            points=[{k: (h * p).tolist() for k, p in zip(NAMES, row)} for row in pts],
        )
        clean = score(actual, data)
        self.assertLess(clean["wrist"]["mean"], 1.0e-7)
        self.assertEqual(clean["ankle"]["count"], 2 * actual.n)
        data["points"][0].pop("right_ankle")
        result = score(actual, data)
        self.assertEqual(result["ankle"]["count"], 2 * actual.n - 1)
        self.assertEqual(result["arcStep"]["count"], 4 * (actual.n - 1) - 1)
        self.assertEqual(result["arcJitter"]["count"], 4 * (actual.n - 2) - 1)
        for change in (
            dict(fps=29),
            dict(points=data["points"][1:]),
            dict(picture=[4, 5]),
            dict(strike=["right_ankle", 1, 1, 3]),
            dict(stances=[("right", 1, 1)]),
        ):
            with self.assertRaises(ValueError):
                score(actual, {**data, **change})
        for name, case in CASES.items():
            left, top, right, bottom = case["crop"]
            dims = [2 * round(288 * (right - left) / (bottom - top)), 576]
            truth = labels(name, dims)
            self.assertEqual(len(case["ticks"]), len(truth["points"]))
            for row in truth["points"]:
                self.assertLessEqual(set(row), set(NAMES))
                self.assertTrue(
                    all(0 <= x <= dims[0] and 0 <= y <= dims[1] for x, y in row.values())
                )

    def setUp(self):
        td = tempfile.TemporaryDirectory(prefix="R6 test scene ")
        self.addCleanup(td.cleanup)
        self.work = Path(td.name)

    def test_examples(self):
        for p in sorted((ROOT / "examples").glob("*.json")):
            with self.subTest(p=p.stem):
                t = Take(load(p))
                q = judge(t)
                self.assertEqual(q["issues"], [])
                dest = self.work / p.stem
                tracks = record(t)
                info = stage(dest, t, tracks)
                for r in t.spec:
                    self.assertEqual(sum(n for f, n in t.spans[r]), t.n)
                    self.assertTrue(all(t.sources[r][f - 1] == f for f in t.actors[r].pins))
                    if t.mode != "scene":
                        self.assertLess(info[r]["maxMatrixError"], 0.00002)
                run_luau(t, dest, self.work / "test.json")

    def test_json_and_author_errors(self):
        p = self.work / "duplicate.json"
        p.write_text('{"frames":1,"frames":10}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load(p)
        for changes, msg in [
            ({"frame": 0}, "unknown field"),
            ({"source": None}, "source should be"),
            ({"frames": 11.5}, "integer"),
            (
                {"actors": {"R": {"keys": {"1": {"look": [1, float("nan"), 0]}}}}},
                "finite",
            ),
            (
                {"actors": {"R": {"keys": {"1": {"right_hand": [1, 2]}}}}},
                "unknown field",
            ),
            (
                {"events": {"1": [{"name": "Tap", "actor": "Lead"}, "Tap"]}},
                "Repeated event",
            ),
            ({"events": {"4": {"name": "Tap", "actor": "Others"}}}, "Unknown event"),
            ({"timing": [[1, 6, 2], [6, 12, 1]]}, "overlapping"),
            ({"timing": [[1, 6, [2, 3]]]}, "6 ticks"),
            ({"shots": [{"frame": 2, "keys": {}}]}, "begin at 1"),
            (
                {"shots": [{"frame": 1, "keys": {"1": [1, 2, 3, 1, 2, 3, 40, 0]}}]},
                "zero length",
            ),
            ({"beats": [{"frame": 2, "event": "Tap", "read": "Tap"}]}, "Missing event"),
            ({"name": "../outside"}, "identifier"),
        ]:
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, msg):
                Take(simple() | changes)

    def test_clocks_and_cuts(self):
        src = example("greeting")
        t = Take(src)
        self.assertEqual(judge(t)["metrics"]["Courier"]["exposures"], {"1": 43, "2": 10, "3": 3})
        for f in (16, 49):
            self.assertTrue(np.allclose(t.sample(f - 1.001)[2], t.camera[f - 2][0]))
            self.assertFalse(np.allclose(t.sample(f - 1)[2], t.camera[f - 2][0]))
        for cadence in ("ones", "twos", "threes", "smooth", "mixed"):
            s = Take(simple() | {"cadence": cadence, "pins": [4, 8, 11]})
            for f in [1, 3, 4, 8, 11, 12]:
                self.assertEqual(s.sources["Lead"][f - 1], f)
            self.assertEqual(s.stepped["Lead"][0], cadence != "smooth")
        s = Take(simple() | {"cadence": "smooth", "timing": [[1, 9, [3, 2, 1, 3]]]})
        self.assertEqual(s.sources["Lead"], [1, 1, 3, 4, 4, 6, 7, 7, 7, 10, 11, 12])
        self.assertFalse(s.stepped["Lead"][9])
        # Direction and frame are checked even for very short and fractional times.
        moved = s.sample(0.875)[0]["Lead"]
        self.assertTrue(np.allclose(moved["right_arm"], s.poses["Lead"][0]["right_arm"]))
        self.assertGreater(
            angle(s.sample(9.5)[0]["Lead"]["right_arm"], s.poses["Lead"][9]["right_arm"]),
            0.1,
        )
        c = Curve([(1, 1), (5, 6), (8, 3), (11, 3)])
        for f in np.arange(1, 11, 0.05):
            self.assertTrue(1 - 1.0e-6 <= c(f) <= 6.00001)

    def test_continuous_airtime_respects_both_stationary_feet_and_landing(self):
        from body import centre
        from space import LEGS, sole

        plan = simple(16)
        del plan["beats"], plan["events"]
        plan["actors"]["Lead"] = dict(
            plants=[
                {"part": leg, "at": [x, 0], "from": a, "to": b, "blend": 0}
                for leg, x in (("right_leg", 0.57), ("left_leg", -0.57))
                for a, b in [(1, 4), (13, 16)]
            ],
            flights=[{"from": 4, "to": 13, "height": 1.1}],
            keys={
                "1": {"hip": 1.88},
                "4": {"hip": 1.77},
                "5": {"right_leg": [18, 5], "left_leg": [-11, 2]},
                "8": {"right_leg": [-40, 6], "left_leg": [21, 9]},
                "12": {"right_leg": [8, 2], "left_leg": [12, 4]},
                "13": {"right_leg": [1, 1], "left_leg": [-3, 0], "hip": 1.83},
                "16": {"hip": 1.72},
            },
        )
        role = "Lead"
        smooth = Take(dict(plan, cadence="smooth"))
        automatic = Take(dict(plan, cadence="mixed"))
        pinned = Take(dict(plan, cadence="mixed", timing=[[12, 13, 1]]))
        exposed = Take(dict(plan, cadence="ones"))
        self.assertFalse(automatic.stepped[role][11])
        self.assertEqual(
            automatic.sources[role], [1, 1, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 16]
        )
        for i, source in enumerate(automatic.sources[role]):
            before, after = automatic.poses[role][i], exposed.poses[role][source - 1]
            for p in before:
                np.testing.assert_allclose(before[p], after[p], atol=1e-8)
        self.assertTrue(all(automatic.stepped[role][i] for i in range(4, 11)))
        for t in (pinned, exposed):
            self.assertTrue(t.stepped[role][11])
            self.assertIn("between floor", issues(t))
            self.assertGreater(judge(t)["errors"], 0)
        for t in (automatic, smooth):
            self.assertEqual(judge(t)["errors"], 0)
            self.assertNotIn("between floor", issues(t))
            for f in (1, 3.75, 4, 13, 13.5, 16):
                p = t.sample(f - 1)[0][role]
                for leg in LEGS:
                    self.assertAlmostEqual(sole(p[leg]), 0, places=6)
                    np.testing.assert_allclose(p[leg], t.poses[role][0][leg], atol=1.0e-7)
            for f in np.arange(4.125, 13, 0.125):
                p = t.sample(f - 1)[0][role]
                self.assertGreater(min(sole(p[leg]) for leg in LEGS), 0.0)
        for f in (4.25, 4.5, 4.75, 12.25, 12.5, 12.75):
            u = (f - 4) / 9
            base = centre(smooth.poses[role][3])
            end = centre(smooth.poses[role][12])
            expected = (1 - u) * base + u * end + [0, 0, 4 * u * (1 - u) * 1.1]
            np.testing.assert_allclose(centre(smooth.sample(f - 1)[0][role]), expected, atol=1.0e-6)
        # The next foot may be the penultimate drawing. A quarter-frame
        # probe alone would miss this dip at F11 + 15/16.
        earlier = copy.deepcopy(plan)
        act = earlier["actors"][role]
        act["flights"][0]["height"] = 0.62
        keys = act["keys"]
        keys["5"] = {"right_leg": [15, 0], "left_leg": [-15, 1]}
        keys["10"] = {"right_leg_shift": [0, 0, 0]}
        keys["11"] = {"right_leg_shift": [0, 0, -0.115]}
        keys["12"]["right_leg_shift"] = [0, 0, 0]
        exact = Take(dict(earlier, cadence="ones"))
        corrected = Take(dict(earlier, cadence="mixed"))
        self.assertFalse(corrected.stepped[role][10])
        self.assertEqual(judge(corrected)["errors"], 0)

        def lowest(t, u):
            return min(sole(t.sample(10 + u)[0][role][p]) for p in LEGS)

        self.assertGreater(lowest(exact, 0.75), 0.0)
        self.assertLess(lowest(exact, 15 / 16), -0.005)
        self.assertGreater(min(lowest(corrected, u / 16) for u in range(17)), 0.0)
        for k in (10, 11):
            for p in LEGS:
                np.testing.assert_allclose(
                    corrected.poses[role][k][p], exact.poses[role][k][p], atol=1.0e-8
                )

        # A held foot can be clear on the last quarter and clip immediately before a landing.
        old = example("flip")
        for f in ("33", "34", "35"):
            for side in ("left_leg_shift", "right_leg_shift"):
                old["actors"]["Jumper"]["keys"][f].pop(side, None)
        self.assertIn("between floor", issues(Take(old)))
        self.assertNotIn("between floor", issues(Take(example("flip"))))

    def test_flight_keeps_moving_through_holds(self):
        t = Take(example("flip"))
        r = "Jumper"
        largest = 0
        for i in range(14, 34):
            sample = t.sample(i + 0.875)[0][r]
            root = t.origins[r][i].copy()
            root[:3, 3] += 0.875 * (t.origins[r][i + 1] - root)[:3, 3]
            moved = np.linalg.norm(sample["torso"][:3, 3] - t.poses[r][i]["torso"][:3, 3])
            largest = max(moved, largest)
            for k, v in relative(t.poses[r][i], t.roots[r][i]).items():
                np.testing.assert_allclose(relative(sample, root)[k], v, atol=1e-6)
        self.assertAlmostEqual(
            largest,
            0.875 * np.linalg.norm(t.origins[r][34] - t.origins[r][33]),
            places=6,
        )
        bad = example("flip")
        bad["actors"][r]["feet"] = "stand"
        with self.assertRaises(ValueError):
            Take(bad)
        t.poses[r][24]["torso"][2, 3] += 1
        self.assertIn("arc", issues(t))

    def test_real_leg_and_pose_failures(self):
        bad = example("greeting")
        keys = bad["actors"]["Courier"]["keys"]
        for f, v in ((24, 2.02), (30, 1.98), (39, 2.03)):
            keys[str(f)]["hip"] = v
        q = judge(Take(bad))
        self.assertTrue(
            any(a <= 27 <= b for i in q["issues"] if i["kind"] == "hip" for a, b in i["frames"])
        )
        t = Take(simple())
        row = t.poses["Lead"][4]
        row["right_leg"][2, 3] -= 0.16
        row["left_arm"][0, 3] -= 1.4
        row["right_arm"][1, 1] *= 3
        t.sources["Lead"][2] = 1
        self.assertTrue({"plant", "floor", "joint", "shape", "timing"} <= issues(t))
        d = simple()
        d["actors"]["Lead"].update(at=[100, 0, 0, 0])
        self.assertIn("missing", issues(Take(d)))

    def test_grip_and_release(self):
        src = example("relay")
        t = Take(src)
        for f in (43, 44, 45, 46):
            for r in t.spec:
                self.assertEqual(t.sources[r][f - 1], f)
        t.objects["Core"][43] = frame((20, 0, 0))
        self.assertTrue({"grip", "handoff", "miss", "framing"} <= issues(t))
        d = copy.deepcopy(src)
        d["props"]["Core"]["mounts"][1]["from"] = 44
        with self.assertRaisesRegex(ValueError, "Overlapping owners"):
            Take(d)
        d = copy.deepcopy(src)
        d["contacts"][0]["solve"] = True
        with self.assertRaisesRegex(ValueError, "own mount"):
            Take(d)
        d = copy.deepcopy(src)
        d["contacts"][0]["to"] = 44
        d["contacts"][0].pop("event")
        self.assertIn("release", issues(Take(d)))
        # Two actors must acquire the same coupled drawing inside a sustained contact.
        d = simple()
        d["actors"]["Other"] = dict(
            at=[3, 0, 0, 0], feet="stand", cadence="ones", keys={"1": {"hip": 1.9}}
        )
        d["actors"]["Lead"]["cadence"] = "threes"
        d["contacts"] = [
            dict(
                a="Lead.right_arm",
                b="Other.left_arm",
                **{"from": 2, "to": 9, "visible": False},
            )
        ]
        t = Take(d)
        self.assertEqual(t.sources["Lead"][1:9], t.sources["Other"][1:9])

    def test_clearance_only_applies_outside_flight(self):
        from body import Actor, centre
        from space import sole

        actor = Actor(
            "R",
            {
                "keys": {"1": {"hip": 1.4, "right_clearance": 0.08, "left_clearance": 0}},
                "flights": [{"from": 3, "to": 9, "height": 1.25}],
            },
            12,
            False,
            [],
        )
        for f in (2, 3, 9, 10):
            q, _ = actor.evaluate(f)
            self.assertAlmostEqual(sole(q["right_leg"]), 0.08)
            self.assertAlmostEqual(sole(q["left_leg"]), 0.0)
        first = centre(actor.evaluate(3)[0])
        for f in (3.25, 4, 6, 8, 8.75):
            u = (f - 3) / 6
            q, _ = actor.evaluate(f)
            np.testing.assert_allclose(centre(q), first + [0, 0, 5 * u * (1 - u)], atol=1e-6)
            # A single mass-centre translation preserves the authored block arrangement.
            self.assertAlmostEqual(sole(q["right_leg"]), sole(q["left_leg"]))

    def test_free_flight_and_premature_catch(self):
        t = Take(example("trick"))
        a, b, h, _ = t.arcs["Token"][0]
        self.assertEqual((a, b), (20, 40))
        for u in np.arange(0, 1, 0.0125):
            props = t.sample(a - 1 + u * (b - a))[1]
            pos = (
                t.pose("Token", a - 1) * (1 - u)
                + t.pose("Token", b - 1) * u
                + (0, 0, 4 * h * u * (1 - u))
            )
            np.testing.assert_allclose(point(props["Token"]), pos, atol=1e-6)
        d = example("trick")
        prop = d["props"]["Token"]
        prop["mounts"][1]["offset"] = [0, 0, -0.32]
        d["actors"]["Magician"]["keys"]["38"]["left_arm"][0] = 108
        d["contacts"][1].pop("a_offset")
        d["contacts"][1]["offset"] = [0, 0, 0.32]
        self.assertIn("early catch", issues(Take(d)))
        prop["mounts"][0]["to"] = 21
        with self.assertRaisesRegex(ValueError, "held object"):
            Take(d)
        bad = Take(example("trick"))
        bad.objects["Token"][21][2, 3] += 0.15
        self.assertIn("flight", issues(bad))

    def test_body_and_prop_intersections(self):
        d = simple()
        d["actors"]["Opponent"] = copy.deepcopy(d["actors"]["Lead"])
        d["props"] = {"Hidden": {"size": [0.5, 0.5, 0.5], "keys": {"1": [0, 0, 3, 0, 0, 0]}}}
        self.assertTrue({"prop", "partners"} <= issues(Take(d)))
        d = example("groove")
        t = Take(d)
        self.assertNotIn("loop", issues(t))
        for part in ("left_leg", "right_leg"):
            np.testing.assert_allclose(
                t.raw["Dancer"][0][part], t.raw["Dancer"][-1][part], atol=1e-6
            )
        d["actors"]["Dancer"]["keys"]["1"]["left_clearance"] = -1
        with self.assertRaisesRegex(ValueError, "clearance"):
            Take(d)

    def test_stride_and_edited_leg(self):
        t = Take(example("dash"))
        r = "Scout"
        self.assertAlmostEqual(np.linalg.norm(t.origins[r][-1] - t.origins[r][0]), 8)
        t.edited = True
        self.assertEqual(len(record(t)["actors"][r]["stride"]["Right Leg"]), 36)
        self.assertEqual(record(t)["backdrop"][5:], [-8, 4])
        d = stage(self.work / "stride", t, record(t))
        self.assertLess(d[r]["supportBetweenKeys"], 0.005)
        t.poses[r][1]["right_leg"][0, 3] += 0.08
        self.assertIn("roll", issues(t))
        self.assertIn("travel", issues(Take(example("dash") | {"mode": "both"})))
        d = simple() | {"loop": True}
        d["actors"]["Lead"]["keys"]["13"] = {"right_arm": [41, 3]}
        self.assertIn("loop", issues(Take(d)))

    def test_individual_steps_and_fixed_camera(self):
        d = example("stop")
        t = Take(d)
        r = "Guide"
        a = t.actors[r]
        self.assertIsNone(a.stride.speed)
        self.assertAlmostEqual(
            np.linalg.norm(t.roots[r][0][:3, 3] - t.roots[r][-1][:3, 3]), 8.45, places=6
        )
        np.testing.assert_allclose(t.roots[r][28], t.roots[r][-1], atol=1e-7)
        worst = 0.0
        for time in np.arange(0, t.n, 0.125):
            body = t.sample(time)[0][r]
            for part in ("left_leg", "right_leg"):
                m = inverse(a.stage) @ body[part]
                worst = max(worst, a.stride.error(m, min(time + 1, t.n), part))
                if time >= 28:
                    np.testing.assert_allclose(body[part], t.poses[r][-1][part], atol=1e-6)
        self.assertLess(worst, 0.002)
        loose = copy.deepcopy(d)
        loose["shots"][0]["keys"]["1"] = [0, 14, 2.55, 0, 0, 2.55, 40.25, 0]
        self.assertIn("screen", issues(Take(loose)))
        old, new = self.work / "rough.json", self.work / "locked.json"
        write(old, loose)
        fit(old, new, "tripod")
        candidate = Take(load(new))
        self.assertEqual(judge(candidate)["issues"], [])
        self.assertEqual(list(candidate.shots[0]["keys"]), ["1"])
        self.assertEqual(candidate.spec, d["actors"])
        loose["shots"][0]["keys"]["20"] = [0, 14, 2.55, 1, 0, 2.55, 40, 0]
        write(old, loose)
        with self.assertRaisesRegex(ValueError, "moving lens"):
            fit(old, self.work / "other.json", "tripod")
        rows = d["actors"][r]["stride"]["steps"]
        rows[2]["from"] = 2
        with self.assertRaisesRegex(ValueError, "free drawing"):
            Take(d)
        rows[2]["from"] = 7
        rows[-1]["to"] = 36
        with self.assertRaisesRegex(ValueError, "landing contacts"):
            Take(d)

    def test_connected_contacts_and_changing_grip(self):
        d = simple(18)
        d["actors"]["Lead"]["cadence"] = "threes"
        for r, x, cadence in (("Other", 3, "threes"), ("Third", 6, "ones")):
            d["actors"][r] = dict(
                at=[x, 0, 0, 0], feet="stand", cadence=cadence, keys={"1": {"hip": 1.9}}
            )
        d["contacts"] = [
            {
                "a": r + ".right_arm",
                "b": q + ".left_arm",
                "from": 2,
                "to": 13,
                "visible": False,
                "solve": False,
            }
            for r, q in (("Lead", "Other"), ("Other", "Third"))
        ]
        t = Take(d)
        d["contacts"].reverse()
        self.assertEqual(t.sources, Take(d).sources)
        for r in t.actors:
            self.assertEqual(t.sources[r][1:13], list(range(2, 14)))
        d = simple(12) | {"cadence": "smooth"}
        d["props"] = {
            "Wand": {
                "size": [0.15, 0.15, 0.4],
                "mounts": [
                    {
                        "part": "Lead.right_arm",
                        "from": 1,
                        "to": 6,
                        "offset": [0, 0, -0.2],
                    },
                    {
                        "part": "Lead.right_arm",
                        "from": 7,
                        "to": 12,
                        "offset": [0, 0.2, -0.1],
                        "rotate": [0, 45, 0],
                    },
                ],
            }
        }
        t = Take(d)
        body, objects, _, _ = t.sample(5.5)
        rel = inverse(body["Lead"]["right_arm"]) @ objects["Wand"]
        np.testing.assert_allclose(point(rel), [0, 0.1, -1.15], atol=1e-6)
        stage(self.work / "grip", t, record(t))
        run_luau(t, self.work / "grip", self.work / "test.json")

    def test_tool_tip_and_approach(self):
        d = example("point")
        t = Take(d)

        def miss(tick):
            body, props, _, _ = t.sample(tick - 1)
            return np.linalg.norm(
                point(props["Blade"], (0, 0, -1.3)) - point(props["Beacon"], (0.43, 0, 0))
            )

        self.assertLess(max(miss(f) for f in np.arange(17, 18.001, 0.125)), 0.005)
        self.assertGreater(min(miss(16), miss(19)), 0.12)
        early = copy.deepcopy(d)
        # A missed centre by itself is no proof of separation.
        early["props"]["Beacon"]["keys"]["16"] = point(
            t.objects["Blade"][15], (0, 0, -1.3)
        ).tolist() + [0, 0, 0]
        self.assertIn("approach", issues(Take(early)))
        d["props"]["Blade"]["mounts"][0]["offset"][2] += 0.13
        self.assertIn("miss", issues(Take(d)))
        d["contacts"][0].update(solve=True, blend=1)
        self.assertNotIn("miss", issues(Take(d)))
        d["props"]["Blade"]["mounts"][0]["to"] = 17
        d["props"]["Blade"]["keys"] = {"18": [1, 2, 3, 0, 0, 0]}
        with self.assertRaisesRegex(ValueError, "must be mounted"):
            Take(d)
        d = example("point")
        c = d["contacts"][0]
        c["a_offset"][-1] = -1.45
        with self.assertRaisesRegex(ValueError, "outside Blade"):
            Take(d)
        d = simple()
        d["contacts"] = [
            {
                "a": "Lead.left_arm",
                "at": [-1.5, 0, 1.45],
                "from": 5,
                "to": 6,
                "approach": True,
                "release": True,
                "blend": 0,
            }
        ]
        t = Take(d)
        d["contacts"][0]["at"] = t.pose("Lead.left_arm", 3).tolist()
        self.assertTrue({"approach", "release"} <= issues(Take(d)))

    def test_reverse_angle_and_closed_stage(self):
        d = example("point")
        self.assertEqual(abs(record(Take(d))["backdrop"][3]), 180)
        d = simple()
        d["shots"] = [
            {"frame": 1, "keys": {"1": [0, 13, 3, 0, 0, 2.4, 33, 0]}},
            {"frame": 7, "keys": {"7": [0, -13, 3, 0, 0, 2.4, 33, 0]}},
        ]
        self.assertGreater(record(Take(d))["backdrop"][4], 5.35)
        d["shots"][0]["keys"]["1"][2] = -0.25
        self.assertIn("lens", issues(Take(d)))
        self.assertNotIn("lens", issues(Take(d | {"stage": "void"})))

    @unittest.skipUnless(
        BLENDER and MEDIA, "use --blender and FFmpeg to test actual rendered pixels"
    )
    def test_reverse_render_and_black_frames(self):
        d = simple(6) | {"stage": "dusk"}
        d["shots"] = [{"frame": 1, "keys": {"1": [0, -13, 3, 0, 0, 2.4, 33, 0]}}]
        src = self.work / "reverse.json"
        write(src, d)
        dest = self.work / "reverse build"
        invoke(
            self.work,
            "build",
            src,
            "--out",
            dest,
            "--render",
            "--width",
            360,
            "--samples",
            4,
            "--stills-only",
        )
        render = load(dest / "render-check.json")
        self.assertEqual(render["flatFrames"], [])
        self.assertGreater(render["minimumChannelRange"], 30)
        verify(dest, src)
        black = self.work / "blank.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=360x202:r=24",
                "-frames:v",
                "6",
                black,
            ],
            check=True,
        )
        with self.assertRaisesRegex(ValueError, "blank"):
            picture_check(black, Take(d))

    def test_angle_cut_or_foreground_motion(self):
        import cv2
        from study import index

        # A new view of the same two-tone wall. Its histogram changes only a little.
        # A changing patch in the middle must not imply a new camera angle.
        for name, delta, partial in (
            ("room", 48, False),
            ("quiet", 21, False),
            ("gesture", 48, True),
        ):
            folder = self.work / name
            (folder / "ref").mkdir(parents=True)
            grid = np.tile(np.arange(384) // 4, (216, 1))
            a = (48 + delta * (grid % 12 < 6)).astype(np.uint8)
            b = (48 + delta * ((grid + 4) % 12 < 8)).astype(np.uint8)
            if partial:
                b[:, :120] = a[:, :120]
                b[:, 264:] = a[:, 264:]
            for f in range(1, 13):
                cv2.imwrite(
                    str(folder / "ref" / f"{f:04d}.jpg"),
                    a if f < 7 else b,
                    [cv2.IMWRITE_JPEG_QUALITY, 100],
                )
            found = index(folder, {"fps": 24, "frames": 12, "start": 0})
            changes = load(folder / "out/changes.json")
            self.assertEqual(found, [7] if name == "room" else [], (name, changes))
            self.assertEqual(changes["check_angles"], [7] if name == "quiet" else [])
            self.assertEqual((folder / "out/angles-01.jpg").exists(), name == "quiet")

    def test_reference_points_per_shot(self):
        s = simple() | {"source": {"use": "match"}}
        lens = [2, 10, 3, 0, 0, 2, 43, 0]
        s["shots"] = [{"frame": f, "keys": {str(f): lens}} for f in (1, 7)]
        goal = Take(s)

        def measured(f, part):
            q = project(*goal.camera[f - 1], goal.aspect, goal.pose(part, f - 1))
            return {
                "frame": f,
                "points": {part: q[:2].tolist()},
                "read": "Compare gesture.",
            }

        s["beats"] = [measured(f, "Lead.head") for f in (1, 5, 7)] + [measured(10, "Lead.torso")]
        # Two different body parts are not two observations of the same point.
        q = judge(Take(s))
        hit = next(i for i in q["issues"] if i["kind"] == "reference")
        self.assertEqual(hit["frames"], [[7, 7]])
        self.assertNotIn("reference", issues(Take(s | {"source": {"use": "study"}})))
        s["beats"].append(measured(12, "Lead.head"))
        self.assertNotIn("reference", issues(Take(s)))

    def test_gameplay_mask_loses_action(self):
        s = simple()
        lead = s["actors"]["Lead"]
        lead["mask"] = ["left_arm"]
        q = judge(Take(s))
        hit = next(i for i in q["issues"] if i["kind"] == "mask")
        self.assertIn("right_arm", hit["detail"])
        self.assertEqual(hit["level"], "look")
        self.assertNotIn("mask", issues(Take(s | {"mode": "scene"})))
        lead["mask"] = ["right_arm"]
        self.assertNotIn("mask", issues(Take(s)))
        d = example("point")
        d["actors"]["Fencer"]["mask"] = ["head", "left_arm"]
        self.assertIn("masked contact", issues(Take(d)))

    def test_empty_insert_and_edge_closeup(self):
        s = simple()
        s["shots"] = [
            {"frame": f, "keys": {str(f): [x, 10, 3, x, 0, 3, 34, 0]}}
            for f, x in [(1, 0), (5, 30), (9, 0)]
        ]
        q = judge(Take(s))
        hit = next(i for i in q["issues"] if i["kind"] == "empty frame")
        self.assertEqual(hit["frames"], [[5, 8]])
        # The camera can cut to just the outer corner of a prop.
        s["props"] = {"Note": {"size": [1, 1, 1], "keys": {"1": [30, 0, 3, 0, 0, 0]}}}
        s["shots"][1]["keys"]["5"] = [30.44, 3, 3, 30.44, 0, 3, 3, 0]
        self.assertNotIn("empty frame", issues(Take(s)))

    def test_lens_clearance(self):
        from mechanics import near_lens

        s = simple()
        eye = Take(s).camera[0][0][:3, 3].tolist()
        for shape in ("sphere", "box", "cylinder"):
            s["props"] = {
                "Item": {
                    "shape": shape,
                    "size": [1, 1, 1],
                    "keys": {"1": [*eye, 0, 0, 0]},
                }
            }
            self.assertIn("lens clearance", issues(Take(s)))
        points = [[-3, 0, 0], [3, 0, 0]]
        self.assertEqual(near_lens(np.zeros((2, 3)), points, 0.5, []), [(0, 0.5)])
        self.assertEqual(near_lens(np.zeros((2, 3)), points, 0.5, [2]), [])
        self.assertEqual(near_lens(np.zeros((2, 3)), points, 0.5, [20], 19), [])

    def test_floor_under_rotated_props(self):
        s = simple()
        obj = {"size": [1, 1, 1], "keys": {"1": [3, 0, 0.5, 45, 20, 0]}}
        s["props"] = {"Object": obj}
        self.assertIn("prop floor", issues(Take(s)))
        self.assertNotIn("prop floor", issues(Take(s | {"stage": "void"})))
        obj["shape"] = "sphere"
        self.assertNotIn("prop floor", issues(Take(s)))
        obj["shape"] = "cylinder"
        self.assertIn("prop floor", issues(Take(s)))
        obj["keys"]["1"] = [3, 0, 0.5, 0, 90, 0]
        self.assertNotIn("prop floor", issues(Take(s)))
        obj["keys"]["5"] = [3, 0, -1, 0, 90, 0]
        self.assertIn("prop floor", issues(Take(s)))

    def test_actual_xml_mutations(self):
        s = simple()
        s["actors"]["Lead"]["mask"] = ["right_arm"]
        t = Take(s)
        game = self.work / "game"
        data = record(t)
        meta = stage(game, t, data)
        p = game / meta["Lead"]["file"]
        tree = ET.parse(p)
        self.assertEqual(len(tree.findall(".//Item[@class='Pose']")), meta["Lead"]["keyframes"] * 3)
        run_luau(t, game, self.work / "oracle.json")
        for k, value in (
            ("Time", "0.999"),
            ("Priority", "1000"),
            ("EasingDirection", "0"),
            ("EasingStyle", "0"),
            ("Weight", "1"),
            ("Value", "Left"),
            ("Loop", "true"),
        ):
            with self.subTest(field=k):
                tree = ET.parse(p)
                nodes = tree.findall(f".//Properties/*[@name='{k}']")
                node = nodes[2] if k.startswith("Easing") else nodes[0]
                node.text = value
                with self.assertRaises(ValueError):
                    check_clip(t, "Lead", p, tree.find("Item"))
        tree = ET.parse(p)
        tree.findall(".//CoordinateFrame/X")[2].text = ".3"
        with self.assertRaises(ValueError):
            check_clip(t, "Lead", p, tree.find("Item"))
        (game / "Clip.luau").write_text("return {}")
        with self.assertRaisesRegex(ValueError, "Loose"):
            check_kit(game, t, data, game / meta["kit"])

    def test_screen_fit(self):
        goal = Take(example("greeting"))
        f = 27
        marker = "Courier.right_arm"
        target = project(*goal.camera[f - 1], goal.aspect, goal.pose(marker, f - 1))[:2].tolist()
        for change in ("body", "lens"):
            d = copy.deepcopy(goal.data)
            d["beats"][1].update(points={marker: target}, tolerance=0.02)
            if change == "body":
                d["actors"]["Courier"]["keys"]["27"]["right_arm"] = [148, 41]
            else:
                d["shots"][1]["keys"]["16"][3] -= 2
            old = self.work / "source.json"
            new = self.work / (change + ".json")
            write(old, d)
            before = Take(d)
            self.assertIn("screen", issues(before))
            fit(old, new, change)
            after = Take(load(new))
            self.assertLess(mismatch(after, f, marker, target), 0.01)
            self.assertEqual(load(old), d)
            with self.assertRaises(ValueError):
                fit(old, new, change)

    def test_between_observations(self):
        # A high-contrast feature takes a detour and returns. Both key poses fit.
        from types import SimpleNamespace

        import cv2

        n = 11
        folder = self.work / "ref"
        folder.mkdir()
        w, h = 320, 180
        marks = [
            {"frame": x, "points": {"Lead.head": [0.5, 0.5]}, "tolerance": 0.015} for x in (1, n)
        ]
        d = SimpleNamespace(
            data={"source": {}},
            beats=marks,
            aspect=w / h,
            fps=24,
            cuts={1},
            camera=[(np.eye(4), 36)] * n,
            pose=lambda r, i: np.array([0.0, 0.0, -10.0]),
        )
        for f in range(1, n + 1):
            shift = 3 * (5 - abs(6 - f))
            pic = np.full((h, w), 75, np.uint8)
            cv2.rectangle(pic, (149 + shift, 80), (171 + shift, 100), 242, -1)
            cv2.line(pic, (152 + shift, 90), (168 + shift, 90), 27, 3)
            cv2.line(pic, (160 + shift, 84), (160 + shift, 96), 27, 2)
            cv2.imwrite(str(folder / f"{f:04d}.jpg"), pic)
        got = trace(d, (self.work, {}))
        self.assertEqual(len(got["samples"]), n - 2)
        self.assertEqual(got["peaks"][0]["frame"], 6)
        self.assertAlmostEqual(got["peaks"][0]["errorInFrameHeights"], 15 / h, delta=0.001)
        self.assertEqual(trace(d, (self.work, {"cuts": [6]}))["skipped"][0]["reason"], "cut")
        d.cuts.add(5)
        self.assertFalse(trace(d, (self.work, {}))["samples"])
        d.cuts.remove(5)
        cv2.imwrite(str(folder / "0005.jpg"), np.zeros_like(pic))
        self.assertFalse(trace(d, (self.work, {}))["samples"])
        d.data["source"] = {"use": "study"}
        self.assertIsNone(trace(d, (self.work, {})))

    def test_control_tangents_and_endpoints(self):
        d = simple(9) | {"cadence": "smooth"}
        a = d["actors"]["Lead"]
        a["keys"]["4"] = {"right_arm": [63, 10, 2], "hip": 1.70}
        a["keys"]["9"]["hip"] = 1.88
        a["tangents"] = {
            "right_arm": {"4": {"in": [16, 3, 0], "out": [3, 0, 0]}},
            "hip": {"4": {"in": -0.01, "out": 0.089}},
        }
        t = Take(d)
        c = t.actors["Lead"].curves["right_arm"]
        self.assertAlmostEqual((c(4) - c(3.99999))[0] / 1e-5, 16, places=3)
        self.assertAlmostEqual((c(4.00001) - c(4))[0] / 1e-5, 3, places=3)
        recorded = record(t)
        self.assertIn("curve", recorded["actors"]["Lead"])
        np.testing.assert_allclose(
            t.sample(3.5)[0]["Lead"]["right_arm"],
            t.actors["Lead"].evaluate(4.5)[0]["right_arm"],
            atol=1e-7,
        )
        held = Take(d | {"cadence": "threes"})
        self.assertNotIn("curve", record(held)["actors"]["Lead"])
        np.testing.assert_allclose(
            held.sample(3.9)[0]["Lead"]["right_arm"],
            held.poses["Lead"][3]["right_arm"],
            atol=1e-7,
        )
        for bad, pattern in [
            ({"hip": {"3": {"in": 1}}}, "before shaping"),
            ({"right_arm": {"4": {"out": 0}}}, "expected|numbers|values|array|list"),
            ({"hip": {"4": {"wrong": 0}}}, "unknown"),
        ]:
            a["tangents"] = bad
            with self.assertRaisesRegex(ValueError, pattern):
                Take(d)
        a["linear"] = ["hip"]
        a["tangents"] = {"hip": {"4": {"out": 0.3}}}
        with self.assertRaisesRegex(ValueError, "curved"):
            Take(d)

    def test_translate_blocks_without_resizing(self):
        from space import PARTS

        d = example("dash")
        r = "Scout"
        baseline = copy.deepcopy(d)
        for k in baseline["actors"][r]["keys"].values():
            for side in ("right", "left"):
                del k[side + "_elbow"]
        a, b = Take(d), Take(baseline)
        displacement = []
        for body, ref in zip(a.poses[r], b.poses[r]):
            for p in PARTS:
                np.testing.assert_allclose(body[p][:3, :3], ref[p][:3, :3], atol=1e-9)
                dv = float(np.linalg.norm(body[p][:3, 3] - ref[p][:3, 3]))
                if p.endswith("_arm"):
                    displacement.append(dv)
                else:
                    self.assertLess(dv, 1e-9)
        self.assertGreater(max(displacement), 0.50)
        self.assertLess(max(displacement), 1)
        a1 = example("dash")
        a1["actors"][r]["keys"]["1"]["left_knee"] = [10, 7, 0.7]
        with self.assertRaisesRegex(ValueError, "free leg"):
            Take(a1)
        k = d["actors"][r]["keys"]["1"]
        k["right_elbow"] = [2, 8, 1.1]
        with self.assertRaisesRegex(ValueError, "guide distance"):
            Take(d)

    def test_mechanics_for_walk_run_and_free_time(self):
        from mechanics import PARTS, analyze, camera_check
        from gait import gait

        for kind, rate in (("walk", 4), ("run", 16)):
            t = Take(gait(kind, speed=rate, fps=30, lead="left"))
            r = next(iter(t.actors))
            stats, issues, trace = analyze(
                {p: [m[p] for m in t.poses[r]] for p in PARTS},
                30,
                stride=t.actors[r].stride,
            )
            self.assertEqual(stats["gait"], kind)
            self.assertGreater(stats["supportContrast"], 0.025)
            self.assertEqual(issues, [])
            self.assertIn(0 if kind == "run" else 3, trace["support"])
        n = 26
        m = np.repeat(np.eye(4)[None], n, axis=0)
        m[:, 2, 3] = 3.0
        u = np.linspace(0, 1, n)
        m[:, 1, 3] = 6 * u
        points = m[:, :3, 3].copy()
        points[:, 1] = 6 * u**5
        # Move one airborne R6 as a unit. Overlaid shoulder and torso
        # centres are a separate malformed fixture which should be caught.
        flat = dict.fromkeys(PARTS, m)
        self.assertIn("shoulder", {e[0] for e in analyze(flat, 24)[1]})
        poses = {p: m.copy() for p in PARTS}
        poses["head"][:, 2, 3] += 1.5
        for side, sign in (("left", -1), ("right", 1)):
            poses[side + "_arm"][:, 0, 3] += 1.5 * sign
            poses[side + "_leg"][:, 0, 3] += 0.5 * sign
            poses[side + "_leg"][:, 2, 3] -= 1.7
        loose = np.arange(n) >= 2
        self.assertTrue(
            any(
                e[0] == "shared time"
                for e in analyze(poses, 24, [2, 25], free={"prop": (points, loose)})[1]
            )
        )
        self.assertFalse(analyze(poses, 24, [2, 25], free={"prop": (m[:, :3, 3], loose)})[1])
        held = np.ones(n, dtype=bool)
        self.assertFalse(analyze(poses, 24, held=held, free={"prop": (points, loose)})[1])
        cams = m.copy()
        cams[4:, 0, 3] = 8.0
        self.assertEqual(camera_check(cams, [])[0][:3], ("cut", 4, 5))
        self.assertFalse(camera_check(cams, [5]))

    @unittest.skipUnless(BLENDER, "add --blender to check the actual running loop")
    def test_stride_between_and_loop(self):
        source = load(HERE.parent / "examples" / "dash.json")
        job = self.work / "run"
        job.mkdir()
        write(job / "motion.json", source)
        invoke(self.work, "build", "run", "--stills-only")
        stats = load(job / "build" / source["name"] / "blender.json")
        self.assertEqual(stats["betweenPoseChecks"], stats["frameCount"] * 6 * 3)
        self.assertLess(stats["maxBetweenDifference"], 0.0001)
        self.assertLess(stats["maxLensDifference"], 0.0001)

    @unittest.skipUnless(BLENDER, "add --blender to check actual stock surfaces and handle edits")
    def test_native_handle_only_edit(self):
        root = self.work
        take = simple(8) | {"cadence": "smooth"}
        (root / "curve").mkdir()
        write(root / "curve" / "motion.json", take)
        invoke(root, "build", "curve", "--stills-only")
        dest = root / "curve/build/Hello"
        qa = load(dest / "blender.json")
        self.assertEqual((qa["nativeBlocks"], qa["visiblePoseChecks"]), (6, 48))
        self.assertEqual(qa["betweenPoseChecks"], 7 * 6 * 3)
        self.assertLess(qa["maxBetweenDifference"], 0.0005)
        scene = dest / "Hello.blend"
        code = """import bpy
from pathlib import Path
s=bpy.context.scene
assert len([o for o in s.objects if o.type=="MESH"])==6
assert len([i for i in bpy.data.images if i.packed_file])==1
rig=next(o for o in s.objects if o.get("r6_id")=="Lead")
ad=rig.animation_data
fc=ad.action.layers[0].strips[0].channelbag(ad.action_slot).fcurves
cur=next(c for c in fc if 'Right Arm' in c.data_path and c.data_path.endswith('.location') and c.array_index==0)
k=cur.keyframe_points[2]
assert k.interpolation=="BEZIER", k.interpolation
assert not any(c.data_path.endswith('.scale') for c in fc)
k.handle_right_type="FREE"
k.handle_right=(k.co.x+.333333,k.co.y+.08)
cur.update()
target=Path(bpy.data.filepath).parents[2]/'handles.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(target))
next(o for o in s.objects if o.get('r6_surface')=='Head').scale.x=1.02
bpy.ops.wm.save_as_mainfile(filepath=str(target.with_name('wrong.blend')))
"""
        subprocess.run(
            isolated(scene) + ["--python-expr", code],
            cwd=root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        invoke(
            root,
            "build",
            "curve",
            "--stills-only",
            "--edited",
            "curve/handles.blend",
            "--out",
            "edited",
        )
        edited, _, _ = verify(root / "edited", root / "curve")
        old = Take(take)
        for i in range(old.n):
            np.testing.assert_allclose(
                edited.poses["Lead"][i]["right_arm"],
                old.poses["Lead"][i]["right_arm"],
                atol=1e-5,
            )

        def at(t):
            return t.sample(2.5)[0]["Lead"]["right_arm"][:3, 3]

        self.assertGreater(np.linalg.norm(at(old) - at(edited)), 0.019)
        run_luau(edited, root / "edited/game", root / "handles.json")
        invoke(
            root,
            "build",
            "curve",
            "--stills-only",
            "--edited",
            "curve/wrong.blend",
            "--out",
            "bad",
            fail="resized original block",
        )

    def test_documented_workflow(self):
        text = (ROOT / "references/motion.md").read_text(encoding="utf-8")
        data = json.loads(text.split("```json", 1)[1].split("```", 1)[0])
        self.assertEqual(judge(Take(data))["issues"], [])
        timing = (ROOT / "references/timing.md").read_text(encoding="utf-8")
        sheet = json.loads(timing.split("```json", 1)[1].split("```", 1)[0])
        starts = Take(simple(36) | sheet).spans["Lead"]
        self.assertEqual([f for f, k in starts if 9 <= f <= 20], [9, 12, 14, 15, 16, 18])
        import re

        for page in ROOT.rglob("*.md"):
            for link in re.findall(r"\]\(([^)#]+)", page.read_text(encoding="utf8")):
                if link.startswith("https://"):
                    continue
                self.assertTrue((page.parent / link).exists(), f"Broken link {page.name} to {link}")

    @unittest.skipUnless(MEDIA, "FFmpeg and ffprobe required")
    def test_portrait_and_accent_clock(self):
        root = self.work
        src = r"aevalsrc=if(between(t\,0.2\,0.219)+between(t\,0.5\,0.519)+between(t\,0.8\,0.819)\,0.8*sin(2*PI*t*720)\,0):s=48000:d=1.001"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=teal:s=180x320:r=60000/1001:d=1.001",
                "-f",
                "lavfi",
                "-i",
                src,
                "-c:v",
                "libx264",
                "-c:a",
                "pcm_s16le",
                "sound.mov",
            ],
            cwd=root,
            check=True,
        )
        invoke(root, "study", "trial", "--clip", "sound.mov", "--audio")
        p = load(root / "trial/motion.json")
        self.assertEqual((p["fps"], p["frames"], p["aspect"]), (60, 60, 9 / 16))
        self.assertEqual(
            [v["frame"] for v in load(root / "trial/out/accents.json")["candidates"]],
            [13, 31, 49],
        )

    def test_story_first(self):
        import story

        root = self.work
        folder = root / "run path"
        invoke(root, "gait", "run", folder, fail="pending")
        invoke(root, "story", folder, "--agree", "yes", fail="actual beats")
        self.assertFalse((folder / "motion.json").exists())
        f = folder / "STORY.md"
        f.write_text("# Run\n\n## Story\n\nA runs forward from the middle of the line.\n")
        invoke(root, "story", folder, "--agree", "Fixture agreement")
        before = f.read_bytes()
        invoke(root, "gait", "run", folder)
        self.assertEqual(f.read_bytes(), before)
        self.assertIn("middle", story.require(folder))
        f.write_text(f.read_text().replace("middle", "right"))
        invoke(root, "build", folder, "--fast", fail="changed")
        f.unlink()
        invoke(root, "build", folder, "--fast", fail="Missing STORY.md")
        f.symlink_to(folder / "motion.json")
        invoke(root, "story", folder, fail="regular file")

    def test_neck_in_chest_space(self):
        from mechanics import check_beats, neck_bend
        from space import rx, rz

        chest = np.tile(np.eye(4), (3, 1, 1))
        head = chest.copy()
        for i in range(3):
            chest[i, :3, :3] = rx(30 * i)
            head[i, :3, :3] = chest[i, :3, :3] @ rz(25 * i) @ rx([0, 39, 71][i])
        self.assertTrue(np.allclose(neck_bend(chest, head), [0, 39, 71]))
        role = {"C": {"head": head, "torso": chest}}
        checks = [{"role": "C", "kind": "neck", "from": 1, "to": 3, "limit": 50}]
        self.assertEqual(check_beats(checks, role, {})[0][1], 3)
        self.assertFalse(check_beats(checks, {"C": {"head": chest, "torso": chest}}, {}))

    @unittest.skipUnless(BLENDER, "check actual Blender cuts")
    def test_bound_shots(self):
        job = self.work / "shots"
        job.mkdir()
        d = simple(12)
        a = [1, 10, 3, 0, 0, 2, 42, 0]
        b = [4, 11, 6, 0, 0, 2, 39, 3]
        d["shots"] = [
            {"frame": 1, "keys": {"1": a}, "locks": [[1, 6]]},
            {
                "frame": 7,
                "keys": {"7": b, "12": a},
                "tangents": {"7": {"out": [-0.24, 0, -0.13, 0, 0, 0, 0.3, 0]}},
            },
        ]
        write(job / "motion.json", d)
        invoke(self.work, "build", "shots", "--stills-only")
        dest = job / "build/Hello"
        self.assertLess(load(dest / "blender.json")["maxLensDifference"], 0.0001)
        code = """import bpy
s=bpy.context.scene
c=[o for o in s.objects if o.type=='CAMERA']
assert len(c)==2
assert {m.frame for m in s.timeline_markers if m.camera}=={1,7}
for a,b in [(7,7),(6,1),(1,1),(12,7)]:
 s.frame_set(a)
 assert s.camera.get('r6_shot')==b
s.frame_set(6,subframe=.75)
assert s.camera.get('r6_shot')==1
"""
        subprocess.run(
            isolated(dest / "Hello.blend") + ["--python-expr", code],
            cwd=self.work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        )

    def test_camera_hold_handles_and_boundaries(self):
        from optics import trace, locked_errors

        v = [1, 9, 4, 0, 0, 3, 38, 0]
        w = [5, 8, 4, 0, 0, 3, 32, 0]
        s = {
            "frame": 1,
            "keys": {"1": v, "4": v, "9": w, "12": w},
            "locks": [[1, 4], [9, 12]],
        }
        t = Take(simple() | {"shots": [s]})
        self.assertNotIn("camera lock", issues(t))
        s["locks"] = [[1, 6]]
        self.assertIn("camera lock", issues(Take(simple() | {"shots": [s]})))
        s["locks"] = [[1, 4]]
        s["tangents"] = {"1": {"out": [0.045, 0, 0, 0, 0, 0, 0, 0]}}
        self.assertIn("camera lock", issues(Take(simple() | {"shots": [s]})))
        s["tangents"] = {"5": {"in": [0] * 8}}
        with self.assertRaisesRegex(ValueError, "keyed point"):
            Take(simple() | {"shots": [s]})
        # A false move between *two equal integer keys* is still a moving hold.
        s["locks"] = [[1, 2]]
        s["keys"]["2"] = v
        s["tangents"] = {"1": {"out": [0.2, 0, 0, 0, 0, 0, 0, 0]}}
        self.assertIn("camera lock", issues(Take(simple() | {"shots": [s]})))
        m = np.tile(np.eye(4), (7, 1, 1))
        m[2, 0, 3] = 1
        f = [35, 35, 35, 35, 42, 35, 35]
        a, findings, _, _ = trace(m, f, [])
        self.assertTrue({"reversal", "zoom"} <= {v[0] for v in findings})
        shots, findings, speed, _ = trace(m, f, [3, 4, 5, 6])
        self.assertEqual(len(shots), 5)
        self.assertFalse(findings)
        self.assertTrue(np.allclose(speed, 0))
        with self.assertRaisesRegex(ValueError, "inside one shot"):
            locked_errors([{"frame": 1, "locks": [[1, 3]]}, {"frame": 3}], m, f)
        m[2, 0, 3] = 0
        m[:, 0, 3] = [0, 0.3, 0.6, 0.6, 0.9, 1.2, 1.5]
        self.assertIn("stall", [v[0] for v in trace(m, [35] * 7, [])[1]])

    def test_preimpact(self):
        from mechanics import check_beats, approach

        m = np.tile(np.eye(4), (4, 1, 1))
        actors = {"Lead": {"torso": m, "right_arm": m}}
        check = {
            "from": 1,
            "to": 4,
            "kind": "handoff",
            "role": "Lead",
            "part": "right_arm",
            "target": "Orb",
        }

        def check_path(x, z=-0.91):
            p = np.column_stack([x, [0] * 4, [z] * 4])
            return check_beats([check], actors, {"Orb": p}, radii={"Orb": 0.7})

        self.assertFalse(check_path([2.0, 1.7, 1.48, 1.26]))
        self.assertTrue(check_path([2.0, 1.7, 1.48, 1.26], z=0))
        self.assertTrue(check_path([2.0, 1.7, 1.48, 1.19]))
        self.assertTrue(check_path([2.0, 1.7, 1.28, 1.29]))
        self.assertTrue(check_path([2.1, 1.9, 1.7, 1.48]))
        self.assertFalse(check_path([22, 16, 9, 1.6]))
        p = np.array([[1, 0, -2.45], [1, 0, -2.28], [1, 0, -2.1], [1, 0, -1.99]])
        self.assertGreater(approach(m, p, 0.7)[1], 0)
        with self.assertRaisesRegex(ValueError, "round prop"):
            check_beats([check], actors, {"Orb": p})

    def test_story_direction_position_and_eyeline(self):
        from mechanics import direction_issue

        forward = np.tile([0.0, 1.0, 0.0], (5, 1))
        path = np.array([[0.0, y, 5.0] for y in (0.0, 0.0, -0.15, -0.3, -1.0)])
        self.assertIsNone(direction_issue(forward, path, -1))
        self.assertEqual(direction_issue(forward, path, 1)[0], 2)
        path[1, 1] = 0.2
        self.assertEqual(direction_issue(forward, path, -1)[0], 1)
        data = simple()
        check = dict(role="Lead", kind="x", target=0, limit=0.4, **{"from": 1, "to": 12})
        data["checks"] = [check]
        self.assertNotIn("story", issues(Take(data)))
        check.update(target=20)
        self.assertIn("story", issues(Take(data)))
        check.update(kind="gaze", target=[0, -20, 4], limit=25)
        self.assertIn("gaze", issues(Take(data)))
        check.update(target=[0, 20, 4])
        self.assertNotIn("gaze", issues(Take(data)))
        check.update(target="missing")
        with self.assertRaisesRegex(ValueError, "target"):
            issues(Take(data))

    def test_repeated_drawings_through_export(self):
        from benchmark import input_frames

        src = self.work / "fixture"
        input_frames(src, "greeting")
        sheet = [(2, 3), (4, 2), (7, 1), (9, 2), (10, 4), (12, 1), (13, 2), (14, 3)]
        pending = [((src / "ref" / f"{index:04d}.jpg").read_bytes(), n) for index, n in sheet]
        f = 1
        holds = []
        for binary, n in pending:
            if n > 1:
                holds.append([f, f + n - 1])
            for _ in range(n):
                (src / "ref" / f"{f:04d}.jpg").write_bytes(binary)
                f += 1
        for name in ("study.json", "motion.json"):
            data = load(src / name)
            data["frames"] = f - 1
            if name == "study.json":
                data["clip"].update(frames=f - 1, end=(f - 1) / data["fps"])
                data["cuts"] = []
            write(src / name, data)
        from reference_checks import sketch

        cues = {}
        first = 1
        for index, n in sheet:
            row = sketch()
            row["right_arm"][1][0] -= index * 0.006
            row["right_arm"][1][1] -= index * 0.005
            cues[str(first)] = row
            first += n
        path = src / "drawings.json"
        write(path, {"frames": cues, "holds": holds})
        invoke(
            self.work,
            "block",
            src,
            "--view",
            "front",
            "--support",
            "stand",
            "--marks",
            path,
            "--build" if BLENDER else "--fast",
        )
        work = src / "blocked"
        self.assertEqual(load(work / "observations/points.json")["holds"], holds)
        take, qa, _ = verify(work / "build/Recovered", work)
        self.assertFalse(qa["issues"])
        self.assertEqual(take.n, 18)
        for first, last in holds:
            for tick in range(first, last + 1):
                self.assertTrue(take.stepped["Lead"][tick - 1])
                for u in (0, 0.125, 0.5, 0.875):
                    sample = take.sample(tick - 1 + u)[0]["Lead"]
                    for name, expected in take.poses["Lead"][first - 1].items():
                        np.testing.assert_allclose(sample[name], expected, atol=2e-6)
        for f in (6, 13):
            self.assertFalse(take.stepped["Lead"][f - 1])
        if BLENDER:
            stats = load(work / "build/Recovered/blender.json")
            self.assertEqual(stats["betweenPoseChecks"], 17 * 18)
            self.assertLess(stats["maxBetweenDifference"], 0.0001)

    @unittest.skipUnless(MEDIA, "FFmpeg and ffprobe required")
    def test_exact_recording_roundtrip(self):
        from benchmark import run

        for case in ("greeting", "flip", "dash"):
            result = run(case, self.work / case)
            self.assertEqual(result["errors"], 0)
            self.assertEqual(result["observations"], result["frames"])
            for part in result["parts"].values():
                self.assertLess(part["max"], 1e-4)

    def test_one_command_clip_to_kit(self):
        from benchmark import input_frames, transforms

        root = self.work
        src = root / "fixture"
        known = input_frames(src, "greeting")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-framerate",
                "24",
                "-i",
                str(src / "ref/%04d.jpg"),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "mpeg4",
                "-q:v",
                "2",
                str(root / "wave.mp4"),
            ],
            check=True,
        )
        invoke(
            root,
            "study",
            "raw",
            "--clip",
            "wave.mp4",
            "--name",
            "Wave",
            "--story-text",
            "Stay planted and wave the right arm.",
            "--agree",
            "Test fixture only",
            "--recording",
            str(transforms(known, src)),
            "--fast",
        )
        work = root / "raw/blocked"
        folder = work / "build/Wave"
        take, qa, _ = verify(folder, work)
        self.assertEqual(known.cuts, take.cuts)
        self.assertEqual(qa["errors"], 0)
        self.assertTrue((folder / "game/Wave.kit.rbxmx").is_file())
        self.assertTrue((folder / "review/match-01.jpg").is_file())
        report = load(folder / "review/match.json")
        self.assertGreater(report["summary"]["right_wrist"]["compared"], 64)
        self.assertLess(report["summary"]["right_wrist"]["p90"], 0.0001)
        file = work / "observations/points.json"
        file.write_text(file.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            verify(folder, work)

    def test_build_release_and_preserve(self):
        root = self.work
        fixture_story(root / "new folder", "Loop the run on an even stride.")
        invoke(root, "example", "dash", "new folder")
        invoke(root, "example", "dash", "new folder", fail="fresh")
        folder = root / "new folder"
        invoke(root, "build", folder, "--fast", "--stills-only")
        build = folder / "build/Dash"
        invoke(root, "verify", build, "--source", folder)
        from stock import MissingPreview, original

        try:
            original()
        except MissingPreview as err:
            preview = False
            invoke(root, "lab", "trial.rbxlx", build, fail=str(err))
            self.assertFalse((root / "trial.rbxlx").exists())
        else:
            preview = True
            invoke(root, "lab", "trial.rbxlx", build)
            self.assertIsNotNone(
                ET.parse(root / "trial.rbxlx").find(".//Item[@class='LocalScript']")
            )
            invoke(root, "lab", "trial.rbxlx", build, fail="fresh")
        invoke(root, "finish", build, "--notes", "Heel at F1", fail="--source")
        invoke(
            root,
            "finish",
            build,
            "--source",
            folder,
            "--notes",
            "Checked the heel at F1.",
            "--zip",
            "out.zip",
        )
        with zipfile.ZipFile(root / "out.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertIn("Dash/game/Dash.kit.rbxmx", z.namelist())
            self.assertIn("Dash/README.md", z.namelist())
            if preview:
                self.assertEqual(
                    z.read("Dash/Dash.preview.rbxlx"), (root / "trial.rbxlx").read_bytes()
                )
            else:
                self.assertNotIn("Dash/Dash.preview.rbxlx", z.namelist())
            self.assertEqual(json.loads(z.read("Dash/motion.json")), example("dash"))
            self.assertIn(b"Loop the run", z.read("Dash/STORY.md"))
            self.assertNotIn(b"Private test reply", z.read("Dash/STORY.md"))
        p = build / "artist.blend"
        p.write_text("hand polish")
        with self.assertRaisesRegex(ValueError, "edited"):
            guard(build)
        invoke(root, "build", folder, "--fast", "--stills-only", fail="Preserving")
        self.assertEqual(p.read_text(), "hand polish")
        bad = simple()
        bad["actors"]["Lead"]["keys"]["1"]["right_arm_shift"] = [0.8, 0, 0]
        write(root / "poor.json", bad)
        invoke(root, "build", "poor.json", "--fast", "--stills-only", fail="withheld")
        self.assertTrue((root / "build/Hello/review/poses-01.jpg").is_file())
        self.assertFalse((root / "build/Hello/game").exists())

    def test_still_and_scene(self):
        root = self.work
        Image.new("RGBA", (77, 90), (40, 50, 80, 100)).save(root / "panel one.png")
        fixture_story(root / "stills")
        invoke(root, "study", "stills", "--stills", "panel one.png", "--frames", 12)
        p = root / "stills/motion.json"
        d = simple() | {
            "mode": "scene",
            "source": load(p)["source"],
            "notes": "Panel 1 sets the opening pose.",
        }
        d["beats"][0]["panel"] = 1
        write(p, d)
        invoke(root, "build", p, "--fast", "--stills-only")
        folder = p.parent / "build/Hello"
        t, _, _ = verify(folder, p)
        self.assertTrue((folder / "review/compare-01.jpg").is_file())
        self.assertFalse((folder / "game/Clip.luau").exists())
        run_luau(t, folder / "game", root / "oracle.json")
        invoke(
            root,
            "finish",
            folder,
            "--source",
            p,
            "--notes",
            "Checked F3.",
            "--zip",
            "only.zip",
            "--portable",
        )
        with zipfile.ZipFile(root / "only.zip") as z:
            packed = json.loads(z.read("Hello/motion.json"))
            self.assertNotIn("source", packed)
            self.assertFalse(any(x.endswith((".rbxlx", ".blend")) for x in z.namelist()))
            self.assertNotIn("panel", packed["beats"][0])
            self.assertFalse(any(x.endswith((".jpg", ".png", ".wav")) for x in z.namelist()))
            self.assertEqual(record(Take(packed)), record(t))
        panel = p.parent / "refs/study-001.png"
        panel.write_bytes(panel.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "changed"):
            verify(folder, p)
        panel.unlink()
        with self.assertRaisesRegex(ValueError, "Missing source"):
            plan(p)

    @unittest.skipUnless(MEDIA, "FFmpeg and ffprobe required")
    def test_video_clock_and_holds(self):
        root = self.work
        ff = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=192x108:d=0.5:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=192x108:d=0.5:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[out]",
            "-map",
            "[out]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "clip.mov",
        ]
        subprocess.run(ff, cwd=root, check=True)
        invoke(
            root,
            "study",
            "take",
            "--clip",
            "clip.mov",
            "--crop",
            "8,10,160,90",
            "--start",
            ".25",
            "--end",
            ".75",
            "--audio",
        )
        folder = root / "take"
        src = load(folder / "study.json")
        self.assertEqual(src["actor_region"], "0,0,1,1")
        self.assertEqual((src["frames"], src["cuts"]), (12, [7]))
        with Image.open(folder / "ref/0001.jpg") as im:
            self.assertEqual(im.size, (160, 90))
        with wave.open(str(folder / "refs/timing.wav")) as audio:
            self.assertEqual(audio.getnframes(), 24000)
        self.assertEqual(load(folder / "out/timing-suggestion.json"), [[1, 12, [6, 6]]])
        p = folder / "motion.json"
        seed = load(p)
        d = simple() | {
            "source": seed["source"],
            "notes": "The cut at 7 frames the lifted hand.",
        }
        write(p, d)
        with self.assertRaisesRegex(ValueError, "boundaries"):
            plan(p)
        d["shots"] = seed["shots"]
        write(p, d)
        invoke(root, "build", p, "--fast", fail="STORY.md")
        fixture_story(folder)
        invoke(root, "build", p, "--fast")
        out = folder / "build/Hello"
        self.assertTrue((out / "review/reference.mp4").is_file())
        d["fps"] = 25
        write(p, d)
        with self.assertRaisesRegex(ValueError, "fps"):
            verify(out, p)
        invoke(root, "study", "bad", "--clip", "clip.mov", "--end", "2", fail="exclusive")
        self.assertFalse((root / "bad").exists())

    @unittest.skipUnless(BLENDER, "add --blender to evaluate a free prop and changing grip")
    def test_played_free_spin_switch_and_release(self):
        d = simple(16) | {"cadence": "smooth"}
        d["props"] = {
            "Light": {
                "shape": "sphere",
                "size": [0.6] * 3,
                "keys": {
                    "1": [0, 0, 5, 0, 0, 0],
                    "5": [0, 0, 5, 0, 0, 0],
                    "7": [0, 0.25, 5, 0, 10, 145],
                    "16": [1, 0, 5, 0, 15, 153],
                },
            },
            "Catch": {
                # The arriving arm is moving down much more slowly than the
                # projectile. The catch must not flatten the incoming arc.
                "shape": "sphere",
                "size": [0.6] * 3,
                "mounts": [
                    {"part": "Lead.left_arm", "from": 1, "to": 3, "offset": [0, 0, -0.3]},
                    {"part": "Lead.right_arm", "from": 13, "to": 16, "offset": [0, 0, -0.3]},
                ],
                "flights": [
                    {
                        "from": 3,
                        "to": 13,
                        "height": 2.25,
                        "spin": {"axis": [0, 1, 0], "turns": -1.25},
                    }
                ],
            },
            "Baton": {
                "size": [0.2, 0.2, 0.5],
                "keys": {"1": [1.5, 1, 3, 0, 0, 0], "16": [1.5, 2, 4, -20, 20, 10]},
                "mounts": [
                    {"part": "Lead.right_arm", "from": 1, "to": 5, "offset": [0, 0, -0.25]},
                    {
                        "part": "Lead.right_arm",
                        "from": 6,
                        "to": 11,
                        "offset": [0, 0.1, -0.2],
                        "rotate": [0, 47, 0],
                    },
                ],
            },
        }
        d["actors"]["Lead"]["keys"].update(
            {"11": {"right_arm": [107, 16]}, "13": {"right_arm": [103, 18]}}
        )
        folder = self.work / "objects"
        folder.mkdir()
        write(folder / "motion.json", d)
        write(folder / "tracks.json", record(Take(d)))
        result = subprocess.run(
            isolated()
            + ["--python", str(SCRIPTS / "blender_scene.py"), "--", str(folder), "640", "4"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-1400:])
        qa = load(folder / "blender.json")
        self.assertEqual(qa["betweenPropChecks"], 135)
        self.assertLess(qa["maxFlightDifference"], 0.00015)
        self.assertLess(qa["maxPropDifference"], 0.00025)

    @unittest.skipUnless(BLENDER, "add --blender to exercise cast review")
    def test_blender_cast_comparison(self):
        """A generated clock and geometry test. It makes no aesthetic judgement."""
        from reference_checks import guide
        from scene_checks import script
        from reel_checks import note

        root = self.work
        guide(root)
        d = script()
        d.pop("tracks")
        d["actors"]["Visitor"]["keys"].update(
            {"5": {"right_arm": [12, 10, 0]}, "8": {"right_arm": [50, 20, 0]}}
        )
        (root / "scene.json").write_text(json.dumps(d))
        invoke(root, "block", ".", "--scene", "scene.json")

        def view(label, *args):
            invoke(root, "direct", "blocked", "--watch", "--out", label, *args)
            return load(root / label / "report.json")

        a = view("initial", "--beats", "1-2", "3-4", "5-8")
        self.assertEqual(a["draft"]["samples"], 29)
        self.assertTrue((root / "initial/watch/realtime.mp4").is_file())
        rows = invoke(
            root, "poses", "initial", "--who", "Visitor", "--first", 5, "--last", 8, "--quarters"
        )
        self.assertEqual(len(rows.splitlines()), 13)
        request = note()
        request.update(watch=a["watch"], source=a["source"])
        request["visual"]["anchors"] = [1, 5, 8]
        request["changes"] = [
            {
                "who": "Visitor",
                "channel": "right_arm",
                "from": 5,
                "to": 8,
                "keys": {"7": [44, 19, 0]},
                "reason": "Test the passing pose.",
            }
        ]
        (root / "edit.json").write_text(json.dumps(request))
        b = view("compare", "--review", "initial", "--plan", "edit.json")
        self.assertEqual(list(b["changed"]), ["Visitor.right_arm"])
        self.assertEqual(b["rejected"], [])
        decision = dict(
            source=b["source"],
            watch=b["watch"],
            comparison=(root / "compare/receipt.txt").read_text().strip(),
            choice="revision",
            at_speed="Fixture clock.",
            sequence="Test frame seven.",
            alternate="Check other views.",
            verdict="Exercise the keep path.",
        )
        (root / "decision.json").write_text(json.dumps(decision))
        final = view("final", "--review", "compare", "--decision", "decision.json")
        self.assertEqual(final["kept"], "revision")
        self.assertTrue((root / "final/take/best.blend").is_file())
        new = load(root / "final/take/motion.json")
        self.assertEqual(new["actors"]["Visitor"]["keys"]["7"]["right_arm"], [44, 19, 0])
        new["events"] = {"7": ["Changed"]}
        (root / "final/take/motion.json").write_text(json.dumps(new))
        invoke(root, "direct", "final/take", "--watch", "--out", "wrong", fail="direction changed")

    @unittest.skipUnless(BLENDER, "add --blender to edit the grips and body")
    def test_blender_grip_and_planted_edit(self):
        root = self.work
        fixture_story(root / "duo")
        invoke(root, "example", "relay", "duo")
        path = root / "duo/motion.json"
        data = load(path)
        data["checks"] = [
            {
                "kind": "gap",
                "role": "Courier",
                "part": "right_arm",
                "target": "Core",
                "min": -0.003,
                "max": 0.003,
                "from": 1,
                "to": 44,
            },
            {
                "kind": "plant",
                "role": "Courier",
                "part": "right_leg",
                "limit": 0.03,
                "height": 0.02,
                "from": 1,
                "to": 44,
            },
            {"kind": "assembly", "role": "Courier", "from": 1, "to": 96, "against": ["Unit"]},
            {"kind": "assembly", "role": "Unit", "from": 1, "to": 96},
            {"kind": "pace", "role": "Courier", "part": "head", "from": 1, "to": 96, "turn": 62},
            {
                "kind": "align",
                "role": "Courier",
                "part": "right_arm",
                "target": "Core",
                "axes": "xyz",
                "from": 1,
                "to": 44,
                "limit": 0.421,
            },
            {
                "kind": "spin",
                "axis": [1, 0, 0],
                "from": 56,
                "to": 60,
                "target": "Core",
                "max": 30,
                "tolerance": 0.04,
            },
        ]
        write(path, data)
        invoke(root, "build", "duo", "--stills-only")
        dest = root / "duo/build/NightShift"
        file = dest / "NightShift.blend"
        qa = load(dest / "blender.json")
        self.assertEqual(qa["betweenGripChecks"], 188)
        self.assertEqual(qa["betweenPropChecks"], 285)
        self.assertLess(qa["maxPropDifference"], 0.00025)
        self.assertEqual([r["samples"] for r in qa["world"]], [173, 173, 381, 381, 381, 173, 17])
        self.assertGreater(qa["world"][-1]["accumulated_degrees"], 1.0)
        code = """import bpy
from mathutils import Quaternion, Vector
sc=bpy.context.scene
sc.frame_set(19)
arm=next(o for o in sc.objects if o.get("r6_id")=="Courier")
hand=arm.pose.bones["Right Arm"]
hand.rotation_quaternion=hand.rotation_quaternion @ Quaternion((1,0,0),.09)
hand.keyframe_insert("rotation_quaternion",frame=19)
body=arm.pose.bones["Torso"]
body.location+=Vector((.055,0.,0.))
body.keyframe_insert("location",frame=19)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath("//../../hand.blend"))
grip=next(o for o in sc.objects if o.name.startswith('Core / Grip Courier'))
core=next(o for o in sc.objects if o.get("r6_prop")=="Core")
def point(t):
    sc.frame_set(int(t), subframe=t%1.)
    return core.matrix_world.translation.copy()
before={i:point(i) for i in range(1,97)}
half=point(20.5)
v=grip.location.copy()
for f,z in [(20.,0),(20.5,-1.),(21.,0)]:
    grip.location=v+Vector((0,0,z))
    grip.keyframe_insert('location',frame=f)
assert max((point(i)-before[i]).length for i in before)<.0001
assert (point(20.5)-half).length>.99
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath("//half.blend"))
"""
        subprocess.run(
            isolated(file) + ["--python-expr", code],
            check=True,
            cwd=root,
            stdout=subprocess.DEVNULL,
        )
        invoke(
            root,
            "build",
            "duo",
            "--stills-only",
            "--edited",
            "duo/hand.blend",
            "--out",
            "edited",
        )
        t, _, _ = verify(root / "edited", root / "duo")
        self.assertGreater(
            np.linalg.norm(t.objects["Core"][18][:3, 3] - t.world["Core"][18][:3, 3]),
            0.075,
        )
        self.assertLess(
            np.max(abs(t.poses["Courier"][18]["left_leg"] - t.raw["Courier"][18]["left_leg"])),
            0.00001,
        )
        self.assertFalse({"grip", "plant", "miss", "release"} & issues(t))
        run_luau(t, root / "edited/game", root / "duo.json")
        self.assertEqual(
            load(root / "edited/blender.json")["world"],
            load(root / "edited/evaluated.json")["world"],
        )
        invoke(
            root,
            "build",
            "duo",
            "--stills-only",
            "--edited",
            "duo/half.blend",
            "--out",
            "fault",
            fail="at F20.5",
        )
        self.assertFalse((root / "fault/game").exists())

    @unittest.skipUnless(BLENDER, "add --blender to exercise a real armature")
    def test_blender_export_edit_reimport(self):
        root = self.work
        fixture_story(root / "actor")
        invoke(root, "example", "greeting", "actor")
        invoke(root, "build", "actor", "--stills-only")
        dest = root / "actor/build/DoubleTake"
        file = dest / "DoubleTake.blend"
        orig = sha(file)
        write(
            root / "centres.json",
            {"actors": {"Courier": {k: "Courier / Centre " + p for k, p in LABEL.items()}}},
        )
        invoke(
            root,
            "build",
            "actor",
            "--stills-only",
            "--edited",
            file,
            "--map",
            "centres.json",
            "--out",
            "mapped",
        )
        mapped, _, _ = verify(root / "mapped", root / "actor")
        self.assertEqual(len(mapped.spans["Courier"]), 56)
        self.assertEqual(load(root / "centres.json"), load(root / "mapped/centres.json"))
        self.assertLess(load(dest / "blender.json")["maxDifference"], 0.00001)
        code = """import bpy
from mathutils import Quaternion
s=bpy.context.scene
s.frame_set(27)
driver=bpy.data.objects.new("Controller Centre",None)
bpy.context.collection.objects.link(driver)
for f,y in ((1,0),(72,.34)):
    driver.location=(0,y,3)
    driver.keyframe_insert("location",frame=f)
arm=next(o for o in s.objects if 'r6_id' in o)
bone=arm.pose.bones['Head']
bone.rotation_quaternion=bone.rotation_quaternion @ Quaternion((0,1,0),.06)
bone.keyframe_insert('rotation_quaternion',frame=27)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath('//../../polish.blend'))
"""
        subprocess.run(
            isolated(file) + ["--python-expr", code],
            check=True,
            cwd=root,
            stdout=subprocess.DEVNULL,
        )
        invoke(
            root,
            "build",
            "actor",
            "--stills-only",
            "--edited",
            "actor/polish.blend",
            "--out",
            "edited",
        )
        t, _, _ = verify(root / "edited", root / "actor")
        self.assertEqual(sha(file), orig)
        self.assertEqual(len(t.spans["Courier"]), 56)
        self.assertGreater(angle(t.poses["Courier"][26]["head"], t.raw["Courier"][26]["head"]), 3.0)
        self.assertLess(angle(t.poses["Courier"][23]["head"], t.raw["Courier"][23]["head"]), 0.1)
        write(
            root / "rig.json",
            load(root / "centres.json") | {"roots": {"Courier": "Controller Centre"}},
        )
        invoke(
            root,
            "build",
            "actor",
            "--stills-only",
            "--edited",
            "actor/polish.blend",
            "--map",
            "rig.json",
            "--out",
            "custom",
        )
        retarget, _, _ = verify(root / "custom", root / "actor")
        self.assertAlmostEqual(retarget.roots["Courier"][-1][1, 3], 0.34, places=5)
        run_luau(retarget, root / "custom/game", root / "custom-check.json")
        invoke(
            root,
            "finish",
            "custom",
            "--source",
            "actor",
            "--notes",
            "Checked custom centre and controller.",
            "--zip",
            "custom.zip",
        )
        with zipfile.ZipFile(root / "custom.zip") as z:
            self.assertEqual(json.loads(z.read("DoubleTake/centres.json")), load(root / "rig.json"))
        fixture_story(root / "jump")
        invoke(root, "example", "flip", "jump")
        invoke(root, "build", "jump", "--stills-only")
        invoke(
            root,
            "build",
            "jump",
            "--stills-only",
            "--edited",
            "jump/build/Clearance/Clearance.blend",
            "--out",
            "flight",
        )
        edited, _, _ = verify(root / "flight", root / "jump")
        self.assertEqual(len(edited.spans["Jumper"]), 50)
        run_luau(edited, root / "flight/game", root / "flight-check.json")


from capture_checks import CaptureTests  # noqa: F401
from scene_checks import SceneTests  # noqa: F401
from reel_checks import ReelTests  # noqa: F401
from shot_checks import ShotTests  # noqa: F401
from drawing_checks import DrawingTests  # noqa: F401
from trace_checks import TraceTests  # noqa: F401
from reference_checks import ReferenceTests, MovementTests, ContactTests, GatherTests, ActionTests  # noqa: F401

if __name__ == "__main__":
    if not LUNE:
        print("Lune unavailable. Skipping Luau playback checks.", flush=True)
    unittest.main(
        argv=[sys.argv[0], *filter(lambda x: x != "--blender", sys.argv[1:])],
        verbosity=2,
    )
