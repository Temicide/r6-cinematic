"""Small counterexamples for both native and portable reference paths."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from block_options import register
from grounding import intervals
from landmarks import coherent, drawing, detect
from observed_plan import compose
from recorded_motion import axes, gaze, limb, rotation
from reference_block import observations, read, solve
from reference_errors import assess
from refine import spacing
from retarget import floor, spin
from screen_pose import load, observe
from seating import matrix
import story
import candidate


def options(folder, *args):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers()
    register(commands, commands.add_parser("start"), portable=not candidate.CLASSIC)
    return parser.parse_args(["block", str(folder), *map(str, args)])


def sketch(x=0.5):
    return {
        "hip": [x, 0.59],
        "neck": [x, 0.34],
        "head": [x, 0.27],
        "right_arm": [[x - 0.1, 0.34], [x - 0.12, 0.58]],
        "left_arm": [[x + 0.1, 0.34], [x + 0.12, 0.58]],
        "left_leg": [[x + 0.04, 0.59], [x + 0.04, 0.84]],
        "right_leg": [[x - 0.04, 0.59], [x - 0.04, 0.84]],
    }


def guide(path):
    """Measured dots are sufficient for the manual path. Do not require a Studio master."""
    doc = story.init(path)
    doc.write_text("# Test\n\n## Story\n\nKeep the stance and extend the right arm.\n")
    story.record(path, "Fixture for the study tests.")
    folder = path / "ref"
    folder.mkdir()
    for i in range(1, 9):
        img = np.zeros((180, 320, 3), np.uint8)
        for x, y in ((160, 106), (160, 61), (128, 61), (122, 104)):
            cv2.circle(img, (x, y), 3, (210, 230, 240), -1)
        assert cv2.imwrite(str(folder / f"{i:04d}.jpg"), img)
    clip = dict(file="study.mp4", fps=24, frames=8, start=0, end=8 / 24)
    if candidate.CLASSIC:
        plan = dict(
            fps=24,
            start=1,
            source=clip,
            stills=[],
            poses=[],
            shots=[dict(first=1, last=8, job="Check weight", face="Looking forward")],
        )
        (path / "plan.json").write_text(json.dumps(plan))
        (path / "review.json").write_text("{}")
        (path / "brief.md").write_text("# Reference\n")
    else:
        (path / "study.json").write_text(
            json.dumps(dict(fps=24, frames=8, cuts=[], clip=clip, picture=[320, 180], stills=[]))
        )
        plan = dict(
            name="Exercise",
            mode="both",
            fps=24,
            frames=8,
            aspect=16 / 9,
            actors={"Lead": {"keys": {"1": {}, "8": {}}}},
            shots=[],
            events={},
            beats=[],
            source=dict(file="study.json", use="match"),
        )
        (path / "motion.json").write_text(json.dumps(plan))
    marks = path / "input.json"
    end = sketch()
    end["right_arm"][1] = [0.26, 0.4]
    marks.write_text(
        json.dumps(
            dict(
                view="front",
                support="stand",
                frames={"1": sketch(), "8": end},
                actions={
                    "8": {"event": "Reach", "focus": "right_arm", "what": "Extend the right arm"}
                },
            )
        )
    )
    return marks


class ReferenceTests(unittest.TestCase):
    def test_nonuniform_smoother_against_dense_solution(self):
        rng = np.random.default_rng(75)
        for n in [3, 4, 11, 48]:
            t = np.cumsum(rng.integers(1, 5, n))
            w = rng.uniform(0.05, 1, n)
            v = rng.normal(size=(n, 3))
            step = np.diff(t)
            diff = np.diff(np.eye(n), axis=0) / step[:, None]
            second = 2 * np.diff(diff, axis=0) / (step[1:] + step[:-1])[:, None]
            expected = np.linalg.solve(np.diag(w) + 3.7 * second.T @ second, w[:, None] * v)
            np.testing.assert_allclose(spacing(t, v, w, 3.7), expected, atol=1.0e-9)

    def test_inversion_and_rigid_axes_roundtrip(self):
        previous = [None] * 3
        for angle in range(0, 389, 8):
            a, b, c = angle, 0.7 * angle, angle - 190
            torso = spin(0, -a) @ spin(1, -b) @ spin(2, c)
            i, j, k = previous[0] = axes(torso, previous[0])
            np.testing.assert_allclose(spin(0, -i) @ spin(1, -j) @ spin(2, k), torso, atol=1e-6)
            head = spin(2, c) @ spin(0, a) @ spin(1, -b)
            i, j, k = previous[1] = gaze(head, previous[1])
            np.testing.assert_allclose(spin(2, i) @ spin(0, j) @ spin(1, -k), head, atol=1e-6)
            arm = matrix([a, b, c], -1)
            previous[2] = limb(arm, -1, previous[2])
            np.testing.assert_allclose(matrix(previous[2], -1), arm, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "rigid"):
            rotation(np.diag([1.0, 1.0, -1.0]).ravel().tolist(), "mirrored")

    def test_plant_flight_boundaries_and_pins(self):
        a = {"part": "right_leg", "at": [0.5, 0], "from": 2, "to": 4, "blend": 0}
        b = {"part": "right_leg", "at": [0.5, 2], "from": 10, "to": 12, "blend": 0}
        jump = {"from": 4, "to": 10, "height": 1.5}
        plants, air, pins = intervals({"plants": [a, b], "flights": [jump]}, 12)
        self.assertEqual(len(plants), 2)
        self.assertEqual(air, [jump])
        self.assertTrue({3, 4, 5, 7, 9, 10, 11} <= pins)
        for bad in (
            {"plants": [a, a]},
            {"plants": [a], "flights": [dict(jump, **{"from": 3})]},
            {"plants": [dict(a, at=[True, 0])]},
            {"flights": [dict(jump, height=0)]},
            {"flights": [dict(jump, to=5)]},
            {"plants": [dict(a, blend=-1)]},
        ):
            with self.assertRaises(ValueError):
                intervals(bad, 12)

    def test_roll_contact_in_turned_frame(self):
        from sole_roll import slip, tilted

        standing = np.eye(4)
        standing[:3, :3] = spin(2, -53.0)
        standing[:3, 3] = [1.5, -3.0, 2.2]
        for offset in np.linspace(-1.2, 1.2, 25):
            hip = standing[:3, 3] + offset * standing[:3, 1] + [0.0, 0.0, 1.0]
            m = tilted(standing, hip)
            self.assertLess(slip(m, standing), 1e-7)
            self.assertAlmostEqual(float((m[:3, 3] + m[:3, 2] - hip) @ standing[:3, 1]), 0.0)
            m[1, 3] += 0.08
            self.assertGreater(slip(m, standing), 0.07)
        with self.assertRaisesRegex(ValueError, "reach"):
            tilted(standing, standing[:3, 3] - standing[:3, 1] * 4)
        row = {"part": "right_leg", "from": 2, "to": 5, "at": [0.55, 0], "roll": True}
        plants, _, _ = intervals({"plants": [row]}, 8)
        self.assertTrue(plants[0]["roll"])
        with self.assertRaisesRegex(ValueError, "roll"):
            intervals({"plants": [dict(row, roll=1)]}, 8)

    def test_late_swing_is_not_a_contact(self):
        from walk_fit import trimmed_runs

        toe = np.array([[1.08, 1.22, 0.96, 0.48, -0.10, -0.83, -1.59]])
        floor = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.28]])
        window = trimmed_runs(toe, floor, 1)
        self.assertEqual([e[:3] for e in window], [(2, 5, 0)])
        self.assertEqual(trimmed_runs(toe, floor + 0.22, 1), [])

    def test_crop_batch_preserves_original_coordinates(self):
        from screen_pose import multiple, predict, variations

        net = load()
        image = np.random.default_rng(772).integers(0, 256, (122, 183, 3), dtype=np.uint8)
        box = np.array([0.25, 0.08, 0.75, 0.92])
        moves = [(0, 0, 1, 0), (0.06, -0.03, 0.91, 17), (-0.04, 0.03, 1.12, -28)]
        batch = multiple(net, *variations(image, box, "right", moves))
        self.assertEqual(len(batch), len(moves))
        for (x, y, scale, roll), values in zip(moves, batch):
            window = box + np.tile([0.5 * x, 0.84 * y], 2)
            for value, truth in zip(values, predict(net, image, window, "right", scale, roll)):
                np.testing.assert_allclose(value, truth, rtol=1e-4, atol=2e-5)

    def test_passing_detector_needs_a_complete_alternation(self):
        from stride_reader import alternating

        ticks = list(range(1, 13))
        rows = {f: drawing(sketch(), 16 / 9, "right", str(f)) for f in ticks}
        self.assertFalse(alternating(rows, ticks, 16 / 9))
        for f, v in rows.items():
            v["angle"] = (90, 0)
            step = 0.14 * np.cos(2 * np.pi * (f - 1) / 12)
            for sign, side in ((1, "left"), (-1, "right")):
                v["uv"][side + "_ankle"] = np.array([0.5 + sign * step, 0.90])
        self.assertTrue(alternating(rows, ticks, 16 / 9))
        self.assertFalse(alternating(rows, ticks[:-1], 16 / 9))
        rows[6]["turn"] = True
        self.assertFalse(alternating(rows, ticks, 16 / 9))

    def test_alternate_support_or_skip(self):
        from walk_fit import choose

        d = np.array(
            [
                [1, 0.67, 0.33, 0, -0.33, -0.67, -1, -0.5, 0.3, 0.9, 1, 1, 1],
                [-1, -0.8, -0.4, 0.1, 0.5, 0.9, 1, 0.67, 0.33, 0, -0.33, -0.67, -1],
            ]
        )
        z = np.zeros_like(d)
        root = np.arange(13) / 3.0
        for s in (1.0, -1.0):
            est, contacts = choose(d * s, z, root * s, 24)
            np.testing.assert_allclose(est, root * s)
            self.assertEqual([q[2] for q in contacts], [0, 1])
        self.assertIsNone(choose(d, z + 1, root, 24))
        self.assertIsNone(choose(np.tile(d[0], (2, 1)), z, root, 24))
        self.assertIsNone(choose(d * 0, z, root, 24))

    def test_no_label_swaps_through_a_cut(self):
        rows = {i: drawing(sketch(), 16 / 9, "front", str(i)) for i in range(1, 8)}
        for i, d in rows.items():
            d["method"] = "r6"
            if i == 2 or i >= 5:
                d["angle"] = (180.0, 0.0)
            if i >= 5:
                for uv in d["uv"].values():
                    uv[0] += 0.16
        rejected = {}
        clean = coherent(rows, rejected, [1, 5], 24)
        self.assertEqual(set(rejected), {2})
        self.assertIn(5, clean)
        self.assertTrue(floor(clean, [1, 5]))
        self.assertFalse(floor(clean, [1]))
        clean[6]["uv"]["left_ankle"][1] -= 0.12
        self.assertFalse(floor(clean, [1, 5]))

    def test_multiple_people_and_unseen_inputs(self):
        q = {"hip": [0.5, 0.6, 1.0], "neck": [0.5, 0.4, 1.0]}
        self.assertIsNone(detect(dict(people=[q, q]), 1, "front", [0, 0, 1, 1])[0])
        with self.assertRaisesRegex(ValueError, "front/back"):
            drawing({"hip": [0.5, 0.5], "neck": [0.5, 0.35]}, 1, "auto", "f")
        for bad in ({"hip": [0.5, float("nan")]}, {"finger": [0, 0]}, {"right_arm": [[0.2, 0.2]]}):
            with self.assertRaises(ValueError):
                drawing(sketch() | bad, 16 / 9, "front", "f")

    def test_cut_on_framing_but_not_arm_or_one_frame_glitch(self):
        from landmarks import reframes

        rows = {i: drawing(sketch(), 16 / 9, "front", str(i)) for i in range(1, 13)}
        rows[3]["uv"]["right_wrist"][1] -= 0.27
        for i, q in rows.items():
            if i == 5 or i >= 9:
                for uv in q["uv"].values():
                    uv[1] += 0.15
        self.assertEqual(reframes(rows, [1], 16 / 9), [9])
        self.assertEqual(reframes(rows, [1, 9], 16 / 9), [])

    def test_reframe_during_lateral_action(self):
        from landmarks import reframes

        rows = {i: drawing(sketch(), 16 / 9, "front", str(i)) for i in range(1, 15)}
        for f, d in rows.items():
            for uv in d["uv"].values():
                uv[0] += (f - 7) * 0.028
                if f >= 8:
                    uv[1] -= 0.13
        # Translation at constant scale is still a possible jump.
        self.assertEqual(reframes(rows, [1], 16 / 9), [])
        for f, d in rows.items():
            if f >= 8:
                for uv in d["uv"].values():
                    uv[1] = 0.46 + (uv[1] - 0.46) * 1.12
        self.assertEqual(reframes(rows, [1], 16 / 9), [8])

    def test_blank_frame_abstention(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "empty.png"
            net = load()
            for value in (0, 128, 255):
                cv2.imwrite(str(f), np.full((240, 320, 3), value, np.uint8))
                self.assertIsNone(observe(net, f, [0, 0, 1, 1], "auto")[0])

    def test_evaluated_tip_offsets_skip_cuts(self):
        info = dict(
            role="A",
            cuts=[1, 3],
            frames={
                str(f): dict(method="marks", uv={"right_wrist": [0.5, 0.5]}) for f in (1, 2, 3, 4)
            },
        )
        r = assess(
            info,
            2,
            lambda role, f: {"right_wrist": np.array([0.5 + f * 0.01, 0.5])} if f < 4 else {},
        )
        hand = r["summary"]["right_wrist"]
        self.assertAlmostEqual(hand["worst"], 0.06)
        self.assertEqual(hand["missing"], [4])
        self.assertAlmostEqual(hand["largest_step_error"], 0.02)
        self.assertNotIn("step_error", r["frames"][3]["points"]["right_wrist"])

    def test_unobservable_action_never_becomes_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            file = guide(src)
            opts = options(src, "--marks", file)
            m = read(file)
            m["actions"]["3"] = dict(event="Touch")
            file.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "observed pose"):
                solve(opts)
            self.assertFalse((src / "blocked").exists())
            self.assertTrue((src / "blocked-observations-1/points.json").is_file())
            m["actions"] = {"8": {"focus": "nose"}}
            with self.assertRaisesRegex(ValueError, "focus"):
                compose(
                    dict(frames=8),
                    {8: drawing(sketch(), 16 / 9, "front", "f")},
                    {},
                    [1],
                    set(),
                    {},
                    m,
                )

    def test_transaction_manual_points_survive_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            file = guide(src)
            original = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
            opts = options(src, "--marks", file)
            self.assertEqual(solve(opts), 0)
            dest = src / "blocked"
            self.assertEqual(story.require(src), story.require(dest))
            for p, v in original.items():
                self.assertEqual(p.read_bytes(), v)
            data = read(dest / "observations/points.json")
            self.assertEqual(set(data["frames"]), {"1", "8"})
            self.assertIn(8, data["pins"])
            if candidate.CLASSIC:
                text = (dest / "scene.py").read_text()
                compile(text, "scene.py", "exec")
                self.assertIn("shot.mark(8, 'Reach')", text)
                self.assertEqual(read(dest / "plan.json")["poses"][-1]["target"], [0.26, 0.4])
                self.assertFalse(read(dest / "seen.json")["judge"])
            else:
                from take import Take
                from inspect_motion import judge

                raw = read(dest / "motion.json")
                self.assertEqual(raw["events"]["8"], ["Reach"])
                points = raw["beats"][-1]["points"]
                self.assertEqual(points["Lead.right_arm"], [0.26, 0.4])
                points["Lead.right_arm"] = [0.92, 0.34]
                issues = judge(Take(raw))["issues"]
                self.assertTrue(
                    any(p["kind"] == "screen" and p["part"] == "Lead.right_arm" for p in issues)
                )
            with self.assertRaisesRegex(ValueError, "Preserving"):
                solve(opts)

    def test_bad_input_and_conflicting_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            file = guide(src)
            opts = options(src, "--marks", file)
            paths = {f: src / "ref" / f"{f:04}.jpg" for f in range(1, 9)}
            plan = candidate.study(src, opts)
            for patch_data in (
                {"views": {"3": "left"}},
                {"pins": [True]},
                {"pins": [0]},
                {"cuts": [5, 3]},
                {"typo": 1},
                {"frames": {"2": []}},
            ):
                with self.assertRaises(ValueError):
                    observations(plan, paths, read(file) | patch_data, opts)
            opts.frames = 15
            with self.assertRaisesRegex(ValueError, "clock"):
                solve(opts)
            file.write_text('{"frames": {}, "frames": {}}')
            with self.assertRaisesRegex(ValueError, "Two entries"):
                read(file)

    def test_pinned_frames_and_manual_priority_in_assist(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            file = guide(src)
            opts = options(src, "--marks", file, "--detector", "r6", "--assist", "--every", "6")
            expected = drawing(sketch(), 16 / 9, "front", "test")
            paths = {f: src / "ref" / f"{f:04}.jpg" for f in range(1, 9)}
            targets = read(file) | {"pins": [4], "cuts": [6]}
            with patch("screen_pose.observe", return_value=(expected, None)) as observe_mock:
                rows = observations(candidate.study(src, opts), paths, targets, opts)[0]
            self.assertEqual(set(rows), {1, 4, 5, 6, 7, 8})
            self.assertEqual(observe_mock.call_count, 4)
            np.testing.assert_allclose(rows[8]["uv"]["right_wrist"], [0.26, 0.4])

    def test_individual_landmarks_after_lens_correction(self):
        from reference_block import facts
        from revise_points import parse, apply
        from view_hints import basis, reorient

        ratio = 16 / 9
        row = drawing(sketch(), ratio, "front", "sample", manual=False)
        rows = {3: row}
        reorient(rows, [1], {1: {"bank": 24, "yaw": -31, "pitch": 15}}, ratio, False)
        for name in row["xyz"]:
            row["xyz"][name] *= 2.8
        xyz = {k: v.copy() for k, v in row["xyz"].items()}
        row["inferred"] = {"left_wrist": row["xyz"].pop("left_wrist")}
        row["confidence"] = {"left_wrist": 0.08}
        row["uv"].pop("left_wrist")
        fixes = {
            "3": {
                "right_wrist": [0.4, 0.55],
                "left_wrist": [0.66, 0.61, 0.07],
                "right_elbow": [0.36, 0.48],
            }
        }
        pts = parse({"fixes": fixes}, 4, {3: None}, {})
        apply(rows, pts, {3: ratio})
        self.assertEqual(facts(rows)["3"]["corrected"]["right_wrist"], [0.38, 0.58])
        self.assertIsNone(row["corrected"]["left_wrist"])
        self.assertNotIn("left_wrist", row["inferred"])
        self.assertNotIn("left_wrist", row["confidence"])
        self.assertNotIn("right_arm", row["rigid"])
        self.assertIn("left_arm", row["rigid"])
        np.testing.assert_array_equal(row["xyz"]["neck"], xyz["neck"])
        axes = basis(-31, 15, 24)
        np.testing.assert_allclose(
            axes @ (row["xyz"]["right_wrist"] - xyz["right_wrist"]),
            np.array([0.02 * ratio, 0.03, 0]) * 2.8,
            atol=1e-8,
        )
        self.assertAlmostEqual(axes[2] @ (row["xyz"]["left_wrist"] - xyz["hip"]), 0.07 * 2.8)
        # Preserve an existing perspective reconstruction if a point is entered unchanged.
        row["xyz"]["head"] += np.array([0.11, -0.15, 0.07])
        before = row["xyz"]["head"].copy()
        apply(rows, {3: {"head": row["uv"]["head"]}}, {3: ratio})
        np.testing.assert_array_equal(before, row["xyz"]["head"])

    def test_invalid_correction_never_synthesizes_a_detection(self):
        from revise_points import parse, apply

        for data in (
            [],
            {"1": []},
            {"1": {}},
            {"-1": {"hip": [0.2, 0.3]}},
            {"2": {"left_wrist": [0.3, 0.3]}},
            {"1": {"leg": [0, 1]}},
            {"1": {"nose": [0.5, 0.3]}},
            {"1": {"right_wrist": [0.1, 1.2]}},
            {"1": {"neck": [0.1, 0.3, False]}},
            {"1": {"head": [0.4, 0.3, float("nan")]}},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse({"fixes": data}, 2, {1: "image"}, {})
        corrections = {"fixes": {"1": {"left_wrist": [0.1, 0.2]}}}
        with self.assertRaises(ValueError):
            parse(corrections, 1, {1: "image"}, {1: sketch()})
        with self.assertRaisesRegex(ValueError, "no detected pose"):
            apply({}, parse(corrections, 1, {1: "image"}, {}), {1: 1.0})

    def test_no_automatic_lunge_from_kick_or_overreach(self):
        from brace import solve, quiet

        # A continuous arc does not establish a second load window.
        arc = np.sin(np.linspace(0, np.pi, 16)) * 2.1
        self.assertLess(len(quiet(arc, 4)), 3)
        # Even a convincing transfer must not mutate a candidate on overreach.
        observed = {i: {} for i in range(1, 17)}
        plan = {"plants": [], "fps": 24}
        readings = np.zeros((2, 16))
        spans = [(0, 3, 0.0), (6, 9, 2.38), (12, 15, 0.0)]
        with (
            patch("brace.anchor", return_value=(0, readings[0], spans)),
            patch("walk_fit.readings", return_value=(readings, readings)),
        ):
            self.assertFalse(solve(observed, {}, [1], plan, set(), False))
        self.assertFalse(plan["plants"])

    def test_camera_guide_rotates_space_only(self):
        from view_hints import basis, lens_hints, reorient
        from refine import axes
        from observed_plan import lens

        rows = {f: drawing(sketch(), 16 / 9, "front", "sample") for f in (1, 2, 3)}
        expected = {k: v.copy() for k, v in rows[1]["uv"].items()}
        old = rows[1]["xyz"]["right_wrist"] - rows[1]["xyz"]["hip"]
        hint = lens_hints(
            {"lenses": {"1": {"yaw": -27, "pitch": 31, "bank": 21, "fov": 52}}}, [1, 3], 3
        )
        reorient(rows, [1, 3], hint, 16 / 9, False)
        for k, v in expected.items():
            np.testing.assert_array_equal(v, rows[1]["uv"][k])
        current = rows[1]["xyz"]["right_wrist"] - rows[1]["xyz"]["hip"]
        now = axes([rows[1], rows[2]])
        np.testing.assert_allclose(now @ current, basis(0, 0) @ old, atol=1e-8)
        self.assertEqual(lens({1: rows[1], 2: rows[2]}, 16 / 9, 16 / 9)[-2:], [52, 21])
        self.assertNotIn("bank", rows[3])
        for vals in (
            {"1": {"fov": None}},
            {"1": {"pitch": 82}},
            {"1": {"bank": 270}},
            {"2": {"bank": 20}},
            {"1": {"unknown": 0}},
        ):
            with self.assertRaises(ValueError):
                lens_hints({"lenses": vals}, [1, 3], 3)

    def test_temporal_reassignment_and_marked_crossing(self):
        from continuity import reconcile

        wide = sketch()
        wide["right_leg"][1][0] = 0.33
        wide["left_leg"][1][0] = 0.67
        rows = {f: drawing(wide, 1, "front", "sample") for f in range(1, 8)}
        for d in rows.values():
            d["method"] = "3d"
        for kind in ("xyz", "uv"):
            p = rows[3][kind]
            p["right_ankle"], p["left_ankle"] = p["left_ankle"], p["right_ankle"]
        rows[5]["method"] = "marks"
        p = rows[5]["uv"]
        p["left_ankle"], p["right_ankle"] = p["right_ankle"], p["left_ankle"]
        reconcile(rows, [1], 1.0, 24)
        self.assertEqual(rows[3]["reassigned"], ["leg"])
        self.assertNotIn("reassigned", rows[5])
        np.testing.assert_allclose(rows[3]["uv"]["right_ankle"], [0.33, 0.84])
        np.testing.assert_allclose(rows[5]["uv"]["right_ankle"], [0.67, 0.84])

    def test_occluded_guide_never_claims_contact(self):
        from retarget import shape

        data = drawing(sketch(), 1, "front", "sample")
        data["inferred"] = {"right_wrist": data["xyz"].pop("right_wrist")}
        data["uv"].pop("right_wrist")
        self.assertIn("right_arm", shape(data, {}, False, False))
        with self.assertRaisesRegex(ValueError, "focus"):
            compose(
                {"frames": 1},
                {1: data},
                {},
                [1],
                set(),
                {},
                {"actions": {"1": {"focus": "right_arm"}}},
            )

    def test_stabilizer_respects_guide_bounds(self):
        from refine import stabilize

        rows = {
            i: {"left_elbow": np.array([0.0, 0.0, dist])}
            for i, dist in enumerate([1.0, 0.8, 0.0, 0.0, 0.6, 0.7], 1)
        }
        observe = {i: {"method": "3d"} for i in rows}
        stabilize(rows, observe, [1], {2}, 24)
        self.assertEqual(rows[2]["left_elbow"][2], 0.8)
        self.assertTrue(all(0.0 <= d["left_elbow"][2] <= 1.0 for d in rows.values()))

    def test_weak_hip_requires_independent_geometry(self):
        from landmarks import confirm

        person = {
            k: [*q, 0.7]
            for k, q in (
                ("neck", [0.5, 0.35]),
                ("right_shoulder", [0.38, 0.38]),
                ("left_shoulder", [0.61, 0.38]),
                ("left_knee", [0.54, 0.70]),
                ("right_ankle", [0.45, 0.87]),
            )
        }
        person["hip"] = [0.50, 0.55, 0.15]
        high = {k: np.array(v[:2]) for k, v in person.items() if v[2] > 0.35}
        screen = {k: v[:2] for k, v in person.items()}
        confirm(person, high, 1, [0, 0, 1, 1], None)
        self.assertNotIn("hip", high)
        confirm(person, high, 1, [0, 0, 1, 1], {"screen": {**screen, "hip": [0.5, 0.80]}})
        self.assertNotIn("hip", high)
        confirm(person, high, 1, [0, 0, 1, 1], {"screen": screen})
        np.testing.assert_allclose(high["hip"], [0.5, 0.55])

    def test_human_adapter_without_package(self):
        from types import SimpleNamespace
        from human_pose import performer

        screen = [SimpleNamespace(x=0.5, y=0.5, visibility=0, presence=0) for _ in range(33)]
        world = [SimpleNamespace(x=0, y=0, z=0) for _ in range(33)]
        for k, x, y in (
            (11, 0.6, 0.28),
            (12, 0.4, 0.28),
            (23, 0.55, 0.52),
            (24, 0.45, 0.52),
            (13, 0.68, 0.41),
            (15, 0.74, 0.54),
            (16, 0.27, 0.47),
        ):
            screen[k] = SimpleNamespace(x=x, y=y, visibility=1, presence=1)
            world[k] = SimpleNamespace(x=(x - 0.5) * 2, y=(y - 0.5) * 2, z=0.0)
        screen[16].visibility = 0.08
        data, why = performer(screen, world, 1, "auto", [0, 0, 1, 1])
        self.assertIsNone(why)
        self.assertNotIn("right_wrist", data["uv"])
        self.assertIn("left_wrist", data["uv"])
        self.assertAlmostEqual(data["angle"][0], 0)
        self.assertGreater(data["xyz"]["right_shoulder"][0], 0)
        self.assertIsNone(performer(screen, world, 1, "auto", [0, 0, 0.3, 1])[0])

    def test_multiple_crops_avoid_an_isolated_identity_jump(self):
        from pose_sequence import choose

        q = np.full((5, 2, 11, 2), 0.5)
        q[:, :, 1, 1] = 0.25
        q[:, 0, 4, 0] = 0.32
        q[:, 1, 4, 0] = 0.32
        q[2, 0, 4, 0] = 0.89
        sd = np.full(q.shape[:3], 0.04)
        peak = np.full_like(sd, 0.24)
        valid = np.ones((5, 2), bool)
        path = choose([1, 2, 3, 4, 5], (q, sd, peak, valid), 1.0, 24)
        self.assertEqual(path[2], 1)
        valid[2, 1] = False
        self.assertEqual(choose([1, 2, 3, 4, 5], (q, sd, peak, valid), 1.0, 24)[2], 0)

    def test_exposure_reservations(self):
        from exposure_sheet import declarations, detect, same
        import numpy as np

        img = np.full((45, 60, 3), 127, np.uint8)
        self.assertTrue(same(img, img.copy()))
        finger = img.copy()
        finger[31:35, 17:23] = 145
        self.assertFalse(same(img, finger))
        plan = {"clip": True, "frames": 9}
        for items in (
            [[5, 3]],
            [[2, 4], [4, 6]],
            [[2, 2]],
            [[2, 10]],
            [[2, 6]],
            [[1, 2.5]],
            [[3]],
            "2-4",
        ):
            with self.assertRaises(ValueError):
                declarations({"holds": items}, 9, [1, 5])
        marked = {"holds": [[2, 4]]}
        for field in ("pins", "manual", "flight"):
            inputs = (
                plan | {"flights": [{"from": 1, "to": 6}]} if field == "flight" else plan,
                {},
                {2: {}},
                marked,
                [1],
                {4} if field == "pins" else set(),
                {3} if field == "manual" else set(),
                1,
            )
            with self.assertRaisesRegex(ValueError, "flight"):
                detect(*inputs)
        self.assertEqual(detect(plan, {}, {2: {}}, marked, [1], {2}, set(), 1), [(2, 4)])
        self.assertEqual(detect(plan, {}, {}, {"holds": []}, [1], set(), set(), 1), [])

    def test_source_hold_split_by_cut_and_release(self):
        from exposure_sheet import detect

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "still.png"
            self.assertTrue(cv2.imwrite(str(path), np.zeros((90, 160, 3), np.uint8)))
            frames = {f: path for f in range(1, 10)}
            seen = {f: {} for f in frames}
            held = detect({"clip": True, "frames": 9}, frames, seen, {}, [1, 4], {6}, {8}, 1)
            self.assertEqual(held, [(1, 3), (4, 5), (6, 7), (8, 9)])


if __name__ == "__main__":
    unittest.main()
