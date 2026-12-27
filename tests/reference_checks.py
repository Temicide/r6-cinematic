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
    def visual_take(self):
        from types import SimpleNamespace

        n = 10
        refs = SimpleNamespace(
            cuts={1},
            fps=24,
            sheets=[],
            guard={1, n},
            aspect=1.7,
            cut=np.arange(n) == 0,
            hold=np.zeros(n, bool),
            support=np.zeros((n, 4), bool),
            air=np.zeros(n, bool),
            mass=(2, 1, 1, 1, 1, 1),
            measured=np.ones(n, bool),
            trunk=np.zeros((n, 2, 2)),
        )
        count = (n - 1) * 4 + 1
        world = np.tile(np.eye(4), (count, 6, 1, 1))
        world[:, :, :, 3] = [0.0, 0.0, -10.0, 1.0]
        return SimpleNamespace(
            count=n,
            refs=refs,
            grid=4,
            world=world,
            p=world[::4],
            all_lens=np.tile(np.eye(4), (count, 1, 1)),
            all_fov=np.full(count, 48.0),
            trunk=refs.trunk.copy(),
            sole=np.ones((count, 6)),
        )

    def visual_note(self):
        return dict(
            watch="review",
            reference="The fingers clear the head.",
            problem="Hand drops to the waist.",
            expected="Keep a high preparation into the reach.",
            channels=["right_arm"],
            anchors=[dict(frame=3, reason="Load"), dict(frame=8, reason="Reach")],
            uncertain=[dict(part="right_arm", reason="Overlapping arms.", **{"from": 5, "to": 6})],
            **{"from": 3, "to": 8},
        )

    def test_watch_ranges_reset_at_a_cut(self):
        from watch_views import spans

        self.assertEqual(spans(22, {1, 7}, None, [1, 5, 6, 7, 22], 25), [[1, 6], [7, 11], [18, 22]])
        self.assertEqual(
            spans(12, {1, 9}, ["3-5", "2-3", "4-8", "9-11"], [], 24), [[2, 8], [9, 11]]
        )
        for s in ["0-5", "6-2", "6-7", "5-14", "1.5-2", "2-3*", "-4"]:
            with self.assertRaises(ValueError):
                spans(12, {1, 7}, [s], [], 24)

    def test_watch_an_occlusion_and_release_in_the_presence_of_camera_motion(self):
        from types import SimpleNamespace
        from watch_focus import moments

        b = self.visual_take()
        b.refs.fps = 8
        b.refs.hold[1:3] = True
        curve = np.arange(b.count)[:, None, None] * 0.14
        b.trunk += curve
        b.refs.trunk += curve
        v = SimpleNamespace(
            arrays=dict(
                seen=np.ones((b.count, 21), bool),
                image=np.zeros((b.count, 21, 2)) + curve,
                played_screen=np.zeros((b.count, 4, 2)) + curve,
            ),
            details=dict(review=[]),
        )
        v.arrays["seen"][7:, 5] = False
        motion = moments(b, v)
        self.assertEqual([x["frame"] for x in motion], [4, 8])
        self.assertEqual(motion[1]["part"], "right_arm")
        b.refs.cut[7] = True
        self.assertEqual([x["frame"] for x in moments(b, v)], [4])
        v.details["review"] = [dict(first=6, part="left_leg", check="arc reversal")]
        self.assertIn(6, [x["frame"] for x in moments(b, v)])

    def test_watch_protects_declared_anchors_and_only_the_requested_arm(self):
        from direct_keys import validate

        b = self.visual_take()
        z = self.visual_note()
        trial = dict(
            name="A",
            reason="Load on the way up.",
            keys={"5": {"right_arm": {"direction": [1, 0, 0]}}},
        )
        plan = dict(source="version", intent="Reach", visual=z, trials=[trial])
        info = {"frames": {}}
        locked, _, checked = validate(plan, "version", info, b)
        self.assertEqual(locked, {1, 3, 8, 10})
        self.assertEqual(list(checked[0][2]), [5])
        for update in [
            dict(anchors=z["anchors"][:1]),
            dict(channels=["right_leg"]),
            dict(channels=["right_arm"] * 2),
            dict(uncertain=None),
            dict(problem=" "),
            dict(balance="balance in air"),
            {"to": 5},
        ]:
            with self.assertRaises(ValueError):
                validate(dict(plan, visual=dict(z, **update)), "version", info, b)
        for update in [
            dict(protect=[5]),
            dict(trials=[trial, trial]),
            dict(trials=[dict(trial, keys={"3": trial["keys"]["5"]})]),
        ]:
            with self.assertRaises(ValueError):
                validate(dict(plan, **update), "version", info, b)
        b.refs.cuts.add(6)
        with self.assertRaises(ValueError):
            validate(plan, "version", info, b)

    def test_auto_torso_target_never_supersedes_a_pin_or_a_hold(self):
        from direct_keys import validate

        b = self.visual_take()
        b.refs.guard.add(5)
        b.refs.torso_only = {5}
        z = self.visual_note()
        trial = dict(
            name="A",
            reason="Recover hand",
            keys={"5": {"right_arm": {"direction": [0.4, 0.1, 0.2]}}},
        )
        d = dict(source="s", intent="Reach", visual=z, trials=[trial])
        with self.assertRaises(ValueError):
            validate(d, "s", {"frames": {}}, b)
        d["goals"] = [dict(part="right_arm", frame=5, at=[0.3, 0.4])]
        locks, _, _ = validate(d, "s", {"frames": {}}, b)
        self.assertNotIn(5, locks)
        for info in [
            dict(frames={}, pins=[5]),
            dict(frames={"5": {"method": "marks"}}),
            dict(frames={"5": {"method": "2d", "corrected": {"hip": [0.4, 0.4]}}}),
        ]:
            with self.assertRaises(ValueError):
                validate(d, "s", info, b)
        with self.assertRaises(ValueError):
            validate(dict(d, protect=[5]), "s", {"frames": {}}, b)
        b.refs.sheets = [(4, 7)]
        with self.assertRaises(ValueError):
            validate(d, "s", {"frames": {}}, b)

    def test_watch_timing_uses_the_chosen_subframe_without_overwriting_a_hold(self):
        from watch_motion import timing

        b = self.visual_take()
        b.world[15, 2, :3, 2] = [0, 1, 0]
        q = dict(part="right_arm", frame=5, read=4.75, **{"from": 4, "to": 6})
        keys = {}
        timing(q, b, keys, (3, 8), set())
        self.assertEqual(keys, {"5": {"right_arm": {"direction": [0, -1, 0]}}})
        timing(dict(q, pivot="center"), b, keys := {}, (3, 8), set())
        self.assertEqual(keys["5"]["right_arm"]["seat"], [0, 1, 0])
        with self.assertRaises(ValueError):
            timing(q, b, {}, (3, 8), {5})
        for at_tick in [4, 4.1, 5, 6]:
            with self.assertRaises(ValueError):
                timing(dict(q, read=at_tick), b, {}, (3, 8), set())
        b.refs.hold[4] = True
        with self.assertRaises(ValueError):
            timing(q, b, {}, (3, 8), set())
        b.refs.hold[:] = False
        b.refs.support[4, 0] = True
        with self.assertRaises(ValueError):
            timing(q, b, {}, (3, 8), set())

    def test_no_change_outside_the_beat_or_unrelated_channel_at_quarters(self):
        from watch_motion import audit

        a, b = self.visual_take(), self.visual_take()
        note = self.visual_note()
        self.assertTrue(audit(a, b, note, {}))
        b.world[17, 2, 0, 3] += 0.05
        result = {}
        self.assertFalse(audit(a, b, note, result))
        self.assertEqual(result["affected_range"], [5.25, 5.25])
        b.world[17, 3, 0, 3] += 0.01
        self.assertIn("unaffected", " ".join(audit(a, b, note, {})))
        b.world[8, 2, 0, 3] += 0.05
        self.assertIn("escaped", " ".join(audit(a, b, note, {})))

    def test_flight_preserves_relative_blocks_and_mass_path_even_between_keys(self):
        from watch_motion import audit

        a, b = self.visual_take(), self.visual_take()
        note = dict(self.visual_note(), balance="Keep the same airborne path")
        a.refs.air[:] = b.refs.air[:] = True
        # A pre-existing one-sample hiccup in the torso is eliminated
        # by moving the arm. Net world-space centre of mass is unchanged.
        a.world[17, :, 0, 3] += 0.01
        a.world[17, 2, 0, 3] -= 0.07
        self.assertEqual(audit(a, b, note, {}), [])
        b.world[17, 1, 2, 3] += 0.006
        self.assertIn("second block", " ".join(audit(a, b, note, {})))
        b.world[17, 1, 2, 3] -= 0.006
        a.sole[17, 5] = 0
        self.assertIn("grounded", " ".join(audit(a, b, note, {})))

    def test_packet_hash_includes_timing_names_and_bytes(self):
        from watch_views import signature

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a = p / "timing.json"
            a.write_bytes(b"1")
            key = signature(p)
            a.write_bytes(b"2")
            self.assertNotEqual(key, signature(p))
            a.write_bytes(b"1")
            self.assertEqual(key, signature(p))
            a.rename(p / "other")
            self.assertNotEqual(key, signature(p))
            a.symlink_to(p / "other")
            with self.assertRaises(ValueError):
                signature(p)

    def test_motion_guide_differentiates_in_seconds_without_bridging_cuts(self):
        from motion_evidence import rate, segment_axes, facing, JOINTS

        time = np.arange(8, dtype=float) / 24
        t = time[:, None, None]
        v = np.concatenate([t * 2, t * 0, t * 3], axis=2)
        v[3:] += 200.0
        v[5] = np.nan
        cuts = np.array([True, False, False, True, False, False, False, False])
        vel = rate(v, time, cuts)
        for i in (0, 1, 2, 3, 4, 6, 7):
            np.testing.assert_allclose(vel[i, 0], [2, 0, 3], atol=1.0e-10)
        self.assertTrue(np.isnan(vel[5]).all())
        self.assertTrue(np.nanmax(abs(rate(vel, time, cuts))) < 1.0e-8)
        with self.assertRaises(ValueError):
            rate(v, time[::-1], cuts)
        x = np.zeros((1, len(JOINTS), 3))
        x[:, 1, 2] = 1
        x[:, 3] = [1, 0, 1]
        x[:, 6] = [-1, 0, 1]
        x[:, 9, 0] = 0.5
        x[:, 12, 0] = -0.5
        x[:, 4] = [1, 0, 0]
        x[:, 5] = [1, 0, -1]
        np.testing.assert_allclose(facing(x)[0, 1], np.eye(3))
        self.assertTrue(np.isnan(segment_axes(x)[0, 2, :, 0]).all())
        x[:, 5] = [1, 1, 0]
        self.assertAlmostEqual(float(np.linalg.det(segment_axes(x)[0, 2])), 1.0)

    def test_explicit_keys_and_source_anchors(self):
        from types import SimpleNamespace
        from direct_keys import validate

        info = dict(
            pins=[3],
            frames={
                "4": {"method": "marks"},
                "5": {"method": "2d", "corrected": {"hip": [0.5, 0.5]}},
            },
        )
        refs = SimpleNamespace(cuts={1, 12}, sheets=[(5, 8)], aspect=1.5)
        b = SimpleNamespace(count=15, refs=refs)
        trial = dict(name="Reach", reason="The wrist passed a handle.", keys={"9": {"twist": 2}})
        d = dict(
            source="measure",
            intent="Hold the cup.",
            protect=[2],
            goals=[dict(frame=9, part="right_arm", at=[0.8, 0.2])],
            trials=[trial],
        )
        protect, goals, trials = validate(d, "measure", info, b)
        np.testing.assert_allclose(goals[9, "right_arm"][0], [0.45, 0.3])
        self.assertEqual(protect, {1, 2, 3, 4, 5, 6, 7, 8, 11, 12})
        self.assertEqual(trials[0][2], {9: dict(twist=2.0)})
        with self.assertRaisesRegex(ValueError, "changed"):
            validate(d, "other", info, b)
        for f in protect:
            trial["keys"] = {str(f): {"lean": 4}}
            with self.assertRaisesRegex(ValueError, "Protected"):
                validate(d, "measure", info, b)
        for v in (
            dict(lean=float("nan")),
            dict(right_arm={"direction": [0, 0, 0]}),
            dict(travel=[0, 0, 0]),
            dict(tilt=True),
        ):
            trial["keys"] = {"9": v}
            with self.assertRaises(ValueError):
                validate(d, "measure", info, b)

    def test_optional_3d_reader_axes_and_missing_hip(self):
        from types import SimpleNamespace
        from depth_guide import unpack, detect
        from motion_evidence import JOINTS

        b = SimpleNamespace(count=2, refs=SimpleNamespace(aspect=1.0, cut=np.array([1, 0], bool)))
        raw = np.zeros((2, 133, 6))
        raw[:] = [0.5, 0.65, 280, 0.7, 0.6, 0.7]
        raw[:, 5:7, 1] = 0.35
        raw[:, 10, :3] = [0.8, 0.2, 350]
        raw[1, 11:13, 3:] = 0
        uv = np.full((2, len(JOINTS), 2), np.nan)
        uv[:, 0] = [0, -0.15]
        uv[:, 1] = [0, 0.15]
        rel, img, _, scores, _ = unpack(raw, {}, b, uv, np.isfinite(uv).all(-1))
        self.assertLess(rel[0, 5, 2], 0)
        np.testing.assert_allclose(img[0, 5], [0.3, 0.3])
        self.assertTrue(np.isnan(rel[1]).all())
        self.assertTrue(np.isnan(scores[1]).all())
        with self.assertRaises(ValueError):
            detect(None, None, [0, 0, 1, 1])

    def test_measured_split_stance_is_grounded_without_widening_straight_poses(self):
        from retarget import stance
        from seating import classic_pose, sole

        rows = {}
        for i in range(1, 9):
            sample = sketch()
            for k in ["left_leg", "right_leg", "right_arm", "left_arm"]:
                sample.pop(k)
            sample.update(right_ankle=[0.32, 0.86], left_ankle=[0.68, 0.86])
            rows[i] = drawing(sample, 1.0, "front", str(i), manual=False)
        feet = stance(rows, 1.0)
        self.assertAlmostEqual(feet["right_leg"]["at"][0], 1.44, places=4)
        row = dict(hip=1.85, lean=0, tilt=0, twist=0)
        for part in feet:
            block = classic_pose(row, feet)[part]
            self.assertAlmostEqual(sole(block), 0)
            self.assertAlmostEqual(abs((block[0] + block[1][:, 2])[0]), 0.54, places=4)
        for s in rows.values():
            s["uv"]["left_ankle"][0] = 0.459
        self.assertIsNone(stance(rows, 1.0))

    def test_caption_can_join_two_long_holds_but_not_a_moving_wrist_or_a_pin(self):
        from drawing_clock import merge_runs

        a = np.full((192, 320, 3), 76, np.uint8)
        b = a.copy()
        cv2.putText(b, "HOLD THE POSE FOR TWO", (9, 171), 0, 0.78, (255, 255, 255), 2, 16)
        data = drawing(sketch(), 1.6, "front", "a", manual=False)
        paths = {1: a, 5: b, 8: b}
        rows = {f: data for f in paths}
        runs = [(1, 4), (5, 8)]

        def test(fixed=()):
            return merge_runs(runs, paths, rows, fixed, (), lambda a: a)

        self.assertEqual(test(), [(1, 8)])
        self.assertEqual(test([5]), runs)
        b[92:98, 93:97] = 255
        self.assertEqual(test(), runs)
        b[92:98, 93:97] = 76
        d = drawing(sketch(), 1.6, "front", "b", manual=False)
        d["uv"]["left_wrist"][0] += 0.055
        rows[5] = d
        self.assertEqual(test(), runs)

    def test_player_track_crossing_miss_and_ambiguous_groups(self):
        from person_path import route

        box = [0, 0, 1, 1]
        ticks = list(range(1, 19))
        seen = {}
        group = {}
        for f in ticks:
            x = 0.14 + 0.04 * f
            group[f] = [
                (np.array([1.0 - x, 0.5]), np.array([0.19, 0.4]), 0.91, np.array([0.0, 1.0])),
                (np.array([x, 0.5]), np.array([0.20, 0.4]), 0.91, np.array([1.0, 0.0])),
            ]
            if f == 8:
                group[f].pop()
            if f in (2, 4, 5):
                seen[f] = dict(hip=np.array([x, 0.55]), neck=np.array([x, 0.44])), 1.0
        self.assertIsNone(route(group, {}, ticks, 1.0, box))
        windows = route(group, seen, ticks, 1.0, box)
        self.assertIsNotNone(windows)
        for i in ticks:
            self.assertAlmostEqual((windows[i][0] + windows[i][2]) / 2, 0.14 + 0.04 * i, places=3)

    def test_temporal_windows_keep_visibility_and_distinct_actors(self):
        from motion_prior import Motion, windows
        from repair_net import Reader
        from repair_features import WINDOW, WIDTH

        rows = {j: drawing(sketch(), 1.6, "front", str(j), manual=False) for j in range(11, 30)}
        self.assertIsNone(windows({11: rows[11]}, 1.6, []))
        del rows[15]
        rows[18]["discounted"] = {"left_wrist": "other player"}
        x, h, p = windows(rows, 1.6, [[11, 13]])
        self.assertEqual(x.shape, (19, 33, 50))
        self.assertEqual(x[2, 16, 49], 1)
        self.assertEqual(p[7, 8, 2], 0)
        self.assertFalse(p[4].any())
        motion = Motion()
        out = motion.run(x)
        self.assertEqual(out.shape, (19, 33, 87))
        repair = Reader()
        self.assertEqual(repair.run(np.zeros((3, WINDOW, WIDTH))).shape, (3, WINDOW, 13))
        with self.assertRaises(ValueError):
            motion.run(x[:, :32])
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / "invalid.onnx"
            bad.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "revision"):
                Reader(bad)
            with self.assertRaisesRegex(ValueError, "revision"):
                Motion(bad)

    def test_foreshortened_forearm_keeps_the_wrist(self):
        from retarget import bend

        marks = sketch()
        marks["right_arm"] = [[0.4, 0.34], [0.43, 0.235], [0.43, 0.232]]
        q = drawing(marks, 1, "front", "F1", manual=False)
        v = bend(q, "right_arm", np.eye(3), {}, candidate.CLASSIC)
        self.assertIn("right_arm", v)
        self.assertEqual(v["right_elbow"][2], 0)
        # An explicitly supplied degenerate bone is not an automatic guess.
        q["method"] = "marks"
        self.assertFalse(bend(q, "right_arm", np.eye(3), {}, candidate.CLASSIC))

    def test_zoom_uses_actor_layer_and_releases_the_hand(self):
        from drawing_clock import zoom

        rng = np.random.default_rng(191)
        im = rng.integers(8, 245, (256, 320, 3), np.uint8)
        # Texture survives subpixel resampling. The flat far background
        # moves separately so whole-frame flow is a poor test.
        im = cv2.GaussianBlur(im, (5, 5), 1.1)
        uv = drawing(sketch(), 1.25, "front", "A", manual=False)["uv"]
        affine = np.array([[0.972, 0.0, 10.0], [0.0, 0.972, 4.0]])
        other = cv2.warpAffine(im, affine, (320, 256))
        other[:, :88] = im[:, :88]
        self.assertEqual(zoom(im, other, uv), "pan")
        x, y = np.rint(affine @ np.r_[uv["right_wrist"] * [320, 256], 1]).astype(int)
        other[y - 15 : y + 15, x - 15 : x + 15] = other[25:55, 13:43]
        self.assertIsNone(zoom(im, other, uv))
        self.assertIsNone(zoom(im, im, uv))

    def test_missing_wrist_and_an_isolated_weak_peak(self):
        from hidden_wrist import recover

        def series(peak, start=1):
            rows = {}
            readings = {}
            for f in range(start, 5):
                mid = f in (2, 3)
                p = sketch()
                p["right_arm"] = [[0.4, 0.34], [0.41, 0.16], [0.42, 0.15]]
                d = drawing(p, 1, "front", str(f), manual=False)
                if not mid:
                    d["uv"].pop("right_wrist")
                    d["xyz"].pop("right_wrist")
                    d["uv"]["right_elbow"] = np.array([0.41, 0.45])
                    d["xyz"]["right_elbow"] = np.array([-0.41, 0.0, -0.45])
                rows[f] = d
                v = np.array([0.42, 0.15] if mid else [0.44, 0.51])
                readings[f] = {"right_wrist": (v, peak if mid else 5.2)}
            recover(rows, readings, 1.0)
            return rows

        lost = series(6.1)
        self.assertNotIn("right_wrist", lost[1]["uv"])
        self.assertIn("right_wrist", lost[1]["inferred"])
        self.assertLess(lost[2]["inferred"]["right_wrist"][1], 0)
        self.assertNotIn("right_wrist", lost[2]["uv"])
        self.assertEqual(lost[2]["discounted"]["right_wrist"], [0.42, 0.15])
        for shot in (series(8.2), series(6.1, 2)):
            self.assertNotIn("discounted", shot[2])
            np.testing.assert_allclose(shot[2]["uv"]["right_wrist"], [0.42, 0.15])

    def test_palm_and_neighbors_must_agree_to_replace_a_weak_wrist(self):
        from hidden_wrist import align

        def candidate(peak=5.95, palm=(0.38, 0.58), split=False):
            rows = {f: drawing(sketch(), 1, "front", str(f), manual=False) for f in (1, 2, 3)}
            if split:
                rows[3]["angle"] = (90, 0)
            point = np.array([0.715, 0.34])
            d = rows[2]
            original = d["xyz"]["right_wrist"].copy()
            d["uv"]["right_wrist"] = point
            align(rows, {2: {"right_wrist": (point, peak, np.array(palm), 5.0)}}, 1.0)
            return d, original

        corrected, orig = candidate()
        np.testing.assert_allclose(corrected["uv"]["right_wrist"], [0.38, 0.58])
        self.assertFalse(np.allclose(corrected["xyz"]["right_wrist"], orig))
        self.assertEqual(corrected["filtered"]["right_wrist"], [0.715, 0.34])
        for d, _ in (candidate(7.1), candidate(palm=(0.73, 0.34)), candidate(split=True)):
            self.assertNotIn("filtered", d)
            np.testing.assert_allclose(d["uv"]["right_wrist"], [0.715, 0.34])

    def test_side_bend_can_cross_horizontal_and_complete_a_wheel(self):
        from retarget import shape, trunk

        def body(t, yaw, depth=0.0):
            y = np.radians(t)
            ray = np.array((np.sin(y), depth, np.cos(y)))
            p = dict(hip=np.zeros(3), neck=ray, crown=1.5 * ray)
            return dict(xyz=p, method="2d", angle=(yaw, 0), rigid=set())

        for yaw in (0, 180):
            for side in (-1, 1):
                previous = {}
                for theta in (
                    0,
                    45,
                    84,
                    89,
                    91,
                    89,
                    92,
                    87,
                    93,
                    116,
                    167,
                    180,
                    196,
                    258,
                    299,
                    340,
                    360,
                ):
                    d = body(theta * side, yaw)
                    q = shape(d, previous, False, False)
                    self.assertAlmostEqual(q["lean"], 0)
                    self.assertAlmostEqual(q["tilt"], -theta * side)
                    np.testing.assert_allclose(q["look"], [0, 0, -theta * side], atol=1e-6)
                    np.testing.assert_allclose(trunk(d)[3][:, 2], d["xyz"]["neck"], atol=1e-6)
                # A measured depth axis and a side view preserve their pitch.
                for method, y, depth in (("3d", 0, 0.25), ("2d", 90, 0.4), ("2d", 0, -0.3)):
                    d = body(35, y, depth)
                    d["method"] = method
                    q = shape(d, previous, False, False)
                    self.assertNotIn("plane", previous)
                    self.assertAlmostEqual(
                        q["lean"], np.degrees(np.arctan2(depth, np.cos(np.radians(35))))
                    )
                    self.assertLess(abs(q["tilt"]), 40)

    def test_profile_shoulders_do_not_force_a_full_turn(self):
        from retarget import trunk

        q = dict(
            method="2d",
            angle=(90, 0),
            xyz={
                "hip": np.zeros(3),
                "neck": np.array([0.0, 0.0, 1.0]),
                "right_shoulder": np.array([1.0e-16, 0.08, 1.0]),
                "left_shoulder": np.array([-1.0e-16, -0.08, 1.0]),
            },
        )
        self.assertAlmostEqual(trunk(q)[2], np.degrees(np.arcsin(0.16 / 0.78)))
        q["method"] = "3d"
        self.assertAlmostEqual(trunk(q)[2], 70)
        q.update(method="2d", corrected={"neck": [0, 0]})
        self.assertAlmostEqual(trunk(q)[2], 70)

    def test_tracking_camera_guards_scale_without_changing_a_normal_shot(self):
        from frame_limits import cover

        ticks = list(range(1, 25))
        basis = np.eye(3)[[0, 2, 1]]
        plan = dict(fps=24, aspect=1.0)
        group = {
            f: {
                "torso": np.zeros(3),
                "body": {"torso": (np.zeros(3), np.eye(3))},
                "uv": {"neck": np.array([0.5, 0.40]), "hip": np.array([0.5, 0.60])},
            }
            for f in ticks
        }
        eye = np.tile([0.0, 0.0, 10.0], (len(ticks), 1))
        cover(ticks, group, eye, basis, plan, 60)
        np.testing.assert_allclose(eye[:, 2], 10.0)
        group[13]["uv"]["neck"][1] = 0.50
        cover(ticks, group, eye, basis, plan, 60)
        self.assertGreater(eye[12, 2], 11)
        self.assertGreater(eye[12, 2], eye[6, 2])
        self.assertGreater(eye[6, 2], 10)
        self.assertLess(eye[:, 2].max(), 12.3)

    def test_uncropped_subject_can_be_recovered_without_switching_players(self):
        from wholebody import recover, subject_window

        def row(f, x):
            y = np.array([x, 0.51])
            return {"hip": y, "neck": y - [0.01, 0.10]}, 1.0

        frames = list(range(1, 15))
        key = {f: row(f, 0.71 + 0.01 * f) for f in (1, 2, 3, 6, 13)}
        self.assertIsNotNone(subject_window(key, frames))
        self.assertIsNone(subject_window({**key, 6: row(6, 0.18)}, frames))
        self.assertIsNone(subject_window(key, frames[:4]))

        def trial(value):
            return [(f, *row(f, value + 0.01 * f)) for f in frames]

        full = (0.0, 0.0, 1.0, 1.0)
        with patch("wholebody.predict", return_value=trial(0.71)) as read:
            self.assertIsNone(recover(None, {}, frames, [0.4, 0.2, 1, 0.8], key))
            read.assert_not_called()
            box, batch, _ = recover(None, {}, frames, full, key)
            self.assertEqual(len(batch), 14)
            self.assertGreater(box[0], 0.32)
            self.assertLessEqual(box[2], 1.0)
        with patch("wholebody.predict", return_value=trial(0.61)):
            self.assertIsNone(recover(None, {}, frames, full, key))

    def test_moving_crop_never_supplies_a_pose_or_hops_onto_the_next_player(self):
        from body_window import anchors, follow

        def pose(x):
            return {"hip": np.array([x, 0.55]), "neck": np.array([x, 0.44])}, 1.0

        order = list(range(1, 29))
        box = [0.0, 0.12, 0.95, 0.88]
        path = {f: pose(0.10 + 0.025 * f) for f in order}
        seed = {f: path[f] for f in (9, 10, 11, 14, 15, 16, 17, 18, 19)}
        self.assertIsNone(anchors({**seed, 11: pose(0.9)}, order, box))
        self.assertIsNone(anchors(path, order, box))
        self.assertIsNone(anchors(seed, order[:4] + order[5:], box))

        def detect(other=False):
            def sample(net, paths, frames, windows, hands):
                for f in frames:
                    # F4 has no measurement at all.
                    uv, aspect = pose(0.19) if other and f >= 26 else path[f]
                    yield f, uv if f != 4 else {}, aspect

            return sample

        windows, found, _ = follow(None, {}, order, box, seed, detect())
        self.assertEqual(set(found), set(order) - {4})
        self.assertLess(windows[1][0] + 0.35, windows[28][0])
        self.assertIsNone(follow(None, {}, order, box, seed, detect(True)))

    def test_profile_entry_before_a_turn_and_no_reverse_approach(self):
        from wholebody import facing

        def run(index, sign=1.0, reverse=False):
            entry = index < 9
            x = 0.5 + sign * (-1 if reverse else 1) * 0.021 * (min(index, 8) - 4)
            span = 0.010 if entry else 0.036
            pts = dict(
                neck=[x, 0.45],
                hip=[x, 0.55],
                head=[x, 0.40],
                left_shoulder=[x - span, 0.45],
                right_shoulder=[x + span, 0.45],
                left_hip=[x - span * 0.8, 0.55],
                right_hip=[x + span * 0.8, 0.55],
            )
            if entry:
                pts["nose"] = [x + sign * 0.024, 0.41]
            return {k: np.array(p) for k, p in pts.items()}, 1.0

        for sign, name in ((1, "right"), (-1, "left")):
            self.assertEqual(facing([run(i, sign) for i in range(27)]), name)
            self.assertEqual(facing([run(i, sign, True) for i in range(27)]), "back")

    def test_sustained_crossing_needs_more_than_continuity(self):
        from continuity import brief_swaps

        rows = {f: {"method": "2d"} for f in range(1, 23)}
        tagged = [2, 3, *range(7, 16), 20]
        self.assertEqual(brief_swaps(rows, list(rows), tagged, "leg", 24), [2, 3, 20])
        self.assertEqual(
            [f for f, v in rows.items() if v.get("identity_review")], list(range(7, 16))
        )
        for r in rows.values():
            r["method"] = "r6"
        self.assertEqual(brief_swaps(rows, list(rows), tagged, "leg", 24), tagged)
        for r in rows.values():
            r["method"] = "2d"
        self.assertEqual(brief_swaps(rows, list(rows), tagged, "leg", 60), tagged)

    def test_reassign_an_impossible_forearm_only_with_two_agreeing_crops(self):
        from crossing_arm import verify

        def measurements():
            group = {}
            for f in range(1, 4):
                uv = dict(
                    hip=[0.50, 0.60],
                    neck=[0.50, 0.40],
                    right_shoulder=[0.60, 0.40],
                    right_elbow=[0.66, 0.48],
                    right_wrist=[0.66, 0.57],
                )
                if f == 2:
                    uv.update(right_elbow=[0.50, 0.49], right_wrist=[0.69, 0.20])
                group[f] = drawing(uv, 1.0, "back", "test", manual=False)
            return group

        def run(conflict):
            d = measurements()
            old = {k: v.copy() for k, v in d[2]["uv"].items()}

            def predict(net, paths, order, boxes, wrists):
                self.assertEqual(order, [2])
                p = measurements()[1]["uv"]
                if conflict and np.ptp(boxes[2][1::2]) > 0.5:
                    p["right_wrist"] = np.array([0.73, 0.57])
                wrists[2] = {"right_wrist": (p["right_wrist"], 6.5)}
                yield 2, p, 1.0

            verify(None, {}, d, 1.0, predict)
            np.testing.assert_allclose(d[2]["uv"]["neck"], old["neck"])
            if conflict:
                self.assertNotIn("rechecked", d[2])
                np.testing.assert_allclose(d[2]["uv"]["right_wrist"], old["right_wrist"])
            else:
                np.testing.assert_allclose(d[2]["uv"]["right_wrist"], [0.66, 0.57])
                np.testing.assert_allclose(d[2]["rechecked"]["right_wrist"], old["right_wrist"])
                np.testing.assert_allclose(
                    d[2]["xyz"]["right_wrist"], [0.66, 0.0, -0.57], atol=1e-6
                )

        run(True)
        run(False)

    def test_no_interpolation_across_a_cut_with_one_hidden_sleeve(self):
        from clearance_fit import enter

        keys = {
            1: dict(right_arm=np.array([-43.0, 0, 0]), right_elbow=np.zeros(3)),
            2: {},
            3: {},
            4: dict(right_arm=np.array([95.0, 0, 0]), right_elbow=np.ones(3)),
        }
        observed = {i: dict(method="2d", uv={}) for i in keys}
        enter(keys, observed, [1, 2], 24)
        for f in (2, 3):
            self.assertEqual(keys[f]["right_arm"][0], 95)
            self.assertEqual(observed[f]["uv"], {})
        self.assertEqual(keys[1]["right_arm"][0], -43)
        del keys[2]["right_arm"]
        observed[3]["method"] = "marks"
        enter(keys, observed, [1, 2], 24)
        self.assertNotIn("right_arm", keys[2])

    def test_visible_hand_clearance_respects_the_camera_ray(self):
        from clearance_fit import sleeve
        from seating import gap, HALF

        blocks = {
            "torso": (np.array([0.0, 0.0, 3.0]), np.eye(3)),
            "right_arm": (np.array([1.42, 0.32, 2.37]), np.eye(3)),
            "right_leg": (np.array([0.78, -0.34, 1.0]), np.eye(3)),
        }
        ray = np.array([0.0, 1.0, 0.0])
        delta = sleeve(blocks, "right_arm", ray, True, np.zeros(3))
        self.assertLess(np.linalg.norm(delta[[0, 2]]), 0.0091)
        p, m = blocks["right_arm"]
        before = gap(blocks["right_leg"], HALF, (p, m))
        after = gap(blocks["right_leg"], HALF, (p + delta, m))
        self.assertGreater(after, before + 0.04)
        self.assertGreater(after, -0.157)

    def test_profile_vote_needs_consistent_nose_and_shoulder_evidence(self):
        from wholebody import facing

        def row(i, d):
            return (
                dict(
                    neck=np.array([0.5, 0.5]),
                    hip=np.array([0.5, 0.6]),
                    head=np.array([0.5, 0.455]),
                    nose=np.array([0.5 + d * (0.021 if i % 2 else 0.012), 0.46]),
                    right_shoulder=np.array([0.51, 0.5]),
                    left_shoulder=np.array([0.49, 0.5]),
                ),
                1.0,
            )

        even = [row(i, 1) for i in range(16)]
        self.assertEqual(facing(even), "right")
        self.assertEqual(facing([row(i, -1) for i in range(16)]), "left")
        self.assertEqual(facing([row(i, 1 if i < 8 else -1) for i in range(16)]), "auto")

    def test_tucked_jump_needs_two_real_contacts_and_one_chest_arc(self):
        from background_motion import tucked, departures

        pts = np.zeros((34, 4, 2))
        pts[:, :, 1] = [0, -1, 1.7, 1.65]
        t = np.linspace(0, 1, 19)
        arc = 4 * t * (1 - t)
        pts[7:26, :2, 1] -= arc[:, None]
        pts[7:26, 2:, 1] -= (arc * (1.0 + 0.72 * np.sin(2 * np.pi * t) ** 2))[:, None]
        pts[7:26, :, 0] = np.linspace(0, 3, len(arc))[:, None]
        pts[26:, :, 0] = 3
        self.assertTrue(tucked(pts, 24))
        events = departures(pts, 24)
        self.assertEqual([(a, b) for a, b, _ in events], [(7, 25)])
        single = pts.copy()
        single[:, 3, 1] = 1.70
        self.assertFalse(tucked(single, 24))
        pts[17, 0:2, 1] += 1.0
        self.assertFalse(tucked(pts, 24))
        self.assertFalse(tucked(pts[:24], 24))

    def test_panning_holds_and_uninterrupted_motion(self):
        from drawing_clock import repeated

        rng = np.random.default_rng(19)
        plates = []
        for _ in range(4):
            a = rng.integers(0, 256, (200, 280, 3), dtype=np.uint8)
            plates.extend([a, np.roll(a, 3, axis=1)])
        paths = {i: i for i in range(1, 9)}
        rows = {f: drawing(sketch(), 1.4, "front", str(f), manual=False) for f in paths}

        def detect(images, edges):
            return repeated(paths, rows, set(edges), set(), lambda i: images[i - 1])

        self.assertEqual(detect(plates, [1]), [(f, f + 1, True) for f in (1, 3, 5, 7)])
        self.assertFalse(detect(plates, [1, 5]))
        self.assertFalse(detect([np.roll(plates[0], i, 1) for i in range(8)], [1]))
        rows[4]["corrected"] = {"head": [0.5, 0.25]}
        self.assertFalse(detect(plates, [1]))

    def test_on_twos_distinguish_a_pan_and_a_camera_cut(self):
        from landmarks import reframes

        def draw(xs):
            return {
                f: drawing(sketch(float(x)), 1, "front", str(f), manual=False)
                for f, x in enumerate(np.repeat(xs, 2), 1)
            }

        rows = draw([0.18, 0.25, 0.37, 0.50, 0.63, 0.72, 0.75])
        self.assertEqual(reframes(rows, [1], 1), [])
        rows = draw([0.18, 0.21, 0.23, 0.62, 0.65, 0.68, 0.72])
        self.assertEqual(reframes(rows, [1], 1), [7])
        self.assertEqual(reframes(rows, [1, 7], 1), [])

    def test_jump_requires_two_feet_a_trunk_and_ground_on_both_sides(self):
        from background_motion import departures, quiet_spans

        seq = np.zeros((33, 4, 2))
        seq[:, :, 1] = [0.0, -1.0, 1.45, 1.44]
        t = np.linspace(0, 1, 15)
        air = 4 * t * (1 - t)
        self.assertFalse(departures(seq, 24))
        seq[8:23, :2, 1] -= air[:, None]
        self.assertFalse(departures(seq, 24))
        seq[8:23, 2, 1] -= air
        self.assertFalse(departures(seq, 24))
        seq[8:23, 3, 1] -= air
        arcs = departures(seq, 24)
        self.assertEqual(len(arcs), 1)
        a, b, h = arcs[0]
        self.assertEqual((a, b), (8, 22))
        self.assertAlmostEqual(h, 1.7, places=4)
        rests = quiet_spans(seq, True, arcs, 24)
        self.assertEqual(len(rests), 4)
        self.assertTrue(all(j <= a or i >= b for i, j, _ in rests))
        self.assertFalse(departures(seq[:19], 24))
        seq[14:17, 3, 1] = np.nan
        self.assertFalse(departures(seq, 24))

    def test_background_translation_cancels_subject_pan(self):
        from background_motion import analyse, departures, displacement

        rng = np.random.default_rng(222)
        img = rng.integers(0, 256, (216, 320, 3), dtype=np.uint8)
        paths = {}
        rows = {}
        with tempfile.TemporaryDirectory() as tmp:
            for f in range(1, 18):
                path = Path(tmp) / f"frame{f}.png"
                self.assertTrue(cv2.imwrite(str(path), np.roll(img, 2 * f, axis=1)))
                paths[f] = path
                rows[f] = drawing(
                    sketch(0.38 + 2 * f / 320), 320 / 216, "front", str(f), manual=False
                )
            points, scene, _ = analyse(paths, rows, sorted(rows), 320 / 216, 24)
            self.assertLess(np.ptp(points[:, 0, 0]), 0.006)
            self.assertAlmostEqual(scene[-1, 0], 32 / 216, places=3)
            self.assertFalse(departures(points, 24))
        blank = np.zeros((128, 160), np.uint8)
        self.assertIsNone(displacement((blank, blank), (blank, blank)))

    def test_pair_choice_penalises_an_unobserved_rotation_reversal(self):
        from camera_reach import ARMS, Option, path

        def pair(turn):
            return Option(0, np.zeros(3), np.zeros(3), (), np.zeros(3), spin(0, turn)), None

        choices = [
            (1, np.array([0.0]), [pair(0)]),
            (2, np.array([0.0, 0.31]), [pair(40), pair(1)]),
            (3, np.array([0.0]), [pair(2)]),
        ]
        obs = {i: drawing(sketch(), 1, "front", str(i), manual=False) for i in (1, 2, 3)}
        self.assertEqual(path(choices, obs, ARMS, 24), [0, 1, 0])
        obs[2]["uv"]["right_wrist"][1] -= 0.36
        self.assertEqual(path(choices, obs, ARMS, 24), [0, 0, 0])

    def test_torso_space_arm_interpolation_respects_an_unobserved_cut(self):
        import copy
        from retarget import shape
        from camera_reach import normalize
        from seating import constrain

        data = {f: drawing(sketch(), 1.5, "front", str(f), manual=False) for f in [1, 2, 4]}
        for key in ["xyz", "uv"]:
            del data[2][key]["right_wrist"]
        samples = {
            f: shape(row, {}, candidate.CLASSIC, False) | {"hip": 2.0} for f, row in data.items()
        }
        constrain(samples, data, {}, candidate.CLASSIC, [1, 3])
        row = copy.deepcopy(samples)
        normalize(row, data, {"fps": 24}, candidate.CLASSIC, [1, 3])
        self.assertNotIn("right_arm", row[2])
        normalize(samples, data, {"fps": 24}, candidate.CLASSIC, [1])
        self.assertIn("right_arm", samples[2])
        self.assertNotIn("right_wrist", data[2]["uv"])

    def test_hidden_leg_gets_room_without_changing_heights(self):
        from leg_spacing import offsets
        from seating import gap, HALF

        r, other = np.array([0.08, 0.0, 1.0]), np.array([-0.06, 0.0, 1.0])
        body = {
            "right_leg": (r, np.eye(3)),
            "left_leg": (other, np.eye(3)),
            "torso": (np.array([0.0, 0.0, 2.93]), np.eye(3)),
        }
        obs = {"uv": {"right_ankle": np.zeros(2)}, "angle": [0.0, 0.0]}
        x, y = offsets(body, obs, np.zeros((2, 3)))
        self.assertEqual((x[2], y[2]), (0, 0))
        self.assertGreater(gap((r + x, np.eye(3)), HALF, (other + y, np.eye(3))), -0.2)

    def test_subject_crop_and_simcc_coordinates(self):
        from wholebody import patch as crop, decode

        image = np.full((200, 400, 3), 127, np.uint8)
        data, rect = crop(image, [0.10, 0.2, 0.50, 0.8])
        self.assertEqual(data.shape, (3, 384, 288))
        self.assertEqual(data.dtype, np.float32)
        x = np.zeros((133, 576))
        y = np.zeros((133, 768))
        x[[5, 6, 11, 12, 9], 288] = 8
        y[[5, 6, 11, 12], 384] = 7
        uv = decode(x, y, rect)
        np.testing.assert_allclose(uv["hip"], [0.30, 0.50], atol=1e-6)
        self.assertNotIn("left_wrist", uv)
        with self.assertRaisesRegex(ValueError, "133"):
            decode(x[:17], y, rect)
        y[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            decode(x, y, rect)

    def test_external_detector_only_installs_verified_bytes(self):
        from install_rtmw import store
        from io import BytesIO

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "test.onnx"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                store(BytesIO(b"test"), dest)
            self.assertFalse(dest.exists())
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_portrait_canvas_has_an_inverse_for_overlay_scores(self):
        data = {
            "role": "Actor",
            "cuts": [1],
            "canvas": [0.5, 1],
            "frames": {"1": {"method": "2d", "uv": {"hip": [0.82, 0.7]}}},
        }
        result = assess(data, 16 / 9, lambda r, f: {"hip": [0.66, 0.7]})
        self.assertAlmostEqual(result["summary"]["hip"]["worst"], 0)
        data["canvas"] = [1.0, 0.5]
        result = assess(data, 16 / 9, lambda r, f: {"hip": [0.82, 0.6]})
        self.assertAlmostEqual(result["summary"]["hip"]["worst"], 0)
        data["canvas"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "framing"):
            assess(data, 16 / 9, lambda r, f: {})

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

    def test_block_reuses_the_actor_region_unless_overridden(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            marks = guide(src)
            file = src / ("review.json" if candidate.CLASSIC else "study.json")
            original = read(file)
            for i, (saved, supplied, expected) in enumerate(
                [
                    ("0.1,.06,.88,.9", [], [0.1, 0.06, 0.88, 0.90]),
                    ("0.1,.06,.88,.9", ["--box", "0,0,1,1"], [0, 0, 1, 1]),
                    (None, [], [0, 0, 1, 1]),
                ]
            ):
                file.write_text(
                    json.dumps(original if saved is None else dict(original, actor_region=saved))
                )
                target = src / ("choice" + str(i))
                params = options(src, "--marks", marks, "--out", target, *supplied)
                self.assertEqual(solve(params), 0)
                d = read(target / "observations/points.json")
                self.assertEqual(d["region"], expected)
            file.write_text(json.dumps(dict(original, actor_region="0,0,.8,nan")))
            with self.assertRaisesRegex(ValueError, "box"):
                solve(options(src, "--marks", marks))
            self.assertFalse((src / "blocked").exists())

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
                self.assertEqual(set(read(dest / "seen.json")), {"shots", "ask"})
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

    def test_default_detection_uses_a_human_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            guide(src)
            opts = options(src)
            paths = {f: src / "ref" / f"{f:04}.jpg" for f in range(1, 9)}
            expected = drawing(sketch(), 16 / 9, "front", "test")

            def detect_people(model, images, order, *args, **kwargs):
                self.assertEqual(model, "example.onnx")
                self.assertEqual(order, list(paths))
                return {f: (expected.copy(), None) for f in order}

            with (
                patch.dict("os.environ", {"R6_HUMAN_MODEL": "example.onnx"}),
                patch("human_pose.read_people", side_effect=detect_people) as reader,
            ):
                rows = observations(candidate.study(src, opts), paths, {}, opts)[0]
            self.assertEqual(set(rows), set(paths))
            reader.assert_called_once()
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                options(src, "--detector", "r6")

    def test_pinned_frames_and_manual_priority_in_assist(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            file = guide(src)
            opts = options(
                src,
                "--marks",
                file,
                "--detector",
                "human",
                "--human-model",
                "local.onnx",
                "--assist",
                "--every",
                "6",
            )
            expected = drawing(sketch(), 16 / 9, "front", "test")
            paths = {f: src / "ref" / f"{f:04}.jpg" for f in range(1, 9)}
            targets = read(file) | {"pins": [4], "cuts": [6]}

            def read_people(model, images, order, *args, **kwargs):
                self.assertEqual(model, "local.onnx")
                self.assertEqual(order, [4, 5, 6, 7])
                return {f: (expected.copy(), None) for f in order}

            with patch("human_pose.read_people", side_effect=read_people) as reader:
                rows = observations(candidate.study(src, opts), paths, targets, opts)[0]
            self.assertEqual(set(rows), {1, 4, 5, 6, 7, 8})
            reader.assert_called_once()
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


class MovementTests(unittest.TestCase):
    def rotating(self, degrees=540, n=145, yaw=0):
        # Screen-right on a front view corresponds to actor-left.
        phase = np.radians(np.linspace(0, degrees, n))
        camera = np.array([0.0, 13.0, 2.8, 0.0, 0.0, 2.8, 36.0, 0.0])
        obs = {}
        for f, t in enumerate(phase, 1):
            dx = 0.071 * np.cos(t)
            nose = 0.039 * np.sin(t)
            pts = dict(
                neck=[0.5, 0.36],
                hip=[0.5, 0.56],
                head=[0.5, 0.29],
                nose=[0.5 + nose, 0.287],
                left_shoulder=[0.5 + dx, 0.36],
                right_shoulder=[0.5 - dx, 0.36],
                left_wrist=[0.5 + 0.68 * dx, 0.45],
                right_wrist=[0.5 - 0.68 * dx, 0.45],
                left_elbow=[0.5 + dx, 0.47],
                right_elbow=[0.5 - dx, 0.47],
            )
            obs[f] = dict(
                uv={k: np.asarray(v) for k, v in pts.items()},
                angle=(yaw, 0.0),
                method="2d",
                projection=camera.copy(),
            )
        plan = dict(clip=True, frames=n, cuts=[1], fps=30, aspect=1.0)
        return obs, plan, phase

    def test_turn_does_not_fold_at_profile_or_apply_across_a_cut(self):
        from full_turn import facing

        for yaw in [0, 90, -90, 180]:
            for degrees in (540, -450):
                obs, plan, truth = self.rotating(degrees, yaw=yaw)
                mid = np.zeros((len(truth), 3))
                angle = facing(mid, obs, plan)
                self.assertIsNotNone(angle)
                self.assertLess(np.max(abs(np.diff(angle))), 0.25)
                self.assertLess(np.percentile(abs(angle - truth), 95), 0.27)
                self.assertIsNone(facing(mid, obs, {**plan, "cuts": [1, 75]}))
                obs[51]["projection"][0] += 1.0
                self.assertIsNone(facing(mid, obs, plan))
                obs[51]["projection"][0] -= 1.0
                obs[51]["corrected"] = {"left_wrist": [0.56, 0.46]}
                self.assertIsNone(facing(mid, obs, plan))
        obs, plan, _ = self.rotating(102)
        self.assertIsNone(facing(mid, obs, plan))
        obs, plan, _ = self.rotating()
        for data in obs.values():
            data["uv"].pop("nose")
        self.assertIsNone(facing(mid, obs, plan))

    def test_paired_turn_and_release_keep_rigid_blocks_and_separate_hands(self):
        from folded_arms import read_hold
        from full_turn import follow

        obs, plan, phase = self.rotating()
        n = len(phase)
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        basis = np.tile(np.eye(3), (n, 1, 1))

        def sample(data, opt):
            chest = basis.copy()
            arms = [
                (mid + offset, basis.copy())
                for offset in ([0.5, 0, -2], [-0.5, 0, -2], [1.5, 0, 0], [-1.5, 0, 0])
            ]
            self.assertTrue(
                follow(mid.copy(), chest, mid + [0, 0, 1.5], basis.copy(), arms, data, opt)
            )
            for p, r in arms:
                np.testing.assert_allclose(np.linalg.det(r), 1, atol=0.00001)
                self.assertTrue(np.isfinite(p).all())
            hands = np.stack([p - r[:, :, 2] for p, r in arms[2:]], axis=1)
            return np.linalg.norm(hands[:, 1] - hands[:, 0], axis=-1)

        with_pair = sample(obs, plan)
        self.assertEqual(plan["continuous_turn"], "paired")
        self.assertLess(with_pair.max(), 1.55)
        self.assertGreater(with_pair.min(), 0.68)
        # The actor is facing away here. The right hand travels screen-right.
        for f in range(50, 64):
            obs[f]["uv"]["right_wrist"][0] = 0.86
        self.assertIsNone(read_hold(obs, plan))
        free = sample(obs, plan)
        self.assertEqual(plan["continuous_turn"], "independent")
        self.assertGreater(free[54:61].mean(), with_pair[54:61].mean() + 0.70)

        # The same label on the far side is over four studs from the
        # shoulder. Keep geometry valid even with a bad detection.
        for f in range(50, 64):
            obs[f]["uv"]["right_wrist"][0] = 0.14
        other = sample(obs, plan)
        self.assertEqual(plan["continuous_turn"], "independent")
        self.assertLess(other.max(), 7.8)

    def test_split_subject_recheck_needs_fresh_pixels_at_each_end(self):
        from split_torso import disputed, recover

        frames = list(range(1, 43))
        correct = ({"neck": np.array([0.48, 0.34]), "hip": np.array([0.5, 0.51])}, 1.0)
        bad = ({"neck": np.array([0.48, 0.34]), "hip": np.array([0.06, 0.69])}, 1.0)
        src = {f: bad if f <= 3 or f > 40 else correct for f in frames}
        result = disputed(frames, src)
        self.assertTrue({1, 2, 3, 41, 42} <= result.keys())
        self.assertFalse(disputed(frames, {f: correct for f in frames}))

        def predict(net, paths, ticks, windows, weak):
            for k in ticks:
                yield k, *correct

        base = (None, {}, frames, [0, 0, 1, 1], src)
        box, recheck, _ = recover(*base, predict)
        self.assertEqual(set(box), set(result))
        self.assertIs(recheck[1][0], correct[0])
        self.assertIs(src[1], bad)

        def incomplete(*args):
            yield from list(predict(*args))[1:]

        self.assertIsNone(recover(*base, incomplete))
        self.assertIsNone(disputed(frames[::2], src))

    def test_stationary_print_extends_only_across_observed_double_arc(self):
        from crossing_step import prepare

        n = 90
        obs, plan, _ = self.rotating(0, n)
        plan.update(advancing=True, fps=50)
        for i, row in enumerate(obs.values()):
            # A nearly stationary stance and a fast ankle close to the ground
            # between two rises. An ankle crossing alone is insufficient.
            tip = np.interp(i, [0, 38, 44, 51, 89], [0.24, 0.24, 0.5, 0.78, 0.78])
            lift = np.interp(i, [0, 31, 37, 43, 50, 57, 89], [0, 0, 0.40, 0.07, 0.45, 0, 0])
            row["uv"].update(
                right_ankle=np.array([0.5, 0.85]), left_ankle=np.array([tip, 0.85 - 0.2 * lift])
            )

        def find(params):
            support = [(46, 55, 0)]
            locked = np.zeros((n, 4))
            locked[46:55, 0] = 1.0
            found = prepare(obs, params, locked, support)
            if not found:
                self.assertEqual(support, [(46, 55, 0)])
            return found

        self.assertTrue(find(plan))
        for extra in [
            dict(holds=[(43, 48)]),
            dict(pins=[41]),
            dict(flights=[{"from": 32, "to": 40}]),
            dict(advancing=False),
        ]:
            self.assertFalse(find({**plan, **extra}))
        for row in obs.values():
            row["uv"]["left_ankle"][1] = 0.84
        self.assertFalse(find(plan))

    def test_half_turn_rejects_single_interior_cut_and_singular_direction(self):
        from full_turn import follow, facing

        obs, plan, phase = self.rotating(360)
        n = len(phase)
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        self.assertIsNone(facing(mid, obs, {**plan, "cuts": [44]}))
        # The sightline can pass through the shoulder. Only that candidate is
        # invalid. A visible wrist still has other plausible depths.
        from turning_arms import score

        eye = np.array([[0.0, 13.0, 3.0]])
        block = (mid[:1] + [0.45, 0, -2], np.eye(3)[None])
        pivot = mid[:1] + [1.4, 0, 0.69]
        ray = (pivot - eye) / np.linalg.norm(pivot - eye)
        tips = np.stack([pivot, pivot + ray * 1.93], 1)
        costs = score(
            mid[:1], block[1], mid[:1] + [0, 0, 1.5], block[1], [block], pivot, tips, ray, 1, pivot
        )
        self.assertTrue(np.isinf(costs[0, 0]))
        self.assertTrue(np.isfinite(costs[0, 1]))
        plan.update(cuts=[44], continuous_turn="paired")
        self.assertFalse(follow(mid, None, None, None, None, obs, plan))
        self.assertNotIn("continuous_turn", plan)

    def test_high_lift_needs_a_pair_of_reaches_and_opposite_supports(self):
        from high_step import sequence, direct
        from raised_pose import guide, steady

        n = 91
        obs, plan, _ = self.rotating(0, n)
        hold = np.zeros((n, 4))
        for i, row in enumerate(obs.values()):
            uv = row["uv"]
            for j, side in enumerate(("right", "left")):
                sign = 0.5 - j
                rise = np.interp(
                    i, [2 + 44 * j, 12 + 44 * j, 32 + 44 * j, 42 + 44 * j], [0, 1, 1, 0]
                )
                uv[side + "_ankle"] = np.array([0.5 - sign * 0.085, 0.84 - 0.239 * rise])
                uv[side + "_knee"] = np.array([0.5 - sign * 0.08, 0.68 - 0.15 * rise])
                uv[side + "_wrist"] = np.array([0.5 - sign * 0.074, 0.50])
                hold[i, j] = float(rise < 0.01)
            if 18 <= i < 25:
                uv.pop("right_ankle")
        lifts = sequence(obs, plan, hold)
        self.assertEqual([x[0] for x in lifts], [0, 1])
        for extra in (
            dict(cuts=[31]),
            dict(holds=[(20, 22)]),
            dict(pins=[39]),
            dict(flights=[{"from": 3, "to": 12}]),
            dict(advancing=True),
        ):
            self.assertFalse(sequence(obs, {**plan, **extra}, hold))
        self.assertFalse(sequence(obs, plan, hold * 0))
        obs[1]["projection"][0] += 0.2
        self.assertFalse(sequence(obs, plan, hold))
        obs[1]["projection"][0] -= 0.2
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        chest = np.tile(np.eye(3), (n, 1, 1))
        crown, head = mid + [0.0, 0.0, 1.5], chest.copy()
        blocks = [
            (mid + offset, chest.copy())
            for offset in ([0.5, 0, -2], [-0.5, 0, -2], [1.5, 0, 0], [-1.5, 0, 0])
        ]
        self.assertTrue(direct(mid, chest, crown, head, blocks, obs, plan, lifts))
        guide(mid, chest, blocks, obs, plan, hold, lifts)
        held = [
            (c[hold[:, j] == 1].copy(), r[hold[:, j] == 1].copy())
            for j, (c, r) in enumerate(blocks[:2])
        ]
        steady(mid, chest, crown, head, blocks, hold, 30)
        for j, t in [(0, 21), (1, 66)]:
            c, r = blocks[j]
            tip = c[t] - r[t, :, 2]
            self.assertGreater((tip - mid[t]) @ chest[t, :, 1], 0.9)
            self.assertGreater(tip[2], 1.3)
            for k, actual in enumerate((c, r)):
                np.testing.assert_allclose(actual[hold[:, j] == 1], held[j][k], atol=1.0e-8)
        for c, r in blocks:
            np.testing.assert_allclose(np.linalg.det(r), 1, atol=0.00001)
            self.assertTrue(np.isfinite(c).all())
        for row in obs.values():
            for s in ("right", "left"):
                row["uv"][s + "_wrist"][1] = 0.19
        self.assertFalse(sequence(obs, plan, hold))


class ContactTests(unittest.TestCase):
    def test_partial_turn_requires_both_hips_and_a_profile(self):
        from full_turn import facing

        data, plan, phase = MovementTests().rotating(132, 91)
        mid = np.zeros((91, 3))
        self.assertIsNone(facing(mid, data, plan))
        for f, ang in enumerate(phase, 1):
            off = 0.05 * np.cos(ang)
            data[f]["uv"].update(
                left_hip=np.array([0.5 + off, 0.56]), right_hip=np.array([0.5 - off, 0.56])
            )
        turn = facing(mid, data, plan)
        self.assertIsNotNone(turn)
        self.assertGreater(np.degrees(turn[-1] - turn[0]), 100.0)
        self.assertIsNone(facing(mid, data, {**plan, "cuts": [1, 46]}))
        for row in data.values():
            row["uv"]["right_hip"][0] = 0.43
        self.assertIsNone(facing(mid, data, plan))

    def test_turn_can_precede_a_bend_but_not_an_inversion(self):
        from full_turn import facing

        data, plan, phase = MovementTests().rotating(225, 136)
        for f, t in enumerate(phase, 1):
            row = data[f]["uv"]
            right = 0.04 * np.cos(t)
            row.update(left_hip=[0.5 + right, 0.56], right_hip=[0.5 - right, 0.56])
            if f > 114:
                row["neck"] = np.array([0.68, 0.52])
        mid = np.zeros((len(data), 3))
        self.assertIsNotNone(facing(mid, data, plan))
        for f in range(115, 137):
            data[f]["uv"]["neck"] = np.array([0.5, 0.77])
        self.assertIsNone(facing(mid, data, plan))

    def feet(self, n=22):
        data = {}
        for f in range(1, n + 1):
            flip = 6 <= f <= 14
            dx = 0.105 * (-1 if flip else 1)
            uv = dict(
                hip=[0.5, 0.5],
                neck=[0.5, 0.3],
                right_ankle=[0.5 + dx, 0.8],
                left_ankle=[0.5 - dx, 0.8],
                right_knee=[0.5 + 0.73 * dx, 0.65],
                left_knee=[0.5 - 0.73 * dx, 0.65],
            )
            data[f] = dict(
                method="2d",
                detector="rtmw",
                rigid=set(),
                uv={k: np.array(v) for k, v in uv.items()},
            )
            if flip:
                data[f]["identity_review"] = ["leg"]
        return data

    def test_long_ankle_mix_up_needs_two_simultaneous_discontinuities(self):
        from continuity import confirm_legs

        rows = self.feet()
        original = [
            sorted((r["uv"]["left_ankle"][0], r["uv"]["right_ankle"][0])) for r in rows.values()
        ]
        confirm_legs(rows, [1], 1.0, 30, [])
        self.assertEqual(
            [f for f, r in rows.items() if "leg" in r.get("reassigned", ())], list(range(6, 15))
        )
        self.assertFalse(any(r.get("identity_review") for r in rows.values()))
        for i, row in enumerate(rows.values()):
            self.assertEqual(original[i], [row["uv"]["left_ankle"][0], row["uv"]["right_ankle"][0]])
        for reason in ("cut", "hold", "gap", "manual", "missing", "crossing", "other", "knee"):
            data = self.feet()
            if reason == "gap":
                data.pop(8)
            if reason == "manual":
                data[11]["corrected"] = {"right_ankle": [0.48, 0.77]}
            if reason == "missing":
                data[13]["uv"].pop("left_ankle")
            if reason == "crossing":
                data[9]["uv"]["left_ankle"] = np.array([0.4, 0.8])
            if reason == "other":
                data[5]["detector"] = "marks"
            if reason == "knee":
                for d in data.values():
                    d["uv"].pop("right_knee")
            confirm_legs(
                data,
                [1, 12] if reason == "cut" else [1],
                1.0,
                30,
                [(7, 9)] if reason == "hold" else [],
            )
            self.assertFalse(any(r.get("reassigned") for r in data.values()), reason)

    def test_kneel_needs_compression_low_shin_and_opposite_support(self):
        from low_stance import kneeling, strength

        n = 80
        obs, plan, _ = MovementTests().rotating(0, n)
        plan["fit_travel"] = True
        hold = np.zeros((n, 4))
        hold[15:65, 1] = 1.0
        for f, d in obs.items():
            low = 23 <= f <= 55
            h = 0.68 if low else 0.52
            d["uv"].update(
                hip=[0.5, h],
                neck=[0.5, h - 0.2],
                right_ankle=[0.63, 0.84],
                left_ankle=[0.41, 0.84],
                right_knee=[0.46, 0.82 if low else 0.68],
                left_knee=[0.41, 0.7],
            )
        folds = kneeling(obs, plan, hold)
        self.assertEqual(folds, [(22, 55, 0)])
        level = strength(n, plan["fps"], folds)
        np.testing.assert_allclose(level[[0, 35, -1]], [0.0, 1.0, 0.0])
        self.assertFalse(kneeling(obs, plan, 1.0 - hold))
        self.assertFalse(kneeling(obs, {**plan, "flights": [{"from": 31, "to": 51}]}, hold))
        self.assertFalse(kneeling(obs, {**plan, "holds": [(31, 32)]}, hold))
        for d in obs.values():
            d["uv"]["right_knee"] = [0.58, 0.68]
        self.assertFalse(kneeling(obs, plan, hold))

    def test_swing_keeps_head_independent_and_rejects_release_or_hold(self):
        from swing_grip import swing, windup

        data, plan, _ = MovementTests().rotating(0, 60)
        plan["fit_travel"] = True
        for row, a in zip(data.values(), np.linspace(-1, 1, 60)):
            lateral = -0.18 * np.sin(2.2 * a)
            row["uv"].update(left_wrist=[0.52 + lateral, 0.46], right_wrist=[0.48 + lateral, 0.46])
        self.assertTrue(swing(data, plan, 60))
        original = np.zeros(60)
        width = np.full(60, 0.125)
        new = windup(original, width, 0.20, data, plan, np.array([0.0, 1.0, 0.0]))
        self.assertGreater(new[8], 0.23)
        np.testing.assert_array_equal(original, np.zeros(60))
        np.testing.assert_array_equal(new[-8:], original[-8:])
        self.assertFalse(swing(data, {**plan, "pins": [35]}, 60))
        self.assertFalse(swing(data, {**plan, "holds": [(11, 14)]}, 60))
        data[28]["uv"]["left_wrist"] = [0.96, 0.23]
        self.assertFalse(swing(data, plan, 60))

    def test_relaxed_arm_repair_respects_source_accents_and_marked_poses(self):
        from turn_wrist import stretches, change

        n = 64
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        pos = mid + [1.25, 0.0, 0.0]
        angle = np.zeros((n, 3))
        angle[:24, 0] = 0.59
        angle[24:, 0] = -0.59
        rotations = change(angle)
        guide = np.tile([[0.0, 1.0], [0.0, 0.0], [0.0, 0.5], [0.0, 0.0], [0.0, 1.0]], (n, 1, 1))
        locked = np.zeros(n, bool)
        windows = list(stretches(mid, (pos, rotations), guide, 50, locked))
        self.assertEqual(len(windows), 1)
        self.assertLess(windows[0][0].start, 24)
        self.assertGreater(windows[0][0].stop, 24)
        locked[23] = True
        self.assertFalse(list(stretches(mid, (pos, rotations), guide, 50, locked)))
        locked[:] = False
        guide[24:, 0, 0] = 0.65
        self.assertFalse(list(stretches(mid, (pos, rotations), guide, 50, locked)))
        np.testing.assert_allclose(np.linalg.det(rotations), np.ones(n), atol=1.0e-10)

    def test_one_arm_solver_preserves_every_other_block(self):
        from capture_support import unit
        from turn_wrist import change, fix, measure, valid

        n = 48

        def block(v):
            return (np.tile(v, (n, 1)).astype(float), np.tile(np.eye(3), (n, 1, 1)))

        parts = [
            block(v)
            for v in [
                [0, 0, 3],
                [0, 0, 4.5],
                [0.51, 0, 1],
                [-0.51, 0, 1],
                [1.36, 0, 2.8],
                [-1.36, 0, 2.8],
            ]
        ]
        aim = parts[5][0] - parts[5][1][:, :, 2]
        c, r = parts[5]
        phase = np.arange(n) - 19
        d = np.sign(phase) * np.clip(1.0 - np.abs(phase) / 8.0, 0.0, 1.0)
        d[19] = 1.0
        r[:] = change(np.column_stack([0.61 * d, 0.0 * d, 0.0 * d]))
        c[:, 1] = 0.47 * d
        c[19:21, 0] -= 0.82
        observations, plan, _ = MovementTests().rotating(0, n)
        plan.update(fit_travel=True, continuous_turn="independent", fps=50)
        for f, dat in observations.items():
            x = 0.5 - aim[f - 1, 0] / (13 * 2 * np.tan(np.radians(18.0)))
            y = 0.5 - (aim[f - 1, 2] - 2.8) / (13 * 2 * np.tan(np.radians(18.0)))
            dat["uv"].update(left_shoulder=[x, y - 0.2], left_elbow=[x, y - 0.1], left_wrist=[x, y])
        eye = observations[1]["projection"][:3]
        ray = unit(aim - eye)

        others = [(a.copy(), b.copy()) for a, b in parts]
        before = measure(parts, 5, eye, ray, -1)
        locked = {**plan, "pins": [19, 20, 21]}
        self.assertEqual(fix(*parts[0], *parts[1], parts[2:], observations, locked), [])
        for (c, u), (prev, r) in zip(parts, others):
            np.testing.assert_array_equal(c, prev)
            np.testing.assert_array_equal(u, r)
        edits = fix(*parts[0], *parts[1], parts[2:], observations, plan)
        self.assertEqual(len(edits), 1)
        name, first, last = edits[0]
        self.assertEqual(name, "left_arm")
        self.assertLess(first, 19)
        self.assertGreater(last, 21)
        after = measure(parts, 5, eye, ray, -1)
        self.assertTrue(valid(parts, 5))
        self.assertLess(after[1], before[1] * 0.4)
        self.assertLess(after[2], before[2] * 0.45)
        self.assertLess(after[3], before[3] * 0.45)
        for j, ((c, u), (prev, r)) in enumerate(zip(parts, others)):
            fixed = (np.arange(n) + 1 < first) | (np.arange(n) + 1 > last) | (j != 5)
            np.testing.assert_array_equal(c[fixed], prev[fixed])
            np.testing.assert_array_equal(u[fixed], r[fixed])

    def test_swing_corrects_depth_without_rewriting_the_approach(self):
        from capture_rig import frame
        from capture_support import unit
        from swing_grip import guide, faces
        from turn_wrist import change

        distance, width, depth, roll = 1.6, 0.4, 0.51, 0.53
        n = 88
        t = np.linspace(-1, 1, n)
        sweep = 0.95 * np.sin(2.3 * t)
        z = t * 0.0
        yaw = change(np.column_stack([z, z, sweep]))
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        head = mid + [0.0, 0.0, 1.5]
        blocks = [(mid + yaw @ [sign * 0.51, 0, -2], yaw.copy()) for sign in (1, -1)]
        data, plan, _ = MovementTests().rotating(0, n)
        plan.update(fit_travel=True, fps=50)
        eye = data[1]["projection"][:3]
        for sign, name in zip([1.0, -1.0], ["right_wrist", "left_wrist"]):
            point = mid + yaw @ [sign * width, distance, 0.29]
            up = unit(np.array([roll * sign, -0.81, 0.15]))
            axis = frame(np.array([0.0, 0.0, 1.0]), up)
            r = yaw @ axis
            uv = (
                np.column_stack([-point[:, 0], 2.8 - point[:, 2]])
                / ((13 - point[:, 1:2]) * 2 * np.tan(np.radians(18.0)))
                + 0.5
            )
            for f, loc in enumerate(uv, 1):
                data[f]["uv"][name] = loc
            for row in data.values():
                row["uv"].update(hip=[0.5, 0.59], neck=[0.5, 0.34])
            jump = depth * sign * np.clip(1.3 - 4.0 * abs(t), 0.0, 1.0)
            c = point + r[:, :, 2] + unit(point - eye) * jump[:, None] + [0.0, 0.0, -0.105]
            blocks.append((c, r))

        base = [(c.copy(), r.copy()) for c, r in blocks]
        self.assertGreater(faces(blocks[2:]).max(), 0.75)
        self.assertEqual(guide(mid, yaw, head, yaw, blocks, data, {**plan, "pins": [38]}), [])
        for (c, r), (x, v) in zip(blocks, base):
            np.testing.assert_array_equal(c, x)
            np.testing.assert_array_equal(r, v)
        changed = guide(mid, yaw, head, yaw, blocks, data, plan)
        self.assertEqual(len(changed), 1)
        first, last = changed[0]
        self.assertGreater(first, 5)
        self.assertLess(last, n - 5)
        self.assertLess(faces(blocks[2:]).max(), 0.2)
        for j, ((c, r), (x, v)) in enumerate(zip(blocks, base)):
            keep = (np.arange(n) + 1 < first) | (np.arange(n) + 1 > last) | (j < 2)
            np.testing.assert_array_equal(c[keep], x[keep])
            np.testing.assert_array_equal(r[keep], v[keep])
            np.testing.assert_allclose(np.linalg.det(r), np.ones(n), atol=1.0e-7)


class GatherTests(unittest.TestCase):
    def two_hands(self):
        result = {}
        for f in range(1, 101):
            a = np.clip((f - 32) / 22.0, 0.0, 1.0)
            gap = 0.014 if 31 <= f <= 68 else 0.29
            points = {"neck": [0.42, 0.42], "hip": [0.42, 0.63]}
            for name, side in [("left", 1), ("right", -1)]:
                points[name + "_wrist"] = [0.6 + side * gap * 0.5, 0.65 - a * 0.23]
                points[name + "_elbow"] = [0.51 + side * 0.028, 0.565 - a * 0.042]
            result[f] = dict(
                method="2d", projection=[0, 0, 0], uv={k: np.array(v) for k, v in points.items()}
            )
        return result, dict(fps=40, fit_travel=True, aspect=1.0)

    def test_gather_leaves_crossings_holds_and_marked_poses_alone(self):
        from gather import lifts

        rows, p = self.two_hands()
        self.assertEqual(len(lifts(rows, p, 100)), 1)
        for override in (
            dict(cuts=[1, 55]),
            dict(flights=[{"from": 30, "to": 43}]),
            dict(holds=[(44, 52)]),
            dict(pins=[36]),
            dict(advancing=True),
            dict(fit_travel=False),
        ):
            self.assertFalse(lifts(rows, {**p, **override}, 100))
        self.assertTrue(lifts(rows, {**p, "holds": [(2, 6)]}, 100))
        rows[61]["corrected"] = {"right_wrist": True}
        self.assertFalse(lifts(rows, p, 100))
        rows[61].pop("corrected")
        for row in rows.values():
            row["uv"]["left_wrist"][0] += 0.13
        self.assertFalse(lifts(rows, p, 100))

    def test_gather_needs_two_elbows_and_an_upward_path(self):
        from gather import lifts

        rows, p = self.two_hands()
        self.assertFalse(lifts({101 - k: x for k, x in rows.items()}, p, 100))
        for row in rows.values():
            del row["uv"]["left_elbow"]
        self.assertFalse(lifts(rows, p, 100))

    def test_cuff_depth_separates_equal_silhouettes_only_on_the_reach(self):
        from gather import reach_cost

        chest = np.tile(np.eye(3), (2, 1, 1))
        mid = np.zeros((2, 3))
        ray = np.array([[1.0, 0.0, 0.0]] * 2)
        tips = np.array([[[0.26, 1.6, 0.5], [2.0, 1.6, 0.5]]] * 2)
        foot = np.array([[0.0, 1.6, 0.5]] * 2)
        costs = reach_cost(tips, mid, chest, ray, foot, 1, np.array([1.0, 0.0]))
        self.assertLess(costs[0, 0], costs[0, 1])
        np.testing.assert_array_equal(costs[1], [0.0, 0.0])

    def test_two_loaded_corners_need_between_frame_tests(self):
        from sole_corner import dense, gap
        from turn_wrist import change

        # Two aligned squares and one in-place half quadrant of a turn.
        c = np.tile([0.0, 0.0, 1.0], (2, 1))
        static = np.tile(np.eye(3), (2, 1, 1))
        tilt = change(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]]))
        a = dense(c, static)
        b = dense(c + [1.01, 0.0, 0.0], tilt)
        depth = gap(a, b)
        self.assertGreater(min(depth[0], depth[-1]), 0.0)
        self.assertLess(depth[2], -0.18)
        np.testing.assert_allclose(b[0][:, 2], 1.0)


class ActionTests(unittest.TestCase):
    def scene(self):
        n = 9
        m = np.tile(np.eye(4), (n, 1, 1))
        body = {part: m.copy() for part in ("torso", "head", "left_leg", "right_arm")}
        body["left_leg"][:, 2, 3] = 1.0
        sphere = np.zeros((n, 3))
        sphere[:, 2] = -1.5
        return {"Lead": body}, {"Orb": sphere}, {"Orb": 0.5}

    def rule(self, kind, part, **args):
        return {"kind": kind, "part": part, "role": "Lead", "from": 1, "to": 3, **args}

    def test_square_does_not_allow_an_airborne_turn_or_require_a_level_chest(self):
        from action_rules import failures, evaluate
        from turn_wrist import change

        scene = self.scene()
        rule = self.rule("heading", "torso", target=[0, 1], limit=2.0)
        torso = scene[0]["Lead"]["torso"]
        torso[:, :3, :3] = change(np.tile([0.53, 0.0, 0.0], (9, 1)))
        self.assertFalse(list(failures(evaluate([rule], *scene))))
        torso[3, :3, :3] = change(np.array([[0.0, 0.0, 1.1]]))[0]
        result = evaluate([rule], *scene)
        self.assertEqual(result[0]["issues"][0]["frame"], 1.75)
        self.assertIn("heading", list(failures(result))[0][2])

    def test_lens_coincidence_does_not_establish_world_contact(self):
        from action_rules import failures, evaluate

        scene = self.scene()
        rule = self.rule("gap", "right_arm", target="Orb", min=-0.02, max=0.04)
        self.assertFalse(list(failures(evaluate([rule], *scene))))
        scene[1]["Orb"][5, 1] = 4.0
        issue = evaluate([rule], *scene)[0]["issues"][0]
        self.assertEqual(issue["frame"], 2.25)
        self.assertIn("maximum gap", issue["message"])

    def test_prestop_requires_clearance_and_approach(self):
        from action_rules import failures, evaluate

        scene = self.scene()
        rule = self.rule("gap", "right_arm", target="Orb", min=0.10, closing=0.52, reopen=0.02)
        z = scene[1]["Orb"][:, 2]
        z[:] = np.linspace(-2.5, -1.82, 9)
        self.assertFalse(list(failures(evaluate([rule], *scene))))
        z[6] -= 0.22
        self.assertIn("reopened by", list(failures(evaluate([rule], *scene)))[0][2])
        z[6] = -1.47
        self.assertIn("minimum gap", list(failures(evaluate([rule], *scene)))[0][2])
        z[:] = -2.2
        self.assertIn("closed by", list(failures(evaluate([rule], *scene)))[0][2])

    def test_sphere_distance_uses_rotated_faces_and_edges(self):
        from action_rules import gap
        from turn_wrist import change

        p = np.eye(4)[None]
        p[:, :3, :3] = change(np.array([[0, np.pi * 0.5, 0]]))
        p[0, :3, 3] = [7.0, -2.0, 0]
        for point, want in [([8.3, -1.1, 0], 0), ([8.5, -2.0, 0], 0), ([7.0, -2.0, 0], -1.0)]:
            self.assertAlmostEqual(float(gap(p, np.array([point]), 0.5, "right_arm")[0]), want)

    def test_holds_support_and_repeated_rules(self):
        from action_rules import sample, failures

        rules = [
            self.rule("plant", "left_leg", height=0.02, limit=0.03),
            self.rule("still", "head", limit=0.02, degrees=2),
        ]
        read = []

        def reveal(f, parts, spheres):
            read.append(f)
            mats = {k: np.eye(4) for k in parts}
            mats["Lead", "left_leg"][2, 3] = 1.0
            if f == 1.5:
                mats["Lead", "left_leg"][0, 3] = 0.3
            if f == 2.75:
                mats["Lead", "head"][2, 3] = 0.2
            return mats, {}

        results = sample(rules, 1, 3, reveal)
        self.assertEqual(len(read), 9)
        self.assertEqual([r["issues"][0]["frame"] for r in results], [1.5, 2.75])
        self.assertEqual(len(list(failures(results))), 2)

    def test_invalid_rules_cannot_become_soft_warnings(self):
        from action_rules import evaluate

        scene = self.scene()
        h = self.rule("heading", "torso", target=[1, 0], limit=12)
        for variation in [
            dict(role="Missing"),
            dict(limit=True),
            dict(limit=float("nan")),
            dict(target=[0, 0]),
            dict(target=[1, 0, 1]),
            dict(part="elbow"),
            dict(to=9),
            dict(flags=1),
        ]:
            with self.assertRaises(ValueError):
                evaluate([{**h, **variation}], *scene)
        with self.assertRaises(ValueError):
            evaluate([self.rule("gap", "right_arm", target="Unknown", max=0.05)], *scene)
        with self.assertRaises(ValueError):
            evaluate(
                [self.rule("gap", "right_arm", target="Orb", max=0.05)], scene[0], scene[1], {}
            )

    def test_partial_shot_checks_available_depth_without_inventing_release(self):
        from action_rules import sample, require

        rows = [
            self.rule(
                "gap", "right_arm", target="Orb", min=0.0, max=0.5, closing=0.30, reopen=0.02
            ),
            self.rule("plant", "left_leg", height=0.01, limit=0.02),
        ]

        def read(f, parts, spheres):
            bodies = {k: np.eye(4) for k in parts}
            bodies["Lead", "left_leg"][2, 3] = 1.0
            return bodies, {"Orb": ([0.0, 0.0, -1.2 if f == 2.75 else -1.6], 0.5)}

        result = sample(rows, 2, 3, read, partial=True)
        self.assertEqual(result[0]["samples"], 5)
        self.assertEqual(result[0]["partial"], [1, 3])
        self.assertEqual(result[0]["deferred"], ["closed_by"])
        self.assertEqual(result[0]["issues"][0]["frame"], 2.75)
        self.assertFalse(result[1]["issues"])
        with self.assertRaises(ValueError):
            require(result)
        with self.assertRaises(ValueError):
            sample(rows, 2, 3, read)
        self.assertEqual(sample(rows, 4, 7, read, partial=True), [])
        self.assertEqual(sample(rows, 1, 1, read, partial=True)[1]["samples"], 1)

    def cast(self, n=9):
        positions = {
            "torso": [0, 0, 3],
            "head": [0, 0, 4.5],
            "right_arm": [1.5, 0, 3],
            "left_arm": [-1.5, 0, 3],
            "right_leg": [0.5, 0, 1],
            "left_leg": [-0.5, 0, 1],
        }

        def actor(x):
            body = {}
            for part, centre in positions.items():
                m = np.tile(np.eye(4), (n, 1, 1))
                m[:, :3, 3] = np.array(centre) + [x, 0, 0]
                body[part] = m
            return body

        return {"Keeper": actor(0.0), "Runner": actor(6.0)}

    def test_assembly_does_not_depend_on_the_camera_or_a_target(self):
        from action_rules import evaluate, failures, require
        from turn_wrist import change

        rule = {"kind": "assembly", "role": "Keeper", "against": ["Runner"], "from": 1, "to": 3}

        def run(bodies):
            return evaluate([rule], bodies, {}, {})

        pose = self.cast()
        require(run(pose))
        # The wrist still touches the torso. Its shoulder end is a stud away.
        x = pose["Keeper"]["right_arm"]
        x[3, :3, :3] = change(np.array([[0.0, np.pi / 2, 0.0]]))[0]
        x[3, 0, 3] = 2.0
        result = run(pose)
        self.assertAlmostEqual(result[0]["right_arm_separation"]["value"], 0.0)
        self.assertGreater(result[0]["right_arm_upper_gap"]["value"], 0.9)
        self.assertEqual(result[0]["right_arm_upper_gap"]["frame"], 1.75)
        with self.assertRaisesRegex(ValueError, "upper gap"):
            require(result)
        for part, location, keyword in [
            ("right_arm", [0.0, 0.0, 3.0], "burial"),
            ("right_arm", [0.7, 0, 4.6], "head/right arm overlap"),
            ("left_leg", [0.05, 0, 1.0], "leg/left leg overlap"),
            ("right_leg", [0.5, 0, 0.2], "floor depth"),
            ("left_arm", [-1.86, 0.0, 3.0], "separation"),
        ]:
            pose = self.cast()
            pose["Keeper"][part][5, :3, 3] = location
            issues = run(pose)
            self.assertTrue(
                any(keyword in why and "F2.25" in why for _, _, why, _ in failures(issues)),
                (keyword, issues),
            )
        pose = self.cast()
        pose["Runner"]["left_arm"][2, :3, 3] = [1.7, 0, 3.0]
        self.assertTrue(any("against Runner.left arm" in z[2] for z in failures(run(pose))))
        with self.assertRaisesRegex(ValueError, "Unknown actor"):
            run({"Keeper": pose["Keeper"]})
        pose["Keeper"]["head"][7, 1, 1] = 1.05
        with self.assertRaisesRegex(ValueError, "rigid"):
            run(pose)

    def test_separation_matches_oriented_box_projections(self):
        from rig_clearance import gap as clearance
        from turn_wrist import change

        # Independent scalar test of the 15 possible directions, including
        # exactly parallel faces. Positive means a clear gap.
        rng = np.random.default_rng(22)
        n = 36
        a = np.tile(np.eye(4), (n, 1, 1))
        b = a.copy()
        for x in (a, b):
            x[1:, :3, :3] = change(rng.normal(size=(n - 1, 3)))
            x[:, :3, 3] = rng.normal(size=(n, 3))
        sa = np.array([0.5, 0.5, 1.0])
        sb = np.array([1.0, 0.5, 1.0])
        from itertools import product

        signs = np.array(list(product([-1.0, 1.0], repeat=3)))

        def scalar(x, y):
            u, v = x[:3, :3], y[:3, :3]
            first = (signs * sa) @ u.T + x[:3, 3]
            last = (signs * sb) @ v.T + y[:3, 3]
            axes = [*u.T, *v.T, *[np.cross(i, j) for i in u.T for j in v.T]]

            def dist(k):
                p = first @ k
                q = last @ k
                return max(p.min() - q.max(), q.min() - p.max()) / np.linalg.norm(k)

            return max(dist(k) for k in axes if np.linalg.norm(k) > 1.0e-6)

        np.testing.assert_allclose(
            clearance(a, sa, b, sb), [scalar(x, y) for x, y in zip(a, b)], atol=1.0e-9
        )

    def test_two_hands_can_touch_but_the_prop_is_off_centre(self):
        from action_rules import evaluate, require

        poses = self.cast()
        rule = {
            "kind": "align",
            "role": "Keeper",
            "part": "right_arm",
            "partner": "left_arm",
            "target": "Orb",
            "from": 1,
            "to": 3,
            "axes": "xy",
            "limit": 0.025,
        }
        points = np.tile([0.0, 0.0, 2.0], (9, 1))

        def run(rules):
            return evaluate(rules, poses, {"Orb": points}, {"Orb": 1.0})

        grips = [
            {
                **{k: v for k, v in rule.items() if k not in ("partner", "axes", "limit")},
                "part": key,
                "kind": "gap",
                "min": -0.005,
                "max": 0.005,
            }
            for key in ("left_arm", "right_arm")
        ]
        points[4, 1] = 0.28
        require(run(grips))
        with self.assertRaisesRegex(ValueError, "alignment xy 0.28000 studs at F2"):
            require(run(grips + [rule]))
        points[4, 1] = 0.0
        require(run([rule, *grips]))
        height = {**rule, "axes": "z"}
        height.pop("partner")
        points[7, 2] += 0.5
        with self.assertRaisesRegex(ValueError, "alignment z"):
            require(run([height]))
        with self.assertRaises(ValueError):
            run([{**rule, "partner": "right_arm"}])
        with self.assertRaises(ValueError):
            run([{**rule, "axes": "zxz"}])

    def test_turn_rate_and_apex_do_not_excuse_an_unplanned_pause(self):
        from action_rules import evaluate, require
        from turn_wrist import change

        n = 25
        pose = self.cast(n)
        slow = {
            "kind": "pace",
            "role": "Keeper",
            "part": "torso",
            "from": 1,
            "to": 7,
            "min": 0.015,
            "window": 2,
            "travel": 0.32,
        }
        glance = {"kind": "pace", "role": "Keeper", "part": "head", "from": 1, "to": 7, "turn": 2}
        x = pose["Keeper"]["torso"]
        x[:, 2, 3] += 1.0 - (np.arange(n) / 4.0 - 3.0) ** 2 / 24.0

        def run():
            return evaluate([slow, glance], pose, {}, {})

        require(run())
        z = x.copy()
        x[8:17] = x[8]
        with self.assertRaisesRegex(ValueError, "minimum path"):
            require(run())
        x[:] = z
        pose["Keeper"]["head"][15, :3, :3] = change(np.array([[0.08, 0, 0]]))[0]
        with self.assertRaisesRegex(ValueError, "turn rate .*F4.75"):
            require(run())
        with self.assertRaises(ValueError):
            evaluate([{**slow, "window": 8}], pose, {}, {})

    def test_spin_uses_signed_world_steps_through_wraps_and_rejects_reversals(self):
        from action_rules import sample, require
        from turn_wrist import change

        rule = {
            "kind": "spin",
            "target": "Orb",
            "axis": [1, 0, 0],
            "min": 6,
            "max": 12,
            "wobble": 0.08,
            "from": 1,
            "to": 6,
        }

        def turn(f, parts, props):
            a = np.radians(170.0 + (f - 1.0) * 10)
            m = np.eye(4)
            m[:3, :3] = change(np.array([[a, 0, 0]]))[0] @ change(np.array([[0.0, 0.52, 0.0]]))[0]
            return {}, {"Orb": (m, 0.5)}

        results = sample([rule], 1, 6, turn)
        require(results)
        self.assertEqual(results[0]["accumulated_degrees"], 50.0)

        def broken(f, parts, props):
            return turn(f - 0.4 if f == 4.25 else f, parts, props)

        with self.assertRaisesRegex(ValueError, "least spin -6.00000.*F4.25"):
            require(sample([rule], 1, 6, broken))
        with self.assertRaises(ValueError):
            sample([rule], 1, 6, lambda *x: ({}, {"Orb": ([1, 2, 3], 0.5)}))
        with self.assertRaises(ValueError):
            sample([{**rule, "axis": [0, 0, 0]}], 1, 6, turn)

    def test_partial_arm_recovery_distrusts_a_single_isolated_reading(self):
        from seat_sleeve import evidence

        def pose(f):
            return {
                "projection": [0.0, 11.0, 2.0, 0.0, 0.0, 2.0, 55.0, 0.0],
                "uv": {
                    "neck": [0.5, 0.41],
                    "hip": [0.5, 0.62],
                    "right_shoulder": [0.42, 0.42],
                    "right_elbow": [0.405, 0.54],
                    "right_wrist": [0.39 + f * 0.0008, 0.65],
                },
            }

        rows = {f: pose(f) for f in range(1, 32)}
        plan = {"fps": 40, "aspect": 1.25}
        for i in (13, 14, 16, 17):
            rows[i]["uv"].pop("right_wrist")
        rows[15]["uv"]["right_wrist"] = [0.7, 0.18]

        def run():
            return evidence(rows, plan, 0, slice(0, len(rows)))

        origins, rays, hang, seen = run()
        self.assertFalse(seen[12:17].any())
        self.assertGreater(hang[14], 0.8)
        self.assertLess(np.linalg.norm(rays[14] - rays[13]), 0.003)
        self.assertEqual(rows[15]["uv"]["right_wrist"], [0.7, 0.18])
        rows[15]["corrected"] = {"right_wrist": True}
        self.assertIsNone(run())
        rows[15].pop("corrected")
        for f in range(8, 22):
            rows[f]["uv"].pop("right_wrist", None)
        self.assertIsNone(run())

    def test_hidden_arc_reseats_only_the_reversed_sleeve(self):
        from seat_sleeve import repair, matrices
        from rig_clearance import upper_gap
        from turn_wrist import change
        from print_roll import angles

        n = 54
        body = self.cast(n)["Keeper"]
        # Hold a neutral stance. The wrong solve aims the upper half away
        # from the torso for six frames while the lower half still touches.
        block = body["right_arm"]
        block[23:29, :3, :3] = change(np.array([[0.0, 1.35, 0.0]]))[0]
        block[23:29, 0, 3] = 0.96 + abs(block[23:29, 0, :3]) @ [0.5, 0.5, 1.0]

        def pair(name):
            return body[name][:, :3, 3], body[name][:, :3, :3]

        def uv(x, z):
            return [0.5 - x / (1.25 * 11.0), 0.5 - (z - 3.0) / 11.0]

        limbs = [pair(k) for k in ("right_leg", "left_leg", "right_arm", "left_arm")]
        rows = {}
        for i in range(n):
            pts = {
                "neck": uv(0.0, 4.0),
                "hip": uv(0.0, 2.0),
                "right_wrist": uv(1.5, 2.0),
                "right_elbow": uv(1.48, 3.0),
                "right_shoulder": uv(1.27, 4.0),
            }
            if 24 <= i < 28:
                pts.pop("right_wrist")
            rows[i + 1] = {
                "uv": pts,
                "projection": np.array(
                    [0.0, 11.0, 3.0, 0.0, 0.0, 3.0, np.degrees(2 * np.arctan(0.5)), 0.0]
                ),
            }
        plan = {"fps": 50, "pins": [1], "cuts": [1], "aspect": 1.25}
        args = (*pair("torso"), *pair("head"), limbs, rows)
        backup = {k: v.copy() for k, v in body.items()}
        for lock in [dict(holds=[(25, 26)]), dict(pins=[25])]:
            self.assertFalse(repair(*args, plan | lock))
            np.testing.assert_array_equal(block, backup["right_arm"])
        self.assertGreater(upper_gap(block, body["torso"]).max(), 0.15)
        changes = repair(*args, plan)
        self.assertEqual(len(changes), 1)
        part, lo, hi = changes[0]
        self.assertEqual(part, "right_arm")
        self.assertLess(upper_gap(matrices(limbs[2]), body["torso"]).max(), 0.035)
        self.assertLess(np.degrees(angles(block[:, :3, :3])).max(), 10)
        for name, old in backup.items():
            if name != part:
                np.testing.assert_array_equal(old, body[name])
            else:
                np.testing.assert_array_equal(old[: lo - 1], block[: lo - 1])
                np.testing.assert_array_equal(old[hi:], block[hi:])

    def test_hip_repair_preserves_the_print_floor_and_release(self):
        from hip_roll import repair, footprint
        from turn_wrist import change
        from print_roll import angles

        n = 24
        body = self.cast(n)["Keeper"]
        for name in ("torso", "head", "right_arm", "left_arm"):
            body[name][:, 2, 3] += 0.13
            body[name][14:, 2, 3] += 0.11
        body["right_leg"][:, 0, 3] = 0.53

        def pair(name):
            return body[name][:, :3, 3], body[name][:, :3, :3]

        limbs = [pair(k) for k in ("right_leg", "left_leg", "right_arm", "left_arm")]
        pos, rot = limbs[1]
        rot[:11] = change(np.array([[-0.51, 0.0, 0.0]]))[0]
        pos[:] = [-0.53, -0.30, 0.0] + rot[:, :, 2]
        pos[:, 2] = abs(rot[:, 2]) @ [0.5, 0.5, 1.0] + np.clip(np.arange(n) - 13, 0, 4) * 0.12
        floor = footprint((pos, rot))
        tip = pos - rot[:, :, 2]
        old = body["left_leg"].copy()
        plan = {"fps": 50, "pins": [1], "cuts": [1]}
        rows = {i + 1: dict(method="2d") for i in range(n)}
        stance = [{"part": "left_leg", "from": 8, "to": 14}]
        args = (*pair("torso"), *pair("head"), limbs, rows)
        for exclude in [
            dict(pins=[12]),
            dict(holds=[(11, 12)]),
            dict(cuts=[1, 12]),
            dict(flights=[{"from": 14, "to": 19}]),
        ]:
            self.assertFalse(repair(*args, plan | exclude, stance))
            np.testing.assert_array_equal(old, body["left_leg"])
        self.assertGreater(np.degrees(angles(rot)).max(), 28)
        corrections = repair(*args, plan, stance)
        self.assertEqual(len(corrections), 1)
        self.assertLess(np.degrees(angles(rot)).max(), 10)
        np.testing.assert_allclose(footprint((pos, rot)), floor, atol=1.0e-7)
        np.testing.assert_allclose((pos - rot[:, :, 2])[:, :2], tip[:, :2], atol=1.0e-7)
        np.testing.assert_array_equal(old[:8], body["left_leg"][:8])


if __name__ == "__main__":
    unittest.main()
