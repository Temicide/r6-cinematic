"""Generated poses for occlusions, held exposures, selective reach and subframe clearance."""

# ruff: noqa: E402
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from actor_clock import extend, still, caption
from raised_hand import read, cues, adapt, fit
from arc_clearance import ease, distance, samples
from body import Actor
from edge_pose import trim
from frame_limits import place
from oblique_pose import attitude, guide, suggest
from paired_fit import Drawings, admissible
from paired_reach import turn
from return_track import intervals, restore
from sleeve_bridge import repair


def box(x):
    points = {
        "hip": [x, 0.63],
        "neck": [x, 0.43],
        "head": [x, 0.36],
        "left_shoulder": [x + 0.08, 0.43],
        "right_shoulder": [x - 0.08, 0.43],
        "left_elbow": [x + 0.1, 0.51],
        "right_elbow": [x - 0.11, 0.54],
        "left_wrist": [x + 0.06, 0.69],
        "right_wrist": [x - 0.16, 0.67],
    }
    return {k: np.array(v) for k, v in points.items()}


def view(x=0.48):
    return dict(uv=box(x), angle=(0.0, 0.0), method="2d", detector="rtmw")


def clip(n=8):
    return {i: view() for i in range(1, n + 1)}


def cropped():
    rows = clip()
    for d in rows.values():
        p = d["uv"]
        p["hip"][1] = 0.88
        p["neck"][1] = 0.48
        p["left_knee"] = np.array([0.55, 0.961])
        p["left_ankle"] = np.array([0.54, 0.981])
        d["xyz"] = {k: np.r_[v, 0.0] for k, v in p.items()}
    return rows


def reach(direction):
    rows = clip()
    for d in rows.values():
        p = {
            "hip": [0, 0, 0.0],
            "neck": [0, 0, 0.3],
            "right_shoulder": [0.10, 0, 0.3],
            "left_shoulder": [-0.10, 0, 0.3],
            "right_wrist": [0.035 + direction * 0.32, 0, 0.21],
            "left_wrist": [-0.035 + direction * 0.32, 0, 0.21],
        }
        d.update(xyz={k: np.array(v) for k, v in p.items()}, lower_cropped=True)
    return rows


def slanted():
    rows = clip()
    for d in rows.values():
        p = {
            "hip": [0.0, 0.0, 0.0],
            "neck": [-0.26, 0, 0.16],
            "head": [-0.34, 0, 0.24],
            "right_shoulder": [-0.17, 0, 0.16],
            "left_shoulder": [-0.35, 0, 0.16],
            "right_hip": [0.08, 0, 0.0],
            "left_hip": [-0.08, 0, 0.0],
            "right_knee": [0.32, 0, -0.17],
            "left_knee": [-0.13, 0, -0.28],
            "right_ankle": [0.56, 0, -0.33],
        }
        d.update(xyz={k: np.array(v) for k, v in p.items()}, angle=(180.0, 0.0))
        d["uv"]["right_ankle"] = np.array([0.974, 0.94])
    return rows


def swing():
    part = "left_leg"
    data = dict(
        feet={"right_leg": [0.55, 0.0]},
        timing=[[1, 2, [2]]],
        keys={
            "3": {
                "left_arm": [0.0, 50.0, 0.0],
                part: [0.0, 0.0, 0.0],
                part + "_shift": [0.09, 0.0, 0.24],
            },
            "4": {part: [0.0, 0.0, 90.0]},
        },
    )
    return data


def blank_arm():
    part = "left_arm"
    keys = {}
    rows = clip(6)
    for i in range(1, 7):
        covered = i in (3, 4)
        keys[str(i)] = {
            part: [0.0, 0.0, 0.0],
            part + "_shift": [0.0, 1.25 if covered else 0.0, 0.0],
        }
        if covered:
            del rows[i]["uv"]["left_wrist"]
    return dict(feet={}, timing=[[3, 4, [2]]], keys=keys), rows


def touch(side):
    rows = clip(12)
    wrists = {}
    sign = 1.0 if side == "right" else -1.0
    for i, d in rows.items():
        d.update(angle=(180.0, 0.0), lower_cropped=True)
        u = d["uv"]
        u.update(
            hip=np.array([0.50, 0.96]), neck=np.array([0.50, 0.4]), head=np.array([0.50, 0.16])
        )
        other = "left" if side == "right" else "right"
        u[other + "_wrist"] = np.array([0.5 - sign * 0.27, 0.95])
        u[side + "_shoulder"] = np.array([0.5 + sign * 0.2, 0.39])
        u[side + "_elbow"] = np.array([0.5 + sign * 0.36, 0.36])
        k = side + "_wrist"
        u[k] = np.array([0.5 + sign * (0.19 + 0.004 * (i // 2)), 0.15])
        wrists[i] = {k: (u[k].copy(), 7.8, np.array([0.5 + sign * 0.08, 0.145]), 7.2)}
    return rows, wrists, [(a, a + 1) for a in range(1, 12, 2)]


class DrawingTests(unittest.TestCase):
    def test_crop_keeps_knees_and_removes_lower_edge_noise(self):
        rows = cropped()
        trim(rows, [1])
        self.assertTrue(all(d["lower_cropped"] for d in rows.values()))
        for d in rows.values():
            self.assertIn("left_knee", d["uv"])
            self.assertNotIn("left_ankle", d["xyz"])
            self.assertNotIn("left_ankle", d["uv"])
            self.assertIn("left_ankle", d["margin"])

    def test_visible_shin_or_correction_protects_whole_shot(self):
        for mode in ("shin", "marks", "manual", "other"):
            rows = cropped()
            if mode == "shin":
                rows[4]["uv"]["left_knee"][1] = 0.908
            if mode == "marks":
                rows[4]["corrected"] = {"left_wrist": True}
            if mode == "manual":
                rows[4]["detector"] = "marks"
            if mode == "other":
                rows[4]["detector"] = "other"
            trim(rows, [1])
            self.assertTrue(all("left_ankle" in d["uv"] for d in rows.values()), mode)

    def test_background_can_move_during_a_held_exposure(self):
        images = {}
        rows = clip()
        base = np.random.default_rng(91).integers(20, 205, (200, 200, 3), dtype=np.uint8)
        for i in rows:
            image = base.copy()
            image[8:23, 4:16] = i * 15
            image[80:150, 80:120] += np.uint8(((i - 1) // 2) * 9)
            images[i] = image
        self.assertTrue(still(images[1], images[2], rows[1], rows[2]))
        runs, added = extend({k: k for k in rows}, rows, {1}, [], set(), images.__getitem__)
        self.assertEqual(added, [2, 4, 6, 8])
        self.assertEqual(runs, [(1, 2), (3, 4), (5, 6), (7, 8)])
        changed = images[2].copy()
        changed[130:138, 60:68] = 0
        self.assertFalse(still(images[1], changed, rows[1], rows[2]))

    def test_no_carry_over_a_cut_or_repeated_untextured_plate(self):
        blank = np.full((160, 160, 3), 75, np.uint8)
        rows = clip()
        self.assertFalse(still(blank, blank, rows[1], rows[2]))
        runs, added = extend(
            {k: k for k in rows}, rows, {1, 5}, [(1, 2), (5, 6)], {5}, lambda k: blank
        )
        self.assertEqual(added, [])
        self.assertEqual(runs, [(1, 2), (5, 6)])

    def test_short_actor_hop_needs_two_agreeing_windows(self):
        order = list(range(1, 10))
        rows = {i: (box(0.20 if i in (4, 5) else 0.77), 1.0) for i in order}
        self.assertEqual([(a, b) for a, b, _, _ in intervals(order, rows)], [(3, 6)])
        frame = [0.0, 0.12, 1.0, 0.88]
        seen = []

        def detect(net, paths, ticks, rect, weak):
            seen.append(rect)
            self.assertGreater(rect[0], frame[0])
            self.assertTrue(np.allclose(rect[1:], frame[1:]))
            for i in ticks:
                u = box(0.76)
                if len(seen) == 2:
                    u["right_wrist"][0] -= 0.18
                yield i, u, 1.0

        with patch("return_track.continuous", return_value=True):
            result = restore(None, None, order, frame, rows, detect)
        self.assertEqual(len(seen), 2)
        self.assertEqual(set(result), {4, 5})
        for _, (points, _), _ in result.values():
            self.assertNotIn("right_wrist", points)
            self.assertAlmostEqual(points["hip"][0], 0.76)
        self.assertAlmostEqual(rows[4][0]["hip"][0], 0.2)
        with patch("return_track.continuous", return_value=False):
            self.assertFalse(restore(None, None, order, frame, rows, detect))
        self.assertEqual(len(seen), 2)

    def test_inconclusive_crop_never_locks_onto_new_actor(self):
        rows = {i: (box(0.20 if i in (4, 5) else 0.77), 1.0) for i in range(1, 10)}
        with patch("return_track.continuous", return_value=True):
            result = restore(None, None, sorted(rows), [0.0, 0.0, 1.0, 1.0], rows, lambda *args: [])
        self.assertEqual(result, {4: None, 5: None})
        self.assertEqual(list(intervals([1, 2, 4, 5, 6, 7, 8], rows)), [])
        for f in range(5, 10):
            rows[f] = box(0.20), 1.0
        self.assertEqual(list(intervals(sorted(rows), rows)), [])

    def test_reach_turn_is_actor_relative_and_exposure_locked(self):
        holds = [(2, 3), (6, 7)]
        x = turn(reach(1), holds)
        y = turn(reach(-1), holds)
        self.assertEqual(len(x), 8)
        self.assertTrue(all(-70.0 <= v < 0.0 for v in x.values()))
        self.assertTrue(np.allclose(list(x.values()), -np.array(list(y.values()))))
        self.assertEqual(x[2], x[3])
        rows = reach(1)
        for d in rows.values():
            d["angle"] = (180.0, 0.0)
        self.assertEqual(x, turn(rows, holds))

    def test_no_shared_turn_from_one_arm_or_profile(self):
        for mode in ("alone", "manual", "profile", "measured", "single"):
            rows = reach(1)
            for d in rows.values():
                if mode == "alone":
                    d["xyz"]["right_wrist"][0] = 0.1
                if mode == "manual":
                    d["corrected"] = {"right_arm": True}
                if mode == "profile":
                    d["angle"] = (90.0, 0.0)
                if mode == "measured":
                    d["method"] = "3d"
            self.assertFalse(turn(rows, [] if mode == "single" else [(2, 3), (6, 7)]), mode)

    def test_lift_uses_the_knee_without_inventing_pixels(self):
        rows = slanted()
        angles = suggest(rows, [(1, 2), (5, 6)])
        self.assertEqual(len(angles), len(rows))
        for f, d in rows.items():
            prepared = guide(d, angles[f])
            self.assertEqual(set(prepared["inferred"]), {"left_ankle"})
            self.assertNotIn("left_ankle", d["uv"])
            self.assertNotIn("inferred", d)
            _, _, _, m = attitude(angles[f][0])
            self.assertAlmostEqual(np.linalg.det(m), 1.0)
            self.assertGreater(m[1, 2], 0.0)
            self.assertGreater(m[2, 2], 0.0)

    def test_ambiguous_or_measured_bend_is_protected(self):
        for what in ("seen", "no_edge", "flat", "manual", "angle", "missing"):
            rows = slanted()
            d = rows[3]
            if what == "seen":
                d["xyz"]["left_ankle"] = np.zeros(3)
                d["uv"]["left_ankle"] = np.array([0.28, 0.81])
            if what == "no_edge":
                d["uv"]["right_ankle"] = np.array([0.79, 0.86])
            if what == "flat":
                d["xyz"]["neck"] = np.array([0.0, 0.0, 0.25])
            if what == "manual":
                d["corrected"] = {"left_knee": True}
            if what == "angle":
                d["angle"] = (90.0, 0.0)
            if what == "missing":
                del d["xyz"]["head"]
            self.assertFalse(suggest(rows, [(1, 2), (5, 6)]), what)

    def test_correction_would_hit_the_other_sleeve(self):
        d = swing()
        d["keys"]["3"]["left_arm"] = [0.0, 0.0, 0.0]
        ref = deepcopy(d)
        self.assertFalse(ease(d, 6, 24, clip(6), [1]))
        self.assertEqual(d, ref)

    def test_clearance_handles_protect_poses_and_loaded_foot(self):
        d = swing()
        ref = Actor("Control", d, 6, False, [], 24)
        before = samples(ref, 3)
        self.assertLess(distance(before, 4, 5)[0].min(), -0.18)
        self.assertEqual(ease(d, 6, 24, clip(6), [1]), [("left_leg", 3)])
        edited = Actor("Edited", d, 6, False, [], 24)
        after = samples(edited, 3)
        self.assertGreaterEqual(distance(after, 4, 5)[0].min(), -0.16)
        np.testing.assert_allclose(after[:, 0:5], before[:, 0:5])
        np.testing.assert_allclose(after[[0, -1]], before[[0, -1]])
        for f in (1, 2, 4, 5):
            np.testing.assert_allclose(samples(edited, f), samples(ref, f), atol=1.0e-8)

    def test_clearance_does_not_cross_cuts_or_move_protected_poses(self):
        for condition in ("cut", "pin", "fixed", "manual", "hold", "camera"):
            d = swing()
            rows = clip(6)
            if condition == "pin":
                d["pins"] = [4]
            if condition == "fixed":
                d["plants"] = [{"part": "left_leg"}]
            if condition == "manual":
                rows[4]["corrected"] = {"left_ankle": True}
            if condition == "hold":
                d["timing"] = [[2, 3, [2]]]
            if condition == "camera":
                d["timing"] = []
            backup = deepcopy(d)
            self.assertFalse(ease(d, 6, 24, rows, [1, 4] if condition == "cut" else [1]), condition)
            self.assertEqual(d, backup)

    def test_only_hidden_sleeve_moves(self):
        d, rows = blank_arm()
        start = Actor("Control", d, 6, False, [], 24)
        self.assertEqual(repair(d, 6, 24, rows, [1]), [("left_arm", 3, 4)])
        after = Actor("Result", d, 6, False, [], 24)
        for f in range(1, 7):
            a = start.posed(f)[0]
            b = after.posed(f)[0]
            for k in a:
                if k == "left_arm" and f in (3, 4):
                    self.assertLess(abs(b[k][1, 3]), 0.02)
                else:
                    np.testing.assert_allclose(a[k], b[k], atol=1.0e-8)

    def test_no_guess_for_visible_tip_missing_elbow_or_manual_pose(self):
        for kind in ("tip", "elbow", "manual", "cut"):
            d, rows = blank_arm()
            if kind == "tip":
                rows = clip(6)
            if kind == "elbow":
                del rows[4]["uv"]["left_elbow"]
            if kind == "manual":
                rows[3]["corrected"] = {"left_shoulder": True}
            self.assertFalse(repair(d, 6, 24, rows, [1, 4] if kind == "cut" else [1]), kind)

    def test_locked_lens_and_manual_composition_are_untouched(self):
        group = clip(6)
        for d in group.values():
            d.update(torso=np.array([0.60, 0.0, 0.0]), lower_cropped=True)
        eye = np.array([0.0, 0.0, 8.0])
        plan = dict(clip=True, aspect=1.0, fps=30)
        keep = eye.copy()
        place(group, dict(plan, tripod=True), sorted(group), np.eye(3), eye, 40.0)
        np.testing.assert_array_equal(eye, keep)
        group[3]["corrected"] = {"hip": True}
        place(group, plan, sorted(group), np.eye(3), eye, 40.0)
        np.testing.assert_array_equal(eye, keep)
        del group[3]["corrected"]
        place(group, plan, sorted(group), np.eye(3), eye, 40.0)
        self.assertGreater(eye[0], 0.05)
        self.assertEqual(eye[2], 8.0)

    def test_invalid_coupled_solution_cannot_move_a_block(self):
        rows = clip(6)
        for d in rows.values():
            d["projection"] = np.zeros(8)
        samples = {f: dict(hip=2.0, lean=0, tilt=0, twist=0, right_arm=np.zeros(3)) for f in rows}
        q = Drawings(list(rows), samples, rows, dict(aspect=1.0), {}, False)
        c, r = q.body[2]
        self.assertFalse(admissible(q.body, {2: (c + 2.0, r)}))
        self.assertFalse(q.update(samples, {2: (c + np.nan, r)}))
        self.assertTrue(all("right_arm_shift" not in d for d in samples.values()))

    def test_change_in_lower_caption_requires_ink_and_a_static_plate(self):
        import cv2

        image = np.full((200, 384, 3), 123, np.uint8)
        letters = image.copy()
        for c, w in [(15, 2), (255, 1)]:
            cv2.putText(
                letters,
                "Start here and keep moving",
                (90, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (c, c, c),
                w,
            )

        def cleaned(q):
            return caption(q, image, cv2.absdiff(q, image).max(2))

        self.assertEqual(cleaned(letters).max(), 0)
        letters[22:29, 110:119] = 0
        self.assertGreater(cleaned(letters).max(), 50)
        image2 = image.copy()
        image2[184:190, 25:341] = 255
        self.assertGreater(cleaned(image2).max(), 50)

    def test_two_holds_merge_only_when_the_whole_pause_is_unchanged(self):
        rows = clip(12)
        base = np.random.default_rng(4).integers(40, 200, (172, 182, 3), dtype=np.uint8)
        images = {i: base.copy() for i in rows}
        first = [(1, 4), (5, 12)]

        def merge(protected):
            return extend({k: k for k in rows}, rows, protected, first, set(), images.__getitem__)[
                0
            ]

        self.assertEqual(merge({1}), [(1, 12)])
        self.assertEqual(merge({1, 5}), first)
        for i in range(5, 13):
            images[i][100:114, 80:94] = 0
        self.assertEqual(merge({1}), first)

    def test_visible_palm_corroborates_either_side_without_moving_a_wrist(self):
        for side in ("left", "right"):
            rows, hands, holds = touch(side)
            original = deepcopy(rows)
            cues(rows, hands, 1.0)
            self.assertEqual(read(rows, holds), side)
            for i, d in rows.items():
                for k, v in d["uv"].items():
                    np.testing.assert_array_equal(v, original[i]["uv"][k])

    def test_no_head_contact_from_missing_fingers_crossings_or_a_front_view(self):
        for attr in (
            "miss",
            "weak",
            "replaced",
            "front",
            "directed",
            "moving",
            "cut",
            "guess",
            "prop",
            "marks",
            "raised",
        ):
            rows, hands, holds = touch("left")
            d = rows[3]
            k = "left_wrist"
            if attr == "miss":
                hands.pop(3)
            if attr == "weak":
                v = hands[3][k]
                hands[3][k] = (v[0], v[1], v[2], 3.0)
            if attr == "replaced":
                d["uv"][k] += np.array([0.05, 0.0])
            if attr == "front":
                d["angle"] = (0.0, 0.0)
            if attr == "directed":
                d["camera"] = np.zeros(8)
            if attr == "moving":
                d["hint"] = "rear"
            if attr == "cut":
                rows.pop(4)
            if attr == "guess":
                d["method"] = "3d"
            if attr == "prop":
                hands[3][k][2][0] = 0.18
            if attr == "marks":
                d["corrected"] = {"head": True}
            if attr == "raised":
                d["uv"]["right_wrist"][1] = 0.35
            cues(rows, hands, 1.0)
            self.assertIsNone(read(rows, holds), attr)

    def test_no_lens_change_during_a_pan_or_a_custom_framing(self):
        rows, hands, holds = touch("left")
        cues(rows, hands, 1.0)
        for keys in ({"1": [0.0, -5.0, 3.5, 0.0, 0.0, 3.5, 24.0, 0.0]}, {"1": [], "8": []}):
            plan = dict(holds=holds, fitted={1: keys}, frames=12, aspect=1.0)
            before = deepcopy(plan)
            self.assertEqual(adapt({}, rows, plan, {}, False), [])
            self.assertEqual(plan, before)

    def test_visible_side_fit_contacts_the_end_of_a_native_block(self):
        from paired_fit import gap, HEAD
        from capture_support import unit

        count = 6
        view = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        pose = np.tile(np.eye(3), (count, 1, 1))
        lens = np.tile(view, (count, 1, 1))
        field = np.full(count, 12.0)

        def vec(point):
            return np.tile(point, (count, 1)).astype(float)

        shape = [
            (vec(v), pose)
            for v in [
                [0, 0, 3],
                [0, 0, 4.5],
                [1.5, 0, 3],
                [-1.5, 0, 3],
                [0.55, 0, 1],
                [-0.55, 0, 1],
            ]
        ]
        origin = vec([0, -18.0, 3.6])
        for j, sign in [(2, 1.0), (3, -1.0)]:
            target = vec([sign * 0.68, -1.0, 4.46])
            target[:, 0] += sign * np.linspace(-0.08, 0.08, count)
            c, r = fit(shape, j, origin, unit(target - origin), 25.0, field, 1.3, lens)
            self.assertTrue(np.allclose(np.linalg.det(r), 1.0))
            self.assertLess((c - r[:, :, 2])[:, 1].max(), -0.54)
            self.assertLess(
                np.max(abs(gap(shape[1], (c - 0.9 * r[:, :, 2], r), HEAD, [0.5, 0.5, 0.1]))), 0.075
            )
            self.assertLess(np.max(np.linalg.norm(np.diff(c, axis=0), axis=1)), 0.18)

    def test_portrait_keeps_a_readable_foreground_and_ignores_background_limbs(self):
        from paired_fit import portrait

        eye = np.array([[0.0, -6.0, 3.0]])
        head = np.array([[0.0, 0.0, 3.0]])
        down = np.array([[0.0, 0.0, -1.0]])
        score = portrait(eye, head, down, 0.26)
        m = np.eye(3)[None]
        self.assertLess(score(head - [0.0, 1.0, 0.0], m)[0, 0], -0.3)
        self.assertEqual(score(head + [0.0, 1.2, 0.0], m)[0, 0], 0.0)
        self.assertEqual(score(head - [0.0, 1.0, 1.4], m)[0, 0], 0.0)

    def test_no_reach_on_disputed_actor_or_controlled_camera(self):
        for tag in ("reassigned", "identity_review"):
            rows, hands, holds = touch("right")
            cues(rows, hands, 1.0)
            rows[5][tag] = ["arm"]
            self.assertIsNone(read(rows, holds))
        rows, hands, holds = touch("left")
        cues(rows, hands, 1.0)
        for tag in ("tripod", "plants", "flights"):
            self.assertEqual(adapt({}, rows, {tag: True}, {}, False), [])

    def test_turn_requires_a_profile_and_two_reliable_ankles(self):
        from stride_pair import prepare

        readings = clip(14)
        for f, d in readings.items():
            w = 0.01 if f <= 5 else 0.066
            a, b = (0.72, 0.91) if f <= 7 else (0.94, 0.74)
            d["uv"].update(
                left_hip=np.r_[0.5 - w, 0.63],
                right_hip=np.r_[0.5 + w, 0.63],
                left_ankle=np.r_[0.39, a],
                right_ankle=np.r_[0.61, b],
            )
        plan = dict(
            frames=14,
            aspect=1.0,
            actor_clock=True,
            hold_camera=True,
            fit_scale=True,
            holds=[(1, 2), (4, 6)],
        )
        for item in (
            "one",
            "frontal",
            "swap",
            "level",
            "suspect",
            "explicit",
            "manual",
            "missing",
            "3d",
        ):
            rows = deepcopy(readings)
            if item == "one":
                del rows[3]["uv"]["left_ankle"]
            if item == "frontal":
                for i in range(1, 7):
                    rows[i]["uv"]["left_hip"][0] = 0.34
            if item == "swap":
                rows[12]["uv"]["left_hip"][0] = 0.78
            if item == "level":
                for d in rows.values():
                    d["uv"]["right_ankle"][1] = d["uv"]["left_ankle"][1]
            if item == "suspect":
                rows[11]["identity_review"] = ["leg"]
            if item == "explicit":
                rows[10]["hint"] = "back"
            if item == "manual":
                rows[9]["corrected"] = {"hip": True}
            if item == "missing":
                del rows[3]
            if item == "3d":
                rows[3]["method"] = "3d"
            self.assertFalse(prepare(rows, plan), item)
            self.assertFalse(any(d.get("turning_stride") for d in rows.values()))
        for key in ("tripod", "plants", "flights", "motion_reader"):
            self.assertFalse(prepare(readings, dict(plan, **{key: True})))
        self.assertTrue(prepare(readings, plan))
        self.assertEqual(readings[4]["exposed_until"], 6)
        self.assertTrue(all(d["turning_stride"] for d in readings.values()))

    def test_floor_clamping_is_applied_after_offset(self):
        rows = clip(4)
        for d in rows.values():
            d["projection"] = np.zeros(8)
        source = {
            f: dict(
                hip=1.9,
                lean=0,
                tilt=0,
                twist=0,
                right_leg=np.zeros(3),
                right_clearance=0.0,
                left_clearance=0.0,
            )
            for f in rows
        }
        q = Drawings(list(rows), source, rows, dict(aspect=1.0), {}, False)
        c, r = q.body[4]
        self.assertTrue(q.update(source, {4: (c + [0.02, 0.0, 0.07], r)}))
        for f in rows:
            np.testing.assert_allclose(source[f]["right_leg_shift"], [0.02, 0.0, 0.17], atol=1.0e-7)
            self.assertEqual(source[f]["right_clearance"], 0.0)

    def test_roll_follows_the_last_exposure_without_turning_the_tip(self):
        from guide_bridge import roll
        from seating import matrix
        from space import angle, frame

        for sign, part in ((1, "right_arm"), (-1, "left_arm")):
            seq = {j: {part: np.r_[0.0, 0.0, 0.0 if j == 1 else 115.0]} for j in range(1, 6)}
            rows = clip(5)
            self.assertEqual(roll(seq, rows, {"holds": []}), [])
            old = matrix(seq[3][part], sign)
            self.assertEqual(len(roll(seq, rows, {"holds": [(1, 2)]})), 1)
            new = matrix(seq[3][part], sign)
            self.assertLess(angle(frame(), frame(r=new)), 30.0)
            np.testing.assert_allclose(old[:, 2], new[:, 2], atol=1.0e-6)
            corners = np.array([[x, y, 1.0] for x in (-0.5, 0.5) for y in (-0.5, 0.5)])

            def points(m):
                return sorted(map(tuple, (corners @ m.T).round(6)))

            self.assertEqual(points(old), points(new))
            np.testing.assert_array_equal(seq[1][part], np.zeros(3))

    def test_occlusion_review_protects_measured_roll_and_user_timing(self):
        from guide_bridge import restore as regularize

        plan = dict(actor_clock=True, hold_camera=True, frames=6, holds=[(1, 2), (4, 5)])
        for item in ("measured", "marks", "explicit", "manual", "support", "missing", "swap"):
            rows = clip(6)
            settings = deepcopy(plan)
            if item == "marks":
                rows[3]["method"] = "marks"
            if item == "measured":
                rows[3]["rigid"] = ["left_arm"]
            if item == "explicit":
                settings["hold_camera"] = False
            if item == "manual":
                rows[3]["corrected"] = {"left_arm": True}
            if item == "support":
                settings["plants"] = ["left_leg"]
            if item == "missing":
                del rows[3]
            if item == "swap":
                rows[1]["identity_review"] = ["arm"]
            self.assertEqual(regularize({}, rows, settings, {}), [], item)

    def test_control_projection_does_not_interpolate_a_stepped_boundary(self):
        from guide_bridge import interleave
        from space import frame

        poses = {"right_arm": [frame((0, 0, 1)), frame((0, 2, 1)), frame((0, 4, 1))]}
        path = interleave(poses, [1, 3, 4])["right_arm"]
        np.testing.assert_allclose(path[:, 1, 3], [0.0, 0.0, 0.0, 0.0, 2.0, 2.5, 3.0, 3.5, 4.0])

    def test_guide_bridge_keeps_both_observed_poses(self):
        from guide_bridge import restore as regularize

        plan = dict(
            actor_clock=True, hold_camera=True, frames=8, aspect=1.0, fps=24, holds=[(1, 2), (4, 5)]
        )
        rows = clip(8)
        samples = {}
        for f, d in rows.items():
            d["projection"] = np.zeros(8)
            if f in (4, 5, 6):
                del d["uv"]["left_wrist"]
            q = dict(hip=2.0, lean=0.0, tilt=0.0, twist=0.0)
            for side in ("left", "right"):
                for k in ("arm", "leg", "elbow", "knee"):
                    q[side + "_" + k] = np.zeros(3)
            q["left_arm_shift"] = np.r_[0.0, 0.94 if 4 <= f <= 6 else 0.0, 0.0]
            samples[f] = q
        original = deepcopy(samples)
        self.assertTrue(regularize(samples, rows, plan, {}))
        self.assertEqual(plan["arm_lines"], [[3, "left_arm"], [6, "left_arm"]])
        for f in (4, 6):
            self.assertLess(abs(samples[f]["left_arm_shift"][1]), 0.76)
            self.assertNotIn("left_wrist", rows[f]["uv"])
        for f in (1, 2, 3, 7, 8):
            for name, val in original[f].items():
                np.testing.assert_array_equal(samples[f][name], val)

    def test_forehead_drop_needs_an_independent_face_cue(self):
        from oblique_pose import head_tilt

        plan = dict(holds=[(1, 2), (4, 5), (8, 10)], hold_camera=True)
        for mode in ("lost", "real", "marked", "leaving", "unsteady", "actor", "unknown"):
            rows = clip(11)
            samples = {}
            for f, d in rows.items():
                d["angled"] = True
                d["uv"]["nose"] = np.r_[0.47, 0.36]
                samples[f] = dict(look=np.r_[1.0, 2.0, 34.0])
            rows[6]["uv"]["head"] = np.r_[0.43, 0.40]
            samples[6]["look"][2] = 53.0
            if mode == "real":
                rows[6]["uv"]["nose"][1] = 0.396
            if mode == "marked":
                rows[6]["corrected"] = {"head": True}
            if mode == "leaving":
                del rows[6]["uv"]["nose"]
            if mode == "unsteady":
                samples[8]["look"][2] = 70.0
            if mode == "actor":
                rows[3].pop("angled")
            if mode == "unknown":
                rows[3]["method"] = "marks"
            snapshot = deepcopy(rows)
            result = head_tilt(samples, rows, plan)
            self.assertEqual(result, [6] if mode == "lost" else [], mode)
            np.testing.assert_allclose(
                samples[6]["look"], [1.0, 2.0, 34.0 if mode == "lost" else 53.0]
            )
            for t in rows:
                np.testing.assert_array_equal(rows[t]["uv"]["head"], snapshot[t]["uv"]["head"])


if __name__ == "__main__":
    unittest.main()
