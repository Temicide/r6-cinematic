"""Original articulated motion fixtures. No third-party recordings or rigs required."""

# ruff: noqa: E402
from pathlib import Path
import argparse
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bvh_reader import decode, NAMES
from capture_support import measure, standing_offset
from capture_rig import fit, clearance, HALF, shoulder_line
from capture_path import ContactPath
from capture_view import choose
import candidate


def recording(tpose=False):
    """A held two-foot stance, a bent right arm, a look and a return."""
    limbs = ""
    for side, x in (("Right", -1), ("Left", 1)):
        limbs += f"""
        JOINT Rig:{side}Arm {{ OFFSET {x * 4} 10 0 CHANNELS 1 Zrotation
          JOINT Rig:{side}ForeArm {{ OFFSET {x * 5} 0 0 CHANNELS 1 Yrotation
            JOINT Rig:{side}Hand {{ OFFSET {x * 4} 0 0 CHANNELS 0
              End Site {{ OFFSET {x} 0 0 }} }} }} }}
        JOINT {side}UpLeg {{ OFFSET {x * 2} 0 0 CHANNELS 0
          JOINT {side}Leg {{ OFFSET 0 -5 0 CHANNELS 0
            JOINT {side}Foot {{ OFFSET 0 -5 0 CHANNELS 0 }} }} }}
        """
    rows = []
    for i in range(17):
        phase = min(i, 16 - i)
        shift = 90 if (i or not tpose) else 0
        rows.append(f"0 10 0 0 0 0 {phase * 4} {shift} {phase * 6} {-shift} 0")
    header = f"""HIERARCHY
ROOT Hips {{ OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT Head {{ OFFSET 0 13 0 CHANNELS 1 Yrotation }}
{limbs} }}
MOTION
Frames: 17
Frame Time: 0.04166666666667
"""
    return (header + "\n".join(rows) + "\n").encode()


class CaptureTests(unittest.TestCase):
    def test_a_true_approach_requires_both_size_and_foot_travel(self):
        from approach_depth import approach, elevation

        n = 150
        ticks = np.arange(1, n + 1)
        phase = np.linspace(0, 1, n)
        scales = 12.0 - 5.0 * phase
        pitch = 0.119
        gain = 0.6498
        camera = 4.6

        def image(h):
            return 0.5 + ((camera - h) / scales - np.sin(pitch) / gain) / np.cos(pitch)

        feet = image(0.14)
        head = image(4.75)
        mid = np.stack((0.51 - 0.07 * phase, image(3.0)), 1)

        def read(foot, face):
            return approach(ticks, 40, mid, foot, face, 9.0, gain)

        exact = elevation(mid, feet, scales, gain)
        np.testing.assert_allclose(exact, [pitch, camera], atol=1.0e-6)
        size, shift, angle, z = read(feet, head)
        self.assertGreater(size, 9.0)
        self.assertLess(shift[-1], -1.0)
        self.assertTrue(0.0 <= angle <= 0.19)
        self.assertTrue(np.isfinite(z))
        self.assertIsNone(read(feet, feet - 0.42))
        self.assertIsNone(read(np.full(n, 0.74), head))
        self.assertIsNone(read(feet, np.where(phase < 0.12, np.nan, head)))
        self.assertIsNone(read(feet, feet - 0.63 + 0.19 * phase))
        self.assertIsNone(read(np.full(n, np.nan), head))
        self.assertGreater(read(feet[::-1], head[::-1])[1][-1], 1.0)

    def test_a_supporting_toe_can_stay_loaded_before_a_short_hop(self):
        from approach_depth import roll

        q = np.zeros((61, 4, 2))
        q[:, 2:, 1] = 1.8
        q[:, 3, 1] = 1.1
        q[23:34, 2, 1] = 1.8 - 0.30 * np.sin(np.linspace(0, np.pi, 11))
        q[23:34, 2, 0] = np.linspace(0.0, 0.65, 11)
        on = np.ones((61, 4), bool)
        self.assertEqual(roll(19, 33, q, on, 50), (23, 33))
        self.assertEqual(roll(19, 33, q[:, [0, 1, 3, 2]], on, 50), (23, 33))
        on[21, 2] = False
        self.assertEqual(roll(19, 33, q, on, 50), (19, 33))
        on[21, 2] = True
        q[:, 3, 1] = q[:, 2, 1]
        self.assertEqual(roll(19, 33, q, on, 50), (19, 33))
        q[:, 3, 1] = 1.1
        q[:, 2, 0] = np.arange(len(q)) * 0.15
        self.assertEqual(roll(19, 33, q, on, 50), (19, 33))

    def test_depth_swing_cannot_move_a_supporting_block(self):
        from approach_depth import swing

        n = 51
        m = np.tile([0.0, 0.0, 3.0], (n, 1))
        r = np.tile(np.eye(3), (n, 1, 1))
        head = m.copy() + [0.0, 0.0, 1.55]
        blocks = [(np.tile([x, 0.0, 1.0], (n, 1)), r.copy()) for x in (0.5, -0.5, 1.5, -1.5)]
        for c, rot in blocks[:2]:
            c[:, 2] = 2.0
            rot[:] = [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, -0.8, 0.6]]
        old = blocks[0][0].copy()
        pins = np.zeros((n, 4))
        pins[:, 0] = 1.0
        pins[:7, 1] = 1.0
        swing(m, r, head, blocks, pins, {1: dict(angle=(0.0, 0.0))}, dict(fps=50))
        np.testing.assert_array_equal(blocks[0][0], old)
        np.testing.assert_array_equal(
            blocks[1][0][:7], np.column_stack([np.full(7, -0.5), np.zeros(7), np.full(7, 2.0)])
        )
        self.assertGreater(abs(blocks[1][0][24, 1]), 0.65)

    def test_a_rising_ground_line_is_not_added_to_the_hop(self):
        from approach_depth import lift_limit

        q = np.zeros((13, 4, 2))
        u = np.linspace(0.0, 1.0, 13)
        q[:, 2:, 1] = (1.0 + 0.41 * u - 0.25 * 4 * u * (1.0 - u))[:, None]
        q[:, 2, 1] -= 0.42
        rising = lift_limit(q, 0.17, 9.0)
        q[:, 2:, 1] -= 0.41 * u[:, None]
        self.assertAlmostEqual(lift_limit(q, 0.17, 9.0), rising)
        self.assertAlmostEqual(rising, 0.81 * 0.17 * 9.0 * 0.25)

    def test_body_switch_needs_a_split_and_independent_agreement(self):
        from same_person import inconsistent, consistent

        order = list(range(1, 33))

        def build(mode):
            result = {}
            for f in order:
                x = 0.22 if f <= 15 else 0.72
                neck = x
                if mode == "split" and f in (8, 9, 18, 24, 25):
                    neck = 0.84 if x < 0.5 else 0.16
                if mode == "stranger":
                    neck = x = 0.5
                result[f] = (dict(hip=np.array([x, 0.63]), neck=np.array([neck, 0.44])), 1.4)
            return result

        good = build("whole")
        broken = build("split")
        self.assertFalse(inconsistent(order, good))
        self.assertTrue(inconsistent(order, broken))
        self.assertTrue(consistent(order, broken, ({}, good, {})))
        for weak in (broken, build("stranger"), dict(list(good.items())[:10]), {}):
            self.assertFalse(consistent(order, broken, ({}, weak, {})))

    def test_planted_roll_rejects_a_reversal_inside_protected_motion(self):
        from print_roll import reverse, repair
        from capture_rig import HALF

        def turns(values):
            c = np.cos(np.radians(values))
            s = np.sin(np.radians(values))
            r = np.tile(np.eye(3), (len(c), 1, 1))
            r[:, 1, 1] = r[:, 2, 2] = c
            r[:, 1, 2] = -s
            r[:, 2, 1] = s
            return r

        bent = turns([0, 0, 0, 19, 0, 0, 0])
        np.testing.assert_array_equal(reverse(bent, 50), [3])
        self.assertFalse(len(reverse(turns([0, 0, 9, 24, 37, 42, 44]), 50)))
        for lock in (
            {},
            {"pins": [4]},
            {"holds": [[3, 4]]},
            {"flights": [{"from": 3, "to": 6}]},
            {"manual": True},
        ):
            r = turns([0] * 7)

            def loc(x, z):
                return np.tile([float(x), 0.0, float(z)], (7, 1))

            foot = loc(0.51, 1)
            foot[:, 1] = bent[:, 1, 2]
            foot[:, 2] = abs(bent[:, 2]) @ HALF
            blocks = [
                (foot, bent.copy()),
                (loc(-0.51, 1), r.copy()),
                (loc(1.54, 3), r.copy()),
                (loc(-1.54, 3), r.copy()),
            ]
            plan = {"fps": 50, **lock}
            before = foot.copy()
            repair(
                loc(0, 3),
                r,
                loc(0, 4.53),
                r,
                blocks,
                {4: {"method": "marks"}} if "manual" in lock else {},
                plan,
                [{"part": "right_leg", "from": 1, "to": 7}],
            )
            if lock:
                np.testing.assert_array_equal(blocks[0][1], bent)
                np.testing.assert_array_equal(foot, before)
                self.assertNotIn("settled_rolls", plan)
            else:
                np.testing.assert_allclose(blocks[0][1], r, atol=1.0e-8)
                np.testing.assert_allclose(foot, loc(0.51, 1), atol=1.0e-8)
                self.assertEqual(plan["settled_rolls"], [("right_leg", 4, 4)])

    def test_paired_print_requires_observed_stationary_ankles(self):
        from paired_jump import prints

        config = {"fps": 50, "paired_push": [(16, 29)]}
        q = np.zeros((45, 4, 2))
        seen = np.ones((45, 4), bool)
        spans = [(1, 9, 0), (4, 9, 1), (34, 42, 0), (34, 43, 1)]
        seen[10, 2] = False
        q[32, 3, 0] = 0.16
        got = prints(spans, config, q, seen, 1)
        self.assertEqual(got, [(1, 9, 0), (4, 13, 1), (28, 42, 0), (34, 43, 1)])

    def test_tuck_needs_two_nearby_feet_and_preserves_landing(self):
        from paired_jump import heels

        n = 20
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        eye = np.array([0.0, 10.0, 3.0, 0.0, 0.0, 3.0, 40.0, 0.0])
        base = np.tile(np.eye(3), (n, 1, 1))
        for mode in ["paired", "apart", "unseen", "short", "stagger"]:
            rows = {}
            for f in range(1, n + 1):
                data = dict(
                    hip=np.array([0.5, 0.53]),
                    neck=np.array([0.5, 0.53 if mode == "short" else 0.31]),
                    right_ankle=np.array([0.45, 0.78]),
                    left_ankle=np.array(
                        [0.84 if mode == "apart" else 0.55, 0.59 if mode == "stagger" else 0.78]
                    ),
                )
                if f == 9 and mode == "unseen":
                    data.pop("left_ankle")
                rows[f] = dict(projection=eye, uv=data)
            plan = {"aspect": 1.0, "fps": 50, "flights": [{"from": 5, "to": 15}]}
            blocks = [(mid - [x, 0.0, 2.0], base.copy()) for x in [-0.53, 0.53]]
            before = [p.copy() for p, r in blocks]
            with np.errstate(all="raise"):
                heels(mid, base, blocks, rows, plan)
            if mode == "paired":
                self.assertEqual(plan["paired_push"], [(5, 15)])
                self.assertGreater(abs(blocks[0][0][9, 1]), 0.1)
                np.testing.assert_allclose(blocks[0][0][:, 2], blocks[1][0][:, 2])
            else:
                self.assertEqual(plan["paired_push"], [])
            fixed = np.ones(n, bool)
            if mode == "paired":
                fixed[5:14] = False
            for (p, r), q in zip(blocks, before):
                np.testing.assert_array_equal(p[fixed], q[fixed])
                np.testing.assert_array_equal(r[fixed], base[fixed])

    def test_grounded_fold_leaves_airborne_pose_intact(self):
        from upright import compress
        from stance_fold import load

        n = 48
        eye = np.array([0.0, 10.0, 3.0, 0.0, 0.0, 3.0, 36.0, 0.0])
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        mid[:12, 2] += 0.85
        head = mid + [0.0, 0.0, 1.52]
        base = np.tile(np.eye(3), (n, 1, 1))
        chest = base.copy()
        blocks = [
            (mid + [x, 0.0, z], base.copy())
            for x, z in [(0.51, -2.0), (-0.51, -2.0), (1.51, 0.0), (-1.51, 0.0)]
        ]
        plan = {
            "fps": 50,
            "aspect": 1.0,
            "deep_offset": 0.17,
            "flights": [{"from": 1, "to": 12}, {"from": 39, "to": 45}],
        }
        observed = {
            i: dict(uv=dict(neck=np.array([0.5, 0.59]), hip=np.array([0.5, 0.82])), projection=eye)
            for i in range(1, n + 1)
        }
        values = [mid, head, chest, *[v for pair in blocks for v in pair]]
        before = [v.copy() for v in values]
        compress(mid, head, blocks, observed, plan)
        load(mid, chest, head, base, blocks, observed, plan)
        for new, prior in zip(values, before):
            for span in [slice(0, 12), slice(38, 45)]:
                np.testing.assert_array_equal(new[span], prior[span])
            self.assertTrue(np.isfinite(new).all())
        self.assertLess(mid[26, 2], 2.3)
        self.assertGreater(chest[26, 1, 2], 0.1)
        np.testing.assert_allclose(np.linalg.det(chest), 1.0, atol=1.0e-8)
        for j in [0, 1]:
            # The bend pivots about the two distinct distal endpoints.
            np.testing.assert_allclose(
                blocks[j][0] - blocks[j][1][:, :, 2],
                before[3 + j * 2] - before[4 + j * 2][:, :, 2],
                atol=1.0e-8,
            )

    def test_close_ankles_require_a_return_and_a_stationary_other_leg(self):
        from foot_pair import bracket, overlaps

        def take(step=False, lift=False):
            rows = {}
            for f in range(1, 35):
                collapse = 12 <= f <= 19
                x = 0.529 if collapse else (0.61 if step and f >= 20 else 0.455)
                rows[f] = {
                    "uv": dict(
                        neck=np.array([0.5, 0.36]),
                        hip=np.array([0.5, 0.56]),
                        right_ankle=np.array([x, 0.72 if lift and collapse else 0.86]),
                        left_ankle=np.array([0.55, 0.86]),
                    )
                }
            return rows

        plan = dict(aspect=1.0, fps=30)
        raw = take()
        d = dict(plan)
        new = bracket(raw, d)
        self.assertTrue(overlaps(d, 0, 13, 18))
        self.assertFalse(overlaps(d, 1, 13, 18))
        self.assertFalse(overlaps(d, 0, 2, 8))
        self.assertEqual(raw[13]["uv"]["right_ankle"][0], 0.529)
        self.assertAlmostEqual(new[13]["uv"]["right_ankle"][0], 0.455)
        self.assertIs(raw[13]["uv"]["left_ankle"], new[13]["uv"]["left_ankle"])
        for args, extra in [
            ({"step": True}, {}),
            ({"lift": True}, {}),
            ({}, dict(pins=[14])),
            ({}, dict(holds=[[18, 21]])),
            ({}, dict(flights=[{"from": 11, "to": 24}])),
        ]:
            rows = take(**args)
            self.assertIs(bracket(rows, dict(plan, **extra))[15], rows[15])
        for name in ["rechecked", "corrected"]:
            rows = take()
            rows[14][name] = {"right_ankle": True}
            self.assertIs(bracket(rows, dict(plan))[14], rows[14])
        rows = take()
        del rows[17]
        self.assertIs(bracket(rows, dict(plan)), rows)

    def test_foot_depth_discontinuity_requires_new_opposing_jumps(self):
        from foot_pair import snaps, brace_support

        a = np.zeros((20, 2, 3))
        b = a.copy()
        b[11:, :, 1] = [0.85, -0.75]
        r = np.tile(np.eye(3), (20, 1, 1))
        parts = [(b[:, j] + [0.0, 0.0, 1.0], r) for j in range(2)]
        mid = np.zeros((20, 3))
        self.assertEqual(snaps(parts, a, mid, 50).tolist(), [10])
        self.assertFalse(len(snaps(parts, b, mid, 50)))
        self.assertFalse(len(snaps([parts[0], parts[0]], a, mid, 50)))
        motion = np.column_stack([np.arange(20) * 0.15, np.zeros(20)])
        self.assertFalse(brace_support(motion, np.full(20, 0.59), 1.0, True))
        self.assertFalse(brace_support(motion, np.full(20, 0.22), 0.25, True))
        self.assertTrue(brace_support(motion, np.full(20, 0.22), 1.0, True))

    def test_occluded_single_return_respects_corrected_drawings(self):
        from arc_return import preserve, soften

        n = 13
        r = np.tile(np.eye(3), (n, 1, 1))
        pts = np.tile([1.0, 0.0, 2.0], (n, 1))
        pts[6, 1] = 1.24
        joints = dict(
            right_wrist=[0.57, 0.52], right_elbow=[0.62, 0.45], neck=[0.5, 0.4], hip=[0.5, 0.6]
        )
        for pins, holds, rechecked, full, expect in [
            ([], [], False, False, True),
            ([7], [], False, False, False),
            ([], [[6, 9]], False, False, False),
            ([], [], True, False, False),
            ([], [], False, True, False),
        ]:
            rows = {f: {"uv": joints} for f in range(1, n + 1) if full or abs(f - 7) not in (1, 2)}
            if rechecked:
                rows[7]["rechecked"] = {"right_wrist": [0.57, 0.52]}
            plan = dict(pins=pins, holds=holds, aspect=1.0, fps=30.0)
            body = [(pts.copy(), r.copy()) for _ in range(4)]
            soften(np.zeros_like(pts), body, rows, plan, preserve(n, rows, plan))
            after = body[2][0]
            self.assertEqual(after[6, 1] < 0.8, expect)
            np.testing.assert_array_equal(
                after[[0, 1, 2, 3, 9, 10, 11, 12]], pts[[0, 1, 2, 3, 9, 10, 11, 12]]
            )
            np.testing.assert_array_equal(body[3][0], pts)

    def test_deliberate_hand_near_face_is_not_a_mask_error(self):
        from arm_guard import loss

        x = np.array([[0.0, -0.6, 2.7]])
        r = np.eye(3)[None]
        eye = np.array([[0.0, 1.0, 0.0]])
        crown = np.array([[0.0, 0.0, 3.0]])
        _, clear = loss(x, r, x, crown, eye, np.zeros(1))
        _, risk = loss(x, r, x, crown, eye, np.ones(1))
        self.assertEqual(clear[0], 0.0)
        self.assertGreater(risk[0], 0.1)

    def test_receding_figure_and_stationary_bow_use_different_depth(self):
        from upright import estimate

        n = 120
        ticks = np.arange(n)
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))

        def read(foot, head):
            hip = np.zeros((n, 2))
            hip[:, 1] = foot - 0.6 * (foot - head)
            return estimate(ticks, 30, hip, foot, head, 9.0, 2.15, mid)[2]

        still = np.full(n, 0.87)
        dip = 0.31 + 0.22 * np.sin(np.pi * ticks / n) ** 2
        np.testing.assert_array_equal(read(still, dip), np.zeros(n))
        distance = read(np.linspace(0.94, 0.69, n), np.linspace(0.14, 0.42, n))
        self.assertGreater(distance[-1] - distance[0], 1.5)
        self.assertTrue(np.all(np.diff(distance) >= -1.0e-8))

    def test_rolling_hips_follow_the_thigh_between_keys_with_fixed_soles(self):
        from capture_path import meet_support

        for legs, hand, sit in [
            ([4], False, False),
            ([4, 5], False, False),
            ([4], True, False),
            ([4, 5], False, True),
        ]:
            c = np.zeros((3, 6, 3))
            c[:, :, 2] = 2.0
            c[:, 4:, 2] = 1.0
            before = c.copy()
            fixed = np.zeros((3, 6), bool)
            fixed[:, legs] = True
            fixed[:, 2] = hand

            def gap(x, y):
                return np.array([0.012, 0.071, 0.012]), np.tile([0.0, 0.0, -1.0], (3, 1))

            meet_support(c, np.zeros((3, 6)), fixed, np.full(3, sit), [(4, gap), (5, gap)])
            np.testing.assert_array_equal(c[:, legs], before[:, legs])
            if hand or sit:
                np.testing.assert_array_equal(c, before)
            else:
                self.assertLess(c[1, 0, 2], 1.96)
                np.testing.assert_allclose(
                    (before - c)[:, 0, 2], 0.053 * np.array([0.75, 1.0, 0.75])
                )

    def test_turning_subject_can_have_one_camera_without_a_false_side_change(self):
        from wholebody import initial_view

        def seen(name):
            s = 1 if name == "right" else -1
            pose = {
                "hip": np.array([0.5, 0.6]),
                "neck": np.array([0.5, 0.4]),
                "head": np.array([0.5 + s * 0.02, 0.31]),
                "nose": np.array([0.5 + s * 0.06, 0.32]),
                "right_shoulder": np.array([0.49, 0.4]),
                "left_shoulder": np.array([0.51, 0.4]),
            }
            return pose, 1.0

        rows = {i: seen("right" if i <= 18 else "left") for i in range(1, 61)}
        self.assertEqual(initial_view(list(rows), rows, 50), "right")
        self.assertEqual(initial_view(list(rows)[:4], rows, 50), "auto")
        self.assertEqual(initial_view([1, 22, 24, 27, 28, 29, 31, 44], rows, 50), "auto")
        for i in (4, 6, 7, 8):
            rows[i] = seen("left")
        self.assertEqual(initial_view(list(rows), rows, 50), "auto")

    def test_real_pixels_required_for_a_short_gap(self):
        from body_window import fill_intervals

        uv = {"hip": np.array([0.5, 0.6]), "neck": np.array([0.5, 0.4])}
        clips = list(range(1, 40))
        trial = {i: (uv, 2.0) for i in clips if i not in (1, 11, 12, 13, 39)}

        def predict(net, paths, ticks, crops, weak):
            self.assertEqual(ticks, [11, 12, 13])
            yield 11, uv, 2.0
            yield 12, {"hip": np.array([0.7, 0.6]), "neck": np.array([0.7, 0.4])}, 2.0
            yield 13, {}, 2.0

        boxes = {}
        weak = {}
        fill_intervals(
            None, {}, clips, [0, 0, 1, 1], trial, boxes, weak, predict, 0.2, np.array([2.0, 1.0])
        )
        self.assertEqual(sorted(boxes), [11])
        self.assertEqual(sorted(weak), [11])
        self.assertEqual(sorted(set(clips) - trial.keys()), [1, 12, 13, 39])

    def test_front_shoulder_turn_preserves_the_foot_blocks_and_arm_lengths(self):
        from turn_pose import yaw

        n = 121
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        basis = np.tile(np.eye(3), (n, 1, 1))
        plan = {"fps": 30, "aspect": 1.0}

        def run(side, rotate, missing=False):
            chest = basis.copy()
            blocks = [
                (mid + [x, 0, z], basis.copy())
                for x, z in ((0.5, -2), (-0.5, -2), (1.5, 0), (-1.5, 0))
            ]
            obs = {}
            for i in range(n):
                f = np.clip((i - 25) / 38, 0, 1)
                span = 0.15 * np.cos(1.51 * f) if rotate else 0.15
                uv = {
                    "hip": [0.5, 0.6],
                    "neck": [0.5, 0.4],
                    "nose": [0.5 + side * 0.055 * f, 0.32],
                    "left_shoulder": [0.5 + 0.5 * span, 0.4],
                    "right_shoulder": [0.5 - 0.5 * span, 0.4],
                }
                if missing:
                    uv.pop("nose")
                obs[i + 1] = {
                    "angle": [0.0, 0.0],
                    "projection": np.array([0.0, 13.0, 2.0, 0.0, 0.0, 2.0, 35.0]),
                    "uv": uv,
                }
            yaw(mid, chest, mid.copy(), basis.copy(), blocks, obs, plan)
            for j, (p, r) in enumerate(blocks):
                np.testing.assert_allclose(r @ r.transpose(0, 2, 1), basis, atol=1.0e-6)
                np.testing.assert_allclose(np.linalg.norm(2 * r[:, :, 2], axis=1), 2.0, atol=1.0e-6)
                if j < 2:
                    np.testing.assert_array_equal(r, basis)
                    np.testing.assert_array_equal(p, mid + [0.5 * (-1) ** j, 0.0, -2.0])
            return chest

        np.testing.assert_array_equal(run(1, False), basis)
        np.testing.assert_array_equal(run(1, True, True), basis)
        for side in (-1, 1):
            result = run(side, True)
            self.assertGreater(result[-1, 1, 0] * side, 0.90)
            self.assertGreater(result[0, 0, 0], 0.98)
            self.assertLess(np.linalg.norm(np.diff(result[:, :, 0], axis=0), axis=1).max(), 0.14)

    def test_front_bend_requires_a_wide_shoulder_line_and_visible_ankles(self):
        from chest_turn import bend

        n = 85
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        basis = np.tile(np.eye(3), (n, 1, 1))

        def run(shorten, wide, heels):
            chest = basis.copy()
            obs = {}
            for i in range(n):
                length = 0.21 - 0.08 * (np.sin(i * np.pi / (n - 1)) ** 2 if shorten else 0.0)
                width = 0.145 if wide else 0.04
                uv = {
                    "hip": [0.5, 0.62],
                    "neck": [0.5, 0.62 - length],
                    "head": [0.5, 0.62 - length - 0.10],
                    "left_shoulder": [0.5 + width / 2, 0.45],
                    "right_shoulder": [0.5 - width / 2, 0.45],
                }
                if heels:
                    uv.update(left_ankle=[0.56, 0.86], right_ankle=[0.44, 0.86])
                obs[i + 1] = {
                    "angle": [0.0, 0.0],
                    "projection": np.array([0.0, 13.0, 2.0, 0.0, 0.0, 2.0, 35.0]),
                    "uv": uv,
                }
            trunk = mid.copy()
            crown = mid.copy()
            head = basis.copy()
            bend(trunk, chest, crown, head, [], obs, dict(fps=30, aspect=1.0))
            if not np.array_equal(chest, basis):
                np.testing.assert_allclose(
                    crown, trunk + chest[:, :, 2] + 0.5 * head[:, :, 2], atol=1e-8
                )
            return chest

        for flags in [(False, True, True), (True, False, True), (True, True, False)]:
            np.testing.assert_array_equal(run(*flags), basis)
        self.assertGreater(run(True, True, True)[n // 2, 1, 2], 0.6)

    def test_air_is_bracketed_and_requires_both_ankles_and_a_rising_trunk(self):
        from step_floor import airborne

        for fps in (12, 24, 30, 50, 60, 120):
            time = np.arange(2 * fps + 1) / fps
            lift = np.clip(1 - ((time - 1.0) / 0.24) ** 2, 0.0, 1.0)
            pts = np.zeros((len(time), 4, 2))
            rest = np.array([2.5, 1.5, 4.3, 4.3])
            pts[:, :, 1] = rest - lift[:, None] * [0.6, 0.6, 0.9, 0.9]
            tracked = np.ones(pts.shape[:2], bool)
            (jump,) = airborne(pts, tracked, fps)
            self.assertLess(abs(0.5 * (jump[0] + jump[1]) / fps - 1.0), 0.02)
            self.assertLess(abs((jump[1] - jump[0]) / fps - 0.48), 0.08)
            self.assertFalse(airborne(pts[fps:], tracked[fps:], fps))
            tracked[fps, 3] = False
            self.assertFalse(airborne(pts, tracked, fps))
            tracked[fps, 3] = True
            for j in (2, 3, slice(0, 2)):
                gesture = pts.copy()
                gesture[:, j, 1] = rest[j]
                self.assertFalse(airborne(gesture, tracked, fps))

    def test_wide_recovery_requires_one_connected_subject(self):
        from body_window import anchors

        order = list(range(1, 41))
        rows = {
            f: (
                {
                    "hip": np.array([0.12 + 0.017 * f, 0.49]),
                    "neck": np.array([0.12 + 0.017 * f, 0.29]),
                },
                2.4,
            )
            for f in order
            if f % 4
        }
        self.assertIsNotNone(anchors(rows, order, (0, 0, 1, 1)))
        self.assertIsNone(anchors({k: (p, 1.0) for k, (p, _) in rows.items()}, order, (0, 0, 1, 1)))
        for f, (p, _) in rows.items():
            if f >= 23:
                for v in p.values():
                    v[0] -= 0.36
        self.assertIsNone(anchors(rows, order, (0, 0, 1, 1)))

    def test_consecutive_occlusions_have_a_continuous_rotation(self):
        from path_bridge import between
        from retarget import spin

        for angle in (0.0, 9.0, 165.0, 179.999999, 180.0, -60.0):
            a = spin(0, -19.0)
            b = a @ spin(1, angle)
            half = between(a, b, 0.5)
            np.testing.assert_allclose(half.T @ half, np.eye(3), atol=1.0e-6)
            np.testing.assert_allclose((a.T @ half) @ (a.T @ half), a.T @ b, atol=1.0e-6)
            np.testing.assert_allclose(between(a, b, 1.0), b)

    def test_hidden_hand_bridge_preserves_drawings_and_support(self):
        from path_bridge import align

        n = 18
        observations = {
            i + 1: dict(
                uv={"left_ankle": np.array([0.4, 0.8]), "right_wrist": np.array([0.65, 0.37])}
            )
            for i in range(n)
        }
        mid = np.tile([0.0, 0.0, 3.0], (n, 1))
        blocks = [(mid.copy(), np.tile(np.eye(3), (n, 1, 1))) for _ in range(4)]
        for f in (6, 7, 8):
            del observations[f]["uv"]["right_wrist"]
        blocks[2][0][5:8, 1] = 2.0
        blocks[2][0][12:15, 1] = 1.12
        blocks[1][0][13, 0] = 0.52
        fixed = np.zeros((n, 4))
        fixed[:, 1] = 1.0
        align(blocks, mid, observations, dict(fps=30, aspect=1.7, holds=[[13, 15]]), fixed)
        self.assertLess(float(np.max(abs(blocks[2][0][5:8, 1]))), 0.01)
        np.testing.assert_allclose(blocks[2][0][12:15, 1], 1.12)
        self.assertAlmostEqual(blocks[1][0][13, 0], 0.52)

    def test_locked_track_respects_cuts_plants_and_moving_camera(self):
        from tripod_track import follow_track

        for field in ("plants", "flights", "pan_holds"):
            self.assertEqual(
                follow_track({}, {}, [1], {field: [{}], "clip": True}, set(), False), []
            )
        self.assertEqual(follow_track({}, {}, [1, 21], {"clip": True}, set(), False), [])
        rows = {
            f: dict(
                method="2d",
                angle=(0, 0),
                projection=np.array([f * 0.1, 10.0, 2.0, 0.0, 0.0, 2.0, 35.0, 0.0]),
            )
            for f in range(1, 20)
        }
        self.assertEqual(
            follow_track(rows, {}, [1], dict(fps=30, frames=19, clip=True), set(), False), []
        )

    def test_recorded_clock_and_identity(self):
        src = decode(recording())
        clip = src.sample(48, first=2, last=15)
        self.assertEqual((clip.first, clip.last, len(clip.xyz)), (2, 15, 27))
        self.assertEqual(clip.names["right_wrist"], "Rig:RightHand")
        self.assertGreater(clip.xyz[0, 3, 0], clip.xyz[0, 6, 0])
        np.testing.assert_allclose(clip.xyz[[0, -1]], src.sample().xyz[[1, -3]])
        np.testing.assert_allclose(clip.xyz[:, 15:17], clip.xyz[:, [11, 14]])
        self.assertTrue(np.isnan(clip.rotations[:, [0, 1, 15, 16]]).all())
        np.testing.assert_allclose(np.linalg.det(clip.rotations[:, 2:15]), 1, atol=1e-7)
        self.assertAlmostEqual(clip.xyz[14, 5, 1], 4 * np.sin(np.deg2rad(48)))
        np.testing.assert_allclose(
            clip.xyz[:, 8], np.tile([-4, 0, 11], (len(clip.xyz), 1)), atol=1e-7
        )

    def test_order_and_shortest_turn(self):
        src = decode(recording())
        src.values[0, 3:6] = [90, 90, 0]
        world = src.world(src.identify(), [0])
        np.testing.assert_allclose(world["head"][0], [[0, 10, 13]], atol=1e-7)
        src.values[:, 3:6] = 0
        src.values[:2, 6] = [178, -178]
        self.assertAlmostEqual(src.sample(fps=48, first=1, last=2).head[1, 0, 0], -1)
        src.values[:2, 6] = [0, 180]
        with self.assertRaisesRegex(ValueError, "half turn"):
            src.sample(fps=48, first=1, last=2)

    def test_setup_pose_and_deliberate_hold(self):
        src = decode(recording(True))
        self.assertEqual(src.sample().first, 2)
        self.assertEqual(src.sample(first=1).first, 1)
        src.values[1] = src.values[0]
        self.assertEqual(src.sample().first, 1)

    def test_mapping_and_corruption(self):
        raw = recording()
        renamed = decode(raw.replace(b"Rig:RightHand", b"Actor:Extra"))
        self.assertEqual(
            renamed.sample(mapping={"right_wrist": "Actor:Extra"}).names["right_wrist"],
            "Actor:Extra",
        )
        with self.assertRaisesRegex(ValueError, "right_wrist"):
            renamed.sample()
        src = decode(raw)
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            src.sample(mapping={"right_wrist": "Rig:LeftHand", "left_wrist": "Rig:RightHand"})
        for data in (
            raw[:-8],
            raw.replace(b"Yposition", b"Xposition"),
            raw.replace(b" 10 ", b" nan "),
            raw.replace(b"Frames: 17", b"Frames: 18"),
            raw.replace(b"LeftLeg", b"RightLeg"),
            raw + b"0\n",
        ):
            with self.assertRaises(ValueError):
                decode(data)

    def test_loaded_tips_and_free_take(self):
        clip = decode(recording()).sample()
        stage = measure(clip)
        poses = fit(stage, classic=candidate.CLASSIC)
        self.assertEqual(len(stage.support), 2)
        for contact in stage.support:
            self.assertEqual((contact["from"], contact["to"]), (1, 17))
            for p in poses.values():
                c, rot = p["parts"][contact["part"]]
                np.testing.assert_allclose((c - rot[:, 2])[:2], contact["at"], atol=1e-6)
                self.assertAlmostEqual(clearance(c[None], rot[None], HALF)[0], 0.0, places=5)
        view = choose(poses, stage.points, stage.weight)
        self.assertTrue(np.isfinite(view["yaw"]))
        free = measure(clip, grounded=False)
        self.assertEqual(free.support, [])
        self.assertFalse(free.weight.any())
        with self.assertRaisesRegex(ValueError, "free take"):
            measure(clip, floor=0, grounded=False)

    def test_allow_for_high_ankle_markers_only_during_stance(self):
        p = np.zeros((36, 17, 3))
        p[:, [0, 1], 2] = [2.2, 3.4]
        p[:, [11, 14], 2] = 0.3
        low = p[:, [11, 14], 2]
        self.assertAlmostEqual(standing_offset(p, low, 0, 24), 0.3)
        p[:, [11, 14], 0] = np.arange(36)[:, None] * 0.14
        self.assertEqual(standing_offset(p, low, 0, 24), 0)
        p[:, [11, 14], 0] = 0
        p[:, 1, 2] = 2.3
        self.assertEqual(standing_offset(p, low, 0, 24), 0)
        clip = decode(recording()).sample()
        self.assertFalse(measure(clip, grounded=False).stand_drop.any())
        self.assertFalse(measure(clip, floor=0).stand_drop.any())

    def test_preserve_contact_timing_and_a_free_apex(self):
        from capture_support import supports

        path = np.zeros((27, 3))
        path[6:21, 2] = 1.2 * np.sin(np.linspace(0.26, np.pi - 0.26, 15))
        path[6:21, 0] = np.linspace(0, 1, 15)
        path[21:, 0] = 1
        _, weight, events = supports(path, path[:, 2], 24, "right_leg")
        self.assertEqual(len(events), 2)
        self.assertLess(events[0]["to"], 10)
        self.assertGreater(events[1]["from"], 18)
        self.assertEqual(weight[13], 0.0)
        airborne = np.full(27, 0.36)
        for limb in ("left_arm", "left_leg"):
            self.assertFalse(supports(path, airborne, 24, limb)[2])

    def test_seated_floor_has_priority(self):
        from capture_rig import CHEST, HEAD

        stage = measure(decode(recording()).sample())
        stage.seated[:] = 1
        # Collapse a seated marker below the rigid torso's required height.
        stage.points[:, :, 2] -= 2.32
        stage.support.clear()
        stage.weight[:] = 0
        poses = fit(stage, classic=candidate.CLASSIC)
        for row in poses.values():
            low = []
            for name, size in (("torso", CHEST), ("head", HEAD)):
                centre, rot = row["parts"][name]
                low.append(float(centre[2] - abs(rot[2]) @ size))
            self.assertAlmostEqual(min(low), 0.0, places=6)

    def test_local_head_flip_does_not_remove_the_look(self):
        from capture_gaze import neck_basis, angle
        from types import SimpleNamespace

        n = 66
        theta = np.deg2rad(32 * np.sin(np.arange(n) / 15.0))
        head = np.stack(
            [
                np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])
                for t in theta
            ]
        )
        raw = head.copy()
        raw[18:27] = raw[18:27] @ np.diag([-1.0, -1.0, 1.0])
        stage = SimpleNamespace(head=raw, adjustments=[], fps=24)
        result = neck_basis(stage, np.repeat(np.eye(3)[None], n, 0))
        np.testing.assert_allclose(result[:18], head[:18], atol=1.0e-7)
        np.testing.assert_allclose(result[27:], head[27:], atol=1.0e-7)
        self.assertLess(angle(result[1:] @ result[:-1].swapaxes(1, 2)).max(), 16.0)
        self.assertEqual(len(stage.adjustments), 1)
        self.assertAlmostEqual(np.max(angle(result[30:])), np.max(angle(head[30:])))

    def test_a_jump_keeps_its_horizon_and_long_travel_stays_in_frame(self):
        from import_bvh import lens

        stage = measure(decode(recording()).sample(), grounded=False)
        poses = fit(stage, classic=candidate.CLASSIC, grounded=False)
        path = stage.points
        rise = np.sin(np.linspace(0, np.pi, len(path)))
        path[:, :, 2] += rise[:, None]
        for i, pose in enumerate(poses.values()):
            for c, _ in pose["parts"].values():
                c[2] += rise[i]
        lens1, short, z = lens(poses, path, 36, 24)
        self.assertLess(np.max(np.ptp(list(lens1.values()), axis=0)), 1.0e-7)
        self.assertGreater(short[8, 0, 1] - short[0, 0, 1], 0.08)
        self.assertLess(z.max(), 0.0)
        travel = np.linspace(0.0, 19.0, len(path))
        path[:, :, 0] += travel[:, None]
        for i, pose in enumerate(poses.values()):
            for c, _ in pose["parts"].values():
                c[0] += travel[i]
        view, screen, _ = lens(poses, path, 23, 24)
        self.assertGreater(np.ptp(np.array(list(view.values()))[:, 0]), 5.0)
        self.assertEqual(np.ptp(np.array(list(view.values()))[:, 2]), 0.0)
        self.assertLessEqual(np.abs(screen / [16 / 9, 1]).max(), 0.400001)
        tripod, _, _ = lens(poses, path, 23, 24, tripod=True)
        self.assertEqual(np.ptp(np.array(list(tripod.values())), axis=0).max(), 0.0)

    def test_resolve_shoulder_error_without_erasing_spin(self):
        stage = measure(decode(recording()).sample())
        stage.shoulders[8] *= -1
        clean = shoulder_line(stage)
        self.assertGreater(clean[8, 0], 0.99)
        theta = np.linspace(0, 2 * np.pi, len(clean))
        stage.pelvis = stage.shoulders = np.c_[np.cos(theta), np.sin(theta), theta * 0]
        np.testing.assert_allclose(shoulder_line(stage), stage.shoulders)

    def test_one_loaded_leg_can_guide_a_passing_chest(self):
        # The middle of a fast leg roll can intersect even when its end
        # drawings are clear. Do not detach or raise the loaded foot.
        spec = {
            "floor": True,
            "contacts": [{"part": "right_leg", "from": 1, "to": 2, "at": [0.55, 0]}],
            "seated": [],
        }
        path = ContactPath(spec, 2)
        q = np.tile(np.eye(4), (3, 6, 1, 1))
        q[:, :, :3, 3] = [
            [0, 0, 2.33],
            [0, 0, 3.83],
            [1.49, 0, 2.33],
            [-1.49, 0, 2.33],
            [0.55, 0, 1],
            [-0.55, 0, 1.2],
        ]
        raw = q.copy()
        d = path.shifts(q, np.zeros(3, dtype=int))
        np.testing.assert_array_equal(q, raw)
        np.testing.assert_allclose(d[:, 4], 0, atol=1e-8)
        np.testing.assert_allclose(d[:, 1], d[:, 0], atol=1e-7)
        self.assertGreater(d[1, 0, 2], 0.05)
        self.assertLess(d[1, 0, 2], 0.16)
        self.assertAlmostEqual(d[0, 0, 2], d[2, 0, 2])
        q[:, :4, 2, 3] += 0.48
        np.testing.assert_allclose(path.shifts(q, np.zeros(3, dtype=int))[:, 0], 0, atol=1e-8)

    def test_reject_contradictory_contacts(self):
        q = {"part": "left_arm", "from": 2, "to": 6, "at": [3.5, -0.7]}
        spec = {"floor": True, "contacts": [q], "seated": []}
        self.assertEqual(ContactPath(spec, 8).fixed.sum(), 4)
        for wrong in [
            spec | {"floor": False},
            spec | {"contacts": [q, q]},
            spec | {"seated": [{"from": 1, "to": 9}]},
        ]:
            with self.assertRaises(ValueError):
                ContactPath(wrong, 8)

    @unittest.skipIf(candidate.CLASSIC, "Portable take without an external cast")
    def test_import_evidence_preservation(self):
        from block_options import register
        from import_bvh import convert
        from retake import sha
        from take import Take

        parser = argparse.ArgumentParser()
        commands = parser.add_subparsers()
        register(commands, commands.add_parser("start"), portable=True)
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            path = base / "exercise.bvh"
            path.write_bytes(recording())
            folder = base / "take"
            opts = parser.parse_args(
                [
                    "mocap",
                    str(folder),
                    "--bvh",
                    str(path),
                    "--story-text",
                    "Hold both feet, turn the head as the right arm moves, then return.",
                    "--agree",
                    "Approved for the synthetic test.",
                    "--tripod",
                ]
            )
            self.assertEqual(convert(opts), 0)
            data = json.loads((folder / "motion.json").read_text())
            Take(data)
            info = json.loads((folder / "observations/points.json").read_text())["capture"]
            evidence = folder / "observations/skeleton.npz"
            self.assertEqual(info["evidence_sha256"], sha(evidence))
            self.assertEqual(info["file_sha256"], sha(path))
            self.assertEqual(info["joints"], NAMES)
            with np.load(evidence, allow_pickle=False) as table:
                self.assertEqual(table["xyz"].shape, (17, 17, 3))
                self.assertEqual(table["stand_drop"].shape, (17,))
                report = json.loads((folder / "observations/report.json").read_text())
                self.assertAlmostEqual(
                    report["standing_offset"]["max_studs"], table["stand_drop"].max()
                )
                np.testing.assert_allclose(table["source_seconds"], np.arange(17) / 24)
            self.assertEqual(len(list((folder / "ref").glob("*.jpg"))), 17)
            with self.assertRaises((ValueError, FileExistsError, RuntimeError)):
                convert(opts)
            self.assertEqual(info["evidence_sha256"], sha(evidence))


if __name__ == "__main__":
    unittest.main()
