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
