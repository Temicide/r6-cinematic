"""Small source-only controls. No detector installation or external media required."""

# ruff: noqa: E402
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import candidate

if candidate.CLASSIC:
    from test_reference import guide
else:
    from reference_checks import guide
from source_follow import follow, shape
from source_index import camera, change, layout, round_detail
from shot_review import inspect_source, seeded
from scene_sources import moving_boxes


def crossing(root, twins=False):
    """Two moving patterns, hidden at the middle. Never label the background as a third actor."""
    paths = {}
    labels = {"East": {}, "West": {}}
    for f in range(1, 32):
        canvas = np.zeros((180, 320, 3), np.uint8) + 25
        for k, x, s, colour in (
            ("East", 32 + 8 * f, 1, (42, 75, 235)),
            ("West", 288 - 8 * f, -1, (162, 207, 45)),
        ):
            if twins:
                s, colour = 1, (42, 75, 235)
            cv2.rectangle(canvas, (x - 21, 44), (x + 21, 128), colour, -1)
            cv2.circle(canvas, (x + s * 9, 57), 7, (236, 202, 237), -1)
            cv2.line(canvas, (x + s * 11, 76), (x - s * 9, 109), (11, 18, 30), 3)
            cv2.rectangle(canvas, (x - 7, 112), (x + 10, 121), (88, 67, 179), -1)
            labels[k][f] = [(x - 22) / 320, 43 / 180, (x + 22) / 320, 129 / 180]
        paths[f] = root / f"{f:04}.png"
        assert cv2.imwrite(str(paths[f]), canvas)
    return paths, labels


def seeds(labels):
    return dict(
        actors={k: {} for k in labels},
        marks=[dict(frame=f, who=k, box=b[f]) for k, b in labels.items() for f in [1, 31]],
    )


class ShotTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_follow_both_sides_of_crossing(self):
        paths, labels = crossing(self.root)
        data = seeds(labels)
        _, rows, _ = seeded(paths, 30, [1], data)
        for name in labels:
            kept, lost = moving_boxes(
                dict(who=name), data, data["marks"], paths, dict(clip=True, fps=30), 1, 31
            )
            self.assertEqual(set(kept) | set(lost), set(paths))
            self.assertFalse(set(kept) & set(lost))
            if name == "East":
                self.assertIn(16, lost)
            for f in [*range(1, 14), *range(19, 32)]:
                self.assertIn(f, kept)
                self.assertIn(name, rows[f])
            for f, track in kept.items():
                p = shape(track["box"])[0]
                q = shape(labels[name][f])[0]
                self.assertLess(np.linalg.norm((p - q) * [320, 180]), 5, (f, track))
                self.assertEqual(rows[f][name]["box"], track["box"])
        data["marks"][2]["box"] = labels["East"][1]
        with self.assertRaisesRegex(ValueError, "same measured crop"):
            moving_boxes(
                dict(who="East"), data, data["marks"], paths, dict(clip=True, fps=30), 1, 31
            )

    def test_identical_appearance_crowded_frames_do_not_become_marks(self):
        paths, labels = crossing(self.root, twins=True)
        data = seeds(labels)
        for name in labels:
            kept, lost = moving_boxes(
                dict(who=name), data, data["marks"], paths, dict(clip=True, fps=30), 1, 31
            )
            self.assertIn(16, lost)
            self.assertGreaterEqual(len(kept), 24)
            for f, track in kept.items():
                p = shape(track["box"])[0]
                q = shape(labels[name][f])[0]
                self.assertLess(np.linalg.norm((p - q) * [320, 180]), 5, (f, track))

    def test_short_trace_can_use_nearby_anchors_inside_the_same_shot(self):
        paths, labels = crossing(self.root, twins=True)
        data = seeds(labels)
        data["shots"] = [dict(frame=1, end=31)]
        plan = dict(clip=True, fps=30)
        kept, lost = moving_boxes(dict(who="East"), data, data["marks"], paths, plan, 12, 20)
        self.assertEqual(set(kept) | set(lost), set(range(12, 21)))
        self.assertIn(12, kept)
        self.assertIn(16, lost)
        self.assertIn(20, kept)
        data["shots"] = [dict(frame=1, end=5), dict(frame=6, end=26), dict(frame=27, end=31)]
        with self.assertRaisesRegex(ValueError, "inside this shot"):
            moving_boxes(dict(who="East"), data, data["marks"], paths, plan, 12, 20)
        with self.assertRaisesRegex(ValueError, "cross a cut"):
            moving_boxes(dict(who="East"), data, data["marks"], paths, plan, 2, 20)

    def test_one_way_overlap_requires_reacquisition(self):
        paths, labels = crossing(self.root, twins=True)
        data = seeds(labels)
        data["marks"] = [m for m in data["marks"] if m["frame"] == 1]
        for name in labels:
            kept, lost = moving_boxes(
                dict(who=name), data, data["marks"], paths, dict(clip=True, fps=30), 1, 31
            )
            self.assertIn(12, kept)
            self.assertNotIn(23, kept)
            self.assertIn(23, lost)

    def test_crop_motion_is_local_and_distinguishes_camera_from_subject(self):
        from source_index import trajectories, background_runs

        rows = {}
        for f in range(1, 10):
            at = 0.1 + 0.025 * f
            bg = None if f in [1, 5, 6] else dict(pixels=[320, 160], affine=[[1, 0, 8], [0, 1, 0]])
            crop = dict(box=[at, 0.1, at + 0.2, 0.6], kind="actor")
            if f == 8:
                crop["crowded"] = ["B"]
            rows[f] = dict(frame=f, pixels=[320, 160], background=bg, tracks={"A": crop})
        trajectories(rows, [1, 6], 20)

        def track(f):
            return rows[f]["tracks"]["A"]

        np.testing.assert_allclose(track(3)["velocity"], [1.0, 0.0])
        np.testing.assert_allclose(track(3)["residual_velocity"], [0.0, 0.0])
        np.testing.assert_allclose(track(3)["residual_acceleration"], [0.0, 0.0])
        self.assertNotIn("residual_velocity", track(5))
        for f in (1, 6, 8, 9):
            self.assertNotIn("velocity", track(f))
        self.assertNotIn("acceleration", track(7))
        runs = background_runs(list(rows.values()))
        self.assertEqual([(b["first"], b["last"]) for b in runs], [(1, 4), (6, 9)])
        np.testing.assert_allclose(runs[0]["shift"], [0.075, 0.0])

    def test_no_tracking_across_hidden_interval_or_cut(self):
        paths, labels = crossing(self.root)
        anchors = {1: labels["East"][1]}
        keep, lost = follow(paths, anchors, 30, [7])
        self.assertEqual(set(keep), set(range(1, 7)))
        self.assertEqual(lost[7], "occluded")
        self.assertTrue(all(f in lost for f in range(7, 32)))
        data = seeds(labels)
        data["marks"] = data["marks"][:1]
        shots, rows, _ = seeded(paths, 30, [1, 6], data)
        self.assertEqual(len(shots), 2)
        self.assertEqual(set(rows), set(range(1, 6)))
        data["shots"] = [dict(frame=1)]
        with self.assertRaisesRegex(ValueError, "cut_note"):
            seeded(paths, 30, [1, 6], data)
        data["cut_note"] = None
        with self.assertRaisesRegex(ValueError, "cut_note"):
            seeded(paths, 30, [1, 6], data)
        with self.assertRaises(ValueError):
            follow(paths, anchors, 30, [1])
        with self.assertRaises(ValueError):
            follow(paths, {2: [0.5, 0.2, 0.5, 0.5]}, 30)
        del paths[13]
        with self.assertRaises(ValueError):
            follow(paths, anchors, 30)

    def test_no_track_from_featureless_image(self):
        grey = np.full((180, 320, 3), 128, np.uint8)
        file = self.root / "grey.png"
        cv2.imwrite(str(file), grey)
        keep, lost = follow({f: file for f in range(1, 8)}, {1: [0.2, 0.2, 0.5, 0.8]}, 24)
        self.assertEqual(list(keep), [1])
        self.assertEqual(len(lost), 6)

    def test_camera_fit_requires_spread(self):
        rng = np.random.default_rng(825)
        raw = np.zeros((240, 420), np.uint8)
        for p in rng.integers([10, 10], [410, 230], (170, 2)):
            cv2.circle(raw, tuple(p), 3, int(rng.integers(60, 255)), -1)
        mat = cv2.getRotationMatrix2D((210, 120), -1.0, 1.02)
        mat[:, 2] += [6, -4]
        now = cv2.warpAffine(raw, mat, (420, 240))
        bg = camera(raw, now)
        self.assertIsNotNone(bg)
        np.testing.assert_allclose(bg["shift"], [6 / 420, -4 / 240], atol=0.001)
        self.assertAlmostEqual(bg["roll"], 1.0, delta=0.10)
        self.assertAlmostEqual(bg["scale"], 1.02, delta=0.002)
        self.assertLess(change(raw, now, bg)["residual"], 0.25 * change(raw, now, None)["residual"])
        self.assertIsNone(camera(raw, now, [[0, 0, 1, 0.8]]))
        self.assertIsNone(camera(raw, raw * 0))
        self.assertTrue(change(raw, raw, None)["repeat"])
        self.assertFalse(change(raw, 255 - raw, None)["repeat"])

    def test_insert_and_object_are_proposals(self):
        frame = np.zeros((180, 320, 3), np.uint8)
        cv2.circle(frame, (172, 92), 40, (201, 212, 205), -1)
        self.assertEqual(round_detail(frame)["kind"], "round detail")
        cv2.rectangle(frame, (83, 33), (267, 154), (200, 183, 195), 2)
        self.assertEqual(layout(frame)[0]["kind"], "inset")

    def test_only_agreed_exact_story_ranges_supply_readings(self):
        import story
        from shot_review import direction, partition, story_ticks, recovery

        path = self.root / "STORY.md"
        path.write_text(
            "# Animation\n\n## Story\n\n- F1–F4. The rider looks back at F3.\n- F5–12. The receiver raises their own left hand at F9.\n<!-- F2–2. Private comment -->\n"
        )
        cuts = [1, 5, 8]
        shots = partition(12, cuts, [])
        story_ticks(self.root, shots)
        self.assertFalse(any("direction" in s for s in shots))
        story.record(self.root, "Test acknowledgement with an unrelated F10.")
        story_ticks(self.root, shots)
        self.assertEqual([s["story_frames"] for s in shots], [[1, 3, 4], [5], [9, 12]])
        starter = direction(shots, None)
        self.assertEqual(starter["shots"][0]["read"], "The rider looks back at F3.")
        self.assertNotIn("read", starter["shots"][1])
        self.assertNotIn("read", starter["shots"][2])
        self.assertEqual(starter["actors"], {})
        self.assertEqual(starter["marks"], [])
        self.assertEqual(starter["beats"], [])
        dst = self.root / "failed"
        dst.mkdir()
        recovery(self.root, dst, cuts, 12)
        self.assertEqual(json.loads((dst / "direction.json").read_text()), starter)
        seed = {
            "shots": [dict(frame=1, read="Latest framing.", keys={"1": [0, 3, 0, 0, 0, 0, 30, 0]})]
        }
        before = json.dumps(seed)
        copied = direction(shots, seed)
        self.assertEqual(json.dumps(seed), before)
        self.assertEqual(copied["shots"][0], seed["shots"][0])
        path.write_text(path.read_text().replace("rider", "passenger"))
        shots = partition(12, cuts, [])
        story_ticks(self.root, shots)
        self.assertFalse(any("direction" in s for s in shots))

    def test_weak_edge_of_short_insert_needs_two_stable_neighbours(self):
        from source_index import insert_edges

        # A cut back to a faster shot on the same background. Their separate
        # rates matter more than the median of one window spanning both shots.
        change = [0.0] + [4.0] * 8 + [35.0] + [2.5] * 7 + [17.0] + [6.8] * 30
        palette = [0.0] + [0.07] * 8 + [0.43] + [0.05] * 7 + [0.26] + [0.1] * 30
        self.assertEqual(insert_edges(change, palette, [10], 30), [18])
        self.assertEqual(insert_edges(change, palette, [18], 30), [10])
        self.assertEqual(insert_edges(change, palette, [10, 18], 30), [])
        self.assertEqual(insert_edges(change, palette, [], 30), [])
        # Neither a nearby flash, a moving background nor an equally abrupt
        # change much later can claim a new shot by association.
        for i, pixel, hue in [(16, 18.0, 0.29), (18, 13.0, 0.11), (19, 9.5, 0.34)]:
            pix, colors = change.copy(), palette.copy()
            pix[i], colors[i] = pixel, hue
            self.assertEqual(insert_edges(pix, colors, [10], 30), [])
        change[33] = 33.0
        palette[33] = 0.29
        self.assertEqual(insert_edges(change, palette, [10], 30), [18])
        palette[17] = 0.12
        self.assertEqual(insert_edges(change, palette, [10], 30), [])

    def test_local_media_and_preservation(self):
        root = self.root / "source"
        guide(root)
        dst = self.root / "report"
        args = SimpleNamespace(
            folder=root, out=dst, every=3, readers="off", movie=False, seeds=None
        )
        self.assertEqual(inspect_source(args), 0)
        ledger = json.loads((dst / "breakdown.json").read_text())
        self.assertEqual(ledger["shots"][0]["repeated"], [[1, 8]])
        rows = [json.loads(s) for s in (dst / "frames.jsonl").read_text().splitlines()]
        self.assertEqual([x["frame"] for x in rows], list(range(1, 9)))
        self.assertTrue(all(not x["tracks"] for x in rows))
        index = (dst / "index.html").read_text()
        self.assertIn("shot-001-01.jpg", index)
        self.assertTrue((dst / "shot-001-01.jpg").is_file())
        with self.assertRaisesRegex(ValueError, "fresh breakdown"):
            inspect_source(args)
        self.assertEqual(index, (dst / "index.html").read_text())
        args.out = root / "ref" / "new"
        with self.assertRaises(ValueError):
            inspect_source(args)
        self.assertFalse(args.out.exists())

    def test_no_retry_on_neighbour(self):
        import wholebody

        base = {
            "neck": np.array([0.3, 0.3]),
            "hip": np.array([0.3, 0.58]),
            "left_shoulder": np.array([0.36, 0.3]),
            "left_wrist": np.array([0.72, 0.32]),
            "right_shoulder": np.array([0.24, 0.3]),
            "right_wrist": np.array([0.2, 0.55]),
        }
        neighbour = {k: v + [0.38, 0] for k, v in base.items()}
        boxes = {1: [0.1, 0.1, 0.44, 0.9], 3: [0.15, 0.1, 0.61, 0.9]}
        with patch.object(
            wholebody, "predict", return_value=[(1, base, 1.0), (3, neighbour, 1.0)]
        ) as predictor:
            data = wholebody.focused(None, {}, [1, 3], lambda f: "front", boxes, [1])
        predictor.assert_called_once_with(None, {}, [1, 3], boxes)
        self.assertNotIn("left_wrist", data[1][0]["uv"])
        self.assertIn("right_wrist", data[1][0]["uv"])
        self.assertIsNone(data[3][0])
        self.assertNotIn(2, data)


if __name__ == "__main__":
    unittest.main()
