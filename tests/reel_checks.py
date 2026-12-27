"""Review integrity, isolated edits and timing in a multi-actor shot."""

# ruff: noqa: E402
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scene_reel import windows, setup, ticks
from scene_revision import edits, protected
from scene_score import grade, scene_rows
from scene_review import packet, seal
from scene_cues import blocking
from scene_views import cameras
from reference_block import write
from take import Take
from space import PARTS
from watch_views import signature


def cast():
    actors = {
        "Scout": {
            "feet": "stand",
            "at": [-2.75, 0, 0, 0],
            "keys": {
                "1": {"hip": 1.93, "right_arm": [-6, 6, 0]},
                "5": {"right_arm": [18, 8, 0]},
                "16": {"right_arm": [104, 23, 0]},
                "24": {"right_arm": [128, 27, 0]},
            },
        },
        "Witness": {"feet": "stand", "at": [2.75, 0, 0, 0], "keys": {"1": {"hip": 1.94}}},
    }
    data = dict(
        name="Look",
        actors=actors,
        frames=24,
        cadence="smooth",
        fps=24,
        props=dict(Lamp=dict(shape="sphere", size=[0.6] * 3, keys={"1": [0, 0, 4, 0, 0, 0]})),
        checks=[
            {
                "kind": "mount",
                "target": "Lamp",
                "at": [0, 0, 4],
                "from": 1,
                "to": 24,
                "limit": 0.001,
            }
        ],
    )
    data["shots"] = cameras(
        Take(data),
        [
            dict(
                frame=f,
                end=z,
                label="Shared view",
                aim=dict(target=["Scout", "Witness"], yaw=yaw, height=8),
            )
            for f, z, yaw in ((1, 18, 0), (19, 24, 12))
        ],
    )
    return Take(data)


def note():
    return dict(
        source="control",
        watch="views",
        visual=dict(
            intent="Signal.",
            at_speed="Late accent.",
            sequence="Arm disappears at ten.",
            uncertain="Hidden wrist.",
            anchors=[1, 5, 16, 19],
            risk="Do not disturb the gaze.",
            improvement="A clean passing pose.",
        ),
        changes=[
            dict(
                who="Scout",
                channel="right_arm",
                to=14,
                keys={"10": [62, 36, 0]},
                reason="Open the silhouette.",
                **{"from": 7},
            )
        ],
    )


def samples(t):
    records = [t.sample(i / 4) for i in range(4 * t.n - 3)]
    return {
        **{
            "actor." + role: np.array([[rec[0][role][part] for part in PARTS] for rec in records])
            for role in t.spec
        },
        "lens": np.array([r[2] for r in records]),
        "fov": np.array([r[3] for r in records]),
        "prop.Lamp": np.array([r[1]["Lamp"] for r in records]),
        "fps": np.array(t.fps),
        "aspect": np.array(t.aspect),
        "divisions": np.array(4),
    }


class ReelTests(unittest.TestCase):
    def test_verified_support_clock_roles_and_table(self):
        from watch_focus import check_support, support_notes, support_record

        t = self.base
        who = next(iter(t.spec))
        record = support_record(self.original["actor." + who], 0.0, t.cuts)
        meta = {"fps": t.fps, "frames": t.n}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp).resolve()
            self.assertFalse(check_support(p, meta, [who], False))
            support_notes(p, {"Draft": {who: record}}, t.fps)
            meta["support"] = "support.json"
            self.assertTrue(check_support(p, meta, [who], False))
            with self.assertRaises(ValueError):
                check_support(p, meta, [who], True)
            with self.assertRaises(ValueError):
                check_support(p, meta, ["Other"], False)
            for k, v in (("fps", 80), ("frames", t.n + 1), ("support", "../support.json")):
                with self.assertRaises(ValueError):
                    check_support(p, dict(meta, **{k: v}), [who], False)

    def test_floor_clearance_uses_rotated_blocks_and_actor_height(self):
        from watch_focus import heights, support_record

        world = self.original["actor.Scout"].copy()
        plane = -3.75
        from space import SIZES, SIGN

        for z in (plane, 0.0, 2.8):
            expected = np.stack(
                [
                    (m[:, None, 2, 3] + (m[:, 2, :3] @ (SIGN * (SIZES[p] * 0.5)).T)).min(1) - z
                    for p, m in zip(PARTS, world.transpose(1, 0, 2, 3))
                ],
                1,
            )
            np.testing.assert_allclose(heights(world, z), expected, atol=1.0e-10)
            self.assertEqual(support_record(world, z, {1})["plane"], z)
        with self.assertRaises(ValueError):
            support_record(world[:-1], plane, {1})
        world[7, 1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            heights(world, plane)

    def test_visible_floor_gaps_restart_at_cuts_and_include_subframes(self):
        from watch_focus import support_record

        w = np.tile(np.eye(4), (25, 6, 1, 1))
        w[:, :, 2, 3] = 5
        w[:, 2, 2, 3] = 2
        w[3:11, 2, 2, 3] += 0.25
        w[5, 2, 2, 3] += 0.125
        w[11, 2, 2, 3] -= 0.1
        w[17, 2, 2, 3] += 0.4
        s = support_record(w, 1.0, {1, 3})
        self.assertEqual(s["samples"], 25)
        self.assertEqual(
            [(q["first"], q["last"], q["side"]) for q in s["excursions"]],
            [
                (1.75, 2.75, "above"),
                (3.0, 3.5, "above"),
                (3.75, 3.75, "below"),
                (5.25, 5.25, "above"),
            ],
        )
        self.assertEqual(s["excursions"][0]["peak"], 2.25)
        self.assertEqual(s["excursions"][0]["clearance"], 0.375)
        self.assertEqual(s["excursions"][0]["part"], "right_arm")
        self.assertEqual(s["excursions"][2]["clearance"], -0.1)

    def test_distinguish_loaded_corner_from_sliding_and_rolling(self):
        from watch_focus import support_record

        w = np.tile(np.eye(4), (21, 6, 1, 1))
        w[:, :, 2, 3] = 6.0
        leg = w[:, 4]
        leg[:, 2, 3] = 1.0
        leg[:, 0, 3] = np.linspace(0, 0.72, 21)
        slip = support_record(w, 0.0, {1})["near"][0]
        self.assertEqual(slip["best_corner_drift"], 0.72)
        self.assertEqual(slip["end_drift"], 0.72)
        self.assertEqual(slip["common_corners"], 4)
        for i, theta in enumerate(np.linspace(0, 0.77, 21)):
            x, y = np.cos(theta), np.sin(theta)
            r = np.array([[x, 0, y], [0, 1, 0], [-y, 0, x]])
            leg[i, :3, :3] = r
            leg[i, :3, 3] = -r @ np.array([0.5, 0, -1])
        pivot = support_record(w, 0.0, {1})["near"][0]
        self.assertAlmostEqual(pivot["best_corner_drift"], 0.0)
        self.assertEqual(pivot["common_corners"], 2)
        self.assertGreater(pivot["end_drift"], 0.1)
        leg[-1, :3, :3] = np.diag([1, -1, -1])
        leg[-1, :3, 3] = [0, 0, 1]
        self.assertIsNone(support_record(w, 0.0, {1})["near"][0]["best_corner_drift"])

    def test_floor_projection_respects_depth_aspect_and_raised_origin(self):
        from watch_views import stage_guide
        from scene_reel import project_points

        w = np.tile(np.eye(4), (6, 1, 1))
        w[:, 2, 3] = 7.0
        w[5, :3, 3] = [0.4, 0.7, 2.2]
        keep = w.copy()
        angle = 0.17
        x, y = np.cos(angle), np.sin(angle)
        view = np.array([[1.0, 0, 0, 0], [0, y, -x, 14], [0, x, y, 0], [0, 0, 0, 1]])
        view[:3, 3] = np.array([0.0, 0.0, 1.0]) + view[:3, 2] * 13
        for a, b in ((320, 200), (192, 384)):
            picture = np.zeros((b, a, 3), np.uint8)
            text = stage_guide(picture, w, 1.0, view, 8.0, a / b)
            self.assertIn("L leg", text)
            self.assertIn("+0.20", text)
            uv = project_points(
                "side",
                0,
                np.array([[0.4, 0.7, 1.0]]),
                dict(aspect=a / b),
                {"side": dict(matrix=view, size=8.0)},
            )
            s, t = np.round(uv[0, :2] * [a, b]).astype(int)
            self.assertGreater(int(picture[t, s].max()), 80)
            self.assertLess(int(np.any(picture, axis=-1).mean() * 100), 2)
        np.testing.assert_array_equal(keep, w)

    def test_select_a_floating_transition_in_played_support(self):
        from watch_focus import moments
        from motion_evidence import ENDS

        n = 50
        w = np.tile(np.eye(4), (4 * n - 3, 6, 1, 1))
        w[:, :, 2, 3] = 2
        w[:, 2, 2, 3] = 1.0
        w[36:67, 2, 2, 3] += np.sin(np.linspace(0, np.pi, 31)) * 0.38
        z = np.zeros(n, bool)
        p = SimpleNamespace(world=w, plane=0.0, count=n, trunk=np.zeros((n, 2, 2)))
        p.refs = SimpleNamespace(
            air=z.copy(),
            measured=~z,
            cut=np.arange(n) == 0,
            cuts={1},
            support=np.zeros((n, 4), bool),
            trunk=p.trunk,
            fps=24,
            hold=z,
        )
        joints = max(ENDS) + 1
        d = SimpleNamespace(
            arrays={
                "image": np.zeros((n, joints, 2)),
                "seen": np.ones((n, joints), bool),
                "played_screen": np.zeros((n, 4, 2)),
            },
            details={"review": []},
        )
        checks = moments(p, d)
        self.assertEqual(checks[0]["frame"], 14)
        self.assertIn("gap", checks[0]["question"])
        p.refs.air[8:20] = True
        self.assertFalse(any("gap" in row["question"] for row in moments(p, d)))

    def test_watch_leaves_both_boundaries_inside_the_shot(self):
        from watch_focus import include_support_edges

        w = np.tile(np.eye(4), (317, 6, 1, 1))
        w[:, :, 2, 3] = 1
        w[41:76, :, 2, 3] += 0.39
        w[55, :, 2, 3] += 0.05
        r = SimpleNamespace(air=np.zeros(80, bool), cut=None, cuts={1, 21, 61}, fps=24)
        p = SimpleNamespace(refs=r, plane=0.0, count=80, world=w)
        frames = {15}
        f = include_support_edges(p, frames)
        self.assertIn(11, f)
        self.assertIn(20, f)
        self.assertTrue(all(0 < x < 21 for x in f))
        self.assertEqual(frames, {15})
        self.assertEqual(include_support_edges(p, {23}), {23})
        r.air[14] = True
        self.assertEqual(include_support_edges(p, {15}), {15})
        r.air[:] = False
        w[76:80, :, 2, 3] += 0.7
        f = include_support_edges(p, {20})
        self.assertIn(11, f)
        self.assertNotIn(21, f)
        w[80:239, :, 2, 3] += 0.4
        w[141, :, 2, 3] += 0.01
        f = include_support_edges(p, {36})
        self.assertEqual(f, {21, 36, 60})

    def test_motion_panel_fits_both_layouts_and_does_not_touch_data(self):
        from watch_views import support_panel

        a = np.tile(np.arange(6.0), (12, 1))
        b = a.copy()
        b[6, 4] = -0.38
        for w, h in [(94, 64), (642, 360), (201, 297)]:
            p = support_panel(w, h, [a, b], 6)
            self.assertEqual(p.shape, (h + 32, w, 3))
            self.assertTrue(p.any())
            self.assertFalse(np.array_equal(p, support_panel(w, h, [a], 6)))
        self.assertEqual(b[6, 4], -0.38)
        self.assertEqual(a[6, 4], 4.0)

    @classmethod
    def setUpClass(cls):
        cls.base = cast()
        cls.original = samples(cls.base)

    def test_subdivision_restores_both_exteriors(self):
        trial, bounds, anchors = edits(self.base, note(), [[6, 16]])
        changed, bad = protected(
            self.original, samples(trial), self.base.spec, self.base.props, bounds, anchors
        )
        self.assertEqual(bad, [])
        self.assertEqual(list(changed), ["Scout.right_arm"])
        for x in np.r_[np.arange(1.0, 7.001, 0.125), np.arange(14.0, 24.0, 0.125)]:
            a = self.base.actors["Scout"].channels(x)
            b = trial.actors["Scout"].channels(x)
            np.testing.assert_allclose(a["right_arm"], b["right_arm"], atol=1.0e-7)
        self.assertNotIn("10", self.base.data["actors"]["Scout"]["keys"])

    def test_protect_neighbour_prop_and_camera(self):
        trial, bounds, anchors = edits(self.base, note(), [[7, 14]])
        values = samples(trial)
        for k in ("actor.Witness", "lens", "prop.Lamp"):
            values[k][36] += 0.01
        _, bad = protected(self.original, values, self.base.spec, self.base.props, bounds, anchors)
        self.assertTrue(any("camera" in v for v in bad))
        self.assertTrue(any("Witness" in v for v in bad))
        self.assertTrue(any("Lamp" in v for v in bad))

    def test_anchor_cannot_move_even_indirectly(self):
        instruction = note()
        instruction["visual"]["anchors"].append(11)
        trial, bounds, anchors = edits(self.base, instruction, [[6, 16]])
        _, bad = protected(
            self.original, samples(trial), self.base.spec, self.base.props, bounds, anchors
        )
        self.assertTrue(any("F11" in v for v in bad))
        instruction["visual"]["anchors"].append(10)
        with self.assertRaisesRegex(ValueError, "anchor"):
            edits(self.base, instruction, [[6, 16]])

    def test_tangent_only_and_linear_exclusion(self):
        instruction = note()
        req = instruction["changes"][0]
        req.pop("keys")
        req["tangents"] = {"7": {"out": [5, 4, 0]}}
        trial, bounds, anchors = edits(self.base, instruction, [[7, 14]])
        changed, bad = protected(
            self.original, samples(trial), self.base.spec, self.base.props, bounds, anchors
        )
        self.assertTrue(changed)
        self.assertEqual(bad, [])
        req["tangents"] = {"7": {"in": [5, 4, 0]}}
        with self.assertRaisesRegex(ValueError, "exterior"):
            edits(self.base, instruction, [[7, 14]])
        t = cast()
        t.actors["Scout"].curves["right_arm"].linear = True
        with self.assertRaisesRegex(ValueError, "curved"):
            edits(t, instruction, [[7, 14]])

    def test_independent_geometry_and_clock(self):
        data = {k: v.copy() for k, v in self.original.items()}
        self.assertFalse(grade(self.base, data)["errors"])
        data["prop.Lamp"][17, 0, 3] += 0.025
        proof = grade(self.base, data)
        self.assertEqual(proof["world"][0]["issues"][0]["frame"], 5.25)
        self.assertTrue(proof["errors"])
        data["fps"] = np.array(20)
        with self.assertRaisesRegex(ValueError, "clock"):
            grade(self.base, data)

    def test_fixed_views_and_real_exposure_count(self):
        self.assertEqual(windows(self.base, ["17-18", "19-24"], []), [[17, 18], [19, 24]])
        self.assertEqual(ticks(self.base, 23, 24), [88, 89, 90, 91, 92, 92, 92, 92])
        views, focus = setup(self.base, [[7, 14]])
        self.assertEqual(len(focus), 32)
        self.assertEqual(set(views), {"side", "top"})
        for v in views.values():
            r = np.array(v["matrix"])[:3, :3]
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1.0e-7)
        self.assertGreater(abs(views["side"]["matrix"][1][2]), 0.05)
        with self.assertRaisesRegex(ValueError, "cut"):
            windows(self.base, ["18-19"], [])
        with self.assertRaisesRegex(ValueError, "complete edit"):
            edits(self.base, note(), [[7, 13]])
        change = note()
        change["changes"][0]["to"] = 20
        with self.assertRaisesRegex(ValueError, "cut"):
            edits(self.base, change, [[7, 20]])

    def test_signals_stay_seated_at_different_tempos(self):
        from action_rules import planned, failures

        for hand, beat in (("left", 13), ("right", 20), ("left", 27)):
            n = beat + 16
            c = {
                "action": "signal",
                "hand": hand,
                "from": 1,
                "beat": beat,
                "hold": beat + 4,
                "to": n,
            }
            role, _ = blocking("Lead", dict(cues=[c]), n)
            scene = Take(
                dict(
                    actors=dict(Lead=role),
                    frames=n,
                    cadence="smooth",
                    name="Wave",
                    checks=[{"kind": "assembly", "role": "Lead", "from": 1, "to": n}],
                )
            )
            self.assertFalse(list(failures(planned(scene))))
            np.testing.assert_allclose(
                scene.poses["Lead"][beat - 1][hand + "_arm"],
                scene.poses["Lead"][beat + 3][hand + "_arm"],
            )

    def test_can_protect_one_moving_block_or_one_hold(self):
        request = note()
        lock = {"who": "Scout", "from": 8, "to": 11, "parts": ["left_arm"]}
        request["visual"]["protect"] = [lock]
        trial, bounds, anchors = edits(self.base, request, [[7, 14]])

        def check():
            return protected(
                self.original,
                samples(trial),
                self.base.spec,
                self.base.props,
                bounds,
                anchors,
                [lock],
            )

        self.assertFalse(check()[1])
        lock["parts"] = ["right_arm"]
        self.assertIn("Protected Scout.right_arm", check()[1][0])
        lock["parts"] = ["hand"]
        with self.assertRaisesRegex(ValueError, "blocks"):
            edits(self.base, request, [[7, 14]])

    def test_only_local_actor_curves_are_outside_contract(self):
        from copy import deepcopy
        from scene_plan import contract

        data = deepcopy(self.base.data)
        token = contract(data, {})
        data["actors"]["Scout"]["keys"]["2"] = {"hip": 1.98}
        self.assertEqual(token, contract(data, {}))
        self.assertNotEqual(token, contract(data, dict(orders=["turn"])))
        data["events"] = {"9": ["Signal"]}
        self.assertNotEqual(token, contract(data, {}))
        del data["events"]
        data["checks"].clear()
        self.assertNotEqual(token, contract(data, {}))

    def test_flag_new_freeze_even_if_peak_unchanged_elsewhere(self):
        from scene_score import compare_passages

        new = {k: v.copy() for k, v in self.original.items()}
        j = PARTS.index("right_arm")
        new["actor.Scout"][29:40, j] = new["actor.Scout"][28, j]
        reasons = compare_passages(
            self.original, new, [("Scout", "right_arm", 7, 14)], {"Scout.right_arm": [8, 11]}
        )[0]
        self.assertIn("stationary interval changed", reasons["inspect"])
        self.assertIn("larger change in acceleration", reasons["inspect"])
        self.assertEqual(reasons["revision"]["holds"], [[8, 10]])

    def test_read_single_actor_and_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            watch = folder / "watch"
            watch.mkdir()
            np.savez_compressed(folder / "draft.npz", **self.original)
            write(
                watch / "timing.json",
                dict(
                    frames=24,
                    fps=24,
                    cuts=[1, 19],
                    source="raw",
                    clips=[dict(first=6, last=16)],
                ),
            )
            still = watch / "test.jpg"
            still.write_bytes(b"test payload")
            token = signature(watch)
            write(
                folder / "report.json",
                dict(
                    source="raw",
                    watch=token,
                    windows=[[6, 16]],
                    compare=False,
                    events=[[10, "Up"]],
                    cast=dict(Scout=dict(floor=0)),
                    objects=self.base.props,
                    draft=dict(frames=24),
                ),
            )
            (folder / "receipt.txt").write_text(seal(folder, False))
            p = SimpleNamespace(source="raw", take=self.base)
            packet(folder, p, token, False)
            opts = SimpleNamespace(
                who="Scout", take="draft", first=9, last=10, quarters=True, part=["right_arm"]
            )
            rows = list(scene_rows(folder, opts))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[-1]["events"], ["Up"])
            self.assertEqual(set(rows[-1]["actors"]), {"Scout"})
            self.assertIn("Lamp", rows[-1]["actors"]["Scout"]["limbs"]["right_arm"]["surface_gap"])
            still.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "pictures"):
                packet(folder, p, token, False)
            with self.assertRaisesRegex(ValueError, "pictures"):
                list(scene_rows(folder, opts))
            (folder / "draft.npz").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "evidence"):
                list(scene_rows(folder, opts))


if __name__ == "__main__":
    unittest.main()
