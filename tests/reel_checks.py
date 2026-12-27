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
                dict(frames=24, fps=24, cuts=[1, 19], source="raw", clips=[dict(first=6, last=16)]),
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
