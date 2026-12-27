"""Original small controls for directed action, partial evidence and camera cuts."""

# ruff: noqa: E402
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import candidate

if candidate.CLASSIC:
    from test_reference import guide, options
else:
    from reference_checks import guide, options
from reference_block import solve, read
from scene_cues import blocking
from scene_views import check
from take import Take
import action_rules


def script():
    def shot(f, subject, cast, height):
        return dict(
            frame=f,
            label="Measure the " + subject,
            read="Follow the prop after the glance.",
            cast=cast,
            aim=dict(target=subject, height=height),
        )

    def beat(f, actor, what):
        return dict(
            frame=f, who=actor, what=what, read="Use the eye line and the actor's right side."
        )

    return dict(
        actors=dict(
            Guide=dict(keys={"1": {"hip": 1.95}}),
            Visitor=dict(at=[4.5, 0, 0, 0], keys={"1": {"hip": 1.85}}),
        ),
        props=dict(ball=dict(shape="sphere", size=[0.84] * 3, keys={"1": [10, 0, 3, 0, 0, 0]})),
        cut_note="Synthetic timing control. The object insert lasts two frames.",
        shots=[
            shot(1, "Guide.head", dict(Guide="face", Visitor="out", ball="out"), 1.8),
            shot(3, "ball", dict(Guide="out", Visitor="out", ball="detail"), 1.8),
            shot(5, "Visitor", dict(Guide="partial", Visitor="body", ball="partial"), 6.3),
        ],
        beats=[
            beat(1, "Guide", "Glance to the left."),
            beat(3, "ball", "Show the signal."),
            beat(5, "Visitor", "Raise the right arm."),
        ],
        marks=[
            dict(
                frame=1,
                who="Guide",
                head_box=[0.29, 0.1, 0.69, 0.9],
                seen=dict(left_eye=[0.58, 0.42]),
                hidden=["hip"],
                inferred=dict(hip=[0.5, 2.0]),
            ),
            dict(
                frame=3, who="ball", seen={"centre": [0.5, 0.5]}, box=[0.366, 0.265, 0.634, 0.735]
            ),
            dict(
                frame=5,
                who="Visitor",
                seen=dict(
                    neck=[0.5, 0.34],
                    hip=[0.5, 0.59],
                    right_shoulder=[0.40, 0.34],
                    right_wrist=[0.38, 0.58],
                ),
            ),
            dict(
                frame=8,
                who="Visitor",
                seen=dict(
                    neck=[0.5, 0.34],
                    hip=[0.5, 0.59],
                    right_shoulder=[0.40, 0.34],
                    right_wrist=[0.23, 0.29],
                ),
            ),
        ],
        tracks=[
            {
                "from": 5,
                "to": 8,
                "channels": ["right_arm"],
                "who": "Visitor",
                "view": "front",
                "required": True,
            }
        ],
    )


class SceneTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        guide(self.root)
        self.path = self.root / "direction.json"
        self.data = script()
        self.out = self.root / "blocked"

    def direct(self):
        self.path.write_text(json.dumps(self.data))
        self.assertEqual(solve(options(self.root, "--scene", self.path)), 0)
        return read(self.out / ("blocking.json" if candidate.CLASSIC else "motion.json"))

    def test_direct_partial_insert_and_second_actor(self):
        original = (self.root / "STORY.md").read_bytes()
        movie = self.direct()
        self.assertEqual((self.out / "STORY.md").read_bytes(), original)
        self.assertEqual([s["frame"] for s in movie["shots"]], [1, 3, 5])
        self.assertEqual(movie["frames"], 8)
        report = read(self.out / "observations/report.json")
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["traced_channels"]["Guide"], {})
        self.assertEqual(set(report["traced_channels"]["Visitor"]), {"5", "8"})
        self.assertEqual(movie["actors"]["Guide"]["keys"], {"1": {"hip": 1.95}})
        self.assertEqual(len([x for x in movie["checks"] if x["kind"] == "assembly"]), 2)
        readings = read(self.out / "observations/points.json")
        self.assertEqual(readings["traces"][0]["solver_offsets"], ["right_arm_shift"])
        self.assertEqual(readings["marks"][0]["inferred"]["hip"], [0.5, 2])
        self.assertNotIn("hip", readings["marks"][0]["seen"])
        if candidate.CLASSIC:
            layout = read(self.out / "layout.json")
            self.assertNotIn("spines", layout["frames"]["1"])
            self.assertIn("ball_box", layout["frames"]["3"])
            stage = read(self.out / "plan.json")
            self.assertFalse(stage["shots"][1]["empty"])
            self.assertEqual(stage["poses"][1]["subject"], "prop")
            self.assertNotIn("subject", stage["poses"][0])
        with self.assertRaisesRegex(ValueError, "Preserving"):
            self.direct()

    def test_hard_rotation_only_constraint_keeps_the_collision_visible(self):
        self.data["tracks"][0]["seat"] = False
        self.direct()
        note = read(self.out / "observations/report.json")
        self.assertIn("head/right arm overlap", str(note["issues"]))

    def test_never_force_a_missing_joint_into_the_picture(self):
        self.data["marks"][0]["seen"]["hip"] = [0.5, 2]
        del self.data["marks"][0]["hidden"], self.data["marks"][0]["inferred"]
        with self.assertRaisesRegex(ValueError, "inside the image"):
            self.direct()
        self.assertFalse(self.out.exists())

    def test_name_every_subject_and_hand(self):
        del self.data["shots"][1]["cast"]["Visitor"]
        with self.assertRaisesRegex(ValueError, "every role"):
            self.direct()
        with self.assertRaisesRegex(ValueError, "own side"):
            blocking("Actor", {"cues": [{"from": 1, "beat": 5, "to": 9, "action": "reach"}]}, 9)

    def test_forbid_tracking_an_inset_across_a_cut(self):
        self.data["tracks"][0].update({"from": 3})
        with self.assertRaisesRegex(ValueError, "one visible body"):
            self.direct()
        self.data["tracks"][0].update({"from": 5, "via": "human"})
        with self.assertRaisesRegex(ValueError, "actor-specific"):
            self.direct()

    def test_exclude_hidden_detector_estimates_before_fitting(self):
        from scene_sources import mask_observation

        obs = {
            key: {"nose": 1, "crown": 2, "neck": 3, "right_wrist": 4, "left_wrist": 5}
            for key in ("uv", "xyz", "inferred", "confidence")
        }
        mask_observation(obs, {"head", "right_wrist"})
        for table in obs.values():
            self.assertEqual(table, {"neck": 3, "left_wrist": 5})

    def test_partial_trace_has_no_fabricated_wrist(self):
        for m in self.data["marks"][2:]:
            m["seen"].pop("right_wrist")
            m["hidden"] = ["right_wrist"]
        with self.assertRaisesRegex(ValueError, "No usable trace"):
            self.direct()
        self.data["tracks"][0]["required"] = False
        movie = self.direct()
        self.assertNotIn("right_arm", movie["actors"]["Visitor"]["keys"]["1"])
        self.assertIn("No usable", str(read(self.out / "observations/report.json")["notes"]))

    def test_no_conflicting_channel_authority(self):
        self.data["tracks"].append(self.data["tracks"][0])
        with self.assertRaisesRegex(ValueError, "Two tracks"):
            self.direct()

    def test_named_cue_does_not_replace_anchor_or_other_arm(self):
        take, applied = blocking(
            "Reader",
            dict(
                keys={"4": {"left_arm": [34, 8, 1], "right_arm": [3, 2, 0]}},
                cues=[
                    {
                        "from": 1,
                        "beat": 4,
                        "to": 8,
                        "action": "reach",
                        "hand": "left",
                        "channels": ["left_arm"],
                    }
                ],
            ),
            8,
            [(4, {"left_arm": [0, 0, 0]})],
        )
        self.assertFalse(applied)
        self.assertEqual(take["keys"]["4"]["left_arm"], [34, 8, 1])
        self.assertEqual([k for k, v in take["keys"].items() if "right_arm" in v], ["4"])

    def test_keep_trace_inside_shot(self):
        rows, used = blocking(
            "Actor",
            dict(keys={"1": {"hip": 2}}),
            15,
            [(6, {"right_arm": [80, 5, 0]}), (10, {"right_arm": [100, 9, 0]})],
            [{"from": 6, "to": 10, "channels": ["right_arm"]}],
        )
        self.assertEqual(set(used), {6, 10})
        t = Take(dict(name="Selected", frames=15, actors=dict(Actor=rows)))
        for f in (1, 4, 5, 11, 12, 15):
            np.testing.assert_allclose(t.actors["Actor"].channels(f)["right_arm"], [3, 5, 0])

    def test_orbits_do_not_hide_wrong_actor(self):
        pose = {"keys": {"1": {"hip": 2}}}
        t = Take(
            dict(
                name="Edge",
                frames=4,
                actors=dict(Fore={**pose, "at": [0, 3, 0, 0]}, Far=pose),
                shots=[{"frame": 1, "keys": {"1": [0, 12, 3, 0, 0, 3, 40, 0]}}],
            )
        )
        checks = check(
            t,
            [
                {"from": 1, "to": 4, "target": p, "state": state}
                for p, state in (
                    ("Far.torso", "visible"),
                    ("Far.torso", "occluded"),
                    ("Far.torso", "out"),
                    ("Fore.upper", "visible"),
                )
            ],
        )
        self.assertEqual([x["failed"] for x in checks], [[[1, 4]], [], [[1, 4]], []])
        self.assertEqual(checks[0]["blockers"], {"Fore.torso": [[1, 4]]})

    def test_signal_shows_length_without_resizing_the_arm(self):
        data = self.direct()
        for hand in ("left", "right"):
            role = "Guide"
            arm = hand + "_arm"
            who, _ = blocking(
                role,
                dict(
                    cues=[
                        {
                            "from": 1,
                            "beat": 14,
                            "hold": 21,
                            "to": 42,
                            "action": "signal",
                            "hand": hand,
                        }
                    ]
                ),
                42,
            )
            movie = dict(name="Arc", actors={role: who}, frames=42, cadence="smooth")
            from scene_views import cameras

            movie["shots"] = cameras(
                Take(movie),
                [
                    dict(
                        frame=1,
                        end=42,
                        label="Raise",
                        read="Read the leading arm.",
                        cast={role: "body"},
                        aim=dict(target=role, height=8, pitch=4),
                    )
                ],
            )
            t = Take(movie)
            rule = {
                "target": "Guide." + arm,
                "minimum": 0.08,
                "min_length": 0.09,
                "from": 1,
                "to": 42,
            }
            measured = check(t, [rule])[0]
            self.assertGreater(measured["shortest"], 0.09)
            self.assertFalse(measured["failed"])
            self.assertTrue(check(t, [dict(rule, min_length=0.8)])[0]["failed"])
            with self.assertRaisesRegex(ValueError, "arm or leg"):
                check(t, [dict(rule, target="Guide")])
            self.assertEqual(len(t.poses[role]), 42)
            for f in range(42):
                r = t.poses[role][f][arm][:3, :3]
                np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-7)
        self.assertIn("Visitor", data["actors"])

    def test_back_of_head_is_not_a_face(self):
        self.data["actors"]["Guide"]["at"] = [0, 0, 0, 180]
        self.direct()
        note = read(self.out / "observations/report.json")
        self.assertTrue(any("Guide.head expected face" in line for line in note["issues"]))

    def test_measured_release_and_cue_clock(self):
        self.data["beats"][1]["event"] = "Flash"
        self.data["checks"] = [
            {
                "kind": "gap",
                "role": "Guide",
                "part": "right_arm",
                "target": "ball",
                "min": 1,
                "from": 1,
                "to": 8,
            }
        ]
        movie = self.direct()
        self.assertEqual(movie["events"], {"3": ["Flash"]})
        report = read(self.out / "observations/report.json")
        self.assertEqual(report["world"][0]["samples"], 29)
        self.assertFalse(report["world"][0]["issues"])

    def test_mount_requires_a_world_anchor_during_the_entire_interval(self):
        rule = dict(kind="mount", target="ball", at=[0, 0, 5], limit=0.001, to=7)
        rule["from"] = 3
        ball = np.tile(np.array([0.0, 0.0, 5.0]), (25, 1))

        def read(tick, parts, spheres):
            self.assertEqual(parts, set())
            return {}, {"ball": (ball[int(round(4 * (tick - 1)))], 0.5)}

        def test():
            return action_rules.sample([rule], 1, 7, read)[0]

        self.assertEqual(test()["issues"], [])
        ball[13, 0] = 0.35
        self.assertEqual(test()["issues"][0]["frame"], 4.25)
        if candidate.CLASSIC:
            import motion

            report = []
            rec = {"first": 1, "last": 7, "mounts": [rule]}
            self.assertEqual(
                motion.mounted(rec, ball[::4], 0.5, report).tolist(), [False] * 2 + [True] * 5
            )
            ball[16, 0] = 0.5
            self.assertFalse(motion.mounted(rec, ball[::4], 0.5, report).any())
            self.assertEqual(report[0]["kind"], "mount")
            self.assertFalse(motion.mounted(dict(rec, mounts=[]), ball[::4], 0.5, []).any())
        for edit in ({"at": [0, 0]}, {"limit": 1.0}, {"role": "Guide"}):
            rule.update(edit)
            with self.assertRaises(ValueError):
                test()
            rule.pop(next(iter(edit)))
            rule.update(at=[0, 0, 5], limit=0.001)

    def test_heel_roll_only_accepts_the_planted_edge(self):
        from stride import rocker

        body = {
            "Walker": {
                "torso": np.tile(np.eye(4), (9, 1, 1)),
                "left_leg": np.asarray(
                    [rocker(np.array([0.0, 0.0, 0.0]), v) for v in np.linspace(0, 0.44, 9)]
                ),
            }
        }
        rule = {
            "kind": "plant",
            "role": "Walker",
            "part": "left_leg",
            "pivot": "heel",
            "from": 1,
            "to": 3,
            "height": 0.001,
            "limit": 0.001,
        }

        def faults(extra):
            return list(
                action_rules.failures(action_rules.evaluate([{**rule, **extra}], body, {}, {}))
            )

        self.assertFalse(faults({}))
        self.assertTrue(faults({"pivot": "toe"}))
        self.assertTrue(faults({"pivot": "centre"}))
        body["Walker"]["left_leg"][3, 2, 3] -= 0.02
        self.assertTrue(faults({}))
        with self.assertRaisesRegex(ValueError, "pivot"):
            faults({"pivot": "unknown"})

    def test_both_side_steps_keep_the_legs_clear(self):
        for first in ("left", "right"):
            source = {"walk": {"from": 3, "to": 43, "by": [1, 0], "first": first, "steps": 4}}
            actor, _ = blocking("Walker", source, 45)
            t = Take(
                dict(
                    actors=dict(Walker=actor),
                    name="Cross",
                    frames=45,
                    cadence="smooth",
                    checks=[{"kind": "assembly", "role": "Walker", "from": 1, "to": 45}],
                )
            )
            self.assertEqual(list(action_rules.failures(action_rules.planned(t))), [])
            np.testing.assert_allclose(t.roots["Walker"][-1][:3, 3], [1, 0, 3])


if __name__ == "__main__":
    unittest.main()
