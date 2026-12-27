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

    def test_early_notice_for_unmeasured_shot_and_late_facing(self):
        from scene_plan import direction_notes

        for shot, end in zip(self.data["shots"], [2, 4, 8]):
            shot["end"] = end
        self.assertFalse(direction_notes(self.data, True))
        mark = self.data["marks"][2]
        mark["box"] = [0.3, 0.1, 0.7, 0.81]
        del mark["seen"]
        self.data["marks"] = self.data["marks"][:3]
        self.data["actors"]["Visitor"]["keys"]["7"] = {"twist": 12}
        notes = direction_notes(self.data, True)
        self.assertTrue(any("F5–8" in s and "lens" in s for s in notes))
        self.assertTrue(any("Visitor" in s and "twist F7" in s for s in notes))
        self.assertFalse(any("lens" in s for s in direction_notes(self.data, False)))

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

    def test_planted_reaction_after_forward_backward_and_side_steps(self):
        from space import LEGS, SIZES, corners

        for delta in ([0, 1.6], [0, -1.5], [1, 0], [-1, 0]):
            for hand in ("right", "left"):
                walk = {"from": 1, "to": 25, "by": delta}
                duck = {
                    "from": 22,
                    "beat": 32,
                    "hold": 39,
                    "to": 47,
                    "hand": hand,
                    "action": "duck",
                }
                spec = {"walk": walk, "cues": [duck]}

                def take():
                    actor, _ = blocking("P", spec, 49)
                    return Take(dict(name="Stop", frames=49, actors={"P": actor}, cadence="smooth"))

                stopped = take()
                walk["settle"] = 0
                rolling = take()
                self.assertFalse(
                    np.allclose(
                        stopped.poses["P"][34]["left_leg"], rolling.poses["P"][34]["left_leg"]
                    )
                )
                for i, row in enumerate(stopped.poses["P"]):
                    for part, m in row.items():
                        if i < 25 or part not in LEGS:
                            np.testing.assert_array_equal(m, rolling.poses["P"][i][part])
                    if i < 28:
                        continue
                    ground = np.vstack([corners(row[g], SIZES[g]) for g in LEGS])
                    floor = ground[abs(ground[:, 2]) < 1e-6]
                    self.assertEqual(len(floor), 8)
                    if 31 <= i <= 38:
                        mass = (2 * row["torso"][:3, 3] + row["head"][:3, 3]) / 3
                        self.assertTrue(np.all(mass[:2] <= floor[:, :2].max(0)))
                        self.assertTrue(np.all(mass[:2] >= floor[:, :2].min(0)))
                    for g in LEGS:
                        np.testing.assert_array_equal(row[g], stopped.poses["P"][28][g])

    def test_walk_rejects_unreachable_settling_window(self):
        for value in (-1, 1.5, True, 3):
            with self.assertRaisesRegex(ValueError, "walk.settle"):
                blocking("P", {"walk": {"from": 1, "to": 18, "by": [1, 0], "settle": value}}, 20)

    def test_shoulder_join_is_local_and_preserves_an_authored_arm(self):
        from scene_plan import seat_generated_arms
        from scene_views import shoulder_overlap
        from copy import deepcopy

        for hand, station in (("left", -3), ("right", 3)):
            cue = {"action": "duck", "from": 6, "to": 35, "beat": 18, "hold": 23, "hand": hand}
            spec = {"cues": [cue], "at": [station, 0, 0, 0]}
            a, _ = blocking("Player", spec, 40)
            shot = {"frame": 1, "label": "Recovery", "keys": {"1": [0, 13, 4.3, 0, 0, 2.75, 34, 0]}}
            mv = dict(
                name="Recovery",
                actors={"Player": a},
                frames=40,
                cadence="smooth",
                shots=[shot],
                checks=[
                    {
                        "kind": "assembly",
                        "role": "Player",
                        "floor": 0,
                        "against": [],
                        "from": 1,
                        "to": 40,
                    }
                ],
            )
            board = dict(
                actors={"Player": spec},
                checks=[],
                pins=[],
                shots=[shot],
                beats=[],
                marks=[],
                props={},
            )
            baseline = Take(mv)
            notes = []
            locked = deepcopy(mv)
            updated, t = seat_generated_arms(mv, baseline, board, notes)
            self.assertEqual(mv, locked)
            self.assertIsNot(updated, mv)
            self.assertTrue(notes)
            p = "left_arm" if hand == "right" else "right_arm"
            n = 0
            for i, (before, after) in enumerate(zip(baseline.poses["Player"], t.poses["Player"])):
                uv = shoulder_overlap(baseline, "Player", p, i)
                if uv is not None and uv < 0.12:
                    self.assertGreaterEqual(shoulder_overlap(t, "Player", p, i), 0.125)
                    n += 1
                for part, m in before.items():
                    if part != p or i + 1 in (1, 6, 18, 19, 20, 21, 22, 23, 35, 40):
                        np.testing.assert_array_equal(m, after[part])
                    else:
                        np.testing.assert_array_equal(m[:3, :3], after[part][:3, :3])
                        self.assertLess(np.linalg.norm(m[:3, 3] - after[part][:3, 3]), 0.111)
            self.assertGreater(n, 0)
            self.assertEqual(list(action_rules.failures(action_rules.planned(t))), [])
            explicit = deepcopy(board)
            explicit["actors"]["Player"]["keys"] = {"14": {p: [2, 6, 0]}}
            self.assertIs(seat_generated_arms(mv, baseline, explicit, [])[0], mv)
            for key in ("marks", "tracks", "contacts"):
                evidence = deepcopy(board)
                evidence[key] = [{"who": "Player", "frame": x} for x in range(1, 41)]
                self.assertIs(seat_generated_arms(mv, baseline, evidence, [])[0], mv)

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

    def test_world_spin_on_a_tilted_release_and_a_moving_catch(self):
        from space import inverse, ry, xyz, grip_angles

        for tilt in [-90, -89.999, -11, 90]:
            r = xyz([38, tilt, -62])
            np.testing.assert_allclose(xyz(grip_angles(r)), r, atol=1e-10)

        for turns in (1.0, -1.25, 0.0):
            t = self.relay(turns)
            text = json.dumps(t, sort_keys=True)
            motion = Take(t)
            self.assertEqual(text, json.dumps(t, sort_keys=True))
            frames = motion.objects["ball"]
            initial = frames[2][:3, :3]
            for tick in range(41):
                got = motion.sample(2 + tick / 4)[1]["ball"][:3, :3]
                np.testing.assert_allclose(got, ry(360 * turns * tick / 40) @ initial, atol=1e-6)
            # The receiving grip remains attached as the owner absorbs the catch.
            grip = [inverse(motion.poses["Two"][i]["left_arm"]) @ frames[i] for i in range(12, 16)]
            np.testing.assert_allclose(grip, [grip[0]] * 4, atol=1.0e-6)
            np.testing.assert_allclose(grip[0][:3, 3], [0, 0, -1.3], atol=1e-6)
            self.assertFalse(any(r["issues"] for r in action_rules.planned(motion)))

        # An explicit orientation is an instruction. Never silently replace it.
        t = self.relay(1)
        t["props"]["ball"]["mounts"][1]["rotate"] = [17, 40, 8]
        with self.assertRaisesRegex(ValueError, "conflicts"):
            Take(t)
        for change in [
            dict(spin=dict(axis=[0, 0, 0], turns=1)),
            dict(spin=dict(axis=[1, 2, 1], turns=4)),
            dict(spin=dict(axis=[0, 1, 0], turns=True)),
            dict(turns=[1, 0, 0]),
        ]:
            t = self.relay(1)
            t["props"]["ball"]["flights"][0].update(change)
            with self.assertRaises(ValueError):
                Take(t)

    @staticmethod
    def relay(turns):
        return dict(
            name="Relay",
            frames=16,
            fps=30,
            cadence="smooth",
            actors={
                "One": {"keys": {"1": {"right_arm": [110, 12]}, "12": {"right_arm": [153, 9]}}},
                "Two": {
                    "at": [0, 8, 0, 180],
                    "keys": {
                        "1": {"left_arm": [60, 5]},
                        "13": {"left_arm": [93, 13]},
                        "16": {"left_arm": [65, 8]},
                    },
                },
            },
            props={
                "ball": dict(
                    shape="sphere",
                    size=[0.6] * 3,
                    mounts=[
                        {
                            "part": "One.right_arm",
                            "from": 1,
                            "to": 3,
                            "offset": [0, 0, -0.3],
                            "rotate": [4, 22, -8],
                        },
                        {"part": "Two.left_arm", "from": 13, "to": 16, "offset": [0, 0, -0.3]},
                    ],
                    flights=[
                        {
                            "from": 3,
                            "to": 13,
                            "height": 1.3,
                            "spin": {"axis": [0, 2, 0], "turns": turns},
                        }
                    ],
                )
            },
            beats=[{"frame": 3, "read": "Release."}, {"frame": 13, "read": "Catch."}],
            checks=[
                {
                    "kind": "spin",
                    "from": 3,
                    "to": 13,
                    "axis": [0, -1 if turns < 0 else 1, 0],
                    "target": "ball",
                    "min": max(0, 36 * abs(turns) - 0.01),
                    "max": 36 * abs(turns) + 0.01,
                    "wobble": 0.01,
                }
            ],
        )

    def test_fast_insert_stays_in_frame_without_changing_flight(self):
        from scene_views import cameras
        from space import project

        raw = self.relay(1)
        original = Take(raw)
        aim = dict(
            target="ball",
            lock=True,
            height=1.28,
            anchor=[0.43, 0.54],
            pitch=24,
            yaw=-28,
            roll=4,
            pan=35,
        )
        shot = dict(frame=1, end=16, label="Across", aim=aim)
        raw["shots"] = cameras(original, [shot])
        staged = Take(raw)
        for i, (camera, fov) in enumerate(staged.camera):
            centre = staged.pose("ball", i)
            np.testing.assert_allclose(centre, original.pose("ball", i))
            np.testing.assert_allclose(
                project(camera, fov, staged.aspect, centre)[:2], aim["anchor"], atol=1e-6
            )
        for change in [dict(lock=1), dict(follow=0.5)]:
            with self.assertRaises(ValueError):
                cameras(original, [dict(shot, aim=aim | change)])

    def test_inline_beat_uses_source_clock_and_retains_declared_event(self):
        self.data["beats"].pop(0)
        shot = self.data["shots"][0]
        shot.pop("label")
        shot["beat"] = {"who": "Guide", "what": "Notice the light", "frame": 2, "event": "Notice"}
        movie = self.direct()
        self.assertEqual(movie["shots"][0]["label"], "Notice the light")
        self.assertEqual([b["frame"] for b in movie["beats"]], [2, 3, 5])
        self.assertEqual(movie["events"]["2"], ["Notice"])
        self.assertIn(shot["read"], movie["beats"][0]["read"])
        self.assertEqual(read(self.out / "observations/scene.json"), self.data)

    def test_inline_beat_cannot_cross_a_cut(self):
        self.data["shots"][0]["beat"] = {"who": "Guide", "what": "Notice", "frame": 3}
        with self.assertRaisesRegex(ValueError, "inside its shot"):
            self.direct()

    def test_cast_can_compose_a_close_up_insert_and_return(self):
        import math

        for shot in self.data["shots"]:
            shot["aim"] = dict(height="measure", match=0.075)
        movie = self.direct()
        heights = []
        for shot in movie["shots"]:
            row = np.asarray(shot["keys"][str(shot["frame"])])
            heights.append(
                np.linalg.norm(row[:3] - row[3:6]) * 2 * math.tan(math.radians(row[6] / 2))
            )
        self.assertTrue(1.4 < heights[0] < 2.0)
        self.assertAlmostEqual(heights[1], 1.8, delta=0.025)
        self.assertTrue(7.7 < heights[2] < 8.2)
        notes = read(self.out / "observations/report.json")["notes"]
        self.assertTrue(any("frames Guide.head " in row for row in notes))
        self.assertTrue(any("frames ball " in row for row in notes))
        self.assertTrue(any("frames Visitor " in row for row in notes))

    def test_fit_preserves_lens_intent_and_uses_one_vote_per_drawing(self):
        from scene_views import cameras
        from space import camera, project
        from framing import bounds

        t = Take(self.relay(1))
        a = dict(
            target="ball",
            pan=22,
            lock=True,
            pitch=17,
            yaw=-42,
            dolly=-0.19,
            fov=28,
            roll=7,
            height=2.7,
        )
        shot = dict(frame=1, end=16, label="Incoming", aim=a)
        gold = cameras(t, [shot])[0]["keys"]
        marks = []
        for f in [1, 6, 10, 13, 16]:
            view, fov = camera(np.array(gold[str(f)]))
            uv = project(view, fov, t.aspect, bounds(t, "ball", f - 1))[:, :2]
            lo, hi = uv.min(0), uv.max(0)
            if f == 1:
                lo[0] = 0.0
            if f == 6:
                hi = lo + (hi - lo) * 0.5
            marks.append(dict(who="ball", frame=f, box=[*lo, *hi]))
        notes = []
        recovered = cameras(t, [dict(shot, aim=dict(a, height="measure"))], marks, notes)[0]["keys"]
        self.assertEqual(set(gold), set(recovered))
        np.testing.assert_allclose(
            list(gold.values()), list(recovered.values()), rtol=0, atol=0.001
        )
        self.assertTrue(any("disagree" in msg for msg in notes))

    def test_loose_crops_and_inferred_points_never_size_the_picture(self):
        from scene_views import cameras

        t = Take(self.relay(1))
        shot = dict(
            frame=1,
            end=16,
            label="Reaction",
            aim={"height": "measure"},
            cast=dict(One="face", Two="out", ball="out"),
        )
        marks = [
            dict(frame=3, who="One", head_box=[0, 0, 1, 1]),
            dict(
                frame=4,
                who="One",
                box=[0.3, 0.4, 0.5, 0.6],
                inferred=dict(neck=[0.4, 0.2], hip=[0.4, 0.8]),
            ),
            dict(frame=6, who="Two", head_box=[0.2, 0.2, 0.5, 0.35]),
        ]
        with self.assertRaisesRegex(ValueError, "no measurable span"):
            cameras(t, [shot], marks)
        for state in ["out", "hidden", "partial", "inset", "detail"]:
            with (
                self.subTest(state=state),
                self.assertRaisesRegex(ValueError, "explicit aim target"),
            ):
                cameras(t, [dict(shot, cast=dict(One=state, ball="out"))], marks)
        face = [dict(frame=4, who="One", head_box=[0.22, 0, 0.78, 1.0])]
        keys = cameras(t, [shot], face)
        self.assertEqual(set(keys[0]["keys"]), {"1", "16"})
        with self.assertRaisesRegex(ValueError, "second automatic fit"):
            cameras(t, [dict(shot, fit=["One"])], face)

    def test_measured_full_figure_is_separate_from_detector_crop(self):
        from scene_views import cameras, outline
        from space import camera, project

        t = Take(self.relay(1))
        shot = dict(
            frame=1,
            end=16,
            label="Body",
            cast={"One": "body"},
            aim={"height": "measure", "match": 0.08},
        )
        room = dict(shot, aim={"height": 8.2, "target": "One"})
        key = cameras(t, [room])[0]["keys"]["1"]
        view, fov = camera(np.asarray(key))
        uv = project(view, fov, t.aspect, outline(t, "One", 0))[:, :2]
        delta = np.array([0.04, -0.02])
        box = np.r_[uv.min(0) + delta, uv.max(0) + delta]
        mark = dict(frame=1, who="One", body_box=box.tolist(), box=[0.0, 0.0, 0.22, 0.23])
        row = cameras(t, [shot], [mark])[0]["keys"]["1"]
        v, angle = camera(np.asarray(row))
        check = project(v, angle, t.aspect, outline(t, "One", 0))[:, :2]
        np.testing.assert_allclose(np.r_[check.min(0), check.max(0)], box, atol=0.004)
        self.data["marks"][0]["body_box"] = [0.3, 0.3, 0.5, 0.5]
        with self.assertRaisesRegex(ValueError, "full silhouette"):
            self.direct()

    def test_aim_reads_the_visible_axis_once_and_preserves_motion(self):
        from scene_views import cameras
        from space import project

        raw = self.relay(1)
        t = Take(raw)
        aim = dict(target="One.head", height=1.7, anchor=[0.5, 0.51], roll=-12, match=0.04)
        shot = dict(frame=1, end=16, label="Tight", aim=aim)
        marks = [
            dict(frame=1, who="One", head_box=[0.10, 0, 0.64, 1.0]),
            dict(frame=3, who="One", head_box=[0.12, 0, 0.65, 0.92]),
            dict(frame=5, who="One", head_box=[0.42, 0, 0.99, 1.0]),
            dict(frame=1, who="Two", head_box=[0.02, 0.1, 0.45, 0.22]),
            dict(frame=17, who="One", head_box=[0.35, 0.20, 0.55, 0.48]),
        ]
        notes = []
        raw["shots"] = cameras(t, [shot], marks, notes)
        aligned = Take(raw)
        self.assertIn("shift limit", notes[0])
        self.assertEqual(len(raw["shots"][0]["keys"]), 2)
        for i, (cam, fov) in enumerate(aligned.camera):
            point = t.pose("One.head", i, False)
            xy = project(cam, fov, t.aspect, point)
            np.testing.assert_allclose(xy[:2], [0.46, 0.51], atol=2e-6)
            np.testing.assert_allclose(aligned.pose("One.right_arm", i), t.pose("One.right_arm", i))
        for invalid in [
            dict(frame=1, who="One", box=[0.2, 0.2, 0.4, 0.5]),
            dict(frame=3, who="One", head_box=[0.0, 0.0, 1.0, 1.0]),
            dict(frame=3, who="One", inferred={"neck": [0.2, 0.1], "hip": [0.2, 0.7]}),
        ]:
            with self.assertRaisesRegex(ValueError, "no usable aim marks"):
                cameras(t, [shot], [invalid])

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
