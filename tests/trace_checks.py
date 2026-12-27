"""Independent lens controls for a selected arm on a directed body."""

# ruff: noqa: E402
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trace_arm import adapt, observe
from space import project
from take import Take


def control(side="right", angle=0, camera_shift=0, rate=30):
    """The projected marks come from a different performance on the same stage."""
    n = 36
    role = "Reader"
    arm = side + "_arm"
    shift = arm + "_shift"
    sign = 1 if side == "right" else -1
    first, last = 7, 30
    frames = [first, 16, 24, last]
    track = dict(who=role, via="human", channels=[arm, shift], **{"from": first, "to": last})
    board = dict(actors={role: dict(at=[0.3, 0, 0, angle])}, tracks=[track], beats=[])
    at = deepcopy(board["actors"][role])
    at["feet"] = "stand"
    rest = {arm: [3, 5, 0], shift: [0, 0, 0]}
    at["keys"] = {str(f): deepcopy(rest) for f in [5, 6, 31, 32]}
    at["keys"]["1"] = dict(lean=2)
    used = {role: {}}
    for f in frames:
        at["keys"][str(f)] = {arm: [-26, -11, 2], shift: [-0.49 * sign, 0.54, 0]}
        used[role][f] = [arm, shift]
    cameras = {}
    for f, w in [(1, -camera_shift), (n, camera_shift)]:
        yaw = np.radians(-angle + w)
        cameras[str(f)] = [float(12 * np.sin(yaw)), float(12 * np.cos(yaw)), 4, 0, 0, 2.5, 36, 0]
    assembly = dict(kind="assembly", role=role, floor=0, against=[], **{"from": 1, "to": n})
    movie = dict(
        name="Trace",
        fps=rate,
        frames=n,
        mode="scene",
        cadence="smooth",
        actors={role: at},
        aspect=1.43,
        checks=[assembly],
        shots=[dict(frame=1, label="Keep the shoulder in silhouette", keys=cameras)],
    )
    g = deepcopy(movie)
    for f, out in zip(frames, [9, 17, 13, 8]):
        g["actors"][role]["keys"][str(f)] = {arm: [4, out, 0], shift: [0, 0, 0]}
    goal = Take(g)
    trace = dict(**track, solver_offsets=[shift], frames={})
    for f in range(first, last + 1):
        m = goal.poses[role][f - 1]
        centre = m[arm][:3, 3]
        up = m[arm][:3, 2]
        spine = m["torso"][:3, 2]
        mid = m["torso"][:3, 3]
        points = [centre + up, centre, centre - up, mid + spine, mid - spine]
        xy = project(*goal.camera[f - 1], goal.aspect, points)
        keys = [side + "_" + s for s in ("shoulder", "elbow", "wrist")] + ["neck", "hip"]
        trace["frames"][str(f)] = dict(uv=dict(zip(keys, xy[:, :2].tolist())))
    return movie, Take(movie), board, used, [trace]


class TraceTests(unittest.TestCase):
    def test_independent_arms_and_moving_camera(self):
        for side, angle, move, rate in [
            ("right", 0, 0, 24),
            ("left", 32, 11, 50),
            ("right", 145, 9, 30),
        ]:
            with self.subTest(side=side, angle=angle):
                args = control(side, angle, move, rate)
                old = args[1]
                source = deepcopy(args[0])
                updated, new, records = adapt(*args)
                self.assertEqual(len(records), 1)
                probe = records[0]
                self.assertTrue(probe["kept"], probe)
                before, after = probe["before"], probe["after"]
                self.assertLess(after["mean_degrees"], 0.35 * before["mean_degrees"])
                self.assertLess(after["peak_studs_s"], 0.55 * before["peak_studs_s"])
                self.assertLess(after["peak_third_difference"], before["peak_third_difference"])
                samples = np.array(
                    [
                        new.sample(f * 0.25)[0]["Reader"][side + "_arm"]
                        for f in range((new.n - 1) * 4 + 1)
                    ]
                )
                wrist = samples[:, :3, 3] - samples[:, :3, 2]
                self.assertAlmostEqual(
                    after["peak_subframe_studs_s"],
                    float(np.linalg.norm(np.diff(wrist, axis=0), axis=1).max() * rate * 4),
                    places=4,
                )
                self.assertAlmostEqual(
                    after["peak_third_difference"],
                    float(np.linalg.norm(np.diff(wrist[::4], axis=0, n=3), axis=1).max()),
                    places=5,
                )
                self.assertEqual(source, args[0])
                self.assertEqual(source["shots"], updated["shots"])
                self.assertEqual(source["checks"], updated["checks"])
                self.assertLess(len(probe["keys"]), 12)
                for tick in np.arange(0.0, old.n - 0.99, 0.25):
                    a, b = [t.sample(tick)[0]["Reader"] for t in (old, new)]
                    for k, v in a.items():
                        if k == side + "_arm" and 5 < tick < 30:
                            continue
                        np.testing.assert_allclose(v, b[k], atol=1.0e-6)

    def test_protected_animation_wins(self):
        for tag in (
            "solver",
            "marks",
            "anchor",
            "guide",
            "event",
            "contact",
            "pin",
            "cue",
            "hold",
            "manual",
            "missing",
        ):
            with self.subTest(tag=tag):
                movie, t, board, used, traces = control()
                trace = traces[0]
                if tag == "solver":
                    trace["arm_fit"] = "solver"
                if tag == "marks":
                    trace["via"] = "marks"
                if tag == "anchor":
                    board["actors"]["Reader"]["keys"] = {"16": {"right_arm": [1, 2, 3]}}
                if tag == "guide":
                    trace["channels"].append("right_elbow")
                if tag == "event":
                    movie["events"] = {"18": ["accent"]}
                if tag == "contact":
                    movie["contacts"] = [dict(a="Reader.right_arm")]
                if tag == "pin":
                    movie["pins"] = [23]
                if tag == "cue":
                    board["actors"]["Reader"]["cues"] = [{"action": "strike"}]
                if tag == "hold":
                    for f in range(14, 22):
                        trace["frames"][str(f)] = deepcopy(trace["frames"]["13"])
                if tag == "manual":
                    board["marks"] = [
                        dict(who="Reader", frame=10, seen={"right_wrist": [0.2, 0.4]})
                    ]
                if tag == "missing":
                    for f in range(9, 25):
                        trace["frames"][str(f)]["uv"].pop("right_wrist")
                old = deepcopy(used)
                a, b, _ = adapt(movie, t, board, used, traces)
                self.assertIs(a, movie)
                self.assertIs(b, t)
                self.assertEqual(old, used)

    def test_folded_elbow_high_wrist_and_missing_interval(self):
        for key, position in [("right_elbow", [0.1, 0.22]), ("right_wrist", [0.40, 0.15])]:
            _, t, _, _, traces = control()
            traces[0]["frames"]["17"]["uv"][key] = position
            self.assertFalse(observe(t, "Reader", "right", traces[0]))
        args = control()
        for f in (13, 14):
            args[-1][0]["frames"][str(f)]["uv"].pop("right_wrist")
        _, _, attempt = adapt(*args)
        self.assertTrue(attempt[0]["kept"])
        self.assertTrue({13, 14}.isdisjoint(attempt[0]["keys"]))

    def test_masked_passage_has_no_measured_key(self):
        args = control(rate=30)
        trace = args[-1][0]
        hidden = {str(f): ["right_elbow", "right_wrist"] for f in range(12, 21)}
        for f, ks in hidden.items():
            for k in ks:
                del trace["frames"][f]["uv"][k]
        self.assertFalse(observe(args[1], "Reader", "right", trace))
        trace["declared_hidden"] = hidden
        self.assertEqual(len(observe(args[1], "Reader", "right", trace)), 15)
        _, _, changes = adapt(*args)
        self.assertTrue(changes[0]["kept"])
        kept = set(changes[0]["keys"])
        self.assertTrue({11, 21} <= kept)
        self.assertFalse(kept.intersection(range(12, 21)))

    def test_mask_records_separate_seen_and_hidden_points(self):
        from scene_sources import observations_by_role

        shots = [
            dict(frame=1, end=10, cast=dict(A="body", B="body", Lamp="detail")),
            dict(frame=11, end=14, cast=dict(A="face", B="out", Lamp="out")),
        ]
        paths = {i: None for i in range(1, 15)}
        hidden = {"from": 4, "to": 7, "who": "A", "hidden": ["right_wrist", "right_elbow"]}
        data = dict(
            marks=[dict(frame=5, who="A", seen={"left_wrist": [0.9, 0.3]}, hidden=["left_ankle"])],
            occlusions=[hidden, dict(who="Lamp", hidden=["centre"], **{"from": 2, "to": 2})],
        )

        def read():
            return observations_by_role(data, shots, ["A", "B"], ["Lamp"], 14, paths)

        original = deepcopy(data)
        result = read()
        self.assertEqual(original, data)
        self.assertEqual(
            [(z["who"], z["frame"]) for z in result],
            [("Lamp", 2), ("A", 4), ("A", 5), ("A", 6), ("A", 7)],
        )
        self.assertEqual(result[2]["hidden"], ["left_ankle", "right_elbow", "right_wrist"])
        self.assertEqual(result[2]["seen"], {"left_wrist": [0.9, 0.3]})
        for variant in (
            {"to": 11},
            {"who": "Other"},
            {"hidden": ["left_wrist"]},
            {"hidden": ["paw"]},
            {"hidden": ["left_ankle", "left_ankle"]},
            {"hidden": []},
            {"from": 8},
        ):
            data["occlusions"] = [dict(hidden, **variant)]
            with self.assertRaises(ValueError):
                read()

    def test_reject_an_unsafe_change_and_keep_the_input(self):
        args = control()
        prior = deepcopy(args[3])
        with patch("scene_plan.inspect", return_value={"issues": ["shoulder gap"]}) as inspect:
            movie, t, results = adapt(*args)
            inspect.assert_called_once()
        self.assertFalse(results[0]["kept"])
        self.assertIs(movie, args[0])
        self.assertIs(t, args[1])
        self.assertEqual(prior, args[3])


if __name__ == "__main__":
    unittest.main()
