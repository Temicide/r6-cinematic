"""Local human observations for an R6 performer. No automatic downloads or external requests."""

import math
from pathlib import Path

import cv2
import numpy as np

from landmarks import CHAINS, VIEW, centre, inside, projected

# Pose Landmarker indices. Ears give a head centre even when the nose points forward.
PAIRS = {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27}


def performer(screen, world, aspect, view, box):
    """Read one detector response. Keep the actual measured screen positions separate from depth."""
    uv = {}
    camera = {}
    weights = {}
    if len(screen) != 33 or len(world) != 33:
        return None, "incomplete human landmarks"

    def use(name, i, minimum=0.45):
        p, q = screen[i], world[i]
        pixel = np.array([p.x, p.y])
        xyz = np.array([q.x, -q.y, -q.z])
        confidence = min(float(p.visibility or 0), float(p.presence or 0))
        if (
            not np.isfinite(np.r_[pixel, xyz, confidence]).all()
            or not inside(pixel, [0, 0, 1, 1])
            or confidence < minimum
        ):
            return
        uv[name], camera[name], weights[name] = pixel, xyz, confidence

    for key, i in PAIRS.items():
        use("left_" + key, i)
        use("right_" + key, i + 1)
    use("nose", 0)
    use("left_ear", 7, 0.30)
    use("right_ear", 8, 0.30)
    for p in (uv, camera):
        centre(p)
        if {"left_ear", "right_ear"} <= p.keys():
            p["head"] = (p["left_ear"] + p["right_ear"]) * 0.5
        p.pop("left_ear", None)
        p.pop("right_ear", None)
    if not {"hip", "neck"} <= uv.keys() or not inside(uv["hip"], box):
        return None, "no full human torso in selection"
    height = np.linalg.norm((uv["neck"] - uv["hip"]) * [aspect, 1])
    if height < 0.065:
        return None, "human torso too small or foreshortened"
    # Infer the camera from the pelvis. A passing arm can turn the upper chest
    # by much more than the camera actually moves.
    axis = camera["right_hip"] - camera["left_hip"]
    yaw = math.degrees(math.atan2(axis[2], -axis[0]))
    if np.linalg.norm(axis[[0, 2]]) < 0.055 and view == "auto":
        return None, "unresolved camera side"
    if view != "auto":
        if abs((VIEW[view] - yaw + 180) % 360 - 180) > 90:
            return None, "human depth side disagrees with selected camera"
        yaw = VIEW[view]
    right, back = projected(yaw)
    up = np.cross(back, right)
    # Scale depth using both upper and lower pairs in the image. The pixel
    # positions survive a cropped or non-square video and never move to fit bones.
    scale = []
    for a, b in [
        ("hip", "neck"),
        *((k[0], k[1]) for k in CHAINS.values()),
        *((k[1], k[2]) for k in CHAINS.values()),
    ]:
        if a in uv and b in uv:
            dx = np.linalg.norm((uv[b] - uv[a]) * [aspect, 1])
            dy = np.linalg.norm((camera[b] - camera[a])[:2])
            if dy > 0.10 and dx > height * 0.20:
                scale.append(dx / dy)
    if not scale:
        return None, "ambiguous depth scale"
    size = float(np.median(scale))
    xyz = {}
    for name, v in uv.items():
        x, y = (v - uv["hip"]) * [aspect, -1]
        z = (camera[name][2] - camera["hip"][2]) * size
        xyz[name] = right * x + up * y + back * z
    return dict(
        uv=uv,
        xyz=xyz,
        angle=(yaw, 0.0),
        rigid=set(),
        method="3d",
        detector="mediapipe",
        confidence={k: round(v, 4) for k, v in weights.items() if k in uv},
    ), None


def read_people(model, paths, order, camera, box, cuts=(1,), *, locked_fps=None):
    path = Path(model).expanduser()
    if path.is_file() and path.suffix.lower() == ".onnx":
        from wholebody import session, observe

        return observe(session(path), paths, order, camera, box, cuts, locked_fps=locked_fps)
    if not path.is_file() or path.suffix.lower() != ".task":
        raise ValueError("--human-model needs an RTMW-x .onnx, a MediaPipe .task, or vision")
    try:
        import mediapipe as mp
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Install mediapipe in the active Python environment or supply --marks."
        ) from exc
    try:
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path.resolve())), num_poses=4
        )
        detector = vision.PoseLandmarker.create_from_options(options)
    except (AttributeError, RuntimeError, ValueError, OSError) as exc:
        raise ValueError(f"Cannot initialise the local MediaPipe Pose Landmarker. {exc}") from exc
    observations = {}
    with detector:
        for f in order:
            image = cv2.imread(str(paths[f]))
            if image is None:
                raise ValueError(f"Cannot open study frame {f}")
            rgb = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )
            result = detector.detect(rgb)
            choices = []
            reason = "no human figure"
            for screen, world in zip(result.pose_landmarks, result.pose_world_landmarks):
                d, reason = performer(
                    screen,
                    world,
                    image.shape[1] / image.shape[0],
                    camera(f),
                    box[f] if isinstance(box, dict) else box,
                )
                if d is not None:
                    choices.append(d)
            if len(choices) > 1:
                observations[f] = (None, "multiple actors in the selection")
            elif choices:
                observations[f] = (choices[0], None)
            else:
                observations[f] = (None, reason)
    return observations
