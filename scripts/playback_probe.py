"""Read the actual six block centres and lens, including held and interpolated frames."""

from pathlib import Path
import math
import numpy as np

PARTS = ("torso", "head", "right_arm", "left_arm", "right_leg", "left_leg")


def measure(role, frames, classic=False, divisions=4):
    import bpy

    if not bpy.app.background:
        raise ValueError("Use a disposable background Blender process")
    sc = bpy.context.scene
    if sc.frame_start != 1 or sc.frame_end != frames:
        raise ValueError("The delivery clock changed")
    if classic:
        import rig

        def body(dg):
            return [np.array(rig.part(role, part)) for part in PARTS]
    else:
        from native import native_surfaces, surface_pose
        from space import LABEL

        centers = {o["r6_part"]: o for o in sc.objects if o.get("r6_role") == role}
        if set(centers) != set(LABEL.values()):
            raise ValueError("Expected six labelled R6 centres")
        surfaces = native_surfaces(centers)

        def body(dg):
            values = []
            for part in PARTS:
                label = LABEL[part]
                q = np.array(centers[label].evaluated_get(dg).matrix_world)
                if surfaces:
                    visible = np.array(surface_pose(surfaces[label].evaluated_get(dg), label))
                    if np.max(np.abs(visible - q)) > 0.00015:
                        raise ValueError("Visible surface moved off its control")
                    q = visible
                values.append(q)
            return values

    poses, lens, fov = [], [], []
    for i in range((frames - 1) * divisions + 1):
        f, sub = divmod(i, divisions)
        sc.frame_set(f + 1, subframe=sub / divisions)
        dg = bpy.context.evaluated_depsgraph_get()
        camera = sc.camera.evaluated_get(dg)
        if (
            camera.data.type != "PERSP"
            or max(abs(camera.data.shift_x), abs(camera.data.shift_y)) > 1.0e-6
        ):
            raise ValueError("Use a centered perspective reference camera")
        corners = camera.data.view_frame(scene=sc)
        angle = math.degrees(2.0 * math.atan(max(abs(p.y / p.z) for p in corners)))
        poses.append(body(dg))
        lens.append(np.array(camera.matrix_world))
        fov.append(angle)
    sc.frame_set(1)
    size = sc.render
    aspect = size.resolution_x * size.pixel_aspect_x / (size.resolution_y * size.pixel_aspect_y)
    result = dict(
        poses=np.asarray(poses),
        lens=np.asarray(lens),
        fov=np.asarray(fov),
        aspect=aspect,
        divisions=divisions,
        fps=sc.render.fps / sc.render.fps_base,
    )
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Non-finite pose in Blender")
    for array in [result["poses"], result["lens"]]:
        rot = array[..., :3, :3]
        if (
            np.max(np.abs(rot.swapaxes(-1, -2) @ rot - np.eye(3))) > 3.0e-5
            or np.min(np.linalg.det(rot)) < 0.99996
        ):
            raise ValueError("A played block or camera was stretched or reflected")
    return result


def store(folder, role, count, classic=False):
    path = Path(folder) / "played.npz"
    np.savez_compressed(path, **measure(role, count, classic))
    return path


def run(folder):
    """The parent has just authored this one temporary candidate."""

    import bpy
    import json
    import sys

    if not bpy.app.background:
        raise ValueError("Playback needs a disposable process")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    request = json.loads((folder / "probe.json").read_text())
    role = request["role"]
    count = request["frames"]
    classic = request["classic"]
    if classic:
        # Only use the scene emitted by the local Classic adapter from fresh
        # numeric keys. Do not import modules from a supplied study.
        import rig
        import shot
        import importlib.util

        spec = importlib.util.spec_from_file_location("r6_probe_scene", folder / "scene.py")
        scene = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scene)
        rig.validate([role])
        scene.build()
        rig.tidy(shot.cuts())
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / "played.blend"), compress=True)
    else:
        from blender_scene import build

        build(folder, 960, 1)
    store(folder, role, count, classic)


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
