"""Render the actual keyed rig in a disposable, freshly generated scene."""

from pathlib import Path
import json
import sys
import numpy as np


def verify(root, request):
    """Do not show a render from a different rig, clock or version of the take."""
    from playback_probe import measure

    actual = measure(request["role"], request["frames"], request["classic"])
    with np.load(root / "played.npz", allow_pickle=False) as f:
        for key, v in actual.items():
            if (
                key not in f
                or f[key].shape != np.shape(v)
                or not np.allclose(v, f[key], atol=0.00015, rtol=0)
            ):
                raise ValueError(f"The reloaded Blender scene changed {key}. Rebuild the draft.")


def subjects(sc, role, classic):
    from playback_probe import PARTS

    if classic:
        import rig

        return [rig.mesh(role, part) for part in PARTS]
    from native import native_surfaces
    from space import LABEL

    bases = {o["r6_part"]: o for o in sc.objects if o.get("r6_role") == role}
    return [native_surfaces(bases)[LABEL[part]] for part in PARTS]


def configure(sc, request):
    import bpy
    from mathutils import Matrix

    # Temporary object colours show the actor's right and left. Do not
    # modify the mesh, assigned materials or source .blend.
    colors = (
        (0.070, 0.307, 0.591),
        (0.92, 0.63, 0.11),
        (0.854, 0.116, 0.059),
        (0.023, 0.572, 0.592),
        (0.572, 0.191, 0.043),
        (0.066, 0.345, 0.133),
    )
    for o, colour in zip(subjects(sc, request["role"], request["classic"]), colors):
        if o.hide_render:
            raise ValueError("The actor must be visible")
        o.color = (*colour, 1.0)
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.use_persistent_data = True
    sc.render.use_compositing = False
    sc.render.use_sequencer = False
    sc.render.film_transparent = False
    sc.render.use_file_extension = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.compression = 10
    sc.render.resolution_percentage = max(
        1, min(100, round(100 * min(720 / sc.render.resolution_x, 442 / sc.render.resolution_y)))
    )
    sc.display.render_aa = "FXAA"
    shade = sc.display.shading
    shade.color_type = "OBJECT"
    shade.light = "STUDIO"
    shade.show_cavity = True
    shade.cavity_type = "WORLD"
    shade.show_object_outline = True
    shade.background_type = "WORLD"
    sc.view_settings.view_transform = "Standard"
    if sc.world is None:
        sc.world = bpy.data.worlds.new("Review")
    sc.world.color = (0.039, 0.048, 0.065)
    # A second, fixed orthographic view reveals depth exchanges and planted
    # feet. Its position and scale are shared by the original and trial.
    view = bpy.data.cameras.new("Review profile")
    view.type = "ORTHO"
    view.ortho_scale = request["side_width"]
    view.clip_end = 10000.0
    side = bpy.data.objects.new("Review profile", view)
    sc.collection.objects.link(side)
    side.matrix_world = Matrix(request["side_camera"])
    return side


def run(root):
    import bpy

    if not bpy.app.background:
        raise ValueError("Use a disposable Blender process")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    request = json.loads((root / "watch.json").read_text())
    verify(root, request)
    out = root / "plates"
    out.mkdir()
    sc = bpy.context.scene
    side = configure(sc, request)
    follow = set(request["focus"])
    shots = sorted(follow | set(range(0, 4 * request["frames"], 4)))
    for view, ticks in [("shot", shots), ("side", sorted(follow))]:
        if view == "side":
            # Clear the binding only after the complete delivery camera pass.
            for marker in sc.timeline_markers:
                if marker.camera is not None:
                    marker.camera = None
            sc.camera = side
        for tick in ticks:
            f, s = divmod(tick, 4)
            sc.frame_set(f + 1, subframe=s / 4)
            cam = sc.camera
            sc.render.filepath = str(out / f"{view}-{tick:06d}.png")
            bpy.ops.render.render(write_still=True)
            if sc.camera != cam or (view == "side" and cam != side):
                raise ValueError("The review camera changed while rendering")
            if sc.frame_current != f + 1 or sc.frame_subframe != s / 4:
                raise ValueError("The evaluation clock moved")
    print("Finished verified Blender pictures", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
