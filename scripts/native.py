"""Read the user's existing Aeresei rig. No embedded script, asset download or new geometry."""

from pathlib import Path
import hashlib
import os

REST = {
    "Torso": (0, 0, 3),
    "Head": (0, 0, 4.5),
    "Right Arm": (1.5, 0, 3),
    "Left Arm": (-1.5, 0, 3),
    "Right Leg": (0.5, 0, 1),
    "Left Leg": (-0.5, 0, 1),
}
DIGEST = "ff75c44b572d32328b62095141c6ce6255c4e9b772ee63d46d92280de1edcdc8"
# Front F, back B, left L, right R, upper and lower faces on the actual MBlocky.
FACES = ("#f6b702", "#02b757", "#0074bd", "#e2231a", "#f68802", "#00a2ff")


def template():
    choice = os.environ.get("R6_RIG")
    path = (
        Path(choice).expanduser()
        if choice
        else (
            Path.home()
            / ".codex/skills/animate-roblox-characters/assets/external"
            / "r6-ik-fk-v222/Blender R6 Rig.blend"
        )
    )
    if not path.is_file():
        raise ValueError(
            "Set R6_RIG to your original Aeresei V2.22 .blend. Use build --fast for a mesh-free colour review and game export, or --edited with an existing mapped cast."
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            "R6_RIG differs from the original V2.22 master. Use --edited with a calibrated map for an edited rig."
        )
    return path.resolve()


def blocks(name, rest):
    """Use only the premade internal FK skeleton and its six original, labelled objects.

    In this isolated working copy, expose the native seven bones for animation.
    The original master, control rig, material, UVs and vertices are never written.
    """
    import bpy
    from mathutils import Matrix
    import math

    names = [p + "_MBlocky" for p in rest]
    with bpy.data.libraries.load(str(template()), link=False) as (available, library):
        if set(names) - set(available.objects):
            raise ValueError("Incomplete R6 MBlocky body")
        library.objects = names
    meshes = dict(zip(rest, library.objects))
    rig = next(c.target for c in meshes["Torso"].constraints if c.type == "CHILD_OF")
    layer = bpy.context.collection
    layer.objects.link(rig)
    rig.hide_viewport = False
    rig.hide_set(False)
    rig.animation_data_clear()
    rig.data.animation_data_clear()
    rig.matrix_world = Matrix.Identity(4)
    rig["r6_root"] = "HumanoidRootPart"
    rig["r6_origin"] = "Aeresei V2.22 / MBlocky"
    rig.name = name + " / Controls"
    # Expose native rig FK without executing or depending on the UI/IK drivers.
    for b in rig.pose.bones:
        for c in list(b.constraints):
            b.constraints.remove(c)
        b.custom_shape = None
        b.matrix_basis = Matrix.Identity(4)
        b.lock_location = b.lock_rotation = (False, False, False)
        b.lock_scale = (True, True, True)
        b.bone.hide = b.bone.hide_select = False
        b.bone.use_inherit_rotation = True
    for c in rig.data.collections_all:
        c.is_visible = True
    for p, obj in meshes.items():
        if not any(
            c.type == "CHILD_OF" and c.target == rig and c.subtarget == p for c in obj.constraints
        ):
            raise ValueError("Unexpected rig binding for " + p)
        layer.objects.link(obj)
        obj.animation_data_clear()
        for c in list(obj.constraints):
            obj.constraints.remove(c)
        obj.hide_viewport = obj.hide_render = False
        obj.hide_set(False)
        obj.name = name + " / " + p
        obj.hide_select = True
        obj["r6_surface"] = p
        obj["r6_shape"] = shape_digest(obj)
        # The vertices already sit in Roblox rest coordinates. Attach the
        # unchanged shape underneath a centre, preserving native face labels.
        obj.matrix_basis = Matrix.Translation(tuple(-x for x in rest[p])) @ Matrix.Rotation(
            math.pi / 2, 4, "X"
        )
    return rig, meshes


def shape_digest(obj):
    """Detect edits to the native shape that would not travel with an R6 motion."""
    import numpy as np

    vertices = obj.data.vertices
    buf = np.empty(len(vertices) * 3, dtype="f")
    vertices.foreach_get("co", buf)
    return hashlib.sha256(buf.tobytes()).hexdigest()


def native_surfaces(bases):
    out = {}
    for label, parent in bases.items():
        candidates = [o for o in parent.children if o.get("r6_surface") == label]
        if len(candidates) != 1 or candidates[0].type != "MESH":
            raise ValueError(f"{parent.name} needs one original {label} mesh")
        obj = candidates[0]
        if obj.modifiers or obj.data.shape_keys or obj.hide_render:
            raise ValueError(f"Use the six visible rigid blocks. Restore {obj.name}.")
        if "r6_shape" in obj and shape_digest(obj) != obj["r6_shape"]:
            raise ValueError(f"Geometry changed on {obj.name}. Move its bone, keep the stock part.")
        out[label] = obj
    return out


def surface_pose(obj, label):
    """Get the game part frame from the actual surface, independent of its controller."""
    import math
    from mathutils import Matrix

    if obj.hide_render or any(abs(v - 1) > 1e-5 for v in obj.scale):
        raise ValueError(f"Hidden or resized original block {obj.name}")
    return (
        obj.matrix_world @ Matrix.Rotation(-math.pi / 2, 4, "X") @ Matrix.Translation(REST[label])
    )
