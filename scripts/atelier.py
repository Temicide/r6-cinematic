"""Light an existing R6 rig in a clean, geometry-free review scene."""

import math
import bpy
from mathutils import Vector


def linear(h):
    def convert(k):
        x = int(h[k : k + 2], 16) / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    return tuple(convert(k) for k in (1, 3, 5))


def lamp(title, place, target, power, width, color, shadow):
    data = bpy.data.lights.new(title, "AREA")
    data.shape = "DISK"
    data.energy = power
    data.size = width
    data.color = color
    data.use_shadow = shadow
    o = bpy.data.objects.new(title, data)
    bpy.context.collection.objects.link(o)
    o.location = place
    o.rotation_euler = (Vector(target) - Vector(place)).to_track_quat("-Z", "Y").to_euler()
    return o


def build_stage(style, layout):
    sc = bpy.context.scene
    before = set(sc.objects)
    x, y, z, yaw, extra = layout[:5]
    distance = layout[5] if len(layout) > 5 else 0
    dress(style)
    stage = bpy.data.objects.new("Review lighting", None)
    bpy.context.collection.objects.link(stage)
    stage.location = (x, y, z)
    stage.rotation_euler[2] = math.radians(yaw)
    for o in set(sc.objects) - before - {stage}:
        if o.parent:
            continue
        if o.location.y < -8 and not o.name.startswith("Seam"):
            o.location.y -= extra
        if distance and o.type == "LIGHT":
            home = o.location.x
            for f in range(sc.frame_end + 1):
                o.location.x = home + distance * (f / sc.frame_end - 0.5)
                o.keyframe_insert("location", index=0, frame=f + 1)
        o.parent = stage


def dress(style):
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new("Sky")
    if not sc.world.node_tree:
        sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    dusk = style == "dusk"
    gallery = style == "gallery"
    sky = "#24344F" if dusk else "#CADBE1" if gallery else "#8598B0"
    bg.inputs[0].default_value = (*linear(sky), 1.0)
    bg.inputs[1].default_value = 0.52 if dusk else 0.68
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    lamp("Softbox", (-5, 6, 9), (0, 0, 2.8), 1110 if dusk else 1220, 5.5, (1, 0.81, 0.63), True)
    lamp("Bounce", (5, 3, 5), (0, 0, 3), 480 if dusk else 570, 6, (0.57, 0.8, 1.0), False)
    lamp(
        "Edge",
        (3, -5, 7),
        (0, 0, 3),
        1600,
        3.8,
        (0.46, 0.83, 1.0) if dusk else (1.0, 0.72, 0.42),
        True,
    )
