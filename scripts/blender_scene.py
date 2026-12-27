"""Build an editable FK armature in a new Blender background process. Never resets a live window."""
# ruff: noqa: E402
# Resolve sibling modules in the isolated Blender or test process before importing them.

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from atelier import build_stage
from native import REST, blocks, native_surfaces, surface_pose
from space import LABEL, unpack, unroblox, inverse, mix
from take import Take, load, sub_pose, write
from blender_curves import Guide

T = Matrix.Translation


def curves(o):
    data = o.animation_data
    if not data or not data.action:
        return []
    action = data.action
    if hasattr(action, "layers") and len(action.layers):
        bag = action.layers[0].strips[0].channelbag(data.action_slot)
        return list(bag.fcurves)
    return list(action.fcurves)


def polish(obj, steps):
    for c in curves(obj):
        keys = c.keyframe_points
        for i, k in enumerate(keys):
            local_step = not any(
                k in c.data_path for k in ('pose.bones["Root"]', 'pose.bones["HumanoidRootPart"]')
            )
            switch = c.data_path.endswith(".influence")
            if switch or (local_step and round(k.co.x) in steps):
                k.interpolation = "CONSTANT"
                k.handle_left_type = k.handle_right_type = "VECTOR"
            else:
                k.interpolation = "BEZIER"
                k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
                # Do not let the other side of a cut pull this shot.
                if i and keys[i - 1].interpolation == "CONSTANT":
                    k.handle_right_type = "VECTOR"
                if i + 1 < len(keys) and local_step and round(keys[i + 1].co.x) in steps:
                    k.handle_right_type = "VECTOR"
        c.update()


def put(o, m, f, prev):
    pos, q, scale = m.decompose()
    if prev is not None and q.dot(prev) < 0:
        q = -q
    o.rotation_mode = "QUATERNION"
    o.location = pos
    o.rotation_quaternion = q
    o.keyframe_insert("location", frame=f)
    o.keyframe_insert("rotation_quaternion", frame=f)
    return q.copy()


def target(label, matrix, parent=None, shape="CUBE"):
    o = bpy.data.objects.new(label, None)
    bpy.context.collection.objects.link(o)
    o.empty_display_type = shape
    o.empty_display_size = 0.19
    o.show_in_front = True
    o.hide_render = True
    if parent is not None:
        o.parent = parent
    o.matrix_basis = matrix
    return o


def constrain_range(obj, controller, a, b, count, release=False):
    """Match a world-space target over a closed exposure range, with no drift before a switch."""
    c = obj.constraints.new("COPY_TRANSFORMS")
    c.name = controller.name
    c.target = controller
    c.target_space = "WORLD"
    c.owner_space = "WORLD"
    if a == 1 and b == count:
        return
    for f, v in ((1, 0), (a, 1), (b + (0.01 if release else 1), 0)):
        if f > count:
            continue
        c.influence = v
        c.keyframe_insert("influence", frame=f)


def supports(t, name, rig, rest):
    actor = t.actors[name]
    planted = [(p, 1, t.n, m) for p, m in actor.fixed.items()]
    planted.extend((p, a, b, m) for p, a, b, m, _ in actor.plants if (p, a) not in actor.rolling)
    for p, a, b, m in planted:
        label = LABEL[p]
        space = Matrix(m.tolist()) @ T(-Vector(REST[label])) @ rest[label]
        pin = target(f"{name} / Plant {label} {a}-{b}", space, rig)
        constrain_range(rig.pose.bones[label], pin, a, b, t.n, release=True)


def make_rig(name, desc, t):
    bpy.ops.object.select_all(action="DESELECT")
    rig, surfaces = blocks(name, REST)
    rig["r6_id"] = name
    root_name = rig.get("r6_root", "Root")
    arm = rig.data
    arm.display_type = "STICK"
    rig.show_in_front = True
    rest = {k: v.matrix_local.copy() for k, v in arm.bones.items()}
    bases = {}
    for p, pos in REST.items():
        obj = target(name + " / Centre " + p, Matrix.Identity(4))
        obj["r6_role"], obj["r6_part"] = name, p
        obj.hide_select = True
        obj.empty_display_size = 0.025
        surfaces[p].parent = obj
        surfaces[p].matrix_parent_inverse = Matrix.Identity(4)
        obj.parent = rig
        obj.parent_type = "BONE"
        obj.parent_bone = p
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_basis = (rest[p] @ T((0, arm.bones[p].length, 0))).inverted() @ T(pos)
        bases[p] = obj

    def channels(row, origin):
        root = Matrix(origin.tolist()) @ T((0, 0, -3))
        mats = {root_name: root @ rest[root_name]}
        for key, matrix in row.items():
            p = LABEL[key]
            mats[p] = Matrix(matrix.tolist()) @ T(-Vector(REST[p])) @ rest[p]
        local = {}
        for p, m in mats.items():
            parent = rig.pose.bones[p].parent
            local[p] = (
                rest[p].inverted() @ m
                if parent is None
                else rest[p].inverted() @ rest[parent.name] @ mats[parent.name].inverted() @ m
            )
        return local

    prev, guide = {}, Guide()
    rows, roots = t.poses[name], t.roots[name]
    for i in range(t.n + int(t.loop)):
        if i == t.n:
            # Supply a virtual next first key without extending the movie.
            origin = t.origins[name][-1]
            travel = origin @ inverse(roots[0])
            row = {p: travel @ m for p, m in rows[0].items()}
        else:
            origin = roots[i]
            row = rows[i] if desc["source"][i] == i + 1 else {}
        for p, m in channels(row, origin).items():
            bone = rig.pose.bones[p]
            prev[p] = put(bone, m, i + 1, prev.get(p))
        if i >= t.n - int(not t.loop):
            continue
        samples = []
        for u in (0.25, 0.5, 0.75):
            if desc["step"][i]:
                end = roots[i + 1] if i + 1 < t.n else t.origins[name][-1]
                samples.append(channels({}, mix(origin, end, u)))
            else:
                samples.append(channels(*sub_pose(t, name, i, u)))
        for p in samples[0]:
            prefix = rig.pose.bones[p].path_from_id() + "."
            guide.transform(prefix, i + 1, [s[p] for s in samples], prev[p])
    supports(t, name, rig, rest)
    polish(rig, {i + 1 for i, v in enumerate(desc["step"]) if v})
    guide.apply(curves(rig))
    rig.animation_data.action.name = name + " / " + t.name
    return rig, bases


def cameras(sc, d, t):
    """One independent Blender camera per edit. A cut has no interpolated flight."""
    for index, shot in enumerate(t.shots):
        start = shot["frame"]
        last = t.shots[index + 1]["frame"] - 1 if index + 1 < len(t.shots) else t.n
        label = f"Shot {index + 1:02d}  {shot.get('label', '')}".strip()
        data = bpy.data.cameras.new(label + " Lens")
        data.sensor_fit = "VERTICAL"
        data.sensor_height, data.clip_start, data.clip_end = 36, 0.03, 500
        cam = bpy.data.objects.new(label, data)
        bpy.context.collection.objects.link(cam)
        cam["r6_shot"] = start
        mark = sc.timeline_markers.new(label, frame=start)
        mark.camera = cam
        if index == 0:
            sc.camera = cam
        guide = Guide()
        prev = None
        for f in range(start, last + 1):
            v = d["lens"][f - 1]
            prev = put(cam, Matrix(unroblox(unpack(v[:12]), True).tolist()), f, prev)
            data.lens = 18 / math.tan(math.radians(v[12] * 0.5))
            data.keyframe_insert("lens", frame=f)
            if f < last:
                sub = [t.optical(f - 1, q) for q in (1, 2, 3)]
                guide.transform("", f, [Matrix(m.tolist()) for m, _ in sub], prev)
                guide.put("lens", f, [[18 / math.tan(math.radians(v / 2))] for _, v in sub])
        polish(cam, set())
        polish(data, set())
        guide.apply(curves(cam) + curves(data))
    sc.frame_set(1)


def make_prop(label, p, d, t, objects):
    # A transform is sufficient for handoff, flight and export. Use a mapped
    # project object for a photographed prop. Never invent its geometry here.
    kind = "SPHERE" if p["shape"] == "sphere" else "CUBE"
    obj = target("Prop / " + label, Matrix.Identity(4), shape=kind)
    obj.empty_display_size = max(p["size"]) * 0.5
    obj["r6_prop"] = label
    obj["r6_dimensions"] = p["size"]
    prev = None
    steps = set()
    guide = Guide()
    previous = None
    # Author one extra transform for a loop. The underlying free track remains
    # editable even when the grip constraint takes over on a held interval.
    track = [unroblox(unpack(v)) for v in p["poses"]]
    if t.loop:
        track.append(t.sample(t.n)[1][label])
    for f, world in enumerate(track, 1):
        if previous is not None and f - 1 not in steps:
            guide.transform(
                "", f - 1, [Matrix(mix(previous, world, u)) for u in (0.25, 0.5, 0.75)], prev
            )
        prev = put(obj, Matrix(world), f, prev)
        previous = world
        hold = p["mount"].get(str(f))
        if hold and f not in t.air[label] and d["actors"][hold[0]]["step"][f - 1]:
            steps.add(f)
    # Each local grip is parented to the real six-part mesh. Keep a free-flight track
    # underneath. Editing an arm now carries its prop through the exact transfer tick.
    for mount in t.props[label].get("mounts", []):
        a = mount.get("from", 1)
        b = mount.get("to", a)
        r, k, offset = p["mount"][str(a)]
        local = Matrix(unroblox(unpack(offset)).tolist())
        grip = target(f"{label} / Grip {r} {k} {a}-{b}", local, objects[r][k], "PLAIN_AXES")
        # A new owner or a free prop must start moving immediately after the
        # last drawing. Only a held exposure keeps following the old hand.
        release = b not in steps
        nxt = 1 if b == t.n and t.loop else b + 1
        next_hold = t.holds[label].get(nxt)
        if (
            b not in steps
            and b not in t.air[label]
            and next_hold
            and next_hold["part"] == mount["part"]
        ):
            other = Matrix(unroblox(unpack(p["mount"][str(nxt)][2])).tolist())
            q = put(grip, local, b, None)
            put(grip, other, b + 1, q)
            offsets = Guide()
            offsets.transform(
                "",
                b,
                [Matrix(mix(np.array(local), np.array(other), u)) for u in (0.25, 0.5, 0.75)],
                q,
            )
            offsets.apply(curves(grip))
            # Releasing after b on this interval would lose the hand's motion.
            release = False
        constrain_range(obj, grip, a, b, t.n + int(t.loop), release)
    polish(obj, steps)
    # Blender's automatic easing changes angular speed at a cut or release.
    # Fit quaternion channels on the same grid as the player. Free translation
    # is linear except for vertical projectile acceleration below.
    guide.rows.pop("location", None)
    guide.apply(curves(obj))
    for curve in curves(obj):
        if curve.data_path == "location":
            for key in curve.keyframe_points:
                if key.interpolation != "CONSTANT":
                    key.interpolation = "LINEAR"
            curve.update()
        if curve.data_path != "location" or curve.array_index != 2:
            continue
        keys = curve.keyframe_points
        for f, accel in t.air[label].items():
            # One-third time handles reproduce the parabola between delivery ticks.
            left, right = keys[f - 1], keys[f]
            y, z = left.co.y, right.co.y
            left.interpolation = "BEZIER"
            left.handle_right_type = right.handle_left_type = "FREE"
            left.handle_right = (f + 1 / 3, y + (z - y + accel) / 3)
            right.handle_left = (f + 2 / 3, z - (z - y - accel) / 3)
        curve.update()
    return obj


def validate(sc, t, objects, props, *, diagnostic=False):
    largest = 0.0
    surfaces = {r: native_surfaces(bases) for r, bases in objects.items()}
    for i in range(t.n):
        sc.frame_set(i + 1)

        def compare(obj, target, actual=None):
            nonlocal largest
            diff = np.max(abs(np.array(obj.matrix_world if actual is None else actual) - target))
            if diff > 0.00015:
                raise ValueError(f"{obj.name} F{i + 1} differs from the source by {diff:.6f}")
            largest = max(largest, float(diff))

        for r, bases in objects.items():
            for key, label in LABEL.items():
                compare(bases[label], t.poses[r][i][key])
                if r in surfaces:
                    mesh = surfaces[r][label]
                    compare(mesh, t.poses[r][i][key], surface_pose(mesh, label))
        for key, o in props.items():
            compare(o, t.objects[key][i])
        compare(sc.camera, t.camera[i][0])
        if abs(math.degrees(sc.camera.data.angle_y) - t.camera[i][1]) > 0.003:
            raise ValueError("Camera field of view changed")
    # Validate the visible block surfaces between delivery frames as well.
    # The virtual loop endpoint must carry the body into its next stride.
    curve_checks = prop_checks = 0
    max_curve = max_lens = max_fov = max_prop = 0.0
    for i in range(t.n if t.loop else t.n - 1):
        for u in (0.25, 0.5, 0.75):
            sc.frame_set(i + 1, subframe=u)
            body, items, lens, fov = t.sample(i + u)
            for label, obj in props.items():
                error = float(np.max(abs(np.array(obj.matrix_world) - items[label])))
                if not math.isfinite(error) or error > 0.00025:
                    raise ValueError(
                        f"Between keys prop {label} F{i + 1 + u:g} differs by {error:.6f}"
                    )
                max_prop = max(max_prop, error)
                prop_checks += 1
            max_lens = max(max_lens, float(np.max(abs(np.array(sc.camera.matrix_world) - lens))))
            max_fov = max(max_fov, abs(math.degrees(sc.camera.data.angle_y) - fov))
            for role, row in body.items():
                for k, label in LABEL.items():
                    matrix = (
                        surface_pose(surfaces[role][label], label)
                        if role in surfaces
                        else objects[role][label].matrix_world
                    )
                    error = float(np.max(abs(np.array(matrix) - row[k])))
                    if error > 0.0005:
                        raise ValueError(
                            f"Between keys {role}.{k} F{i + 1 + u} differs by {error:.6f}"
                        )
                    curve_checks += 1
                    max_curve = max(max_curve, error)
    if max_lens > 0.0005 or max_fov > 0.003:
        raise ValueError(f"Between keys lens drift {max_lens:.6f} or {max_fov:.5f} degrees")
    grip_error = 0.0
    grip_checks = 0
    for label, mounts in t.holds.items():
        for f, owner in mounts.items():
            if f == t.n or mounts.get(f + 1) != owner:
                continue
            role, k = owner["part"].split(".")
            part = objects[role][LABEL[k]]
            expected = np.linalg.inv(t.poses[role][f - 1][k]) @ t.objects[label][f - 1]
            for fraction in (0.5, 0.875):
                sc.frame_set(f, subframe=fraction)
                relative = np.array(part.matrix_world.inverted() @ props[label].matrix_world)
                grip_error = max(grip_error, float(np.max(abs(relative - expected))))
                grip_checks += 1
    flight_error = 0.0
    for label, air in t.air.items():
        for f, k in air.items():
            for u in (0.5, 0.875):
                sc.frame_set(f, subframe=u)
                target = t.sample(f - 1 + u)[1][label]
                delta = np.array(props[label].matrix_world)[:3, 3] - target[:3, 3]
                flight_error = max(flight_error, float(np.linalg.norm(delta)))
    if flight_error > 0.00015:
        raise ValueError(f"Between-frame projectile drift {flight_error}")
    if grip_error > 0.00015:
        raise ValueError(f"Between-frame grip drift {grip_error}")
    from action_rules import sample, sizes, require

    radii = sizes(t)

    def evaluated(tick, parts, spheres):
        sc.frame_set(int(tick), subframe=tick % 1.0)
        body = {(r, k): np.array(surface_pose(surfaces[r][LABEL[k]], LABEL[k])) for r, k in parts}
        return body, {key: (np.array(props[key].matrix_world), radii[key]) for key in spheres}

    world = sample(t.data.get("checks", []), 1, t.n, evaluated)
    if not diagnostic:
        require(world)
    # An inspection pass must be able to show the fault. Never use it to export.
    sc.frame_set(1)
    return {
        **({"world": world} if world else {}),
        "frameCount": t.n,
        "nativeBlocks": 6 * len(surfaces),
        "visiblePoseChecks": t.n * 6 * len(surfaces),
        "maxDifference": largest,
        "betweenPoseChecks": curve_checks,
        "maxBetweenDifference": max_curve,
        "maxLensDifference": max_lens,
        "maxFovDegrees": max_fov,
        "betweenGripChecks": grip_checks,
        "maxGripDifference": grip_error,
        "betweenPropChecks": prop_checks,
        "maxPropDifference": max_prop,
        "maxFlightDifference": flight_error,
    }


def save_view(sc, arms):
    bpy.ops.object.select_all(action="DESELECT")
    lead = arms[0]
    lead.select_set(True)
    bpy.context.view_layer.objects.active = lead
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.region_3d.view_perspective = "CAMERA"
                view.overlay.show_overlays = False
                view.shading.type = "SOLID"
                view.shading.color_type = (
                    "TEXTURE" if any(a.get("r6_origin") for a in arms) else "MATERIAL"
                )
                view.shading.show_cavity = True
                view.shading.cavity_type = "BOTH"
                view.shading.light = "STUDIO"
    sc.frame_set(1)


def build(folder, width, samples, *, diagnostic=False):
    if not bpy.app.background:
        raise RuntimeError("Use a fresh Blender background process")
    sc = bpy.context.scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    t = Take(load(folder / "motion.json"))
    d = load(folder / "tracks.json")
    sc.name = t.name
    sc.frame_start = 1
    sc.frame_end = t.n
    sc.render.fps = t.fps
    sc.render.fps_base = 1
    sc.render.resolution_percentage = 100
    sc.render.resolution_x = width
    sc.render.resolution_y = 2 * round(width / t.aspect / 2)
    sc.render.engine = "BLENDER_EEVEE_NEXT" if bpy.app.version < (5, 0, 0) else "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = samples
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.compression = 20
    sc.render.filepath = "//frames/"
    sc.render.use_file_extension = True
    sc.render.use_overwrite = True
    sc["r6_schema"] = 1
    sc["r6_exposures"] = json.dumps(t.spans)
    doc = bpy.data.texts.new("Motion.json")
    doc.write((folder / "motion.json").read_text())
    build_stage(t.stage, d["backdrop"])
    objects = {}
    arms = []
    for name, desc in d["actors"].items():
        rig, blocks = make_rig(name, desc, t)
        objects[name] = blocks
        arms.append(rig)
    if any(a.get("r6_origin") for a in arms):
        # Discard unused indirect library dependencies in this isolated scene.
        bpy.data.orphans_purge(do_recursive=True)
    props = {name: make_prop(name, p, d, t, objects) for name, p in d["props"].items()}
    cameras(sc, d, t)
    for f, title, value, who in t.events:
        sc.timeline_markers.new(title, frame=f)
    bpy.context.view_layer.update()
    stats = validate(sc, t, objects, props, diagnostic=diagnostic)
    save_view(sc, arms)
    write(folder / "blender.json", stats)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / (t.name + ".blend")), compress=True)
    print("Checked Blender pose matrices", stats)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    build(Path(args[0]).resolve(), int(args[1]), int(args[2]))
