"""Evaluate an edited R6 scene in a disposable background Blender. Original files stay untouched."""
# ruff: noqa: E402
# Resolve sibling modules in the isolated Blender or test process before importing them.

import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from space import LABEL, PARTS, inverse, mix, pack, unpack
from take import Take, load, write


def capture(p, output, mapping=None):
    import bpy
    from mathutils import Matrix

    if not bpy.app.background:
        raise RuntimeError("Use a fresh background process")
    t = Take(load(p))
    sc = bpy.context.scene
    if (
        sc.frame_start != 1
        or sc.frame_end != t.n
        or abs(sc.render.fps / sc.render.fps_base - t.fps) > 0.001
    ):
        raise ValueError(
            "Set Blender to frames 1 through the planned end and match the delivery fps"
        )
    ratio = (
        sc.render.resolution_x
        * sc.render.pixel_aspect_x
        / (sc.render.resolution_y * sc.render.pixel_aspect_y)
    )
    if abs(ratio - t.aspect) > 0.005:
        raise ValueError("The render and delivery aspects differ")
    objs = {}
    controls = {}
    props = {}

    def bind(key, o):
        if key in objs:
            raise ValueError(f"More than one object claims {key}")
        objs[key] = o

    if mapping:
        data = load(mapping)
        roots_map = data.get("roots", {})
        if not isinstance(roots_map, dict) or set(roots_map) - set(t.actors):
            raise ValueError("Map roots by actor name to a calibrated root centre.")
        for role, item in roots_map.items():
            controls[role] = sc.objects[item]
        for role, labels in data["actors"].items():
            for part, obj in labels.items():
                if part not in LABEL:
                    raise ValueError(f"Map the six part centres by label, unknown {part}")
                bind((role, LABEL[part]), sc.objects[obj])
        for p, obj in data.get("props", {}).items():
            props[p] = sc.objects[obj]
    else:
        if sc.get("r6_schema") != 1:
            raise ValueError("Use a generated .blend or specify a calibrated object map")
        for o in sc.objects:
            if "r6_role" in o:
                bind((o["r6_role"], o["r6_part"]), o)
            if "r6_prop" in o:
                if o["r6_prop"] in props:
                    raise ValueError("Duplicated prop")
                props[o["r6_prop"]] = o
            if "r6_id" in o:
                if o["r6_id"] in controls:
                    raise ValueError("Duplicated actor controls")
                controls[o["r6_id"]] = o
    expected = {(r, label) for r in t.spec for label in LABEL.values()}
    if (
        set(objs) != expected
        or set(props) != set(t.props)
        or (not mapping and set(controls) != set(t.spec))
    ):
        raise ValueError(
            f"Check mapped R6 objects. Missing {expected - set(objs)}. Extra {set(objs) - expected}."
        )
    from native import native_surfaces, surface_pose

    surfaces = {
        role: native_surfaces({p: objs[role, p] for p in LABEL.values()})
        for role, arm in controls.items()
        if not mapping and arm.get("r6_origin")
    }
    result = {"frames": [], "mapped": bool(mapping)}

    def read(f, u):
        sc.frame_set(f, subframe=u)
        dg = bpy.context.evaluated_depsgraph_get()

        def ev(o):
            return o.evaluated_get(dg)

        def rigid(m, who):
            a = np.array(m)
            if (
                not np.isfinite(a).all()
                or np.max(abs(a[:3, :3].T @ a[:3, :3] - np.eye(3))) > 2e-5
                or np.linalg.det(a[:3, :3]) < 0.99998
            ):
                raise ValueError(
                    f"Scale or shear on {who} at frame {f}. Supply rigid centre transforms in studs."
                )
            return pack(a)

        lens = ev(sc.camera)
        if lens.data.type != "PERSP" or abs(lens.data.shift_x) + abs(lens.data.shift_y) > 1e-6:
            raise ValueError("Use a centred perspective camera for Roblox")
        xy = lens.data.view_frame(scene=sc)
        fov = math.degrees(2 * math.atan(max(abs(v.y / v.z) for v in xy)))
        if not 1 <= fov <= 120:
            raise ValueError(f"Vertical FOV {fov} outside the Roblox range on {f}")
        group = {}
        roots = {}
        for role in t.spec:
            group[role] = {
                p: rigid(ev(objs[role, label]).matrix_world, role + "." + p)
                for p, label in LABEL.items()
            }
            if role in surfaces:
                for part, surface in surfaces[role].items():
                    actual = surface_pose(ev(surface), part)
                    centre = ev(objs[role, part]).matrix_world
                    drift = np.max(abs(np.array(actual) - np.array(centre)))
                    if not np.isfinite(drift) or drift > 0.00015:
                        raise ValueError(
                            f"{role}.{part} surface moved off its control at F{f}. Edit the pose bone."
                        )
            if mapping and role in controls:
                roots[role] = rigid(ev(controls[role]).matrix_world, role + ".Root")
            elif mapping:
                roots[role] = pack(mix(t.origins[role][f - 1], t.origins[role][min(f, t.n - 1)], u))
            else:
                arm = ev(controls[role])
                root = arm.get("r6_root", "Root")
                loc = (
                    arm.matrix_world
                    @ arm.pose.bones[root].matrix
                    @ arm.data.bones[root].matrix_local.inverted()
                )
                roots[role] = rigid(loc @ Matrix.Translation((0, 0, 3)), role + ".Root")
        return dict(
            poses=group,
            roots=roots,
            props={k: rigid(ev(o).matrix_world, k) for k, o in props.items()},
            camera=rigid(lens.matrix_world, "camera"),
            fov=fov,
        )

    # A Blender artist can edit a handle without moving any integer key.
    # Preserve those changes on the same subframe grid as the runtime.
    for f in range(1, t.n + 1):
        frame = read(f, 0.0)
        active = [r for r in t.spec if not t.stepped[r][f - 1]]
        lens_active = f < t.n and f + 1 not in t.cuts
        if lens_active or (active and (f < t.n or (t.loop and not mapping))):
            frame["between"] = []
            for u in (0.25, 0.5, 0.75):
                sample = read(f, u)
                part = {
                    "poses": {r: sample["poses"][r] for r in active},
                    "roots": {r: sample["roots"][r] for r in active},
                }
                if lens_active:
                    part.update(camera=sample["camera"], fov=sample["fov"])
                frame["between"].append(part)
        result["frames"].append(frame)
    # Sampling the original curves matters. A spherical prop can pass through
    # a sleeve on a handle edit without moving either neighbouring key.
    from action_rules import sample, sizes, require

    radii = sizes(t)

    def measured(tick, parts, spheres):
        row = read(int(tick), tick % 1.0)
        return (
            {(r, k): unpack(row["poses"][r][k]) for r, k in parts},
            {key: (unpack(row["props"][key])[:3, 3], radii[key]) for key in spheres},
        )

    report = sample(t.data.get("checks", []), 1, t.n, measured)
    if report:
        result["world"] = report
        require(report)
    write(output, result)
    print("Read evaluated curves from", t.n, "frames")


def apply(t, recording):
    """Keep original holds, splitting only where the Blender edit changes a presented drawing."""
    t.edited = True
    data = load(recording)
    if len(data["frames"]) != t.n:
        raise ValueError("Edited frame count differs")
    t.between, t.optics = {}, {}
    for i, row in enumerate(data["frames"]):
        for sub, sample in enumerate(row.get("between", []), 1):
            if "camera" in sample:
                t.optics[(i, sub)] = (unpack(sample["camera"]), sample["fov"])
            for role, parts in sample["poses"].items():
                t.between[(role, i, sub)] = (
                    {k: unpack(v) for k, v in parts.items()},
                    unpack(sample["roots"][role]),
                )
        for role in t.spec:
            t.poses[role][i] = {k: unpack(v) for k, v in row["poses"][role].items()}
            t.roots[role][i] = unpack(row["roots"][role])
        for p in t.props:
            t.objects[p][i] = unpack(row["props"][p])
        t.camera[i] = (unpack(row["camera"]), row["fov"])
    for r, src in t.sources.items():
        if t.loop:
            # The virtual closure is the edited opening pose on the next traversal.
            # Retain the planned displacement, even for a travelling in-place clip.
            advance = t.origins[r][-1] @ inverse(t.origins[r][0])
            t.origins[r][-1] = advance @ t.roots[r][0]
            t.raw[r][-1] = {k: advance @ m for k, m in t.poses[r][0].items()}
        last = 0
        for i in range(t.n):
            # A moving Root can carry a held drawing. Compare in root space.
            carry = t.roots[r][i] @ inverse(t.roots[r][last])
            if i + 1 == src[i] or any(
                np.max(abs(t.poses[r][i][p] - carry @ t.poses[r][last][p])) > 5e-6 for p in PARTS
            ):
                last = i
            src[i] = last + 1
        starts = [i + 1 for i, f in enumerate(src) if f == i + 1]
        t.spans[r] = [[a, b - a] for a, b in zip(starts, starts[1:] + [t.n + 1])]
    return t


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :]
    capture(*argv)
