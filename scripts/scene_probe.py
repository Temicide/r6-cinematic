"""Build and read back a fresh editable directed cast inside isolated Blender."""

from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def stage(root, t, classic):
    import bpy

    if classic:
        import scene_cast
        import rig

        rig.validate(list(t.spec))
        scene_cast.play(root / "motion.json")
        import motion

        rec = motion.read(1, t.n)
        local = [r for r in motion.judge(rec) if r["level"] == "fault"]
        with (root / "cast.json").open("x") as f:
            json.dump({"errors": [str(r["say"]) for r in local]}, f)
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(root / "played.blend"), compress=True)
    else:
        from blender_scene import build

        build(root, 960, 4, diagnostic=True)
        created = root / (t.name + ".blend")
        if created != root / "played.blend":
            created.rename(root / "played.blend")
    # Reload only what this process just built, with automatic script execution off.
    bpy.ops.wm.open_mainfile(filepath=str(root / "played.blend"), load_ui=False, use_scripts=False)
    sc = bpy.context.scene
    got = [(m.frame, m.name) for m in sc.timeline_markers if not m.camera]
    for f, title, *_ in t.events:
        if (f, title) not in got:
            raise ValueError(f"Missing marker {title} at F{f} after Blender reload")
    cuts = sorted(m.frame for m in sc.timeline_markers if m.camera)
    if cuts != sorted(t.cuts) and not (not cuts and list(t.cuts) == [1]):
        raise ValueError(f"Check camera markers {cuts} against cuts {sorted(t.cuts)}")
    return sc


def measure_all(sc, t, classic):
    import bpy
    from playback_probe import measure

    data = {}
    for role in t.spec:
        result = measure(role, t.n, classic)
        data["actor." + role] = result.pop("poses")
        for k, v in result.items():
            if k in data and not np.allclose(data[k], v, atol=2.0e-5, rtol=0):
                raise ValueError("The lens or timing changed between actors")
            data[k] = np.asarray(v)
    if t.props:
        if classic:
            by_name = {"ball": bpy.data.objects["Ball"]}
        else:
            by_name = {o["r6_prop"]: o for o in sc.objects if "r6_prop" in o}
        if set(by_name) != set(t.props):
            raise ValueError("The scene no longer has the planned prop tracks")
        for name in t.props:
            data["prop." + name] = []
        for tick in range(4 * t.n - 3):
            f, sub = divmod(tick, 4)
            sc.frame_set(f + 1, subframe=sub * 0.25)
            dg = bpy.context.evaluated_depsgraph_get()
            for name, obj in by_name.items():
                o = obj.evaluated_get(dg)
                size = np.asarray(o.dimensions if classic else o["r6_dimensions"])
                if not np.allclose(size, t.props[name]["size"], atol=0.002, rtol=0):
                    raise ValueError(f"Changed prop dimensions on {name} at F{tick / 4 + 1:g}")
                m = np.array(o.matrix_world)
                if classic:
                    m[:3, :3] = np.array(o.matrix_world.to_quaternion().to_matrix())
                data["prop." + name].append(m)
        for name in t.props:
            data["prop." + name] = np.asarray(data["prop." + name])
    sc.frame_set(1)
    return data


def plates(root, t, sc, request):
    import bpy
    from mathutils import Matrix
    from watch_blender import subjects, configure

    views = request["views"]
    side = configure(
        sc,
        dict(
            role=next(iter(t.spec)),
            classic=request["classic"],
            side_width=views["side"]["size"],
            side_camera=views["side"]["matrix"],
        ),
    )
    top = side.copy()
    top.data = side.data.copy()
    top.name = "Review overhead"
    top.data.ortho_scale = views["top"]["size"]
    sc.collection.objects.link(top)
    top.matrix_world = Matrix(views["top"]["matrix"])
    primary = None
    for i, role in enumerate(t.spec):
        # Keep the colour-coded rig intact. Distinguish supporting roles only
        # by the torso tint in this temporary view.
        surfaces = subjects(sc, role, request["classic"])
        if len(surfaces) != 6 or any(o.hide_render for o in surfaces):
            raise ValueError("Use a complete visible cast in the review scene")
        palette = (
            (0.07, 0.307, 0.591),
            (0.57, 0.153, 0.495),
            (0.20, 0.514, 0.12),
            (0.70, 0.32, 0.09),
        )
        surfaces[0].color = (*palette[i % len(palette)], 1.0)
        if primary is not None:
            for obj, reference in zip(surfaces[1:], primary[1:]):
                obj.color = reference.color
        else:
            primary = surfaces
    if request["classic"] and t.props:
        bpy.data.objects["Ball"].color = (1.0, 0.67, 0.03, 1.0)
    # Preserve the delivery aspect when changing to a smaller review plate.
    w = max(160, min(640, round(t.aspect * 400)))
    h = max(90, round(w / t.aspect))
    sc.render.resolution_percentage = 100
    sc.render.image_settings.compression = 44
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.pixel_aspect_x = max(1.0, t.aspect * h / w)
    sc.render.pixel_aspect_y = max(1.0, w / h / t.aspect)
    out = root / "plates"
    out.mkdir()
    focus = set(request["ticks"])
    for label, camera in (("shot", None), ("side", side), ("top", top)):
        # Preserve the actual face and orientation labels in the delivery view.
        # Auxiliary views use diagnostic actor-side colours for crossings.
        sc.display.shading.color_type = "OBJECT" if camera else "TEXTURE"
        if camera:
            for m in sc.timeline_markers:
                if m.camera is not None:
                    m.camera = None
            sc.camera = camera
        times = focus if camera else focus | set(range(0, 4 * t.n, 4))
        for tick in sorted(times):
            f, s = divmod(tick, 4)
            sc.frame_set(f + 1, subframe=s * 0.25)
            before = sc.camera
            sc.render.filepath = str(out / f"{label}-{tick:06d}.png")
            bpy.ops.render.render(write_still=True)
            if sc.camera != before or camera and sc.camera != camera:
                raise ValueError("The lens changed while rendering")
            if sc.frame_current != f + 1 or sc.frame_subframe != s * 0.25:
                raise ValueError("The playback clock moved during a render")


def run(root):
    import bpy

    if not bpy.app.background:
        raise ValueError("Use a fresh background process")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    from take import Take, load

    t = Take(load(root / "motion.json"))
    request = json.loads((root / "probe.json").read_text())
    sc = stage(root, t, request["classic"])
    played = measure_all(sc, t, request["classic"])
    np.savez_compressed(root / "played.npz", **played)
    if request.get("views"):
        plates(root, t, sc, request)
    print("Verified scene probe", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
