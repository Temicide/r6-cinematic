"""Roblox animation export. Read the XML back and reconstruct every visible block before release."""

import hashlib
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from framing import preview_space
from space import (
    LABEL,
    LEGS,
    PARTS,
    inverse,
    mix,
    pack,
    reconstruct,
    relative,
    roblox,
    unpack,
)
from take import sub_pose, write

PRIORITIES = {
    "Core": 1000,
    "Idle": 0,
    "Movement": 1,
    "Action": 2,
    "Action2": 3,
    "Action3": 4,
    "Action4": 5,
}
XYZ = ["X", "Y", "Z"] + [f"R{i}{j}" for i in range(3) for j in range(3)]
RUNTIME = Path(__file__).resolve().parent.parent / "runtime"


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def prop(n, kind, key, value):
    node = ET.SubElement(n.find("Properties"), kind, name=key)
    if value is not None:
        node.text = str(value)
    return node


def model(kind, label):
    root = ET.Element("roblox", version="4")
    ids = itertools.count()

    def item(parent, kind, name):
        n = ET.SubElement(parent, "Item", {"class": kind, "referent": f"RBX{next(ids)}"})
        ET.SubElement(n, "Properties")
        prop(n, "string", "Name", name)
        return n

    return root, item(root, kind, label), item


def xml(node):
    ET.indent(node, " ")
    return ET.tostring(node, encoding="unicode") + "\n"


def protect(t, r, i):
    # A smooth segment is sampled at quarter ticks. Easing independently on
    # each baked key would brake the same swing dozens of times per second.
    return not t.stepped[r][i] and (i < t.n - 1 or t.loop)


def clip_keys(t, r):
    """Exact exposed drawings plus a distinct duration key. Never duplicate final events."""
    labels = [(f, label, value) for f, label, value, actor in t.events if actor in (None, r)]
    for f in [a for a, n in t.spans[r]] + [t.n + 1]:
        end = f > t.n
        i = f - 1 if not end else 0 if t.loop else t.n - 1
        markers = [] if end else [(a, b) for at, a, b in labels if f == at]
        local = relative(t.poses[r][i], t.roots[r][i])
        yield (f - 1) / t.fps, local, markers, (t.stepped[r][i] and not end)
        # Relative joint interpolation can lift a planted heel even with correct integer poses.
        # Follow the curved source with subkeys. Never split an exposed drawing.
        if not end and protect(t, r, i):
            for u in (0.25, 0.5, 0.75):
                pose, origin = sub_pose(t, r, i, u)
                yield (i + u) / t.fps, relative(pose, origin), [], False


def export_clip(t, r, label):
    root, seq, item = model("KeyframeSequence", label)
    prop(seq, "bool", "Loop", str(t.loop).lower())
    prop(seq, "token", "Priority", PRIORITIES[t.priority])
    mask = t.spec[r].get("mask", PARTS)
    for seconds, joints, events, step in clip_keys(t, r):
        key = item(seq, "Keyframe", events[0][0] if events else "Keyframe")
        prop(key, "float", "Time", format(seconds, ".10g"))
        for title, value in events:
            prop(item(key, "KeyframeMarker", title), "string", "Value", value)

        def pose(parent, label, matrix):
            node = item(parent, "Pose", label)
            cf = prop(node, "CoordinateFrame", "CFrame", None)
            for tag, v in zip(XYZ, pack(matrix)):
                ET.SubElement(cf, tag).text = format(v, ".9g")
            # Verified on the engine. In advances immediately. InOut switches midway.
            prop(node, "token", "EasingStyle", 1 if step else 0)
            prop(node, "token", "EasingDirection", 1)
            return node

        hrp = pose(key, "HumanoidRootPart", np.eye(4))
        torso = pose(hrp, "Torso", joints["torso"] if "torso" in mask else np.eye(4))
        if "torso" not in mask:
            prop(torso, "float", "Weight", "0")
        for part in PARTS[1:]:
            if part in mask:
                pose(torso, LABEL[part], joints[part])
    return xml(root)


def value(node, field):
    v = node.find(f"./Properties/*[@name='{field}']")
    if v is None:
        raise ValueError(f"Missing {field} on {node.get('class')}")
    return v.text or ""


def transform(node):
    cf = node.find("./Properties/CoordinateFrame[@name='CFrame']")
    return unpack([float(cf.findtext(tag)) for tag in XYZ])


def check_clip(t, role, path, seq=None):
    if seq is None:
        seq = ET.parse(path).getroot().find("./Item[@class='KeyframeSequence']")
    if (
        seq is None
        or value(seq, "Loop") != str(t.loop).lower()
        or int(value(seq, "Priority")) != PRIORITIES[t.priority]
    ):
        raise ValueError(f"{path}: missing sequence or wrong loop or priority")
    keys = seq.findall("./Item[@class='Keyframe']")
    expected = list(clip_keys(t, role))
    if len(keys) != len(expected):
        raise ValueError(f"{role}: wrong exported drawing count")
    mask = set(t.spec[role].get("mask", PARTS))
    worst = 0.0
    starts = {}
    for key, (time, joints, cues, step) in zip(keys, expected):
        f = 1 + round(time * t.fps, 5)
        markers = [
            (value(m, "Name"), value(m, "Value"))
            for m in key.findall("./Item[@class='KeyframeMarker']")
        ]
        if abs(float(value(key, "Time")) - time) > 1e-5 or cues != markers:
            raise ValueError(f"{role} {f}: the exported frame time or event differs")
        root = key.find("./Item[@class='Pose']")
        torso = root.find("./Item[@class='Pose']")
        if (
            value(root, "Name") != "HumanoidRootPart"
            or value(torso, "Name") != "Torso"
            or not np.allclose(transform(root), np.eye(4))
        ):
            raise ValueError("The pose tree must start at an identity HumanoidRootPart and Torso")
        children = [torso, *torso.findall("./Item[@class='Pose']")]
        nodes = {value(x, "Name"): x for x in children}
        if len(nodes) != len(children) or set(nodes) != {LABEL[p] for p in mask | {"torso"}}:
            raise ValueError(f"{role} {f}: wrong R6 pose tree")
        if "torso" not in mask and (
            float(value(torso, "Weight")) != 0 or not np.allclose(transform(torso), np.eye(4))
        ):
            raise ValueError(f"{role} {f}: an unmasked parent would override the base animation")
        decoded = {}
        for p in PARTS:
            if p in mask:
                x = nodes[LABEL[p]]
                if (
                    int(value(x, "EasingStyle")) != int(step)
                    or int(value(x, "EasingDirection")) != 1
                ):
                    raise ValueError(f"{role} {f}: {p} timing lost")
                decoded[p] = transform(x)
                if not np.allclose(decoded[p], joints[p], atol=1e-6, rtol=1e-6):
                    raise ValueError(f"{role} {f}: {p} transform mismatch")
            else:
                decoded[p] = joints[p]
        if not np.isfinite(np.asarray(list(decoded.values()))).all():
            raise ValueError("Nonfinite exported transform")
        if float(f).is_integer():
            starts[int(f)] = decoded
    for i, s in enumerate(t.sources[role]):
        blocks = reconstruct(starts[s], t.roots[role][i])
        for p in mask:
            worst = max(worst, float(np.max(np.abs(blocks[p] - t.poses[role][i][p]))))
    if worst > 2e-5:
        raise ValueError(f"{role}: XML reconstruction error {worst}")
    metrics = {
        "keyframes": len(keys),
        "frames": t.n,
        "checkedParts": len(mask),
        "maxMatrixError": worst,
    }
    stride = t.actors[role].stride
    if stride or t.actors[role].rolling:
        from sole_roll import slip

        dist = 0.0
        actor = t.actors[role]
        for left, right in zip(expected, expected[1:]):
            at = (left[0] + right[0]) * 0.5 * t.fps + 1
            # Reconstruct against the actual export path, including mapped or edited roots.
            i = min(t.n - 1, max(0, int(at) - 1))
            following = (
                t.roots[role][i + 1]
                if i + 1 < t.n
                else (t.origins[role][-1] if t.loop else t.roots[role][i])
            )
            origin = mix(t.roots[role][i], following, at - 1 - i)
            joints = {k: mix(left[1][k], right[1][k], 0.5) for k in PARTS}
            pose = reconstruct(joints, origin)
            if stride:
                for p in LEGS:
                    dist = max(dist, stride.error(inverse(actor.stage) @ pose[p], at, p))
            for p, a, b, standing, _ in actor.plants:
                if (p, a) in actor.rolling and a <= at <= b:
                    dist = max(dist, slip(pose[p], standing))
        metrics["supportBetweenKeys"] = round(dist, 6)
        if stride and stride.speed is not None:
            metrics["studsPerSecond"] = stride.speed
        if dist > 0.045:
            raise ValueError(
                f"{role} heel or toe slip {dist:.4f} between keys. Use smooth cadence or adjust stance."
            )
    return metrics


def record(t):
    """One model of reality for Blender and the scene player. All matrices in Roblox coordinates."""
    data = {
        "version": 1,
        "name": t.name,
        "frames": t.n,
        "fps": t.fps,
        "loop": t.loop,
        "aspect": t.aspect,
        "stage": t.stage,
        "backdrop": preview_space(t),
        "cuts": sorted(t.cuts),
        "events": [list(x[:3]) + [x[3] or ""] for x in t.events],
        "lens": [pack(roblox(cam, True)) + [round(v, 6)] for cam, v in t.camera],
        "actors": {},
        "props": {},
    }
    lenses = {}
    for index in range(t.n - 1):
        if index + 2 in t.cuts:
            continue
        a, left = t.camera[index]
        b, right = t.camera[index + 1]
        sub = [t.optical(index, q) for q in (1, 2, 3)]
        if any(
            np.max(abs(m - mix(a, b, q * 0.25))) > 2e-6
            or abs(fov - left - (right - left) * q * 0.25) > 0.000005
            for q, (m, fov) in enumerate(sub, 1)
        ):
            lenses[str(index + 1)] = [pack(roblox(m, True)) + [round(v, 6)] for m, v in sub]
    if lenses:
        data["optics"] = lenses
    for i, (r, rows) in enumerate(t.poses.items()):
        a = t.spec[r]
        data["actors"][r] = {
            "color": a.get("color", ["#236a88", "#d4513c", "#7062ae", "#217268"][i % 4]),
            "trim": a.get("trim", "#f7d167"),
            "style": "rig",
            "source": t.sources[r],
            "step": t.stepped[r],
            "parts": {LABEL[p]: [pack(roblox(row[p])) for row in rows] for p in PARTS},
        }
        if t.actors[r].stride:
            # A rolling support changes contact edge between delivery frames.
            # Keep its three intermediate poses in the lab's scene comparison.
            samples = [sub_pose(t, r, i, u)[0] for i in range(t.n) for u in (0.25, 0.5, 0.75)]
            data["actors"][r]["stride"] = {
                LABEL[p]: [pack(roblox(m[p])) for m in samples] for p in PARTS
            }
        origins = t.roots[r] + ([t.origins[r][-1]] if t.loop else [])
        if any(not np.array_equal(origins[0], m) for m in origins[1:]):
            data["actors"][r]["roots"] = [pack(roblox(m)) for m in origins]
        if not t.actors[r].stride and not all(t.stepped[r]):
            motion = {}
            for i in range(t.n):
                if not protect(t, r, i):
                    continue
                samples = [sub_pose(t, r, i, u)[0] for u in (0.25, 0.5, 0.75)]
                nxt = (i + 1) % t.n
                end = t.origins[r][-1] @ inverse(t.roots[r][0]) if t.loop and not nxt else np.eye(4)
                active = {}
                for p in PARTS:
                    # Skip static and exactly straight paths to keep the scene small.
                    a0, a1 = rows[i][p], end @ rows[nxt][p]
                    if any(
                        np.max(abs(m[p] - mix(a0, a1, k / 4))) > 2e-6
                        for k, m in enumerate(samples, 1)
                    ):
                        active[LABEL[p]] = [pack(roblox(m[p])) for m in samples]
                if active:
                    motion[str(i + 1)] = active
            if motion:
                data["actors"][r]["curve"] = motion
    for p, rows in t.objects.items():
        desc = t.props[p]
        holds = {}
        for f, mount in t.holds[p].items():
            role, k = mount["part"].split(".")
            local = inverse(t.poses[role][f - 1][k]) @ rows[f - 1]
            holds[str(f)] = [role, LABEL[k], pack(roblox(local))]
        data["props"][p] = {
            "shape": desc.get("shape", "box"),
            "glow": desc.get("glow", False),
            "size": desc["size"],
            "color": desc.get("color", "#fac55b"),
            "poses": [pack(roblox(m)) for m in rows],
            "mount": holds,
            "air": {str(f): v for f, v in t.air[p].items()},
        }
    return data


def module(text):
    eq = "="
    while "]" + eq + "]" in text + "]" + eq:
        eq += "="
    return "return [" + eq + "[" + text + "]" + eq + "]\n"


def scene_modules(data, name="Take", prefix="Frames"):
    # Keep every script comfortably editable in Studio, even for long multi-actor scenes.
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if len(text) <= 120000:
        return {name: module(text)}
    parts = {
        f"{prefix}_{i // 120000 + 1:04d}": module(text[i : i + 120000])
        for i in range(0, len(text), 120000)
    }
    loader = "local chunks = {}\n"
    for i, key in enumerate(parts, 1):
        loader += f'chunks[{i}] = require(script.Parent:WaitForChild("{key}"))\n'
    parts[name] = loader + "return table.concat(chunks)\n"
    return parts


def path_data(t, recorded):
    # A controller can read this relative path without applying camera or character transforms.
    data = {
        "name": t.name,
        "fps": t.fps,
        "frames": t.n,
        "loop": t.loop,
        "priority": t.priority,
        "actors": {},
    }
    for r, a in t.actors.items():
        path = t.roots[r] if getattr(t, "edited", False) else t.origins[r][: t.n]
        first = inverse(path[0])
        end = t.origins[r][-1] if t.loop else path[-1]
        offset = [pack(roblox(first @ m)) for m in [*path, end]]
        info = {
            "events": [list(e[:3]) for e in t.events if e[3] in (None, r)],
            "mask": list(a.d.get("mask", PARTS)),
        }
        if a.stride and a.stride.speed is not None:
            info["speed"] = a.stride.speed
        if any(v != offset[0] for v in offset[1:]):
            info["path"] = offset
        data["actors"][r] = info
    for prop, thing in recorded["props"].items():
        for tick, (role, part, matrix) in thing["mount"].items():
            f = int(tick)
            mode = "free" if f in t.air[prop] else "hold" if t.stepped[role][f - 1] else "blend"
            grip = data["actors"][role].setdefault("grips", {}).setdefault(prop, {})
            grip[tick] = [part, matrix, mode]
    return data


def kit_modules(t, data):
    scripts = {}
    if t.mode != "scene":
        scripts["Clip"] = (RUNTIME / "Clip.luau").read_text(encoding="utf-8")
        scripts.update(scene_modules(path_data(t, data), "Motion", "Path"))
    if t.mode != "clip":
        scripts["Player"] = (RUNTIME / "Player.luau").read_text(encoding="utf-8")
        scripts.update(scene_modules(data))
    return scripts


def check_kit(dest, t, data, file):
    root = ET.parse(file).getroot().find("./Item")
    if root.get("class") != "Folder" or value(root, "Name") != t.name:
        raise ValueError("Wrong kit name or class")
    scripts = kit_modules(t, data)
    nodes = root.findall("./Item[@class='ModuleScript']")
    if (
        len(nodes) != len(scripts)
        or {value(n, "Name"): value(n, "Source") for n in nodes} != scripts
    ):
        raise ValueError(
            "The imported script sources differ from the checked player or data. Rebuild."
        )
    if any((dest / (k + ".luau")).read_text(encoding="utf-8") != v for k, v in scripts.items()):
        raise ValueError("Loose module sources disagree with the kit")
    seqs = root.findall("./Item[@class='Folder']/Item")
    if t.mode != "scene":
        if len(seqs) != len(t.spec) or set(value(n, "Name") for n in seqs) != set(t.spec):
            raise ValueError("Missing role in Clips")
        for seq in seqs:
            check_clip(t, value(seq, "Name"), file, seq)


def export_kit(dest, t, data, report):
    root, folder, item = model("Folder", t.name)
    for label, code in kit_modules(t, data).items():
        (dest / (label + ".luau")).write_text(code, encoding="utf-8", newline="\n")
        prop(item(folder, "ModuleScript", label), "ProtectedString", "Source", code)
    if t.mode != "scene":
        clips = item(folder, "Folder", "Clips")
        ids = itertools.count()
        for role in t.spec:
            node = ET.parse(dest / report[role]["file"]).getroot().find("Item")
            node.find("./Properties/string[@name='Name']").text = role
            for o in node.iter("Item"):
                o.set("referent", f"RBXPOSE{next(ids)}")
            clips.append(node)
    fname = t.name + ".kit.rbxmx"
    file = dest / fname
    file.write_text(xml(root), encoding="utf-8", newline="\n")
    check_kit(dest, t, data, file)
    return fname


def stage(dest, t, data):
    dest.mkdir(exist_ok=True)
    report = {}
    if t.mode in ("clip", "both"):
        for role in t.spec:
            label = t.name if len(t.spec) == 1 else t.name + "_" + role
            file = dest / (label + ".rbxmx")
            file.write_text(export_clip(t, role, label), encoding="utf-8")
            report[role] = {"file": file.name, **check_clip(t, role, file)}
    report["kit"] = export_kit(dest, t, data, report)
    write(dest / "exports.json", report)
    return report
