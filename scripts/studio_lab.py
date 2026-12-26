"""Write a fresh, standalone Studio place. Never connects to a running game or publishes."""

import copy
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from deliver import (
    RUNTIME,
    kit_modules,
    module,
    prop,
    record,
    scene_modules,
    xml,
)
from pipeline import verify
from space import JOINTS, LABEL, pack, roblox
from take import load
from stock import add_cast


def continuous(t):
    """The same performance before exposure selection. Only the local review needs it."""
    clean = copy.copy(t)
    clean.sources = {r: list(range(1, t.n + 1)) for r in t.spec}
    clean.stepped = {r: [False] * t.n for r in t.spec}
    clean.poses = {r: rows[: t.n] for r, rows in t.raw.items()}
    clean.objects = {p: rows[: t.n] for p, rows in t.world.items()}
    return record(clean)


def create(path, builds, *, announce=True):
    dest = Path(path).absolute()
    if dest.exists() or dest.is_symlink() or dest.suffix.lower() != ".rbxlx":
        raise ValueError("Use a fresh .rbxlx path for the isolated Studio review")
    root = ET.Element("roblox", version="4")
    ids = itertools.count()

    def tag():
        return "RBX" + str(next(ids))

    def item(parent, kind, name=None, code=None):
        node = ET.SubElement(parent, "Item", {"class": kind, "referent": tag()})
        ET.SubElement(node, "Properties")
        prop(node, "string", "Name", name or kind)
        if code is not None:
            prop(node, "ProtectedString", "Source", code)
        return node

    area = item(root, "Workspace")
    prop(area, "bool", "StreamingEnabled", "false")
    item(root, "Lighting")
    players = item(root, "Players")
    prop(players, "bool", "CharacterAutoLoads", "false")
    server = item(root, "ServerScriptService")
    item(server, "Script", "ReviewOnly", 'game:GetService("Players").CharacterAutoLoads = false\n')
    start = item(item(root, "StarterPlayer"), "StarterPlayerScripts")
    item(
        start,
        "LocalScript",
        "R6ReviewClient",
        (RUNTIME / "Review.client.luau").read_text(encoding="utf-8"),
    )
    store = item(item(root, "ReplicatedStorage"), "Folder", "R6Review")
    item(store, "ModuleScript", "Player", (RUNTIME / "Player.luau").read_text(encoding="utf-8"))
    item(store, "ModuleScript", "Rig", (RUNTIME / "ReviewRig.luau").read_text(encoding="utf-8"))
    item(store, "ModuleScript", "Check", (RUNTIME / "ReviewCheck.luau").read_text(encoding="utf-8"))
    catalog = []
    count = 0
    library = item(store, "Folder", "Library")
    for directory in builds:
        folder = Path(directory).resolve(strict=True)
        if folder in dest.resolve().parents:
            raise ValueError("Put the review place outside the build")
        t, qa, stamp = verify(folder)
        if t.name.lower() in {i.lower() for i in catalog}:
            raise ValueError(f"Duplicate take {t.name}")
        catalog.append(t.name)
        count = max(count, len(t.spec))
        take = item(library, "Folder", t.name)
        clips = item(take, "Folder", "Clips")
        d = record(t)
        d["shots"] = [[s["frame"], s.get("label", "")] for s in t.shots]
        d["mode"] = t.mode
        exports = load(folder / "game" / "exports.json")
        if t.mode != "scene":
            for r, actor in d["actors"].items():
                actor["roots"] = [pack(roblox(m)) for m in t.roots[r]]
                if t.loop:
                    actor["roots"].append(pack(roblox(t.origins[r][-1])))
                actor["mask"] = [LABEL[p] for p in t.spec[r].get("mask", LABEL)]
                file = folder / "game" / exports[r]["file"]
                clip = ET.parse(file).getroot().find("Item")
                for n in clip.iter("Item"):
                    n.set("referent", tag())
                clip.find("./Properties/string[@name='Name']").text = r
                clips.append(clip)
        if t.mode != "scene":
            sequence = {
                name: code
                for name, code in kit_modules(t, d).items()
                if name in ("Clip", "Motion") or name.startswith("Path_")
            }
            for name, code in sequence.items():
                item(take, "ModuleScript", name, code)
        if not stamp["edited"] and any(any(rows) for rows in t.stepped.values()):
            for name, code in scene_modules(continuous(t), "Continuous", "Guide").items():
                item(take, "ModuleScript", name, code)
        for name, code in scene_modules(d).items():
            item(take, "ModuleScript", name, code)
    shared = add_cast(item(store, "Folder", "Stock"), count, tag)
    basis = {LABEL[k]: [pack(c0), pack(c1)] for k, (c0, c1) in JOINTS.items()}
    item(
        store,
        "ModuleScript",
        "Catalog",
        module(json.dumps({"takes": catalog, "joints": basis}, separators=(",", ":"))),
    )
    if shared is not None:
        root.append(shared)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8", newline="\n") as file:
        file.write(xml(root))
    ET.parse(dest)
    if announce:
        print(
            f"Built {dest}. Use Play in a separate Studio window. This place has no live game or upload dependency."
        )
