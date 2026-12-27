"""Load the matching local Studio rig for private playback. Never fetch or ship a rig here."""

from pathlib import Path
import copy
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

STUDIO_SHA = "a85e1ce13b6cb15c2094be8afcf6bd66ab2017e10f42be6ecb95faa20dd93444"
DEFAULT = Path.home() / ".codex/skills/animate-roblox-characters/assets/external/r6-ik-fk-v222"
PARTS = {"HumanoidRootPart", "Torso", "Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"}


class MissingPreview(ValueError):
    """A local preview dependency is absent. Other export validation stays mandatory."""


def studio_source():
    root = Path(os.environ.get("R6_RIG", str(DEFAULT / "Blender R6 Rig.blend"))).expanduser().parent
    if os.environ.get("R6_STUDIO_RIG"):
        return Path(os.environ["R6_STUDIO_RIG"]).expanduser()
    sibling = root / "Studio R6 Rig.rbxm"
    return sibling if sibling.is_file() else DEFAULT / "Studio R6 Rig.rbxm"


def rojo():
    pinned = Path.home() / ".rokit/tool-storage/rojo-rbx/rojo/7.6.1/rojo"
    return os.environ.get("ROJO") or (str(pinned) if pinned.is_file() else shutil.which("rojo"))


def original():
    """Read Rojo XML directly, or use a local offline conversion of the stock pair."""
    source = studio_source()
    if not source.is_file():
        raise MissingPreview(
            "Missing Studio rig. Set R6_STUDIO_RIG to your existing R6 .rbxmx or original V2.22 .rbxm."
        )
    if source.suffix.lower() == ".rbxmx":
        root = ET.parse(source).getroot()
    else:
        if hashlib.sha256(source.read_bytes()).hexdigest() != STUDIO_SHA:
            raise ValueError(
                "Changed Studio master. Use a reviewed, script-free .rbxmx for a custom R6 rig."
            )
        tool = rojo()
        if not tool:
            raise MissingPreview(
                "Use a local Rojo executable or supply your existing .rbxmx with R6_STUDIO_RIG"
            )
        with tempfile.TemporaryDirectory(prefix="r6-stock-") as tmp:
            directory = Path(tmp)
            shutil.copyfile(source, directory / "original.rbxm")
            project = {"name": "Stock", "tree": {"$path": "original.rbxm"}}
            (directory / "default.project.json").write_text(json.dumps(project))
            result = subprocess.run(
                [tool, "build", "--output", "original.rbxmx"],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=40,
            )
            if result.returncode:
                raise ValueError(
                    "Rojo could not read the existing Studio rig. " + result.stderr[-350:]
                )
            root = ET.parse(directory / "original.rbxmx").getroot()
    if len(root.findall("Item")) != 1 or root.find("Item").get("class") != "Model":
        raise ValueError("Use one existing R6 Model for preview")
    model = root.find("Item")
    allowed = {
        "Model",
        "Part",
        "Attachment",
        "Motor6D",
        "Humanoid",
        "Animator",
        "Shirt",
        "Pants",
        "SpecialMesh",
        "Decal",
        "BodyColors",
        "CharacterMesh",
        "ShirtGraphic",
        "Vector3Value",
    }
    unexpected = {o.get("class") for o in model.iter("Item")} - allowed
    if unexpected:
        raise ValueError(f"Only a script-free stock R6 body is supported. Unexpected {unexpected}")
    parts = model.findall("./Item[@class='Part']")
    names = {o.findtext("Properties/string[@name='Name']") for o in parts}
    if (
        names != PARTS
        or len(parts) != 7
        or len(model.findall(".//Item[@class='Motor6D']")) != 6
        or model.find("./Item[@class='Humanoid']/Item[@class='Animator']") is None
    ):
        raise ValueError("Use existing R6 parts, six Motor6Ds, Humanoid and Animator")
    shared = root.find("SharedStrings")
    keys = {x.get("md5") for x in shared} if shared is not None else set()
    if any((x.text or "").strip() not in keys for x in model.iter("SharedString")):
        raise ValueError("The Studio rig is missing shared data")
    return model, shared


def add_cast(parent, count, tag):
    """Reserve one existing stock rig per concurrent actor, reusing the pool across takes."""
    master, shared = original()
    for i in range(count):
        body = copy.deepcopy(master)
        refs = {}
        for obj in body.iter("Item"):
            old = obj.get("referent")
            if not old or old in refs:
                raise ValueError("The Studio rig has ambiguous instance references")
            refs[old] = tag()
            obj.set("referent", refs[old])
        for ref in body.iter("Ref"):
            if ref.text not in ("null", None):
                if ref.text not in refs:
                    raise ValueError("Use a self-contained R6 rig")
                ref.text = refs[ref.text]
        body.find("Properties/string[@name='Name']").text = "Stock" + str(i + 1)
        parent.append(body)
    return shared
