"""Select a locally owned, tested master. Do not search projects or download a rig."""

from pathlib import Path
import hashlib
import os

CURRENT = "bc6742db2c81ef37ab0bd710e4abe68d854d3a0d1abe679d4553b286cd3760b0"
EARLIER = "ff75c44b572d32328b62095141c6ce6255c4e9b772ee63d46d92280de1edcdc8"
VERSIONS = {CURRENT: "2.5", EARLIER: "2.22"}


def identify(path):
    if path.suffix.lower() != ".blend" or not path.is_file():
        raise ValueError("Set R6_RIG to the original Aeresei R6 IK/FK v2.5 Blender file.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in VERSIONS:
        raise ValueError(
            "This master differs from the tested Aeresei rig. Choose an unedited original."
        )
    return VERSIONS[digest]


def resolve(source=None, *, current=False):
    explicit = source or os.environ.get("R6_RIG")
    if explicit:
        path = Path(explicit).expanduser()
    else:
        root = Path.home()
        path = root / ".local/share/r6-cinematic/Aeresei_R6_IKFK_v2.5.blend"
        if not current and not path.exists():
            path = (
                root
                / ".codex/skills/animate-roblox-characters/assets/external/r6-ik-fk-v222/Blender R6 Rig.blend"
            )
    version = identify(path)
    if current and version != "2.5":
        raise ValueError("Use the original v2.5 master to prepare the full editable IK/FK cast.")
    return path.resolve(), version
