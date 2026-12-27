"""Audit a public source tree or a clean export before distribution. Runs offline."""

import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "assets/motion.onnx": "1d0971d58ab7295d31fc02af8a2ef0dadd85d87714a88446f4a14136eddbd2b1",
    "assets/repair.onnx": "a8c3e4321f3bbc570f6f0f5cb98b74bd435fb9baf900df3d837174cea72fe3d8",
}
FILES = {".gitignore", "LICENSE", "README.md", "SKILL.md", "requirements.txt", "assets/mark.svg"}
TYPES = {
    "scripts": {".py", ".swift"},
    "runtime": {".luau"},
    "agents": {".yaml"},
    "tests": {".py", ".luau"},
    "references": {".md"},
    "examples": {".json"},
}


def inventory(root):
    if (root / ".git").exists():
        names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
        return {p for p in names if p}
    return {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if (p.is_file() or p.is_symlink()) and "__pycache__" not in p.parts
    }


def audit(root=ROOT):
    names = inventory(root)
    bad = set(MODELS) - names
    for name in names:
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or path.resolve().parent not in {root, path.parent}
        ):
            bad.add(name)
            continue
        if name in MODELS:
            if hashlib.sha256(path.read_bytes()).hexdigest() != MODELS[name]:
                bad.add(name)
            continue
        rel = Path(name)
        if name not in FILES and (
            len(rel.parts) != 2 or rel.suffix not in TYPES.get(rel.parts[0], set())
        ):
            bad.add(name)
            continue
        data = path.read_bytes()
        if (
            len(data) > 320_000
            or b"\0" in data
            or data[:7] == b"version"
            and b"git-lfs.github.com/spec/" in data
        ):
            bad.add(name)
            continue
        if rel.suffix in {".py", ".swift"} and path.name != "release_checks.py":
            if any(
                marker in data
                for marker in (b"screen_pose", b"stride_reader", b'choices=("auto", "r6"')
            ):
                bad.add(name)
    if bad:
        raise ValueError("Unexpected or missing public files: " + ", ".join(sorted(bad)))
    print(f"Verified {len(names)} public files, including two pinned temporal models.")


if __name__ == "__main__":
    audit()
