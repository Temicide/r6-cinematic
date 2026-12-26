"""Install the optional local readers. Only --download connects to a model host."""

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import urllib.error
import urllib.request


@dataclass(frozen=True)
class Weight:
    model: str
    repo: str
    revision: str
    filename: str
    size: int
    sha: str
    subfolder: str = ""

    def location(self):
        return (
            Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "r6-cinematic"
            / self.filename
        )

    def valid(self, path):
        if path.is_symlink() or not path.is_file() or path.stat().st_size != self.size:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest() == self.sha


POSE = Weight(
    "RTMW-x",
    "twehrbein/ExMR",
    "4d32e6036d195fa6c8dc35d875ba84a51d10cf16",
    "rtmw-x_384x288_fp16.onnx",
    184493423,
    "957ddb5ed34576593a918b3e514003ab9cc85d037309b9a23d9e0209530e98ed",
)
DEPTH = Weight(
    "RTMW3D-x",
    "Soykaf/RTMW3D-x",
    "a4f0d54c52ee44ee4e1dda1936d714490c6234d2",
    "rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx",
    369330857,
    "4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd",
    "onnx/",
)
PEOPLE = Weight(
    "YOLOX-s",
    "opencv/object_detection_yolox",
    "78c368f74ce73ee28fc7a1be418a598c71b58b52",
    "object_detection_yolox_2022nov.onnx",
    35858002,
    "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
)


def available(weight=POSE):
    """An absent optional package or cache must not break Vision or R6-only studies."""
    try:
        path = weight.location()
        if importlib.util.find_spec("onnxruntime") is not None and weight.valid(path):
            return path
    except OSError:
        return None
    return None


def store(stream, path, weight=POSE):
    """Publish verified bytes on the same volume. Preserve any concurrent installation."""
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        tmp = Path(d) / weight.filename
        with tmp.open("wb") as out:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                if out.tell() + len(chunk) > weight.size:
                    raise ValueError("Unexpected file size")
                out.write(chunk)
        if not weight.valid(tmp):
            raise ValueError(
                f"{weight.model} file size or SHA-256 does not match the tested export"
            )
        os.link(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group()
    model.add_argument(
        "--depth", action="store_true", help="Select the optional 369 MB 3D guide for the animator."
    )
    model.add_argument(
        "--people",
        action="store_true",
        help="Select the additional 36 MB YOLOX-s person locator. The pose reader is still required.",
    )
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--status", action="store_true")
    how.add_argument("--file", type=Path, help="Install a verified local copy")
    how.add_argument(
        "--download",
        action="store_true",
        help="Fetch the selected Apache-2.0 file only (default is the 184 MB RTMW-x pose model)",
    )
    args = parser.parse_args()
    weight = DEPTH if args.depth else PEOPLE if args.people else POSE
    path = weight.location()
    if args.status:
        print(
            weight.model,
            "ready" if available(weight) else "needs the verified detector and onnxruntime",
            path,
        )
        return
    if not weight.valid(path):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Keeping the existing file {path}. Verify it manually.")
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < weight.size + 16 * 1024**2:
            raise ValueError(f"Insufficient space in {path.parent}")
        if args.file:
            with args.file.expanduser().open("rb") as stream:
                store(stream, path, weight)
        else:
            url = f"https://huggingface.co/{weight.repo}/resolve/{weight.revision}/{weight.subfolder}{weight.filename}"
            print(f"Fetching {weight.model} from {url}")
            with urllib.request.urlopen(url, timeout=90) as stream:
                store(stream, path, weight)
    print(f"Verified {path} with SHA-256 {weight.sha}")
    if not available(weight):
        print("Install onnxruntime in the Python environment that runs the skill.")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not download weights. {exc.reason}") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
