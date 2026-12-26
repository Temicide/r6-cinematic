"""Check ambiguous wrist and ankle observations in a second view of the same pixels."""

from pathlib import Path
import numpy as np
import cv2
from played_arc import TIPS


def confirm(net, folder, points, rect, frames):
    """Flip the sampled crop, never the actor. Keep only matches to the original torso."""
    from wholebody import patch, decode, GRID
    from landmarks import inside

    inp = net.get_inputs()[0]
    batch = inp.shape[0] if isinstance(inp.shape[0], int) else 2
    if batch not in (1, 2):
        raise ValueError("Unexpected verification batch")
    out = {}
    for start in range(0, len(frames), batch):
        chunk = frames[start : start + batch]
        inputs = []
        for f in chunk:
            p = Path(folder) / "ref" / f"{f:04d}.jpg"
            if not p.is_file():
                raise ValueError("Missing reference for verification")
            data = points["frames"][str(f)]
            image = cv2.imread(str(p))
            if image is None:
                raise ValueError("Could not open verification frame")
            box = np.asarray(data.get("focus", rect), float)
            center = (box[:2] + box[2:]) * 0.5
            lo, hi = center + (box.reshape(2, 2) - center) * 0.92
            crop, transform = patch(image, [*lo, *hi])
            inputs.append((np.ascontiguousarray(crop[:, :, ::-1]), transform))
        x = [p[0] for p in inputs]
        while len(x) < batch:
            x.append(x[-1])
        try:
            xs, ys = net.run(None, {inp.name: np.stack(x)})
        except Exception as exc:
            raise ValueError("Cannot verify reference crop") from exc
        for f, (_, affine), vx, vy in zip(chunk, inputs, xs, ys):
            data = points["frames"][str(f)]
            origin, extent, pixels = affine
            reflected = decode(vx, vy, affine)
            pivot = (2.0 * origin[0] - extent[0] / GRID[0]) / pixels[0]

            def mirror(q):
                return np.array([pivot - q[0], q[1]])

            if not {"neck", "hip"} <= reflected.keys():
                continue
            unit = np.array([pixels[0] / pixels[1], 1.0])
            hip = data["uv"]["hip"]
            neck = data["uv"]["neck"]
            scale = np.linalg.norm((np.asarray(neck) - hip) * unit)
            if (
                max(
                    np.linalg.norm((mirror(reflected[k]) - data["uv"][k]) * unit)
                    for k in ("hip", "neck")
                )
                > scale * 0.19
            ):
                continue
            entry = {}
            for k in TIPS:
                side, part = k.split("_")
                rev = ("left" if side == "right" else "right") + "_" + part
                if rev in reflected and k in data["uv"]:
                    v = mirror(reflected[rev])
                    if inside(v, (0, 0, 1, 1)):
                        entry[k] = v.round(7).tolist()
            if entry:
                out[str(f)] = entry
    return out


class Check:
    """Lazily re-detect only proposed high-value changes in a mirrored crop."""

    def __init__(self, folder, box):
        import json
        from install_rtmw import available

        self.reader = available()
        self.folder = folder
        self.rect = box
        self.points = json.loads((folder / "observations/points.json").read_text(encoding="utf8"))
        self.net = None
        self.cache = {}
        self.reason = None

    def veto(self, old, new, changes, detail):
        from played_arc import length

        if not self.reader or detail["method"] != "agent":
            return
        frames = sorted(
            {
                int(i) + 1
                for (i, j) in changes
                if self.points["frames"].get(str(int(i) + 1), {}).get("detector") == "rtmw"
            }
        )
        missing = [f for f in frames if str(f) not in self.cache]
        if missing:
            from wholebody import session

            try:
                if self.net is None:
                    self.net = session(self.reader)
                values = confirm(self.net, self.folder, self.points, self.rect, missing)
                for f in missing:
                    self.cache[str(f)] = values.get(str(f), {})
            except (OSError, ValueError, cv2.error):
                self.reader = None
                self.reason = "Second crop was unavailable"
                return
        estimates = []
        factor = np.array(self.points.get("canvas", [1.0, 1.0])) * [old.refs.aspect, -1.0]
        for i, j in changes:
            key = TIPS[j]
            value = self.cache.get(str(i + 1), {}).get(key)
            if value is None:
                continue
            other = (np.array(value) - 0.5) * factor
            first = length(old.xy[i, j] - other)
            second = length(new.xy[i, j] - other)
            estimates.append((float(first), float(second)))
        if estimates:
            detail["second_crop"] = estimates
            errors = np.array(estimates)
            if (
                np.mean(errors[:, 1] - errors[:, 0]) > 0.001
                or np.max(errors[:, 1] - errors[:, 0]) > 0.009
            ):
                return "Another crop contradicts the edit"
