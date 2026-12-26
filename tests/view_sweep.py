"""Recover the walk and dash from 48 moving views. Use only RGB and the clock."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import ROOT, load, run


def views():
    # Facing, lead side, forward speed multiplier, stride half-width.
    for angle in (90, -90, 65, -65, 111, -111, 45, -45):
        yield 1, angle, "right", 1.0, 0.55
    for angle, speed in ((76, 0.85), (-76, 0.85), (90, 1.12), (-90, 1.12)):
        # Vary the feet independently of the original hand animation. An arm
        # solver that simply presumes opposite hand and foot should fail here.
        yield 1, angle, "left", speed, 0.62
    for sign in (-1, 1):
        for angle, lead, speed, width in (
            (47, "right", 0.91, 0.62),
            (53, "right", 1.08, 0.48),
            (58, "left", 1.04, 0.55),
            (69, "left", 1.0, 0.53),
            (98, "left", 0.94, 0.63),
            (128, "right", 1.0, 0.58),
        ):
            yield 2, angle * sign, lead, speed, width


def source(name, view):
    group, angle, lead, speed, width = view
    data = load(ROOT / "examples" / (name + ".json"))
    stride = data["actors"]["Scout"]["stride"]
    stride["speed"] *= speed
    stride.update(lead=lead, width=width)
    end = stride["speed"] / data["fps"] * (data["frames"] - 1)
    radius, z, h, fov = (10.8, 3.3, 2.45, 35) if group == 1 else (11.5, 4.35, 2.48, 34)
    phi = math.radians(angle)
    for tick, camera in data["shots"][0]["keys"].items():
        x = -(int(tick) - 1) * stride["speed"] / data["fps"] + end / 2
        camera[:] = [x - radius * math.cos(phi), radius * math.sin(phi), z, x, 0, h, fov, 0]
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, help="Write per-joint and contact measurements to a new JSON file"
    )
    args = p.parse_args()
    results = []
    with TemporaryDirectory(prefix="r6-sweep-") as temp:
        for name in ("walk", "dash"):
            for i, view in enumerate(views()):
                label = f"{name} {view[1]:+4}° {view[2]:5}"
                row = dict(
                    case=name,
                    group=view[0],
                    angle=view[1],
                    lead=view[2],
                    speed=view[3],
                    width=view[4],
                )
                results.append(row)
                try:
                    result = run(
                        name,
                        Path(temp) / str(len(results)),
                        automatic=True,
                        source=source(name, view),
                    )
                except ValueError as exc:
                    row["failure"] = str(exc)
                    print(label, "unresolved", exc, flush=True)
                    continue
                row["result"] = result
                parts = result["parts"]
                hand = max(parts[s + "_arm"]["median"] for s in ("left", "right"))
                foot = max(parts[s + "_leg"]["median"] for s in ("left", "right"))
                slip = max(r["drift"] for r in result["contacts"])
                clock = result["support_timing"]
                print(
                    f"{label}  median of worse hand {hand:.2%}  foot {foot:.2%}  "
                    f"loads {clock['matched']}/{clock['expected']} +{len(clock['extra'])}  "
                    f"drift {slip:.3f}  errors {result['errors']}",
                    flush=True,
                )
    if args.out:
        with args.out.open("x", encoding="utf8") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return int(any("failure" in r or r["result"]["errors"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
