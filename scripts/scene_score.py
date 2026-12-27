"""Evaluate the independent Blender readback and give the reviewer an indexed motion trace."""

from types import SimpleNamespace
import numpy as np

from action_rules import evaluate, failures, sizes, split
from body import contact_point, contact_target
from mechanics import check_beats
from scene_views import check, ranges
from space import PARTS, project, SIZES
from timing import span


def record(data, tick, who):
    return {p: data["actor." + who][tick, j] for j, p in enumerate(PARTS)}


def world(data, t):
    return (
        {k: {p: data["actor." + k][:, j] for j, p in enumerate(PARTS)} for k in t.spec},
        {k: data["prop." + k] for k in t.props},
    )


def contact(data, t, items):
    results = []
    for item in items:
        a, b = span(item, t.n, "contact")
        tolerance = item.get("tolerance", 0.045)
        errors = []
        for index in range((a - 1) * 4, (b - 1) * 4 + 1):
            actors = {k: record(data, index, k) for k in t.spec}
            props = {k: data["prop." + k][index] for k in t.props}
            errors.append(
                float(
                    np.linalg.norm(
                        contact_point(item, actors, props) - contact_target(item, actors, props)
                    )
                )
            )
        worst = int(np.argmax(errors))
        results.append(
            dict(
                who=item["a"],
                frame=a + 0.25 * worst,
                miss=errors[worst],
                limit=tolerance,
                failed=errors[worst] > tolerance + 2.0e-4,
            )
        )
    return results


def projection(data, pts, tick):
    p = project(data["lens"][tick], data["fov"][tick], float(data["aspect"]), pts)
    return np.where(p[..., 2:3] > 0.05, p[..., :2], np.nan)


def verify(t, data):
    n = 4 * t.n - 3
    if (
        int(data["divisions"]) != 4
        or abs(float(data["fps"]) - t.fps) > 0.0001
        or abs(float(data["aspect"]) - t.aspect) > 0.005
    ):
        raise ValueError("Incorrect clock, picture aspect or sample rate")
    required = {"actor." + k: (n, 6, 4, 4) for k in t.spec}
    required.update({"prop." + k: (n, 4, 4) for k in t.props})
    required.update(lens=(n, 4, 4), fov=(n,))
    for k, shape in required.items():
        if k not in data or data[k].shape != shape or not np.isfinite(data[k]).all():
            raise ValueError(f"Missing or invalid {k} samples")
    maximum = {}

    def compare(k, i, expected):
        err = float(np.max(abs(data[k][i] - expected)))
        if k not in maximum or err > maximum[k]["error"]:
            maximum[k] = dict(error=err, frame=i / 4 + 1)

    for i in range(n):
        roles, props, lens, fov = t.sample(i / 4)
        compare("lens", i, lens)
        compare("fov", i, fov)
        for k, v in roles.items():
            compare("actor." + k, i, np.stack([v[p] for p in PARTS]))
        for k, v in props.items():
            compare("prop." + k, i, v)
    return maximum


def trajectory(data, t, actors):
    """World endpoint paths at delivery rate. Fast accents and holds are cues for inspection."""
    result = {}
    for role, parts in actors.items():
        for key, m in parts.items():
            poses = m[::4]
            offset = 0 if key in ("head", "torso") else -1
            points = poses[:, :3, 3] + poses[:, :3, 2] * offset
            speed = np.linalg.norm(np.diff(points, axis=0), axis=-1) * t.fps
            turn = np.linalg.norm(np.diff(poses[:, :3, :3], axis=0), axis=(1, 2))
            stills = ranges((np.flatnonzero((speed < 0.001) & (turn < 0.0001)) + 2).tolist())
            changes = np.linalg.norm(np.diff(points, n=3, axis=0), axis=-1)
            result[f"{role}.{key}"] = dict(
                path_studs=round(float(speed.sum() / t.fps), 5),
                peak_studs_s=round(float(np.max(speed, initial=0)), 5),
                fastest=int(np.argmax(speed)) + 2 if len(speed) else None,
                peak_third_difference=float(np.max(changes, initial=0)),
                holds=[[a - 1, b] for a, b in stills if b > a],
            )
    return result


def passage(data, role, part, first, last):
    """Report the edited passage separately so a larger accent elsewhere cannot hide a new hitch."""
    import math

    a, b = (first - 1) * 4, (last - 1) * 4 + 1
    m = data["actor." + role][a:b:4, PARTS.index(part)]
    offset = 0 if part in ("head", "torso") else -1
    points = m[:, :3, 3] + offset * m[:, :3, 2]
    delta = np.diff(points, axis=0)
    speed = np.linalg.norm(delta, axis=1) * float(data["fps"])
    turns = np.linalg.norm(np.diff(m[:, :3, :3], axis=0), axis=(1, 2))
    stopped = ranges((np.flatnonzero((speed < 0.001) & (turns < 0.0001)) + first + 1).tolist())
    jerk = np.linalg.norm(np.diff(points, n=3, axis=0), axis=1)
    length = []
    for i, r in enumerate(m):
        end = r[:3, 2] * (SIZES[part][2] * 0.5)
        j = a + 4 * i
        pix = project(
            data["lens"][j],
            float(data["fov"][j]),
            float(data["aspect"]),
            r[:3, 3] + np.array([-end, end]),
        )
        if np.min(pix[:, 2]) > 0.05:
            dx, dy = pix[0, :2] - pix[1, :2]
            length.append((round(math.hypot(float(dx * data["aspect"]), float(dy)), 6), first + i))
    return dict(
        first=first,
        last=last,
        peak_speed=round(float(speed.max()), 5),
        fastest=int(speed.argmax()) + first + 1,
        peak_third_difference=round(float(np.max(jerk, initial=0)), 6),
        shortest_axis=min(length) if length else None,
        holds=[[lo - 1, hi] for lo, hi in stopped if hi > lo],
    )


def compare_passages(base, new, bounds, changed):
    """Prioritize where to look. These cues never choose the winning motion."""
    from scene_revision import dependencies

    rows = []
    for target in sorted(changed):
        role, part = target.split(".")
        for lo, hi in sorted(
            {(a, b) for r, key, a, b in bounds if r == role and part in dependencies(key)}
        ):
            x, y = (passage(s, role, part, lo, hi) for s in (base, new))
            look = []
            if y["peak_speed"] > 1.25 * x["peak_speed"] + 0.1:
                look.append("faster passing pose")
            if x["fastest"] != y["fastest"] and max(x["peak_speed"], y["peak_speed"]) > 0.1:
                look.append("speed peak moved")
            if y["peak_third_difference"] > x["peak_third_difference"] * 1.25 + 0.005:
                look.append("larger change in acceleration")
            if x["holds"] != y["holds"]:
                look.append("stationary interval changed")
            before, after = x["shortest_axis"], y["shortest_axis"]
            if before and (not after or after[0] + 0.002 < before[0] * 0.8):
                look.append("shorter projected block")
            rows.append(dict(target=target, draft=x, revision=y, inspect=look))
    return rows


def grade(t, data):
    maximum = verify(t, data)
    bad = [
        f"{k} differs from the directed playback at F{v['frame']:g} by {v['error']:.6g}"
        for k, v in maximum.items()
        if v["error"] > (0.002 if k == "fov" else 0.00025)
    ]
    actors, objects = world(data, t)
    facts, beats = split(t.data.get("checks", []))
    physical = evaluate(facts, actors, objects, sizes(t))
    bad.extend(v[2] for v in failures(physical))
    bodies = {r: {p: v[::4] for p, v in row.items()} for r, row in actors.items()}
    centres = {r: v[::4, :3, 3] for r, v in objects.items()}
    centres["camera"] = data["lens"][::4, :3, 3]
    issues = check_beats(beats, bodies, centres, radii=sizes(t))
    bad.extend(f"F{f} {r} {why}" for r, f, why, hard in issues if hard)
    take = SimpleNamespace(
        n=t.n,
        spec=t.spec,
        props=t.props,
        part=t.part,
        aspect=float(data["aspect"]),
        camera=list(zip(data["lens"][::4], data["fov"][::4])),
        objects={k: v[::4] for k, v in objects.items()},
        poses={k: [record(data, i, k) for i in range(0, 4 * t.n - 3, 4)] for k in t.spec},
    )
    visibility = check(take, t.data.get("visibility", []))
    bad.extend(
        f"{r['target']} expected {r['state']} at {r['failed']}" for r in visibility if r["failed"]
    )
    contacts = contact(data, t, t.contacts)
    bad.extend(
        f"{r['who']} missed contact by {r['miss']:.5f} studs at F{r['frame']:g}"
        for r in contacts
        if r["failed"]
    )
    return dict(
        basis="Reloaded Blender scene at quarter frames. Check silhouettes in the images.",
        frames=t.n,
        fps=t.fps,
        samples=4 * t.n - 3,
        agreement=maximum,
        world=physical,
        visibility=visibility,
        contacts=contacts,
        motion=trajectory(data, t, actors),
        errors=bad,
    )


def derivatives(x, k, hz):
    """One-sided endpoint velocity. Acceleration requires two neighbours."""
    i, j = max(0, k - 1), min(len(x) - 1, k + 1)
    return ((x[j] - x[i]) * (hz / (j - i)), (x[j] - 2 * x[k] + x[i]) * hz**2 if i < k < j else None)


def scene_rows(folder, opts):
    from reference_block import read, local
    from scene_review import seal
    from pose_reader import number
    from space import sole
    from action_rules import gap

    report = read(local(folder, "report.json"))
    if local(folder, "receipt.txt").read_text().strip() != seal(folder, report["compare"]):
        raise ValueError("The playback evidence changed")
    from watch_views import signature

    if (folder / "watch").is_symlink() or signature(folder / "watch") != report.get("watch"):
        raise ValueError("The reviewed pictures or timing changed")
    timing = read(local(folder, "watch/timing.json"))
    actors = report.get("cast", {})
    selected = [opts.who] if opts.who else list(actors)
    take = opts.take or "draft"
    if not selected or any(r not in actors for r in selected) or take not in report:
        raise ValueError("Choose a recorded scene actor and take")
    n = report[take]["frames"]
    lo = opts.first
    hi = opts.last if opts.last is not None else lo
    if not 1 <= lo <= hi <= n or n != timing["frames"]:
        raise ValueError("Choose a frame interval on the recorded clock")
    with np.load(local(folder, take + ".npz"), allow_pickle=False) as packet:
        data = dict(packet)
    arms = opts.part or PARTS[2:]
    rate = float(data["fps"]) * 4
    endpoints = {}
    for r in selected:
        for k in arms:
            m = data["actor." + r][:, PARTS.index(k)]
            endpoints[r, k] = m[:, :3, 3] - m[:, :3, 2]
    for tick in range(4 * (lo - 1), 4 * (hi - 1) + 1, 1 if opts.quarters else 4):
        f = 1 + tick / 4
        result = dict(
            frame=f,
            seconds=number(tick / rate),
            cut=f in timing["cuts"],
            take=take,
            events=[label for when, label in report["events"] if when == f],
            lens=number(data["lens"][tick]),
            vfov=number(data["fov"][tick]),
            actors={},
            props={},
        )
        for key in report["objects"]:
            prop = data["prop." + key]
            v, a = derivatives(prop[:, :3, 3], tick, rate)
            result["props"][key] = dict(
                matrix=number(prop[tick]), velocity=number(v), acceleration=number(a)
            )
        for r in selected:
            poses = data["actor." + r]
            body = poses[tick, 0]
            person = dict(
                torso=number(body),
                head=number(poses[tick, 1]),
                facing=number(body[:3, 1]),
                limbs={},
            )
            for k in arms:
                m = poses[tick, PARTS.index(k)]
                tip = endpoints[r, k]
                v, a = derivatives(tip, tick, rate)
                row = dict(
                    matrix=number(m),
                    end=number(tip[tick]),
                    uv=number(projection(data, tip[tick], tick)),
                    velocity=number(v),
                    acceleration=number(a),
                )
                if k.endswith("_leg"):
                    row["floor_clearance"] = number(sole(m) - actors[r]["floor"])
                for name, spec in report["objects"].items():
                    if spec["shape"] == "sphere" and np.ptp(spec["size"]) < 1.0e-6:
                        distance = gap(
                            m[None],
                            data["prop." + name][tick, None, :3, 3],
                            spec["size"][0] * 0.5,
                            k,
                        )
                        row.setdefault("surface_gap", {})[name] = number(distance[0])
                person["limbs"][k] = row
            result["actors"][r] = person
        yield result
