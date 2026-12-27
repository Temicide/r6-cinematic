# R6 Cinematic

A local animation toolkit and [agent skill](SKILL.md) for Roblox R6. Start with a prompt, video, storyboard, articulated BVH or existing performance. Get editable poses, a camera, comparison sheets and a checked game export. The six blocks stay rigid.

Use human footage and drawn references you have permission to adapt. For R6 performances, start with original poses, a storyboard, or world transforms from your own rig. This public toolkit has no automatic R6 video reader. The optional temporal models use [sports joint tracks and original procedural motion](references/human-benchmark.md). Inference, pose solving and review work locally. No API key, cloud inference or bundled game assets are required.

## Try it

Use Python 3.10 or newer. These commands use a POSIX shell. On Windows use `.venv\Scripts\python.exe` in place of `python` after creating the virtual environment.

```sh
git clone --depth 1 --single-branch --no-tags https://github.com/Temicide/r6-cinematic.git
cd r6-cinematic
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/r6.py doctor
python tests/benchmark.py greeting stop groove
```

The benchmark turns three original motion plans into world transforms, rebuilds them as editable keys and compares the played endpoints with the originals. It runs without Blender or Studio.

For a first export, use one of the [nine example plans](examples/). Install FFmpeg and ffprobe for video input and playblasts.

```sh
python scripts/r6.py build examples/greeting.json --fast --out work/greeting
python scripts/r6.py verify work/greeting --source examples/greeting.json
```

Inspect `work/greeting/review/` for the performance, spacing, weight and camera checks. The Roblox kit is under `work/greeting/game/`. See [playing a clip or a full scene](references/playback.md).

## From a motion capture recording

Use a local humanoid BVH and a folder containing your agreed `STORY.md`. The [movement guide](references/capture.md) explains how to start a new folder, map joints and choose a floor or a free take.

```sh
python scripts/r6.py mocap work/turn --bvh ./turn.bvh --mode both --tripod --build
python scripts/r6.py direct work/turn --out work/turn-review --movie
```

The review puts the moving skeleton beside the six blocks played in Blender. Check planted tips, shoulder and hip attachment, hand paths and recovery. A captured performance can contain tracking errors. Use the [frame-level review tools](references/direction.md) to inspect and adjust only the flawed passages.

## From a clip to an editable take

Use local media you have permission to use. Decide the beats first. Install a [local human reader](references/blocking.md#optional-human-detector) first or use Vision on a supported Mac. The example is for a front-facing person who keeps both feet planted. Supply your own reference and your own confirmation. An agent should use the user's actual reply.

```sh
python scripts/r6.py study work/hello --clip ./hello.mp4 --name Hello \
  --story-text "Plant both feet, turn toward the viewer, wave the right arm and lower it." \
  --agree "I confirm this right-handed wave." \
  --view front --support stand --detector human --fast
```

The `--fast` flag runs ingest, blocking, diagnostics and export in one invocation. For a configured Blender installation use `--build` to include the editable scene or `--render` to also render a clean movie. With an existing confirmed `STORY.md`, omit the two story arguments. Use `--delegated` only for explicit delegation. Use `study` alone to prepare a reference before making those decisions.

| Path inside `work/hello/blocked/` | What to check |
| --- | --- |
| `observations/` | Actor side, skipped frames, measured points and estimates |
| `motion.json` | Editable channels, camera keys, poses, event ticks and support |
| `build/Hello/review/` | Reference comparisons, played endpoints, silhouettes, arcs and timing |
| `build/Hello/qa.json` | Exact frames for errors and visual warnings |
| `build/Hello/game/` | Verified exports when blocking errors are clear |

Inspect the source and played pictures together. A clean geometry check cannot spot every wrong gesture. Correct a missed hand or cut with [measured guides](references/blocking.md). For example, rerun `python scripts/r6.py block work/hello --marks guide.json --out work/revision --fast`. For one missed wrist, a complete guide can be as small as `{"fixes":{"12":{"right_wrist":[0.35,0.14]}}}`. Measure those coordinates on the actual picture, relative to the top left. Each candidate keeps the original study intact. Edit the candidate directly for acting, timing, contacts and camera polish. Use `build` again after an edit. A failed check keeps the review and withholds the game export.

## When the subject crosses a fixed shot

If the background stays put while the subject walks, pivots, reaches or jumps, fit a shared stage and camera. Start from an existing unposed study with an agreed story. Keep one crop around the entire performance.

```sh
python scripts/r6.py block work/turning --detector human --tripod --travel --build
```

Check which person the reader followed, the planted sole, both ends of a jump and the first free step. See the [playback checks, six unseen shots and remaining failures](references/travel.md). Use measured marks or the normal camera path if the background moves.

## What it can see

- **Footwork** can recover alternating side-view steps, a braced lunge, heel-to-toe pivots and an estimated root path under a tracking camera. Check the [floor prints](references/blocking.md#check-motion-against-a-fixed-floor) separately from the lens. A game controller still has to supply the corresponding travel.
- **Timing** preserves repeated drawings in full-rate video, including mixed holds and smooth moves. Check the last drawing and its release in `observations/points.json`. Use [explicit holds](references/blocking.md#preserve-the-source-rhythm) when the camera moves.
- **Human and drawn references** can use [local RTMW-x and person recovery](references/blocking.md#optional-human-detector), Apple Vision, MediaPipe or measured points. Review who is being followed through every crossing. Stills need authored timing.
- **Measured recordings** can restore the six native blocks and camera from matching transform samples. Props, ownership, sound cues and gameplay handoffs need explicit authoring.
- **Depth, cropped hands, spinning silhouettes, camera motion and close contact** can be ambiguous. Review the overlays. The estimator is an aid for blocking and timing. It cannot certify a professional result or recover hidden action from pixels alone.

## Playback refinement

For a confirmed study of one human performer, install the optional readers once, then build with an existing rig. See [model terms and offline installation](references/blocking.md#optional-human-detector).

```sh
python -m pip install onnxruntime
python scripts/install_rtmw.py --download
python scripts/install_rtmw.py --people --download
python scripts/r6.py block work/serve --detector human --build --out work/serve/take-01
```

Open `comparison.jpg`, `report.json` and `best.blend` under the new take's refinement folder. The [agent pass](references/refinement.md) measures Blender playback, tries bounded curve edits and keeps a rollback copy. Compare with `--refinement off`. M11 retargeting and M12 repair are optional experiments. See [tests on volleyball and animation](references/human-benchmark.md) and the [point tracker comparison](references/trackers.md) for the cases that still need attention.

### Direct the performance

Watch the source and the actual Blender motion together. [The visual review](references/visual.md) produces a full-speed movie, ordered strips and a quarter-speed alternate view. The animator or connected agent identifies which poses work and which passage needs attention. Try one local curve or key change, play it again and record a keep or rollback decision. The CLI verifies the selected take. Keep private footage and review output outside the repository.

```sh
python scripts/r6.py direct work/serve/take-01 --out work/read-01 --watch
python scripts/r6.py poses work/read-01 --first 5 --last 8 --part right_arm
```

Start with `work/read-01/watch/replay.mp4`. Use `--beats 5-8` in a fresh output directory to inspect another passage. [Frame data and optional M11 or RTMW3D guides](references/direction.md) help with ambiguous depth. An R15 rig is optional. A new study remembers the subject region between commands. Use the same `--box` for every variation when comparing a performance.

## Install as a skill

Clone into a fresh `~/.agents/skills/r6-cinematic` folder for personal use, or a project's `.agents/skills/r6-cinematic` folder for that project. Do not overwrite a customised installation. Install the requirements in a virtual environment in that checkout, or point `R6_PYTHON` at a prepared Python interpreter. Use `$r6-cinematic` with a brief, references and a destination rig. The entry point is [SKILL.md](SKILL.md). The CLI also runs on its own.

## Optional tools

| Tool | Use |
| --- | --- |
| FFmpeg and ffprobe | Video extraction, playblasts, sound timing and movie verification |
| Blender | Set `BLENDER` if it is outside the normal search paths. Set `R6_RIG` to the original [Aeresei v2.5 master](references/action.md#prepare-the-rig) and check `doctor`. The portable editor also accepts v2.22. For your own rig use [edited scenes and calibrated centre maps](references/production.md). |
| Studio and Rojo | Set `R6_STUDIO_RIG` to a reviewed script-free R6 model for the optional `lab` preview. The stock binary conversion requires Rojo. |
| Lune | Runs additional Luau playback comparisons when installed |

Rigs, games and source footage are separate from this project. The default release ZIP can include a local rig. Use `finish --portable` to omit the Blender file and Studio preview. Review your own assets, rights and notes before sharing any export. These tools never publish an animation to Roblox.

## Development

```sh
python scripts/r6.py test
python scripts/r6.py test --blender
python tests/release_checks.py
python tests/benchmark.py greeting stop groove walk dash point trick flip
python tests/view_sweep.py --out views.json
```

The Blender tests require the stock master. See the [benchmark and limits](references/benchmark.md), [motion format](references/motion.md), [posing](references/decisions.md), [timing](references/timing.md) and [camera](references/camera.md) guides.

For a bug report, include a minimal original example, the command, the first incorrect frame and what should have happened. For changes to the solver, include a regression test and compare both motion quality and coverage. Keep private media, credentials and third-party rigs outside pull requests.

[MIT license](LICENSE) for the code, examples and the included M11 human retargeting and M12 motion repair weights. The [pass labels](references/human-benchmark.md) retain CC BY 4.0. Third-party tools and materials retain their own terms. This project is independent of Roblox.
