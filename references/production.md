# Working from a reference through Blender

The agent performs the steps. Start in a fresh job directory. Point `R` to `scripts/r6.py` next to this skill. The commands work outside a game checkout. Reuse an existing project adapter when the destination already has an animation format or rig.

## Tools

`python3 "$R" doctor` reports the chosen interpreter, Blender, FFmpeg and optional tools. Python 3.10+ needs NumPy, OpenCV and Pillow. In a new environment use a job-local virtual environment if needed. `R6_PYTHON` can point to the interpreter with those packages. Set `BLENDER` to a Blender executable when needed. Use a background Blender that supports the current Action API. The portable build has been exercised in Blender 5.3. Use FFmpeg and ffprobe on PATH for video. No account, upload, remote model or add-on is necessary for a standard rig.

## From a decided story to the first take

Use [reference blocking](blocking.md) for the local detector, the measured recording route, manual guides, support, flights and comparison pages. Append `--block --build` to `study` for an editable candidate. Use `--fast` for a mesh-free build or `--render` with the local Blender setup for a clean movie. The default `--build` uses Blender when the executable and verified source rig are present. It reports a fallback to the portable build if either is unavailable.

## Read the actual source

```sh
python3 "$R" study "$D" --clip "/path/to/clip.mp4" --start 1.25 --end 4.25 --name Turn --audio
python3 "$R" study work/boards --stills one.png two.png three.jpg --frames 48 --mode scene
```

- `--start` is inclusive. `--end` is exclusive. Omit both for the whole clip. `--crop x,y,w,h` takes displayed pixels after orientation. `--box left,top,right,bottom` selects the moving subject region in fractions, for example `--box .1,.05,.73,.94`. Use the box to separate background and character motion. It leaves the framing intact.
- The default `--use match` keeps the source clock. Common video frame rates round to the nearest integer. A 29.97 fps clip uses 30 fps. Atypical rates, panels and `--use study` default to 24. Set `--fps` explicitly to preserve fast accents or a chosen project rate. Match uses source frame F at delivery frame F after resampling. The clip duration sets the count. Study allows new timing, direction and cuts.
- Inspect the numbered `out/source-*.jpg` and `out/studies-*.jpg` pages. Assess motion using adjacent frames in `ref/`. Compare suggested cuts with the pictures on **both** sides. Inspect any `out/angles-*.jpg` rows for a possible change of lens or angle on the same set. Each row shows two frames before and two after. Fast gestures can look similar. These uncertain changes are held for visual review. Correct the list in `motion.json` shots and explain any changed match boundaries in `source.cut_note`. Take extra care with flashes, match cuts, inserts, mirrored clips and rapid pans. See [timing](timing.md) for suspected holds.
- `--audio` creates a private timing WAV and estimates transient sounds in `out/accents.json` if the video has audio. Listen to check the suggested hits. `--vision 2` optionally samples every second frame locally on macOS with [Apple Vision](https://developer.apple.com/documentation/vision/detecting-human-body-poses-in-images). Inspect `out/pose-*.jpg` and `out/poses.json`. Landmarks are `[u,v,confidence]` per detected person. Check identity and body side for every pose. Block rigs, occlusions and crowded shots can defeat this. Read the silhouette instead when landmarks fail.
- For a link use accessible playback and the requested time range. If only panels are available, name the panels and estimate duration. Look first for people animating the same movement on R6. Then use a real side or front demonstration to resolve a mechanical question. See [movement studies](movement.md). Record observations and resulting changes. Borrow the movement, then stage the requested performance. Never invent views or times.

## Plan and measure

The study creates a scaffold with the measured clock and candidate shots. The empty keys are deliberate. The agent supplies the sequence in [motion.json](motion.md) without handing the work to the user. Keep the `source` object and write short `notes`. Use one action description per important beat. Include `ref` for a selected source frame when borrowing a movement or `panel` for a numbered still. Example from a timed gesture study follows.

```json
{
  "frame":27,
  "read":"The raised hand clears the brim before it swings out.",
  "points":{"Courier.head":[0.552,0.420],"Courier.right_arm":[0.395,0.303]},
  "visible":["Courier.head","Courier.right_arm"],
  "tolerance":0.025
}
```

For a matched shot, measure the same focal point at two or more distinct frames. A reference warning identifies shots where that comparison is missing. If the point disappears behind something, check the surrounding silhouettes directly and record the uncertainty. Compare the size of the head or torso and the angle of stable lines first. If several points drift together, adjust the lens or stage. If one point drifts, change the pose. Choose plausible depth from the reference. A single image cannot uniquely determine a 3D transform. Fit only the quantities the evidence supports.

```sh
python3 "$R" build "$D" --fast
python3 "$R" fit "$D" --kind body --out "$D/pose2.json"
python3 "$R" build "$D/pose2.json" --fast --out "$D/test2"
```

`fit` is optional. For a locked shot use `--kind tripod` with one lens key per shot. It fits one aim and field of view to every measured beat in the shot. For intentional camera moves use `--kind lens` to fit individual beat frames. It creates a sibling candidate only on net improvement without a new hard geometric error. Check all targets and their neighbours. A fix at one point can weaken a silhouette or another beat. The comparison sheet marks measurements in gold and calculated positions in mint. Keep the better candidate as the source for later builds.

## Review and revise

`build` writes to `build/<name>` beside the source. Use `--out` for alternatives. Inspect `qa.json` and the `review` folder. Geometric errors leave a review and withhold the game kit. Warnings need a visual decision. Reruns compare the previous files with their saved hashes. A changed Blender file or an extra personal file is preserved. Choose another output location.

| Question | Inspect |
| --- | --- |
| Does each beat read? | `blocking.mp4`, then `poses-*.jpg` at thumbnail size. Further actors have their own side and gameplay sheets |
| Did it follow the source? | `compare-*.jpg`, `reference.mp4` for matched footage, `qa.json` screen errors |
| Does it drift between beats? | For matched footage, mark the same part twice within a shot. `tracked-*.jpg` and `tracking.json` report two-way optical flow estimates and skipped intervals. Confirm flagged frames by eye and add the observed point before fitting. The estimate can follow texture or a background instead of a limb. |
| Does the [camera](camera.md) follow the source? | `camera.png` and `camera.json`, background edges, the entry and exit frames and the actual movie at normal speed |
| Where does it hitch? | `arcs-*.jpg` for projected endpoints, `spacing-*.png` for world displacement and `timing.mp4` for the two readings |
| Does it survive export? | The clean movie, `game/exports.json`, then the [Studio lab and game](playback.md) |

`--fast` skips Blender. `--stills-only` skips diagnostic movies. For a game preview use `build "$D" --render --width 960 --samples 8` or the requested resolution. For an empty view check the camera on both sides of the cut. Check a prop's lowest corner or rim against the floor while it spins. The preview is silent by design. The default preview uses your existing labelled rig, lighting and a plain background. The Studio viewer can show a floor grid. The six rig parts retain their original meshes and textures. Check `render-check.json` and examine frames with nearly uniform colour. A completely blank movie fails. For an edited set, inspect the actual walls and floor too. `--keep-frames` retains the rendered PNG sequence locally. `verify "$B" --source "$D"` checks the current take and media against the build. Include the exact candidate file when it differs from `motion.json`.

## Blender polish

Open a copy of the built `.blend`. The file contains the six rigid blocks per actor, a Root control, shot and cue markers, one camera per shot, lighting, prop controllers and the motion plan as a text block. Prop controllers are Blender empties. Attach a copy of a supplied asset for a finished prop. The Studio viewer has temporary guides. Toggle overlays to see the controls. In Pose Mode edit the named bones. The head follows the torso in the armature. Keep the Root for controller movement. Use the torso for compression and counterturn. Locked feet and mounted props follow their Plant and Grip targets during the declared windows. Move those windows in the plan.

Scrub around contacts. Check the hand or toe in [Motion Paths](https://docs.blender.org/manual/en/latest/animation/motion_paths.html). For precise block endpoints inspect the exported arc sheets as well. In the [Graph Editor](https://docs.blender.org/manual/en/5.0/editors/graph_editor/fcurves/properties.html) keep intentional holds Constant, smooth only the channels that need it and inspect nearby keys. Retain the shot rate, frame range and aspect. Use ordinary rigid transforms with no animated scale. Save a separate packed file and read it back.

```sh
python3 "$R" build "$D" --edited "$D/polish.blend" --out "$D/polished" --render
python3 "$R" verify "$D/polished" --source "$D"
```

For another Blender rig, inspect its rest axes and controllers first. Constrain unit-scale empties to evaluated **part centres** with orientation corrected to this skill's neutral axes. One Blender unit must represent one stud. Set the active perspective camera and match the frame range. Supply `--map` with a file of this form, plus the matching actor and prop plan.

```json
{"actors":{"Lead":{"torso":"ChestCentre","head":"HeadCentre","right_arm":"RA","left_arm":"LA","right_leg":"RL","left_leg":"LL"}},"props":{}}
```

The mapped rig supplies the six evaluated transforms, lens and any named props. For controller motion, either use the plan's travel or add `"roots":{"Lead":"ControllerCentre"}` to the map. The object sits at the HumanoidRootPart centre, normally three studs above the floor in neutral, with the same corrected axes. Keep the planned cycle displacement for a loop. Use the plan for exposure intent, constraints, cuts, cues and masks. A mapped release includes `centres.json` for re-export. Check a neutral frame and a known asymmetric pose before a full pass. Use a packed standalone file because the copy builds in isolation. The exporter samples integer delivery frames. Match the authored cadence and inspect the between-frame playback in Studio. Curves between those integer samples are reconstructed for the game.

## Handoff

Use `finish` after reviewing. In `--notes` name at least one observed result and any remaining limitation. Specify `--zip` for a new destination. A release omits the reference frames, comparison pages and timing audio. It includes the game kit and detached plan, plus any rendered preview. Default packaging can include the editable Blender file and a Studio preview place when a local rig is available. Use `--portable` to omit those rig files. For an edited Blender take the detached plan predates the edits, so keep the actual edited file separately. Keep approved work intact on subsequent revisions. To exercise the portable regression kit run `python3 "$R" test --blender`. Lune adds runtime comparisons when available.
