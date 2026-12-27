# Block a performance from a reference

Read the agreed story. Watch the complete action before accepting a solve. Write down the actor's **own** side, the supporting foot, the acting end, who owns each prop and the last frame before the action reverses. Use the reference clock. A command can produce a playable first pass. The animator still has to verify what it means in the game.

## Choose the strongest evidence

1. **Matching measured recording.** If the source performance is yours and comes with the corresponding six-block transform stream, pass `--recording path/to/filmed.json --source-role A --from-frame 268`. Frame 268 becomes delivery frame 1. The file needs `first`, `last`, `fps`, `wide`, `cuts`, `cam` and `roles`. Each camera sample is a position, nine row-major orientation values and twice the tangent of half the vertical field of view. Each block supplies `at` and `turn` arrays in stage space, Z up. This route reads numbers only. Check source and delivery alignment. It carries the actor and lens. Author the prop, contact, sound and event tracks separately.
2. **Original R6 movement.** Start with a story, a local motion plan or an authorized recording of transforms. Use the pose and timing tools for a new performance. The public toolkit has no automatic R6 video reader.
3. **Human movement study.** Use `--detector human` for a single visible performer. Start with the local RTMW-x reader for live action and drawn characters. Check a face turn, a folded pose and a fast accent before trusting the track. Resolve shoulders, wrists, hips and ankles against the source. Turn a bent arm into a rigid, sliding forearm. Preserve the wrist direction. Match weight, timing and support to the real action. With a local MediaPipe bundle you can work across platforms.
4. **Drawings, difficult views and mixed shots.** Mark the clearest extremes and breakdowns yourself. A still describes a pose. Give the action its missing approach, follow-through and recovery. For several stills provide a timing map. For an original performance use the story, an appropriate motion example and authored keys.

For a video, auto detection uses the human reader. Examine the numbered pages before using a result. Use all frames for contact, cuts, fast motion and short holds. `--every 3` is for a first look at long footage.

### Read hard shots

Choose `--view front`, `back`, `left` or `right` when the opening camera side is clear. Right means looking at the actor's right side. Check the shoulder attachment and each crossing, especially where clothing hides a joint.

In `observations/points.json`, `detector` names the reader, `hint` gives the quadrant tried, `roll` is a crop rotation, and `bank` is the camera roll in degrees. Inspect `reassigned` for a change of side made by the trajectory check. Low-confidence directions under `inferred` can help continue an arc through an occlusion. They are never counted as measured endpoints or proof of a contact. A pose that looks convincing can still have the wrong free hand.

When the horizon or composition reveals a different camera, set `lenses` in the marks file. For example, `{"lenses":{"1":{"yaw":-30,"pitch":34,"bank":20,"fov":42},"25":{"bank":0}}}` starts with an elevated oblique shot and levels the view at a cut on frame 25. Use any subset of these fields at each shot start. Positive pitch raises the eye. Yaw 0 faces the actor and 90 views their right side. Positive bank makes an upright line lean clockwise. FOV is vertical. A forced angle keeps the measured image points. Check the ground plane and compare adjacent shots.

### Optional human detector

For a human or drawn athlete, use `--detector human`. The optional reader estimates the body and hands. The second download helps recover the selected player when the first read drops frames. Run these once from the skill folder with the same Python used to block the shot.

```sh
python -m pip install onnxruntime
python scripts/install_rtmw.py --download
python scripts/install_rtmw.py --people --download
```

These are separate [RTMW-x](https://huggingface.co/twehrbein/ExMR#license) and [YOLOX-s](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) files, about 184 MB and 36 MB. Review the upstream licences. Only the two explicit download commands contact the model host. Use `--file PATH` in place of `--download` for a matching file or `--status` to check the cache. The installer verifies the exact release and SHA-256 before publishing to the local cache. Neither file travels with this skill.

A study saves its subject area for later blocks. Omit `--box` to reuse the saved area, or supply it again to change the area for this take. A new study defaults to the full frame. Keep the player and both wrists inside `--box LEFT,TOP,RIGHT,BOTTOM` in 0–1 picture coordinates. Check the first, middle and last positions and step through crossings in the numbered observations. A detector can follow a defender after the attacker leaves the frame. Correct actor-side joints on the last reliable pose, the crossing and the first clear pose. Use `--assist` with full marked poses. A still arm at the edge of an occlusion may be a tracking loss. Check whether the drawing itself repeats. Watch the [played comparisons](refinement.md) and read the [measured limitations](human-benchmark.md).

An explicit `--human-model` takes precedence over `R6_HUMAN_MODEL`, the verified RTMW-x cache and the macOS fallback. Use a trusted RTMW-x 384×288 SimCC ONNX export, a local [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) `.task` with the `mediapipe` package, or `--human-model vision` for [Vision](https://developer.apple.com/documentation/vision/detecting-human-body-poses-in-3d-with-vision) on supported macOS with Swift. Use measured marks if no reader is available. Inference stays local.

## Decisions the animator owns

- **Support**. Use `--support stand` for two fixed soles. Use `--support free` when you intend to supply the print or flight intervals yourself. Auto checks still feet per shot and attempts to identify a full side-view somersault. Its inferred rise is an initial estimate in studs. Override it when the reference or game gives the height. Verify the launch, airborne centre and first impact at the real frame rate.
- **Travel**. Use `--tripod` for a locked lens, or `--travel` for lateral root motion under a locked lens. Follow the floor or a fixed line to tell the difference between an actor moving and a camera moving. Forward depth, a tracking camera and a zoom can look alike. Measure stage distances and move the root explicitly when depth matters.
- **Sides**. Green means actor right on the observation pages. Orange means actor left. A frontal right hand normally begins on the left of the picture. Keep an arm's anatomical name as it passes across the chest. Check the frame before, at and after the crossing.
- **Multiple actors**. Isolate one role at a time into separate fresh candidates using the same clock. Reconcile both in one world and use one camera. Key their shared contact and separate them on release. Name the final controller and verify that only one event fires.

## Read a fixed camera performance

Use the [fixed-camera playback checks and limits](travel.md) for crossings, turning, paired jumps, foot rolls and grounded recovery.

Use this for a walk across a room, a turn and reach, a short hop, a fight rehearsal or a held pose with a change of support. Check a background corner and two separate points on the ground across the full shot. If the lens moves or a cut changes the floor, separate the shots and recover the camera first. Use the animated camera and measured positions when they exist.

```sh
python3 "$R" block "$STUDY" --out "$NEW" --detector human --tripod --travel --build
```

Start from an unposed study with its agreed story. Give the new candidate an unused output path. Keep every source frame. This fit uses one person in one view with a visible floor, automatic support, no marks and at most 2,000 frames. A region can isolate the actor. Check that it covers the entire movement. The wide view needs enough observations to connect one body across the frame. A closer pass rereads uncertain frames from the source. It leaves a gap if the new measurements cannot follow that actor.

1. **Read the turn.** A stable opening view can keep the camera fixed while the actor turns. A shoulder line that narrows as the nose moves to one side suggests a body turn. A short hip-to-neck line with shoulders still wide suggests a bow. Compare the actual sleeve over the face and the return to profile. Side estimates become unreliable on spins, inverted figures, tilted cameras and some stylized proportions. Use the original drawings to settle the direction.
2. **Read the support.** The solver estimates stage scale and lateral travel together. A quiet ankle can anchor the end of a rigid leg. See `plants` and `flights` in `observations/report.json`. Confirm the load against the original ground, then watch the sole across fractional frames. A high heel with a low toe can still be carrying weight. Look for a rise in the chest and both feet before interpreting it as a jump. A hand taking weight, a stair, a seat or a missing floor needs its own support decisions.
3. **Keep the best take.** Compare the original clock and the evaluated Blender motion at entry, load, release, impact and recovery. Inspect the second view. Look for an elbow-shaped detour carried by the single block, a slipping footprint and a hand that changes sides behind the chest. Make a [directed correction](direction.md) only on weak ranges. Preserve holds and accents and replay the result in Studio.
4. **Choose a fallback.** With a known lens, `--travel --support free` keeps the ordinary lateral fit without these support estimates. Use measured marks to override a wrong actor, limb, plant or jump. Use `--view` when you can identify the initial camera side. Depth, force, exact toe pressure and prop ownership remain uncertain in a single image stream.

## Check motion against a fixed floor

On a three-quarter walk, the solver can extend the far print through a brief overlap if the visible steps agree on speed. Verify both ends against a fixed floor grid. Extra planted frames can delay the release.

For walking and running, use every frame. Auto support looks for alternating, low, sustained sweeps of the legs across the hip. On a clear side view it can estimate ground prints and the hip path. A rolling leg loads the rear edge, passes through a flat sole, then pushes off the front edge. Watch the free leg for a premature landing. Check the entire move with a locked grid too.

For a lunge, look for one stationary heel and a change of stance width as the hips follow the advancing foot. The reader can infer a long rear print and the shorter load windows of the stepping foot across a side-view cut. Check that the forward leg clears the floor as it returns. A held kick, a camera circling the actor or a cropped ankle can make this ambiguous. Confirm the pause and the body weight on the step before retaining the print.

When the hips stay near the same place in the picture and the feet alternate, the solver can infer a following camera and approximately constant root speed. With visible displacement it estimates travel from the hip path. A treadmill, a backward step, a moving platform and a moving lens can look similar. These are estimates in stage studs. Check the direction and actual speed against the reference. Preserve the controller's speed if the game sets it.

- Inspect the first and last ticks in each `plants` row in `observations/report.json`. Check `flights` separately. The load windows can begin or end a frame early even with low drift. A missed, cropped or cut-off swing can leave gaps.
- Use `--support free` to decline automatic prints and implied travel. With a known locked lens, `--travel --support free` still measures the lateral translation. Use `--support stand` only for two stationary feet.
- Override the full set of prints in the marks file when the action calls for specific contacts. Keep `roll` off on a planted block. Set `"roll":true` to pivot from heel to toe over a ground print while the body passes. In the latter case `at` is the centre of the footprint with the leg upright. Supply or author the corresponding root travel.
- For fast starts, inspect the moving shoulder against the planted leg, then the first airborne drawing. Check the landing and the next free heel together. The solver can flag an intentional running flight for inspection. An automatic contact never certifies the story beat.

## Correct the evidence

Write JSON alongside the study. Pass it with `block STUDY --marks guide.json --out work/revision-02`. A new candidate preserves the prior one. This example describes a planted right-hand greeting with two rigid arm endpoints per drawing.

```json
{
  "view": "front",
  "support": "stand",
  "frames": {
    "1": {
      "hip": [0.50, 0.58], "neck": [0.50, 0.34], "head": [0.50, 0.27],
      "right_arm": [[0.40, 0.34], [0.39, 0.58]],
      "left_arm": [[0.60, 0.34], [0.61, 0.58]]
    },
    "12": {
      "hip": [0.51, 0.57], "neck": [0.49, 0.33], "head": [0.48, 0.26],
      "right_arm": [[0.40, 0.36], [0.35, 0.14]],
      "left_arm": [[0.59, 0.34], [0.62, 0.57]]
    }
  },
  "actions": {
    "12": {
      "what": "Reach with the right hand",
      "read": "The forearm clears the head while both soles stay flat",
      "focus": "right_arm",
      "tolerance": 0.05,
      "event": "Signal"
    }
  }
}
```

Use one-based delivery ticks. The picture origin is the top left. Each point is `[u,v]` in fractions of width and height. A third number is relative depth towards the camera in picture heights. Supply meaningful relative depths for the entire chain or keep it planar. Use the centre of each end face, especially on a block pointing at the camera. Use three points for a human limb, ordered base, elbow or knee, then tip. A torso needs hip and neck, or both paired shoulders and hips. Omit hidden joints. Check the support and counterweight on the performed take.

| Entry | Meaning |
| --- | --- |
| `"fixes": {"12":{"right_wrist":[0.35,0.14]}}` | Correct a visible joint within a detected or tracked pose and preserve the other observations. |
| `"cuts": [16,42]` | First frame of each new shot. Replaces guessed boundaries. Frame 1 is implicit. |
| `"views": {"16":"right"}` | Side for the shot starting at F16. Other shots use the global view. |
| `"panels": [1,12,24]` | One tick for each still, strictly increasing. The original video clock stays intact. |
| `"holds": [[3,4],[8,11]]` | Keep F3 through F4 and F8 through F11 on their first drawing. The next tick releases the pose. Use `[]` for continuously sampled motion. |
| `"pins": [8,9,10]` | Keep observed timing accents through curve reduction. Read the warning for any pin with no observation. |
| `"actions"` | A named cue needs an observed frame. An optional `focus` checks an arm tip, leg tip or head in the played picture. Tolerance is a fraction of picture height. |
| `"plants": [{"part":"left_leg","at":[-0.54,0],"from":1,"to":8,"yaw":0,"blend":2}]` | World print in local stage studs. Hold from F1 through F8. Use a short blend into or away from it. |
| `"flights": [{"from":8,"to":20,"height":2.4}]` | Last supported and first landed ticks. Arc height is above their centre-to-centre line. Only the interior is airborne. |

### Repair a single joint

Compare the tip of the played block with the picture first. A bad detector point can be farther from the real hand than the played motion. Measure the centre of the visible end face. Use `fixes` with any of `hip`, `neck`, `head`, `crown`, or an actor-side joint such as `left_shoulder`, `left_elbow`, `left_wrist`, `right_hip`, `right_knee` or `right_ankle`. Keep a two-number correction to preserve estimated depth. Give a third coordinate for a depth you know, measured from the central hip towards the camera in picture heights.

Each corrected drawing gets a timing pin, even with `--every`. The original measurement remains under `corrected` in `observations/points.json`. A null value marks a newly supplied point. Check nearby frames for a kink in the arc. A correction inside an automatic hold starts a fresh drawing. Move an explicit hold boundary if it would cover the correction.

Use a full drawing under `frames` when the reader missed the whole pose. Keep `fixes` on separate ticks and use `--assist` when combining full drawings with automatic detection. A leg correction disables automatic prints so the foot stays editable. Declare any known contact intervals separately. The solver still applies stock lengths, seating, explicit ground constraints and camera fitting. Verify the played result after a correction.

- A marks file that contains only actions, timing or support leaves detection on. With manual poses, use `--assist` for additional detections. Use `--track` for short two-way optical flow between marked frames. Marked frames win. Protect a change of shot with a cut.
- Give stationary feet or specific prints and flights, never both for the same interval. Keep a translating actor on a consistent world floor. Add an explicit first free pose after a grab. A named event does not establish contact.
- Keep the number of guides small enough to edit. If a landmark is wrong, repair the source measurement. If the measurement is right, correct attachment, swing, perspective or weight in the candidate.

## Preserve the source rhythm

Read the [actor through a pause](source-review.md#check-a-held-drawing-through-its-release) when the background keeps moving or the visible body changes at the image edge. Inspect the exposed poses, acting side and the first moving frame on both sides of a hold.

The full-rate reader compares complete frames against the first picture in each run. It keeps repeated drawings on twos, threes or a mixed clock, even with small compression differences. A moving hand, a cut or a protected cue breaks a run. A drifting camera or active background can hide a true hold. Watch through the release and compare `holds` in `observations/points.json` to the original clock.

Set `holds` to provide your own exposure sheet. Each inclusive range needs a measured first drawing, stays within one shot and must leave other panels, action pins and flights intact. This replaces detection and holds the actor while the camera can keep moving. For a moving hold with subtle shifts in the chest or hand, keep the measured movement. Measure the pause at full speed and step through its last two frames, the release and the next moving drawing.

## Verify the played frames

1. Compare the study's source sheets with `observations/observations-*.jpg`. Orange captions identify skipped frames. Read `points.json` for measured coordinates, method, cuts and uncertainty. Check `report.json` for coverage and assumed support. A failed solve can leave an observations-only sibling for a second attempt.
2. Open `match-01.jpg` and `match.json` from the build review. Cyan rings show the observations, amber crosses the played endpoints. The pages prioritise large position or frame-to-frame errors. The report uses picture heights and excludes the step across a cut. A small error means the playback followed the measurement. Look at the underlying arm or leg to catch an incorrect measurement.
3. Inspect the shot in silhouette and from the side without the camera move. Check when the hips load, when the acting tip overtakes the torso, and when the free side settles. Check for a broken shoulder, a leg sliding under weight, a one-frame reversal, a swallowed hold, a late takeoff or an early release. Scrub at least two frames each side of the problem. Fix the earliest bad pose and retest its neighbours.
4. Keep the story, role names, event clock, accepted contacts and frame boundaries intact through revisions. Run another checked build and compare with the previous candidate. Preserve the version with the clearer acting and verified support. Do not accept a quieter curve that erases a hit or a stronger image that breaks the game handoff. Only sign off after watching the result.

## Research behind the checks

[R6 walk feedback](https://devforum.roblox.com/t/feedback-on-2nd-r6-walk-animation/1779706) and [R6 combo feedback](https://devforum.roblox.com/t/feedback-on-r6-combo-animation/707780) motivate checking weight and the shoulder through a moving silhouette. Compare the [footskate cleanup work by Kovar, Schreiner and Gleicher](https://graphics.cs.wisc.edu/Papers/2002/KSG02/) when identifying a planted interval and blending its boundaries. The [contact discussion by Daniel Holden](https://theorangeduck.com/page/inverse-kinematics-foot-locking) explains why a low shoe alone gives unreliable stance estimates. Here each R6 leg is one rigid block. There is no extra knee to solve.

After the R6 study, review [ATHLETE.X, 5.90–6.50 s](https://www.youtube.com/watch?v=OVP9-L5qmO8&t=5s). The near foot drops, the hips pass over it and the rear leg opens late. For the [AcuSpike approach, 20.30–22.30 s](https://www.youtube.com/watch?v=FMtUqoxfR50&t=20s), compare the arms trailing during the long braking step with their forward swing at launch. Use those transitions to choose support and arm keys. Keep any footage private and separate from distributable work.
