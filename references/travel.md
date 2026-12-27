# Moving across a fixed shot

Use this path when the floor and background stay in place as the performer moves. Good examples include rising from a chair, moving into a reach, changing direction and a standing jump. A slow tracking shot can disguise several steps. Check two background features near opposite edges before choosing it.

Start with the agreed story, an authorized clip and an unposed study. Keep the source clock and one consistent crop around the whole movement. Use the local human reader with person detection when available. From the skill folder, run the following with a new output directory.

```sh
python scripts/r6.py block "$STUDY" --detector human --tripod --travel --out "$TAKE" --build
python scripts/r6.py direct "$TAKE" --out "$REVIEW" --watch
```

This solve needs a single connected performance with a visible floor, full sampling and automatic support. It limits the special fit to 2,000 frames. Split longer footage on real shot boundaries. Use ordinary human detection with measured points for an uncertain subject, a moving camera, stylized perspective or a cropped body. With an authored root and a reliable lens, `--travel --support free` disables estimated prints.

## Check each decision in playback

1. **Follow one person.** A new study remembers the normalized `--box`, including an explicit crop within the picture. Blocking reuses it unless you override it. Without a saved area the reader searches the full frame. Use exactly the same rectangle when comparing approaches. Compare the first clear chest, the crossing and the last clear chest. A fast turn can move the hip and neck together. Repeated stretches where just one moves can indicate two bodies in a single pose. The reader rechecks that case against a separate person track. It looks for agreement across distant parts of the original. When identity stays ambiguous, reduce the region or supply marks. Inspect gaps as well as accepted joints.
2. **Locate the turn in the torso.** Compare face direction, which shoulder hides the chest, hip width, and the step that takes weight. Keep the floor fixed. An in-place twist should change the silhouette while a stationary background stays still. A flipped body can put both wrists close to the right pixels. Check from the side.
3. **Read the foot from heel through toe.** Look for a planted end rolling through one footprint. A one-frame thigh reversal can create a visible twitch while the tip hardly moves. The local repair checks adjacent keys, follows the loaded end, tests clearance and protects marks, cuts, flights, holds and pinned frames. Check each reported `supported_rolls` range and a few frames either side. A real change of direction needs its own key.
4. **Separate a tuck from a step.** If both shoes rise together in a nearly straight-on jump, one rigid leg can appear to shorten. Inspect both ends of the jump and the changing space below the pelvis. The paired fit needs two measured ankles, similar heights and a stable torso. It preserves the takeoff and landing keys. For a scissor kick or a staggered landing, provide the separate plants and flight manually.
5. **Let the hips accept the weight.** Compare the lowest point after landing with the reference. Lean the chest and let the leg blocks swing in depth about the foot. Look for an arm continuing with the elbow when the wrist disappears. The elbow is a direction cue. It does not establish hand contact.
6. **Watch for an approach.** If a person grows in the frame and the supporting shoe tracks downward over several steps, the camera may be looking down a sloped line of sight. Use the same stationary lens for the whole passage. Keep the last quiet ankle planted through the start of the heel roll. Judge the rise of a light hop against the floor between prints. A lifted knee alone can give a false takeoff.

Review `observations/report.json`, the ordered source frames and the actual Blender action. Include the next free drawing and the final recovery. Use [directed edits](direction.md) on the bad passage only. Keep the earlier take until the replay and Studio comparison agree.

## Reading a change of direction

Use the recovered world path as a draft. Open the synchronized review in both the delivery camera and the side view. Look at the drawings before and after the instant of maximum overlap.

| What you see | What the automatic draft can do | What to check in motion |
| --- | --- | --- |
| An enormous stretch at the entrance or exit while one end of the spine stays still | The RTMW reader tries a tighter region around the consistent end. It requires fresh hip and neck observations for the whole disputed interval. | Confirm the same person's head, shoes and acting side on both sides of the repair. If the reader stops, isolate the intended performer or mark the uncertain poses. |
| A turn through profile into the opposite view | In a level, locked shot with clear shoulder order and a head profile, the solver follows one continuous heading. The wrist paths can pass across the chest. A sustained close hand pair can travel together. | Watch the shoulder that first hides the chest. Check the actual direction of rotation, the gap between the sleeves, any prop and the release. A glance alone cannot establish a full turn. |
| A fast low sweep across the supporting ankle with a rise on either side | On an advancing step the solver can extend an existing plant over the same observed stationary ankle. The other leg stays free through the sweep. | Check the last grounded drawing, the foot order at the crossing and the first clear release. Keep the travelling foot free even if the tips coincide for a frame. |
| Repeated front or rear knee lifts with both hands reaching toward the leg | The solver can use the opposite support, visible knee, moving ankle and joined reach to show the raised leg in front. The whole R6 leg carries the height. | A side view should show the forward lift, a connected hip, and the hands over the raised leg. Verify the support before changing the grip. A high kick with free arms calls for a different pose. |
| The body turns and then folds low | During a partial turn the reader checks the order of both hip and shoulder pairs and a passing profile. The bend can happen later in the shot. | Look for a continuous turn of the chest. Keep the head free to lead or follow. A glance or a sideways lean can fool a frontal view. |
| Both legs seem to change sides for a few drawings | For disputed labels the reader tests whether both ankles jump together at entry and exit, and checks the alternative path across the interval. | Follow each shoe back to a clear pose. Preserve a true crossing, takeoff or weight change. |
| One knee goes down and the other foot takes weight | A sustained low shin and opposite support allow the hips to drop. The rigid rear leg sweeps down in depth. | Check the rear corner against the floor, the loaded shoe and the first drawing of the rise. A deep bow can look like a kneel. |
| Both hands stay together through a swing | The solver can turn the shoulders under a separate gaze and close a depth gap between the sleeve ends. | Follow the gap from a second view at windup, maximum speed and exit. For a prop, check each face against the handle independently. Keep a real release. |
| Two hands rise together, then appear to merge in profile | When both forearms support a sustained lift, the solver can bring the cuffs forward together. It can offset the hidden sleeve slightly below the visible one. | Inspect both end faces from overhead. Treat the stagger as an inference. Check for a real handoff, two different targets or a release before accepting it. |
| The second shoe arrives close to the first | A small roll about the planted end can clear the other block between keys while keeping the print fixed. | Inspect both soles and hips through the change of support. Verify that the moving foot still arrives on the original frame. |
| A free arm flicks forward and back as the chest turns | A bounded correction follows the observed elbow and wrist through the turn. It leaves the other arm alone and checks clearance between keys. | Check the outgoing arc at speed. Mark a deliberate snap, strike or held drawing before blocking. |

These estimates use the local two-dimensional human observations. They need consistent evidence across time. Read the take's notes to see which decisions were applied. During a turn, independently check the ankles even if the hands look right. During a lift, inspect both the screen position and the hand-to-knee distance. If a locked view hides the movement that matters, keep the reference timing and repair just the affected blocks with [visual review](visual.md).

## What the checks show

We kept the camera, 50 fps clock, input crop, RTMW reader, automatic repair and export criteria fixed for six previously unopened [ASPset-510](https://github.com/anibali/aspset-510) sports clips. They cover 1,214 frames and 4,856 wrist and ankle targets. The actors already appeared in development. The original capture data supplied the target projections after the two candidates were frozen. Both versions found 1,194 frames. Scores include every played frame and cases that failed export.

| Metric | Previous release | Frozen fixed-camera trial |
| --- | ---: | ---: |
| Endpoints within 5% of cropped picture height | 3,166 | 3,607 |
| Takes passing export | 2 / 6 | 4 / 6 |
| Clear arm and leg exchanges | 28 | 10 |
| Mean wrist error in picture heights | 8.77% | 7.61% |
| Mean foot error in picture heights | 13.20% | 11.48% |
| Median planted tip travel in studs | 0.487 | 0.047 |
| 90th percentile planted tip travel in studs | 1.670 | 1.079 |
| Mean torso direction error | 8.48° | 8.55° |
| Local processing time, 16 GB M4 | 804 s | 755 s |

After opening those results we corrected a spectator crossing, a reversing support leg and an implausible split on a tucked jump. A further check on a player approaching a fixed camera improved 696 to 731 of 844 endpoints within tolerance. Wrist error fell from 1.18% to 0.89% of picture height and foot error fell from 5.08% to 3.91%. The mean heading error on that same shot increased from 9.7° to 12.3° and the hip path error rose from 0.82% to 0.95%. We then used all 18 available shots for development. In this later pass 12,692 of 14,416 endpoints fell within the same tolerance. All 18 exported. Studio sampled 3,604 frames at seven instants per frame across six blocks. All 151,368 comparisons passed, with the largest block discrepancy below 0.015 stud. That measures playback agreement only.

We checked for a side exchange only when the projected endpoints were more than 8% of picture height apart and swapping the pair improved their summed distance by more than 8%. One arm and eight leg exchanges remained. The stance estimate uses low, slow feet in measured 3D for at least five ticks. The longest residual slide reached 1.82 studs. Heading still missed by more than a quarter turn on 53 frames. Treat a spin, a hand near the face, a cropped shoe, a stair, a prop or a person obscuring the performer as a reason to inspect the original sequence before export. The 18-shot results are development measurements. A separate test is needed to establish how often these fixes generalize.
