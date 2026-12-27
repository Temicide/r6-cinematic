# Read a reference before blocking

Use the full original clip at speed first. Decide what the audience should understand, where the weight goes, who acts and whether a contact actually happens. Inspect shots and timed inserts on the same frame clock. Take responsibility for these decisions as the animator. Ask for direction only if the agreed story leaves a consequential choice open.

## Make a local shot review

Set `R` to the skill's `scripts/r6.py` and `D` to the clip study directory. A new multi-shot study with no direction file prepares `out/source-review/index.html` automatically. Use `--breakdown` when ingesting a clip to explicitly request the movie too, including on a single shot or with `--scene`. If a first body fit fails, keep that study. Inspect the missing intervals before attempting another trace.

```sh
python3 "$R" breakdown "$D" --out "$D/first-look" --movie
python3 "$R" breakdown "$D" --out "$D/roles" --seeds "$BOARD" --movie --every 4
```

Open `index.html`. Compare adjacent, unmarked images with the estimates underneath. The optional silent movie shows both views together at delivery speed. See a questionable frame in context, then return to the unmarked source. Use the original soundtrack for cues. Stars indicate measured rectangles. Question marks indicate estimates. Red marks flag competing actor regions. The reader does not infer an identity from a face.

- `breakdown.json` records the input digest, delivery clock, original and reviewed cuts, shot proposals, repeated pictures, high-change transitions, named crop ranges, ambiguity and background motion. Frame 1 is time zero of the extract. A transition at frame 36 concerns the move from 35 to 36.
- `frames.jsonl` has one row per delivery frame. The proposal interval controls only the local detector and shape checks. Image change, named tracks and background motion run on every frame. Unread frames are distinct from examined frames with no detections.
- Local subject detection uses available readers. `--readers off` leaves simple shape and motion tests active. No download is required for this review. A border could be scenery or a panel. A circular outline could be a light. A large eye is evidence for a detail shot. None establishes a full pose, a prop owner or a hit.

## Keep the source clock

Open `direction.json` beside the shot review. It is an editable start for `--scene`. Preserve the original evidence by working on a copy. The animator assigns identities, checks both sides of each cut and completes the actions. If a full-body pass stops at a close-up, check its observations directory for this file and reuse the existing source clock.

An agreed story line beginning with an exact range such as `F19–26. The signal rotates in view.` can supply the shot's `read` when the range matches a single shot. A named frame elsewhere in the story adds a review cue. It does not force a cut. A seed's existing reads, marks and camera keys take precedence. Check all short inserts, dissolves and rapid changes at full speed. A fast change can be one drawing inside a pose or a cut to another subject.

On an insert, check motion through the cut, direction of spin where the source shows it, ownership and any intruding sleeve at the edge. With a face in close-up, compare gaze, head angle and timing. Leave unseen joints unknown. Retain original acting only where the source gives no reliable measurement, and identify those intervals in the handoff.

## Follow the right person

Use a [scene file](scene.md) or a small seed file for the second pass. Keep names stable through screen reversals. Pick well-separated, unoccluded views on both sides of any crossing. Measure tight but usable rectangles as normalized left, top, right and bottom from the upper left. Include the acting endpoints when you will trace them. Keep faces, body regions and props distinct. Write the marks yourself after seeing the actual frames.

Here two performers cross on one shot. The numbers illustrate the file format. Replace them with the actual reviewed evidence.

```json
{
  "actors": {"Guide": {}, "Rider": {}},
  "shots": [{"frame": 1, "cast": {"Guide": "body", "Rider": "body"}}],
  "marks": [
    {"frame": 2, "who": "Guide", "box": [0.07, 0.14, 0.36, 0.97]},
    {"frame": 2, "who": "Rider", "box": [0.61, 0.19, 0.91, 0.92]},
    {"frame": 16, "who": "Guide", "hidden": ["right_wrist"]},
    {"frame": 19, "who": "Guide", "hidden": ["hip"]},
    {"frame": 33, "who": "Guide", "box": [0.62, 0.18, 0.88, 0.93]},
    {"frame": 33, "who": "Rider", "box": [0.10, 0.16, 0.39, 0.96]}
  ]
}
```

If you omit `shots` the study's proposed boundaries apply. Explain a change in `cut_note`. Supply a fresh anchor for each shot. Use `head_box` for faces. A torso estimate from a measured hip and neck can guide a visual check. Only a reviewed `box` can start a moving human crop. Neither a guessed joint nor a face crop authorizes a body trace.

To apply the evidence, include a trace like this in the complete direction file. Then run `block` with `--scene`. Protect channels that already work.

```json
{"who": "Guide", "from": 3, "to": 31, "via": "human", "follow": true, "channels": ["right_arm"]}
```

Do not combine `follow` with a fixed trace `box`. Each trace stays inside one shot. Anchors can sit just outside the trace in that shot. Supply marks for the other visible actors too. The reader works from each anchor in both directions, compares conflicts with the other named actors and withholds crowded or unreliable observations. A single forward track cannot safely carry identity past a collision. Add another reviewed anchor on the far side. Mark an occluded hip or neck explicitly to stop propagation. A hidden wrist need only exclude that wrist. Look at `observations/points.json` for accepted crops, exclusions and rejected frames, then `observations/report.json` for actual channel use. A missing key in the evidence still needs a designed motion or hold in the editable take.

## Interpret motion carefully

`tracks` includes the crop centre, extent and supporting method. Ordinary velocities use image heights per second, with positive X rightward and positive Y downward. Accelerations use image heights per second squared. Residuals subtract a two-dimensional background fit. The background shift itself is in fractions of frame width and height. Scale above one means the image grew. Positive roll is clockwise. Missing background leaves residuals unknown. Measurements do not cross cuts, unresolved gaps or disputed overlaps.

These are motions of rectangles. A hand entering a crop, loose padding, a turn or a different anchor can change them abruptly. Check size, perspective, camera motion and neighbouring frames before attributing momentum to a character. Use the [played scene review](scene-review.md) to inspect the actual wrist, foot, support and torso on the rig. Check depth, ownership and ground clearance in world space. Preserve deliberate freezes and moving layers during a hold. Recheck the action in the exported player. Keep source pictures, crops and review files local.

## When a limb disappears

Read across the disappearance at normal speed. Check the last clear drawing, the occluding shape and the first trustworthy return. Mark only what the camera loses. For example, add this field at the top level of the scene board used by both `breakdown --seeds` and `block --scene`.

```json
{
  "occlusions": [
    {"who": "Guide", "from": 12, "to": 16, "hidden": ["right_elbow", "right_wrist"], "read": "The far hand passes behind the coat."}
  ]
}
```

Frames are inclusive and must exist in one shot. Split at a cut. You can also hide one point for one frame in `marks`. A visible measurement for a point in its hidden range is a conflict. Check `withheld` in `frames.jsonl` and the labelled review strips. A missing point remains absent from the trace even when a curve carries the pose through the gap. Reacquire the correct side on the way out. Mark a clear anchor or direct an original action when a hidden motion could involve a catch, turn or other change of intent.

## A relaxed arm beside the body

Sometimes a whole-body reader sees a turning figure while the director has locked the torso in another view. Applying just the fitted arm to the locked body can swing it through the chest. On an isolated `human` arm trace with automatic offsets, the scene solver can compare the observed shoulder-to-wrist direction to the block in the actual lens. It can propose a hanging pose with modest forward swing and a soft return to an existing pose at the edge of the trace. The arm stays native size. Short declared occlusions can use surrounding curves when both ends agree. Depth remains ambiguous.

Check `arm_comparisons` in `observations/report.json`. The before and after readings compare the projected direction to visible observations. The speed and third difference checks look for sudden changes at and between keys. Check the selected take at speed, in profile and from above. A small image error can hide a wrong facing direction. A good reading cannot establish a contact.

The comparison skips fast or folded gestures, strong foreshortening, deliberate holds, props, contacts and explicit posing on the arm. It keeps the previous curve when the candidate loses the measured direction, disturbs protected poses or fails physical checks. Add `"arm_fit": "solver"` to that trace to keep the original fit. Use `--refinement off` for a comparison without automatic refinement. Keep the same hidden ranges in both runs.

## Check a held drawing through its release

1. Watch the entire performance once at speed. Pick the last advancing pose, the held interval and the first new drawing. Check the fingers, chin and leading foot while the background moves. A shifting subtitle can break a true hold. An advancing wrist over a still body is motion.
2. Use the human reader at full rate. Inspect `actor_holds` in `observations/points.json` for extra repeated frames found around the subject. Replay them at quarter speed. Count each exposed drawing once when judging a turn. The same drawing can occupy several frames. Check that its release is sharp and that the next arc carries through.
3. Read `disputed_track` and `reacquired` through a crossing. Two closer crops must agree with the surrounding track to recover a short loss. Compare the face, clothing, travel direction and acting side. If a bystander still takes over, choose an explicit region or split the shot. Keep genuinely hidden points absent.
4. Check `lower_cropped` and `margin`. A few detections hugging the bottom edge can put a shoe on the hem of a shirt. Keep a visible knee. Direct unseen support from the sequence. A face-only insert still needs the scene route.
5. See the paired arms, rear head touch, tucked knee or pivot from the side. Compare shoulder attachment, the joined hands, the near sleeve against the face, both feet and the line of travel. A short inferred arm path over a hidden wrist needs a clear return. Even when the picture reads well, a meeting of silhouettes cannot establish contact. Verify the block surfaces and any held prop in world space.

These estimates are for an unmarked first draft with automatic support. A cropped torso may use a neutral base. A tucked figure can float above a provisional floor. Give the character the actual height, weight shift and takeoff or landing from the story. Use the surrounding footage or a second view to direct depth. If the shot never reveals support, report the uncertainty. Do not deliver the guess as a verified jump.

For a false pause, supply the correct `holds` list, or `[]` for continuous motion. Preserve the original reference rate. For a wrong reading, fix only the responsible landmark or action and replay the adjacent poses. Confirm that correcting an ear or wrist did not change an intentional head accent, the lens or the loaded foot.
