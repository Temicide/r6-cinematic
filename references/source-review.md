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
