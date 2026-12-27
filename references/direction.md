# Direct a performance from playback

Astra, or the animator using this skill, makes the acting decisions. The local tools measure motion, preserve the source and replay proposed edits. They do not contact a model service or pretend to perform the visual review. The same process works with an animator writing the plan by hand.

Start with a single measured actor on a full-rate timeline. Read the agreed story. Use the existing R6 rig, an unaltered source study, a fitted take and Blender. Keep the study, contact sheets, movie, motion data and any notes containing user material private. Use a fresh sibling folder on every pass. In the commands below, `R` points to `scripts/r6.py` and `TAKE` is the blocked folder.

## First watch the motion

Start with [visual direction and the rollback decision](visual.md) for a measured take. `--watch` renders the reloaded Blender scene, the entire ordered comparison and consecutive beat views. This page describes the numerical data, optional guides, lighter diagnostic drawings and a separate goal-based search. The goal search can rank several proposals. Visual direction compares one change and waits for an explicit decision.

```sh
python "$R" direct "$TAKE" --out work/read-01 --movie
python "$R" poses work/read-01 --first 20 --last 27 --part right_arm
```

1. Watch the source and the complete played motion at normal speed. Identify the action and its rhythm. Mark which side performs the task, where weight arrives, the contact or gesture, the first free drawing, follow-through and recovery. For a loop also check the join. Measure the camera separately. Check a stationary background before interpreting a turn or translation.
2. Use `index.json` for cuts, holds, short windows with context on either side, fast motions, suspected exchanges and disagreement. These are prompts to look. A fast reversal may be an intentional strike. Watch the adjoining exposures. The full path remains available at every tick. Use `--at 20 21 22 23 24` on a new review to request specific stills. Without FFmpeg, omit `--movie` and inspect the numbered images and Blender timeline.
3. Check the uncluttered reference first. Compare it with the measured points, then inspect the blocks through the shot camera and from the side in Blender. In a connected session use Blender MCP to inspect and pose on the existing controls. Keep any open working scene intact. The review plates draw evaluated Blender transforms. Confirm overlaps, occlusion and lighting on the real rig before deciding.
4. If a turn, occlusion or bent limb is ambiguous, compare the same take with an articulated guide. A second model can make a confidently wrong assignment. Check the shoulder, elbow, wrist and opposite side before acting. Keep the original take available if the guide fails.

## Optional articulated estimates

```sh
python "$R" direct "$TAKE" --guide m11 --out work/temporal --movie
python scripts/install_rtmw.py --depth --download
python "$R" direct "$TAKE" --guide rtmw3d --out work/depth --movie --at 21 22 23 24
python "$R" poses work/depth --first 22 --part right_arm left_arm
```

The default `off` displays image evidence. M11 uses the detected sequence, so a persistent side error can survive. RTMW3D reads the original local frames and crops independently of the chosen R6 pose. It needs ONNX Runtime and the optional [RTMW3D-x ONNX export](https://huggingface.co/Soykaf/RTMW3D-x/tree/a4f0d54c52ee44ee4e1dda1936d714490c6234d2/onnx) marked Apache-2.0. Review the model's terms before use. The [RTMW paper](https://arxiv.org/abs/2407.08634) describes the model. For offline use, replace `--download` with `--file /path/to/model.onnx`. The installer checks the exact size and digest. The weights stay outside this repository. For an older study without recorded regions use `--box left,top,right,bottom` in normalized image units. A tracked region takes precedence.

The guide is an articulated observation of the motion. R15 is optional. Inspect a matching R15 playback if one exists. Keep raw human measurements separate from any R15 proportions, IK choices or joint limits. Avoid copying the forearm angle onto a whole R6 arm. On a reach, keep the wrist path and the negative space around the face. Let the block move at the shoulder and let the chest turn. During a push, anchor the hand and move the mass away from it. On a carry, keep the grip spacing and let the hips counterbalance. In acting, the gaze can change before the shoulders. In fast action, key the passing position that explains the change of direction. Preserve intentional stillness, uneven spacing and the release of held drawings.

## Author the decision

Record the observed defect, the frames that can move and a concrete image goal. Use the `source` from the matching index. A goal is a point read by the animator from the original image, in normalized coordinates from the top left. State the desired contact on its original frame. Never substitute a confidence peak for a visible mark. If the point is hidden, use an adjacent visible goal to evaluate the passage. If there is no adequate evidence, preserve the pose and flag the uncertainty.

Here is the shape of a plan for an illustrative eight-frame reach. Read the actual pose and coordinates for the performance before using it.

```json
{
  "source": "replace with index.json source",
  "intent": "Keep the supporting foot down. Reach a handle on frame 5 and release on 7.",
  "protect": [2, 4, 7, 8],
  "goals": [{"frame": 5, "part": "right_arm", "at": [0.57, 0.44], "weight": 1}],
  "trials": [{
    "name": "Lead with the chest",
    "reason": "The wrist stops short as the chest squares up early. Keep the crossing arm clear.",
    "keys": {
      "5": {"twist": 8, "right_arm": {"seat": [1.36, 0.04, 0.72], "direction": [0.16, 0.97, 0.18]}},
      "6": {"twist": 5, "right_arm": {"direction": [0.21, 0.96, 0.08]}}
    }
  }]
}
```

- Use the actor's own `right_arm`, `left_arm`, `right_leg` or `left_leg`. A goal can also use the head centre, torso top (`neck`) or torso bottom (`hip`). Give a separate entry for each observed goal. Weights are positive, up to 10.
- Keys specify absolute values at individual delivery frames. Author each drawing that should move. Each trial starts from the same take. A frame omitted between two keys retains its original drawing. Only the adjacent subframes may interpolate into the correction.
- `direction` points down the block from the proximal end toward its tip in stage XYZ, with Z up. Use any nonzero length. `seat` places that proximal end in studs relative to the chest centre in chest axes for arms, or to the hip in facing axes for legs. Omit it to keep the normal rig solve. `roll` sets twist around the block. `lean`, `tilt`, `twist` and `look` use the rig's degree conventions. `hip` sets height and `move` sets the two local horizontal offsets. Keep the camera, delivery clock, plants and flight intervals fixed.
- Provide up to 12 alternatives. Protect good anchors yourself. Source pins, hand-marked frames, cuts, held drawings and their boundary constraints are also checked. Fix incorrectly measured anchors in a new blocking pass. Use the normal rig controls for loops, multiple actors, explicit contact changes, different timing or a new shot.

```sh
python "$R" direct "$TAKE" --out work/test-01 --plan work/choice.json --guide m11 --movie
python "$R" direct work/test-01/take --out work/read-02 --movie
```

## Decide from the replays

Examine `report.json` and `take/best.blend`. The tool samples all six blocks and the lens four times per frame in a disposable Blender process. It checks for changes outside the edit, new separations and intersections, floor errors, support drift, side exchanges, speed spikes and losses at visible points. A detached block cannot win by getting the tip right. In the goal-based search only a measurable gain at the animator’s goals can be retained. Rejected trials leave the source untouched. If every trial fails, the copy keeps the original. Numeric checks have tolerances and cannot judge intent. An existing defect can still be present.

Review the new take in Blender and in Studio, including the unedited beats. Check the silhouette at game scale, contact from another angle, shoulder seams, weight transfer, clipping, gaze and the return to play. If the safer-looking score reads worse, keep the earlier take. Try a new plan based on that take's review. Repeat while there is a specific, defensible gain. Record the kept path, source hash, frame ranges, what improved, remaining concerns and verification in the private animation folder. On resume, read that record and STORY.md before continuing. A release still requires the ordinary build and review.

## Read the measurements

`poses` returns one JSON object per requested frame and uses null for unknowns. Its directions, seats and UVs describe the **input** take. Inspect the retained take separately for subsequent edits. `trajectory.npz` holds arrays on the delivery clock. Load with `numpy.load(path, allow_pickle=False)`. The index records joint order and segment pairs.

- `image`, `seen`, `corrected`, `suggestion` and `guide_projected` separate measurements, interventions and estimates. Array image coordinates are measured from the optical centre in picture heights, Y up. The command converts UVs back to the original picture. `raw_wholebody`, when present, retains all 133 winning bins or image positions and peak responses for each local crop.
- `guide_world`, `velocity`, `acceleration`, `guide_orientation`, `bone_basis` and `bone_direction` give estimated stage motion. The 21 slots include optional feet and hand landmarks. Missing joints and indeterminate bend planes remain NaN. Rotations use right-handed column bases. A bone line alone cannot determine axial roll. Derivatives use seconds and stop at cuts and missing observations.
- `lens`, `fov`, `played`, `played_screen`, `played_bottom`, `played_tips` and their derivatives describe the R6 playback. `before.npz` and `take/played.npz` contain the actual quarter-frame samples. `constrained_support` is a rig condition. `guide_support` is a model prediction. Height near the floor and the pelvis above the ankle are cues to balance. Neither is a force measurement. Single-view scale, absolute depth and camera travel remain ambiguous.

## What one difficult development shot showed

The live attack from the [five-clip study](human-benchmark.md) used [Shev123's CC0 footage](https://commons.wikimedia.org/wiki/File:Paris_Volley_Resovia,_24_October_2013_-_31_-_Fin_du_permier_set.webm), zero-based frames 83–132 cropped to x 76–1012 and y 336–1080, delivered at 24 fps. A crossing actor pulled the tracked wrist down on frame 22. The animator keyed frames 20–27 and kept the takeoff and landing. Raising the striking shoulder further required drawing the opposite arm away from the thigh. Numbers use earlier visible labels and the same 50-frame Blender playback for every row. Errors use percent of picture height.

| Input to the decision | Mean wrist error | Wrist arc error | Strike error | Visible tips within 5% | First landing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing measured take with automatic repair | 3.172 | 2.668 | 6.628 | 70/104 | 34 |
| Directed from footage and R6 playback | 2.453 | 1.765 | 3.767 | 75/104 | 34 |
| Second pass with the articulated guide | 2.459 | 1.841 | 3.294 | 75/104 | 34 |

Both directed exports passed 2,100 block checks each in local Studio Play, including seven times within each frame interval. The largest between-key positional discrepancy was 0.0084 stud. Both retained the same 15 pre-existing overlap samples elsewhere in the take. The animator had already seen the shot, the second pass benefited from the first and the benchmark labels had been available. This demonstrates a repair and its tradeoffs on a known example. It cannot establish a general advantage for the guide.

## Does an estimated skeleton improve the edit?

Try directing from the reference and the R6 replay first. Ask for depth when you have a concrete question about a hidden limb, a grip or a foreshortened reach. A second look can correct a particular pose while making only a small difference across a shot.

We selected one [ASPset-510](https://github.com/anibali/aspset-510) recording for each of two held-out performers and three camera positions by a fixed hash before viewing. At 50 fps the six clips span 936 frames. One fixed crop per shot came from the supplied bounding boxes. All arms used the same crop, performer, clock, RTMW measurements, geometric solver, automatic repair, locked camera and lateral travel. No marker positions informed the edits.

The directing assistant inspected reference and Blender playback, set goals for up to two ranges and 20 edited frames per clip, tried up to four plans, then froze the choices for all six clips. The assisted pass started from the same original takes and could keep the earlier choices. It also saw the RTMW3D estimate, which supplied 895 of 936 frames. The same assistant saw both passes. The second pass includes the benefit of another look.

We froze those choices before opening the 3D labels for scoring. Each crop was checked against the supplied camera calibration, including the world-to-camera transform. All 15,912 joint projections fell inside the boxes with an 18-pixel margin. We projected the four R6 tips from actual Blender playback. The target was the anatomical wrist or ankle even when occluded. Errors are in percent of crop height. Arc measures the change in wrist error per frame. Jitter measures the second difference of all four tip errors. Lower is better on those columns.

| Playback | Wrist | Arc | Jitter | Wrist reversals | Tips within 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic | 2.413 | 0.662 | 0.618 | 14/555 | 2,531/3,744 |
| Directed with the pictures and replay | 2.312 | 0.648 | 0.614 | 8/555 | 2,552/3,744 |
| Directed with the additional 3D guide | 2.305 | 0.644 | 0.609 | 8/555 | 2,552/3,744 |

A reversal requires target separation above 8% and a reduction of more than 8% of picture height in summed error when exchanging sides. Weighting clips equally gave mean wrist errors of 2.373%, 2.262% and 2.255%. Mean absolute timing error at each hand’s highest image position **increased** from 13.50 to 13.83 and 13.92 frames. The largest outlier was a repeated reach. A height maximum alone can select the wrong beat.

The edits addressed arms. All three passes had 5.818% foot error, 22 ankle reversals in 673 separated frames, 1.88° projected trunk inclination error and 401 of 3,726 quarter samples with an overlap above 0.18 stud. Three clips failed the framing check and were withheld from export. All six remained in the scores. At 30 inferred stances the median horizontal extent of the R6 foot tip was 0.470 stud, with a worst case of 3.879. All passed over a brief airborne heel flick without lifting both soles. Treat these as failed movement checks even when the wrist looks good.

**Reproduction details.** The recordings in order were 1e28-0008 left, 1e28-0070 mid, 1e28-0048 right, 8a59-0115 left, 8a59-0016 mid and 8a59-0118 right. We used the full clips. The corresponding crops in source pixels as x, y, width, height were (1072,852,400,572), (1844,836,1344,580), (1568,854,1166,490), (1326,930,230,442), (1840,886,314,498) and (2056,878,392,472). We treated an ankle within 0.105 m of its low reference height and moving below 0.74 m/s for five frames as likely planted. The airborne check required six frames with both ankles up over 0.135 m or both block soles over 0.17 stud. These are motion cues.

On a 16 GB M4 the automatic builds took 65–139 seconds per clip. Preparing the additional guide and playback checks took 23–73 seconds per clip, excluding the animator’s time. These cases do not establish a general advantage for a specific model or R15. Only two people appear, aggregate model tests had used these performers before, the clips all have fixed cameras and we tested one estimated skeleton. The measurements and editable source stay local.
