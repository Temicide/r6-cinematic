# Review the played scene

Follow [scene direction](scene.md) through the first build. Watch every shot in sequence. The director owns the comparison and the choice. The program prepares the pictures, measures both performances and checks whether a proposed repair stays within its scope.

## Watch before editing

Use a fresh study with the agreed story, the approved rig and local reference frames. With Blender configured, `--scene … --build` normally writes `blocked-review` alongside `blocked`. A fast pass or `--refinement off` can skip this step. A failed build may still produce diagnostic views. Retain the failure until a new build passes. For a different range, or after changing the draft, make a fresh review. This example uses frames from the signal exercise.

```sh
D="$STUDY/blocked"
A="$STUDY/watch-01"
python3 "$R" direct "$D" --watch --beats 1-18 19-26 27-47 --out "$A"
python3 "$R" poses "$A" --who Lookout --first 31 --last 39 --part right_arm --quarters
```

1. Open `watch/index.html` locally. Watch `realtime.mp4` through at delivery speed, including the way into and out of each cut. Name the subject, action, support, handedness, facing and point of attention. Check where the eye goes. Watch for a lost entrance, a wrong look or a response before the cause.
2. Read the consecutive `lens` strips and play the relevant `detail` clips. Each source drawing holds its recorded exposure while Blender advances in quarter frames. A panel remains labelled with the last available source frame. Identify landmarks you doubt and the poses you trust. A single convincing frame can hide a broken arc, an accidental stall, or an early release.
3. Use the `world` strips, oblique profile and overhead view to check depth, weight transfer, elbow intent, attachment and who actually owns the prop. Red marks the right arm and teal marks the left in the diagnostic views. Look at the real rig in Blender for details. An orange wire outline is a through-surface guide for an empty. It cannot prove visibility or contact.
4. Open `report.json`. Read the world checks, visibility, contact misses, peak speeds and stationary intervals against the action. Use `poses` for one JSON row per frame or quarter frame. It gives played world transforms, endpoint velocities and accelerations, projected positions, floor clearance and signed gaps to round props. Positions are in studs, time is in seconds, velocities and accelerations use those units. Treat near-zero gaps as contact only within the agreed tolerance. Separate true contact from a planned near miss or cut before impact.

The review rebuilds the editable keys in a disposable Blender process, reopens the file, and reads the evaluated rig on a grid of four samples per frame interval, including both endpoints. One-based frame `f` is at `(f - 1) / fps` seconds. A terminal exposure holds through the last picture. The review is silent. Verify sound and the destination event clock separately. Workbench plates are for reading poses, depth and timing. Check the final image and runtime rig independently.

In profile, read the short marks at the depth of each actor's low blocks. The numbers are signed distances to a horizontal plane through that actor's origin. An actor on a step or over an edge needs the real surface checked in Blender. A camera move can hide a lift. Inspect `watch/support.json` for each actor's highest gap, deepest crossing and possible pivot changes. Use [support review](visual.md#read-the-supporting-blocks) to distinguish a sliding foot from a controlled roll. Check the drawing before and after the interval in the same shot.

## Make the smallest useful change

Keep a good draft when it already reads. For a specific failure, write an edit file outside the review folders. Copy `source` and `watch` from the draft report. Write observations about this performance. The following illustrates how to shape one passing pose in an earlier draft. It is a testable proposal, never a standard wrist pose.

```json
{
  "source": "<source from A>",
  "watch": "<watch from A>",
  "visual": {
    "intent": "The lookout signals with the right hand while the visitor makes room.",
    "at_speed": "The hand seems to skip from low to high.",
    "sequence": "The arm narrows to its end face at frames 34 to 36.",
    "uncertain": "The lens hides the wrist depth.",
    "anchors": [27, 31, 39, 46],
    "protect": [
      {"who": "Lookout", "parts": ["head", "left_arm"], "from": 27, "to": 47},
      {"who": "Lookout", "parts": ["right_arm"], "from": 39, "to": 46}
    ],
    "risk": "Keep the feet planted and clear the indicator.",
    "improvement": "Show the long edge through the lift and stop on the existing beat."
  },
  "changes": [
    {
      "who": "Lookout", "channel": "right_arm", "from": 31, "to": 39,
      "keys": {"33": [8.732, 16.948, 0], "35": [60.618, 41.397, 0], "37": [128.889, 38.906, 0]},
      "tangents": {
        "35": {"in": [36.926, 5.996, 0], "out": [36.926, 5.996, 0]},
        "37": {"in": [15.953, -8.175, 0], "out": [15.953, -8.175, 0]}
      },
      "reason": "Carry the hand outside the chest silhouette during the lift."
    }
  ]
}
```

- Protect reliable poses with `anchors` and moving passages or holds with `protect`, including intentional anime exposures and impact poses. Each protected range covers the stated world blocks on all sampled subframes. Keep the action's source clock.
- Choose one watched interval per existing channel, entirely inside a shot. Keep both ends. Keys are absolute channel values. A `null` removes an existing interior key. Tangents are slopes in channel units per frame, with `in` and `out` specified independently. The exterior of each boundary stays fixed. A tangent-only repair can change the motion between two good drawings.
- Check which blocks inherit the change. Chest changes can move both arms and the head. Reblock from the direction file for a different actor, camera, delayed channel, shot, ownership, missing action or changed agreement. Retain the earlier take. Keep a continuous story across cuts.
- Name each repair and its expected visible effect. Avoid smoothing the entire cast. Preserve held poses, sharp accents, free arcs and smaller trailing actions. Resolve bad contacts in world space even when a projection matches.

## Compare and keep one take

```sh
B="$STUDY/compare-01"
python3 "$R" direct "$D" --watch --review "$A" --plan "$EDIT" --out "$B"
python3 "$R" poses "$B" --take revision --who Lookout --first 34 --last 37 --quarters
```

Watch the full comparison, the consecutive strips and the alternate views again. Read `changed` and `rejected`. `passages` isolates each edit, flags shifted peaks, changes in stationary intervals, reduced projected length and unusually large derivatives for inspection. A speed peak can be deliberate. Check its cause and timing. The third difference measures a change in acceleration in studs per frame cubed at the delivery rate. Compare it only on the same timeline. A warning prioritizes review. Hard failures block keeping a revision.

Write a decision file using the new `watch` and `source` from B and the comparison value in `B/receipt.txt`. Choose `draft` to roll back any regression, weak gain or uncertainty. Choose `revision` only when the played movement is better and all constraints hold. Describe the actual evidence.

```json
{
  "source": "<source from B>",
  "watch": "<watch from B>",
  "comparison": "<receipt from B>",
  "choice": "revision",
  "at_speed": "The lift reads once and ends on the signal.",
  "sequence": "The arm stays readable through frames 34 to 37 and holds through frame 46.",
  "alternate": "The high view shows the indicator clear of the hand during the lift.",
  "verdict": "Keep the wider arc. The speed peak remains on frame 35."
}
```

```sh
K="$STUDY/kept-01"
python3 "$R" direct "$D" --watch --review "$B" --decision "$DECISION" --out "$K"
```

The choice is rebuilt and checked against the recorded samples. `take/best.blend` is an editable copy. `played.npz` contains the verified transforms. Sources, timing, pictures and receipts travel together. Keep them local. A draft kept for rollback can still have faults. A changed story, cut list, camera, event or constraint requires rebuilding from the direction. A change to the source files or pictures after review requires a new review.

Run `python3 "$R" build "$K/take"` and the ordinary delivery checks. Verify the exported player in Studio. Edit `motion.json` for repeatable source changes. Preserve any separate manual Blender work.

Start the next review on the retained source only if something specific still reads wrong. Record shots that needed manual direction, failed trials and the remaining uncertainties. Report actual Blender and live player evidence separately. Never count a clean geometry report as a visual judgement.
