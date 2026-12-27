# Direct motion from the pictures

Treat mocap as a first draft. You direct and verify the performance in this session. Use the measurements for timing, trajectory, momentum, body orientation and possible poses. Decide what the action means by watching it. An estimate can put a hand in the right place in a still and have it travel through the wrong side of the body.

This workflow runs locally on a measured single actor. It needs Blender, FFmpeg and the ordinary [blocking setup](blocking.md). Use a private working folder. Keep the source, notes, picture strips, movies and all measurements there. In the examples `R` is the path to `scripts/r6.py` and `D` is an agreed, blocked take. Use a fresh output directory on each pass.

## Start with the full shot

1. Read STORY.md and the last decision. State the task in one sentence, including who leads and where weight lands. Play the original in order, at its delivery rate. Check camera movement against the background. Compare the player at the intended gameplay or shot size. Track the performer's own left and right through turns.
2. Watch the source alongside the reloaded, keyed Blender rig. Compare anticipation, drive, impact, release and recovery. For quiet acting try gaze, breath, weight shift, gesture and response. Check both sides of the join for a loop. Keep a strong draft when it already reads.
3. Pick the smallest weak interval. Confirm what happens before and after it. Distinguish reliable anchors, dubious observations and a visible fault. A blocking error spanning the whole take calls for another blocking pass. A scene cut, identity change, unseen leg or lost prop deserves attention before local polish.

```sh
python "$R" direct "$D" --out work/first --watch
python "$R" poses work/first --first 19 --last 26 --part right_arm
python "$R" direct "$D" --out work/load --watch --beats 19-26 --at 21 22 23 24
```

Start with `watch/replay.mp4`. Then read the numbered overview and consecutive `watch/beat-01-001.jpg` pages in order. Inspect `watch/beat-01.mp4` at its encoded rate for quarter-speed playback with an alternate camera. It holds the last source exposure while the rig plays three genuine in-betweens. There is no invented source motion. Red and orange are the actor's right arm and leg. Teal and green are the left. The side camera reveals depth, clipping, weight and bad arcs. Its framing is for diagnosis only.

The first pass suggests short intervals in `index.json` under `attention`. It can miss a poor movement. Always include the actual story beats. Use inclusive one-based ranges, separate ranges at cuts and leave a good drawing at each end. Look for moving hands during a painted hold, a foot that glides under a still pelvis, a second unmotivated preparation, the wrong arm after a crossing, or a contact that arrives early. Verify observations with the full frames and the Blender controls. In a connected session use Blender MCP. Keep work in a separate scene or a disposable process.

If playback is ambiguous, repeat the read with `--guide m11` or `--guide rtmw3d` and use the same guide for the proposal. A measured BVH study shows its recorded skeleton. Read [pose and guide conventions](direction.md). An R15 preview can help explain a hard turn. Preserve the original measurements and the R6 silhouette.

## Read the supporting blocks

A camera following the torso can hide a floating actor. In the slow profile a short line marks the horizontal plane at each low block's depth. The dotted line joins the lowest block to that plane. Read the signed distances in studs alongside the reference. A negative number means a block crosses the plane. Check the side, source and actual surface before deciding what needs a key. Platforms, stairs, hangs and jumps may all be intentional.

Use `watch/support.json` to find subframe excursions, their peaks and near-plane intervals. The plane passes through the actor's stage origin. `end_drift` tracks the centre of the distal face. `best_corner_drift` measures the least drift among corners that stayed near the plane through that interval. A rolling shoe can move its centre while an edge stays put. No common corner may indicate a change of pivot. These measurements cannot establish weight bearing on their own.

For automatic review, short selected gaps include their edges in the same shot. Check the last load, first free drawing, first return and settle. For a long passage, unmarked contact or missed action, name the whole interval with `--beats`. Respect any flight the story requires. Pin a planted end only when the source supports it. Play both versions and check the effect on the torso and camera.

## Choose what to preserve

| Motion | Look for | Local repair worth testing |
| --- | --- | --- |
| Two-handed grip or carry | Do the hands maintain their relative depth during the turn? | Key both blocks together for the one loose drawing. Preserve the grip before and after. |
| Reach, throw or strike | Where is the hand loaded, and when does the shoulder lead? | Translate the upper end, turn the rigid arm through the arc and keep the contact. Check face clearance. |
| Running, footwork or landing | Does the pelvis pass over the supporting foot before push-off? | Correct the passing leg in flight. Reblock a mistaken plant or a root path that misses the support. |
| Drawn pause or sudden accent | Which exact drawing releases? Is the smear intentional? | Keep the repeated drawings and the first arrival. Edit the spacing just outside the hold. |
| Gesture or reaction | Can the gaze lead the chest and the hand settle later? | Delay the free limb locally while protecting the look, the resting pose and the response. |

## Test one change

This example illustrates a false dip in a raised arm. Read the matching `source` and `watch` strings from `work/load/report.json`. Replace the descriptions, frame numbers and coordinates with observations from the actual shot. The plan contains one alternative. The source stays intact.

```json
{
  "source": "draft source digest",
  "intent": "Keep the reach on 24 and the body's path through the air.",
  "visual": {
    "watch": "draft watch digest",
    "from": 21,
    "to": 24,
    "reference": "The hand stays high behind the head, then opens above the shoulder.",
    "problem": "The played arm drops to the waist for one drawing and snaps back up.",
    "expected": "Carry the loaded arm around the shoulder in one continuous arc.",
    "channels": ["right_arm"],
    "anchors": [
      {"frame": 21, "reason": "The shoulder is loaded and the hand is still high."},
      {"frame": 24, "reason": "The extension arrives on the original impact."}
    ],
    "uncertain": [
      {"part": "right_arm", "from": 21, "to": 23, "reason": "A second performer crosses the wrist."}
    ],
    "balance": "The pose is airborne. Preserve the mass-centre arc while the free arm moves."
  },
  "goals": [{"frame": 22, "part": "right_arm", "at": [0.588, 0.410]}],
  "trials": [{
    "name": "Carry the load",
    "reason": "The elbow passes high instead of folding toward the waist.",
    "keys": {"22": {"right_arm": {"direction": [0.62, -0.70, 0.41], "seat": [1.137, 0.30, 0.49]}}}
  }]
}
```

Only list blocks you intend to change. State each known uncertainty or give an empty array. Use `goals` for actual image evidence, in fractions from the top left. Omit them when the problem is depth, a grip or timing without an accurate visible point. Never invent a mark. The optional `balance` explanation allows one free arm in uninterrupted flight to share a small translation with the rig. The mass centre, torso path and every other relative block pose are checked. Omit it for ordinary poses.

For a timing change, replace `keys` with the field inside the following object. The wrist reads the earlier part of the existing swing at frame 23. The edit preserves the endpoints and tapers the time offset locally. Choose `joint` as the ordinary pivot. An arm can use `center` to test a turn around the block's centre. Inspect the seam at each quarter-frame. Do not retime across pins, cuts, a held exposure or support.

```json
{"timing": [{"part": "right_arm", "from": 22, "to": 24, "frame": 23, "read": 22.75, "pivot": "center"}]}
```

Update the goal frame if using a goal for this alternative. Each comparison rereads the source and the reviewed playback. It checks for altered anchors, camera changes, unintended interpolation, slipping, separation, clipping, abrupt motion and damage to unaffected blocks.

```sh
python "$R" direct "$D" --out work/compare --review work/load --watch --beats 19-26 --plan work/plan.json
```

## Watch again and decide

Read the trial result in `work/compare/report.json`. A failed candidate cannot be kept. For a viable revision, replay `work/compare/watch/replay.mp4` at speed with source, draft and revision. Inspect the ordered comparison and alternate view, including the original lead-in and recovery. Check the complete movement in Blender. A high score cannot approve a take. Reject a repair if the gain is negligible or the motion reads worse.

Use the **comparison** report for all three digests below. Write the decision after inspection. Choose `draft` for rollback or `revision` for a clear improvement.

```json
{
  "source": "comparison source digest",
  "watch": "comparison watch digest",
  "comparison": "comparison digest",
  "choice": "revision",
  "at_speed": "The arm now makes one preparation and reaches on 24.",
  "sequence": "The side view keeps the hand level through 22. The legs retain their split.",
  "verdict": "Keep the high arc. Inspect the opening stance in its own pass."
}
```

```sh
python "$R" direct "$D" --out work/kept --review work/compare --decision work/decision.json
```

The tool recreates the selected motion from editable inputs and checks its playback. A successful choice writes `work/kept/take` with `best.blend`, the editable source and the matching observations. Changing an input or picture invalidates the comparison. This binds the decision to a take. It cannot prove that someone watched it.

For another correction, start a fresh inspection of the retained take. Recheck earlier successes. Stop when the motion reads or a different source, framing, support or timing decision is needed. Preserve the best previous take if a later build or Studio check fails. Run the usual build, inspect the complete Blender playback and check the exported sequence in Studio at game scale. Record the story version, source and comparison digests, kept folder, unresolved frames, reason and actual checks. Resume from that record. Keep delivery approval separate.

The lightweight `--movie` and nonvisual `--plan` comparison in [the direction guide](direction.md) remain useful for measurements and fallback. If real playback or a source exposure is unavailable, report the gap and keep the draft. Never describe a numerical pass as a completed visual review.

See [the matched playback comparison](visual-results.md) for examples where a local edit helped and where the shot needed a new first solve.
