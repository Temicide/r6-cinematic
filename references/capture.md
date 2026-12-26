# Animate a performance on six rigid parts

Start with what the character does, who or what they act on and where the weight goes. Keep the source clock and the actor’s own right and left through camera changes. A shot can change how an action looks without changing which arm performed it.

## Choose the most direct evidence

- **An existing R6 take.** Inspect the original channels, attachment pivots and played poses. Keep the edits and reuse the source clock.
- **Video, game footage or drawn frames.** Use the reference reader. Keep the original pictures and record the performer, view, shot changes and held drawings. For a foreshortened reach, inspect an optional 3D estimate alongside the pictures. A missing elbow is an uncertainty to resolve. A wrist behind the chest can stay there for several frames.
- **An articulated performance.** Import a local humanoid BVH using the command below. It can carry a performance from an articulated rig such as R15 if the exporter includes the actual joint pivots. A video does not need a conversion through R15 first. Keep the video too when available. Inspect whether the capture itself lost the pose.
- **A written action or boards.** Pick readable key poses from the intent. Establish the support changes, object constraints, direction of travel and rhythm. Draw the extremes and breakdowns first. Add in-betweens where they explain the force, then check the other view.

## Direct the movement

Choose one or more rows according to the action. For instance, a tired character retrieving a bag needs the acting, footwork and carry checks.

| Action | Preserve | Check in playback |
| --- | --- | --- |
| Conversation, gaze, mime, emotes | The decision, eye line, head lead, chest response, hand punctuation and still listener | Watch the face direction without sound. Let the head finish before the next glance. |
| Walk, run, turn, strafe, stop | Travel speed, planted support, passing side, body lean and braking step | Track the same load point through touchdown, transfer and release. Check the loop seam and gameplay speed. |
| Dance, stylised acting, drawn animation | Rhythm, accented shapes, line of action, deliberately repeated drawings and off-beat motion | Count the actual holds. Keep fast transitions short and preserve the release frame when editing adjacent curves. |
| Fight, throw, swing, catch | Load, torso lead, striking side, contact plane, short accent and recoil | Check the exact tip at impact from two views. The other arm counterbalances or guards. A moving target needs its own track. |
| Lift, carry, tool use, doors | Reach, grip, load change, external pivot and release | Check hands relative to the object from pickup through the last held frame. Inspect secondary hand drift and prop clipping. |
| Jump, vault, climb, swim | Push direction, takeoff, path of the hips, changes of support, flight and recovery | Distinguish a palm, ledge, wall or water from the floor. Check ascent, apex and landing in world space. |
| Crouch, sit, crawl, fall, roll, get up | Floor transfer between sole, knee, hand, shoulder, seat and back | Use a low camera. Avoid rolling an arm through the ribs or locking a wrist when the shoulder takes the load. Check the rise before the first step. |
| Paired action, crowd or handoff | Each performer’s direction, shared point and relative timing | Keep separate actor tracks on a common clock. Check the space between them, including any touch, from both sides. |

**Keep the R6 silhouette.** Translate and turn the whole block. For an elbow bend, read where the hand must land, which direction the upper arm suggests and how the chest contributes. At the peak, move the shoulder and chest just enough for the end to reach. Keep a credible connection at the other end. During a recovery let the tip trail the torso. Never stretch a limb to make the numbers agree. Prefer the action that reads in the final shot while also surviving the side view.

**Choose who owns travel.** For a live character, the controller normally owns displacement. Preserve the measured travel for matching and test the in-place clip at the same velocity. For a staged scene, keep the travel in the performance. Applying both can double the distance. Test the transition into and out of the action with the actual game controls.

## Import an articulated reference

Use an empty destination or one containing only a confirmed `STORY.md`. Set `R` to the skill’s `scripts/r6.py` and use a local performance you have rights to process. This example uses the existing story.

```sh
python3 "$R" mocap "$TAKE" --bvh "$SOURCE" --fps 24 --mode both --build
python3 "$R" direct "$TAKE" --out "$REVIEW" --movie
python3 "$R" poses "$REVIEW" --first 1 --last 8 --part right_arm
```

The editable plan is `motion.json`. Use `--mode clip`, `--mode scene` or `--mode both` as appropriate. Use `--fast` for a preliminary CPU check or `--render` for a full movie in place of `--build`.

For a new folder, pass `--story-text "$BEATS"` with the actual `--agree "$REPLY"` or the actual `--delegated "$REPLY"`. Reuse a confirmed story on resume. Do not manufacture agreement, overwrite an edited take or publish local sources and measurements.

- **Clock.** `--first` and `--last` are inclusive, one-based source frames. Delivery uses 1–120 fps. The first and last selected samples are retained, with duration rounded to the nearest delivery frame. Specify `--first 1` to keep a deliberate one-frame T pose. Otherwise an isolated calibration T can be dropped when both hands jump immediately to a stable pose. Check the reported range.
- **Axes and scale.** Use `--up y` or `--up z`. The default faces the actor forward at the first pose. `--heading` retains the original world heading. The stage has Z up, with X to the actor’s right and Y forward at the neutral facing. Both human leg lengths are used to estimate one scale for the whole performance. Rotations follow the file’s channel order.
- **Ground.** Set `--floor` to the known ground height in source units, especially for cropped jumps. Without it, height and motion determine candidate supports. For swimming, a suspension, a ladder or a moving platform, use `--free` to skip the flat floor and supply the appropriate supports during staging. The free take is raised for inspection. It does not create a ladder, stairs, a prop or a second actor.
- **View.** Automatic framing chooses a single angle using body visibility, travel and changes of support. `--tripod` locks the camera for a drift check. `--yaw 0` looks from the front of the neutral actor, `--yaw 90` from their right. The review camera can miss an acting beat. Choose the final shot yourself.
- **Rig.** One rooted humanoid per recording. Required landmarks are the head and both sides of the shoulder, elbow, wrist, hip, knee and ankle. Toes are optional. Use exact source names for overrides, for instance a local JSON map with `{"right_wrist":"Rig:RightHand","left_wrist":"Rig:LeftHand"}` passed to `--map`. Map a shoulder to the upper arm’s pivot, an elbow to the forearm’s pivot and a wrist to the hand’s pivot. The hip centre and neck centre come from paired landmarks. Stop on a missing or ambiguous chain.
- **Length.** A take holds up to 2,000 delivery frames. For longer performances, choose meaningful shot or rest boundaries. Include shared source frames at either end, keep a common ground and heading, match the root across overlaps and discard duplicated handles after checking velocity. Preserve the shot clock.

## Read the evidence and revise

`ref/` shows the original articulated markers through the review camera. `observations/points.json` stores bindings, projection, timing and hashes. `observations/skeleton.npz` stores the source frames and seconds, staged 3D joints, orientation bases, stage transform and inferred contact weights. Joint order follows `capture.joints`. Contact columns are right foot, left foot, right hand and left hand. Derived midpoints and absent toe axes have no measured rotation. Missing toe positions repeat the ankle for the support calculation.

Compare `measured` and `at` in `observations/report.json`. The first is the estimated contact adapted to the rig’s width. The second is the fitted horizontal tip location. The block’s lowest corner can move as it rolls about a fixed projected tip. Check both. A small numerical slip score does not establish that a print was correctly inferred. Review orientation repairs and any adjustments in the report against the original. Weight transfer is inferred from movement and support. No force measurement is available.

Use [directed playback](direction.md) to inspect the measured and played sequence together. Identify a specific limb, time range and intended change. Protect reliable anchors including held drawings, takeoff, landing and the first free frame. Adjust only the affected channels. Replay the edited take in Blender and compare the same frames from both angles. Reject a change that exchanges sides, slips a contact or damages a good curve. Keep both the original and the best editable source. Check Studio playback at speed, through the transitions and between keyframes. Record the accepted path and any unresolved limits on resume.

## What the checks cover

We exercised the reader on 440 [CMU recordings](human-benchmark.md) at 24 fps, including walking, dance, gestures, martial arts, jumps, floor work and transitions. There were 414 grounded and 26 free takes. The recordings were used for development. Early passes exposed interpenetration on turns and single supports between keys. In one previously unseen batch of 220, we counted 16 separations over 0.085 stud, three peer overlaps over 0.21 and 71 deep limb contacts with the torso over 0.62. We then used the failures to revise the curves. This makes the following a regression check.

| Check | Scope | Observation |
| --- | --- | --- |
| Evaluated curves | 79,338 frames and 316,032 quarter-frame poses | No failures at those three thresholds. No grounded block below −0.001 stud. |
| Blender | 14 selected exports, 2,295 frames and 9,138 poses | Verified block geometry and inferred support in played motion. |
| Local Studio Play | Same 14 exports, 96,390 block comparisons | Six parts at seven times per frame. Maximum position difference from Blender was 0.0151 stud. |

Passing a geometry check cannot establish expressive timing or the correct weight on each foot. The average distance from the scaled source wrist to the rigid arm tip was 1.22 studs, and from the ankle to the leg tip 0.40. The largest adjustment to a support target was 1.82 studs. The worst quarter step differed from a straight interpolation of its keyed tip displacement by 0.79 stud. Scrub loaded turns and releases in slow motion. Fix a distracting hitch even if both end poses pass. Use an alternate angle to check the choice of arm line and the amount of torso compensation. These estimates do not transfer automatically to a custom rig.

The data used in this project was obtained from [mocap.cs.cmu.edu](https://mocap.cs.cmu.edu/). The database was created with funding from NSF EIA-0196217. We used [converted BVH files](https://github.com/una-dinosauria/cmu-mocap/blob/09a07f54f3bbb58797325f009282d0b2048a2871/READMEFIRST.txt) locally.
