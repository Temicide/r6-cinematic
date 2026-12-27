---
name: r6-cinematic
description: Create, retarget, repair or review Roblox R6 animation from a prompt, human video, drawings, storyboard, humanoid BVH mocap or Blender file. Use for one-shot reference animation, markerless blocking, any six-part character performance, gameplay clip, loop, emote, acting, locomotion, combat, dance, object interaction, sports, cutscene, camera choreography, timing on ones, twos and threes, Blender to Roblox export or Studio playback. Agree the story, then complete reference-to-game production with internal revisions.
---

# R6 Cinematic

**Decide once, then work through delivery.** Read the animation folder's `STORY.md` on every start or resume. Reuse a confirmed story. If the user explicitly delegates the story, decide the beats, save them and proceed without another question. Otherwise agree a new story before posing. Ask one plain-language question covering only unresolved beats. Reconfirm a changed story once. Preserve the agreed action during a repair. Handle technical decisions and every revision yourself.

Under `## Story`, name the start, the actor's own left or right, the action, the defining contact and the ending or return to play. Record only the actual reply with `python3 "$R" story "$D" --agree "$REPLY"` or use `--delegated "$REPLY"` after explicit delegation. Keep the reply private. Never manufacture agreement or record an inspection you have not performed.

**Stay in this session.** Do the animation, visual comparison, repairs and verification yourself. Do not invoke another agent or wait for a separate reviewer. The optional `--refinement agent` mode is a local numerical routine. Watch the result against the reference and make the artistic decision yourself.

**Prove the action.** Check the approach, contact, first free frame and recovery against that story, from the side and through the final lens. Measure the actor’s facing, hand, support, object path and location against the set. Screen left can be the actor’s right. A camera cut cannot fix the wrong action. Preserve the user's correction when older references or a gaze target disagree.

**After agreement, own the whole result.** Work through observation, posing, playback, correction and delivery. Make routine decisions yourself. Write the motion plan and run the tools. Keep drafts internal unless requested. Honour the user's scope, accepted choices and project instructions.

**Study R6 first.** Honour the user's supplied brief, beats and timing. For motion, first watch an animator doing the action on R6. Use a related R6 action if needed. Let it guide silhouette, spacing, holds and how the blocks slide. Use live action second for weight, force and contact. Translate it to six parts. Record a specific frame, observation and pose choice. See [movement studies](references/movement.md).

**Use the existing colour-coded rig.** Keep the six parts at native size. Use the original face colours to check roll and contact. Skip avatar creation, clothing, new meshes, textures and sets. Reuse requested game props and existing actors for the playback check.

**Check the agreed action in 3D.** Use [world checks and rig setup](references/action.md) before blocking. Pin the actor, contact hand, facing, support, object clearance and deliberate holds in `motion.json`. For multi-actor staging add `assembly` to every role and check each pair. Use `align` alongside `gap` for a hand or two-arm platform, `spin` for a round prop and `pace` for a slow interval. Verify the actual curves between keys, even when the lens hides a mistake.

**Choose the action before the method.** Use [the movement guide](references/capture.md) for acting, travel, dance, combat, tools, partner work, jumps, crawling and floor recovery. Identify what must move, what must stay planted and when control returns. A written brief, a drawing, a clip, an existing performance and a measured skeleton each need different evidence. For an articulated humanoid BVH run `mocap` on the existing rig, then watch the recorded skeleton beside the actual R6 take. Keep purposeful holds and the actor’s own left and right. Use the [playback and posing guide](references/direction.md) to make the artistic decisions.

## 1. Choose how the animation will play

Find the reference, actual rig, relevant game controller and any existing animation source. Use the destination project's adapters for its own rig and triggers. Leave unrelated game assumptions behind.

- `clip` for a live character. Preserve input, masks, root physics and the game camera.
- `scene` for a staged performance with a directed camera, props and a return to play.
- `both` for a scene plus reusable in-place tracks. Use this when the destination is unspecified.

**Choose the scene route before fitting a single actor.** For a close-up, inset, prop shot, multiple performers or a continuous action across cuts, read [scene direction](references/scene.md). Watch the full source, assign each actor and object, then prepare `--scene` yourself. Keep visible evidence, occluded joints and original acting distinct. Check the user's latest action, side, facing, ownership and contact decisions through the whole interval on played frames. If an automatic pass loses the torso, inspect the missing range and continue with scene direction. Preserve the source clock and the best existing take.

**Carry the story into the shot plan.** Use the local `direction.json` from source review. Keep accepted timing, assign the acting side and distinguish visible landmarks from original acting. For a cropped or multi-actor film, direct the shots on that clock. Measure framing once per shot where the evidence permits it. Inspect held support and shoulder joins in the played rig. Correct only the failing interval, replay and compare.

**Read the cast through each cut.** For video, use the [source review](references/source-review.md) before assigning body measurements. Check cut neighbours, close details, prop ownership, holds and camera drift. In a crowd give the intended role and its neighbours separate visible anchors on both sides of a crossing. Keep unknowns open. Reacquire after occlusion. Use a moving crop only for a reviewed human trace and inspect what it actually supplied. Withhold hidden joints for their exact frame ranges. Check the arm in the directed camera and in profile when only one limb follows the source.

**Separate framing from acting.** Anchor the starting pose for each role. A late first key can affect an earlier cue. For a face or object insert, check cropping and lens movement on consecutive frames. For a handoff or throw, identify the actual owner through release and catch. Check the gap and the object's direction of spin through the cut in world space. See [camera and flight controls](references/scene.md#frame-a-detail-and-follow-a-throw).

**Compare the played cast before delivery.** Use the [scene review](references/scene-review.md) for a directed take. Watch the whole reference and playback at speed. Inspect consecutive frames, profile and overhead around each disputed beat. Identify unreliable evidence and protect trusted poses, supports, intentional holds, camera and cues. Correct only the wrong action or curves. Replay the same windows and keep a revision only if the acting improves and physical checks hold. Return to the best take on a regression.

This public version supports human and drawn references, authored animation and measured transform recordings. It has no R6 video reader. Do not look for extra R6 weights or merge older asset folders.

For human video, anime or a storyboard, read [reference blocking](references/blocking.md) and use the measured path first. Set `R` to this skill's `scripts/r6.py`. From a fresh study containing the agreed `STORY.md` run the following.

```sh
R="$HOME/.agents/skills/r6-cinematic/scripts/r6.py"
D="work/gesture"
python3 "$R" doctor
python3 "$R" study "$D" --name Greeting --mode both --clip "$VIDEO" --block --build
D="$D/blocked"
```

For a new folder, include `--story-text "$BEATS" --delegated "$REPLY"` with the user's actual delegation, or `--agree "$REPLY"` with their confirmation. For an existing unposed study run `block "$D" --build`. For a posed take or edited scene, work from that source. Never restart over manual work.

**Repair the measurement that is wrong.** Compare the source picture with both the detected and the played point. For a single missed wrist, correct its measured centre with `"fixes":{"12":{"right_wrist":[0.35,0.14]}}` in the marks file. Retain the other joints. Recheck the frame on either side for a kink.

**Direct the performance from the pictures.** Mocap supplies a draft, timing, trajectories, momentum cues and possible poses. You own the acting. Follow [the visual review](references/visual.md) for every measured single-actor take. Run `direct "$D" --out "$REVIEW" --watch`. Watch the original in order at speed, then `watch/replay.mp4`. Inspect the actual reloaded Blender rig against the source. Check the task, support, staging and action on both sides of a crossing. Read consecutive strips and slow alternate views around real beats. Use `--beats 19-26` for an overlooked interval and [poses or a guide](references/direction.md) for measurements. An articulated guide or R15 is optional. Identify reliable anchor poses, uncertain evidence and faults in movement even when a still looks right.

**Repair only the weak passage.** Inspect the shot and side views in Blender MCP. Check the signed gaps in profile and the intervals in `watch/support.json` against the intended surfaces. Look through release and recovery. Name the affected blocks and protect the good drawings, camera, contacts, exposure changes and impacts. Compare one change with `direct --watch --review` and a visual `--plan`. Adjust local keys or spacing. Watch both versions again at speed and in sequence. With `--review` and `--decision` keep a clear gain or roll back. Reinspect the retained take before another change. Reblock a wrong actor, support or whole-body path. If visual review is unavailable, keep the reliable draft and flag what remains unverified. Build and check the actual export in Studio. Record the kept folder, reason, frame ranges and remaining uncertainty for resume. Automatic checks cannot approve the acting.

**Watch the retargeted take.** For live action and drawn people, run `--detector human --build` with the local whole-body reader when available. Use one consistent region per performance. For drawn motion, [check the hold and release](references/source-review.md#check-a-held-drawing-through-its-release) on the actor. Verify the feet and any hidden reach separately. Inspect [the playback comparison](references/refinement.md) and play the original alongside the kept take. Check the tracking first. When the wrong athlete takes over or the take misses a jump, correct the observations and block again. When a single channel is wrong, pin the good poses and repair that interval only. Verify the release, the landing and the return to balance in Blender and Studio. A lower tracking error alone cannot approve a take.

**Check who moves.** Read [fixed-camera motion](references/travel.md) before fitting the floor. On a full-body performance filmed from a stationary camera, use `--detector human --tripod --travel` at source rate. Check the background first. Inspect the upper body as the actor turns across the shot, the toe at push-off, the first landing and the next step. Keep camera motion and stage travel independent on pans, zooms and cuts. See [the fixed-camera workflow](references/blocking.md#read-a-fixed-camera-performance).

**Check the floor separately from the camera.** At full rate the reference solver can infer a rolling print and root travel from alternating side-view strides. Check the passing wrist and far shoe against the original. Arms can lead on the same side as the step. For a lunge, check the continuous rear print and both releases of the stepping foot. Read `plants` in `observations/report.json`. Step through heel strike, passing pose and push-off with a fixed grid. Inspect the leg behind the body. A good camera match can hide a sliding sole. Use `--support free` to disable inferred support, or supply the measured footwork. Check the held drawing and its release against `holds` in `observations/points.json`.

**Keep going after the first solve.** Inspect the numbered observations and comparison overlays against the source frames. Repair actor swaps, missing contact frames or an ambiguous view with a few measured landmarks and rerun `block` from the original study into a fresh `--out`. When the observations are sound, correct the motion, weights and camera in the candidate. Read the measured errors and verify the played pictures before accepting a revision.

Use `--stills` for ordered panels, `--use study` for a movement study with different timing. For an original walk or run without a reference, start with `python3 "$R" gait run "$D" --speed 16` in a fresh folder. For other originals and repairs, borrow motion from a relevant [example](examples/) or plan. Omit legacy styling. See [reference and Blender operations](references/production.md) only as needed.

## 2. Direct it like an animator

1. Watch the whole reference at speed. Confirm cuts on adjacent frames, including any `angles-*.jpg` suggestions. Read the acting side, support, gaze and prop owner. For a directed [camera](references/camera.md), match the source angle, motion, holds and cut boundaries. Mark inferences.
2. Refine or author `motion.json` using the [controls](references/motion.md). Name the intent of each shot. Block the hardest silhouette and contact, then the full sequence. Mark beats, cues and the first free drawing. Encode the defining [story checks](references/motion.md#check-the-story-in-3d), including pre-impact handoffs. For matching video, measure the same focal point at several frames in each shot. Set weight on the supporting foot before pushing off. Keep the six blocks rigid.
3. Add breakdowns for direction, acceleration, drag and recovery. Look at torso spacing before adjusting the extremities. Follow [the posing guide](references/decisions.md) when a movement looks weak. Choose [ones, twos and threes](references/timing.md) by phrase. Keep the camera, music and game clock aligned.
4. Run the quick build. Read `qa.json`, watch blocking and timing at speed and inspect the source, silhouette, side and gameplay views. Confirm suggested drift in `tracked-*.jpg` against the reference. Fix the earliest visible cause. Rebuild until the action reads, contacts hold, feet stay credible and cuts, events and loop seams survive. Inspect neck tilt relative to the chest, shoulder attachment and the camera speed plot. Resolve warnings visually.

```sh
python3 "$R" build "$D" --fast
python3 "$R" build "$D" --render --width 960 --samples 8
B="$D/build/Greeting"
python3 "$R" verify "$B" --source "$D"
python3 "$R" lab "$D/Preview.rbxlx" "$B"
```

## 3. Prove the delivery

Watch the actual render when requested. Always watch the silent playblast. Check approach, contact, departure and recovery frame by frame. If permitted by the project, open the separate review place in Studio, Play and press T. Reuse an existing test place where required. For a target game, integrate through its existing entry point, then test the real input, interactions, interruption, replay and return to control. Follow [playback](references/playback.md). Keep original files intact. Obtain authorization for external publishing. Set `REVIEW` to a short, truthful note on what you saw and any remaining limitations.

```sh
python3 "$R" finish "$B" --source "$D" --notes "$REVIEW"
```

Use `finish --portable` for a package without the local .blend and preview place. Check asset rights before sharing a rig. Deliver the playable export, editable source and preview appropriate to the request. State what changed, what was verified and any gap. If one tool is unavailable, complete every independent pass and distinguish local evidence from actual game playback.
