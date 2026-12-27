# Check what the actor does

Write one sentence per action before posing. Name the actor, **their** hand, where the chest faces, who has the object, whether it touches, and when the action stops. A person looking back may still run forward. A cut just before impact must preserve daylight between the hand and object. When the director changes the action, update the story and checks together and rerun the affected range including both joins. Resolve contradictory instructions before keying.

## Prepare the rig

Run `python scripts/r6.py doctor`. For the standard Blender path, set `R6_RIG` to the unedited [Aeresei v2.5 master](https://devforum.roblox.com/t/r6-ik-fk-blender-rig-v25/3586405) on your computer. Confirm the reported version and path. The tool recognizes tested originals by file digest and never downloads or edits the master. An explicit invalid choice fails. The portable editor uses its native seven-bone FK armature and six MBlocky surfaces. The older tested v2.22 file remains compatible with that editor. Use a separate local `R6_STUDIO_RIG` for playback. Neither a Blender template nor a Studio model comes with this project.

## Bind the story to the motion

Use inclusive drawing numbers. This extract shows a courier bracing, approaching a sphere with the right arm and stopping short. The brief requires a square chest, a free hand and a deliberate held glance. A different story calls for different checks.

```json
{
  "checks": [
    {"kind":"heading","role":"Courier","part":"torso","target":[0,1],"limit":3,"from":3,"to":24},
    {"kind":"plant","role":"Courier","part":"left_leg","limit":0.04,"floor":0,"height":0.025,"from":3,"to":18},
    {"kind":"gap","role":"Courier","part":"right_arm","target":"Core","min":0.025,"closing":0.3,"reopen":0.02,"from":7,"to":22},
    {"kind":"gap","role":"Courier","part":"right_arm","target":"Core","min":0.025,"max":0.08,"from":22,"to":24},
    {"kind":"still","role":"Courier","part":"head","limit":0.01,"degrees":0.3,"from":22,"to":24}
  ]
}
```

- **Heading** measures horizontal facing in degrees from a fixed world direction. X points right and Y forward at rest. Z points up. Torso lean can change without yaw. Test gaze separately. Do not prescribe a direction to every jump.
- **Plant** bounds the horizontal drift of the foot end centre from its first sample and the lowest rotated corner's height error above or below the shared floor, in studs. For a rolling step name `pivot` as `toe` or `heel` to measure that edge instead. The chosen edge must stay grounded and the lowest corner must still clear the floor. Default `centre` measures the sole centre.
- **Gap** measures the signed distance from the actual rotated block to a round prop. Positive means clear, zero tangent and negative inside. Use a small interval around zero for contact, a positive minimum for a miss, or separate intervals for each owner and the first free sample. `closing` requires a net reduction by the final sample. `reopen` limits retreat from the closest approach so far. A gap alone cannot tell which end of the block touches. Inspect the contact point through the lens and from the side.
- **Still** bounds displacement in studs and rotation in degrees from the first pose. A slow action should continue through the apex. Only lock an intentional hold.

Use the same actor and prop names as the take. A missing actor, block or sphere invalidates its check. A cut changes the view, never the coordinate system. Keep a check across cuts when the physical action continues. Split intentional resets at their true boundaries. These checks measure what you specify. They cannot infer an intended hand, or judge acting from a score.

## Review the result

Inspect the actual performance at speed, then step through the first wrong interval including its neighbors. Compare source, lens, side and overhead. Revise a trajectory, support, anticipation or release only where evidence warrants it. Check the changed passage and preserved channels again. Keep the earlier version if the edit fails to improve the movement or violates a commitment.

A full Blender check samples the actual curves every quarter frame, including between keys, and reports the worst value and frame for each bound. A cropped review can measure its own overlap with a rule. It cannot prove a complete release or authorize export. Test the final player separately at its presentation rate.

## Portable take

Put `checks` at the top level of `motion.json`. See [story checks](motion.md#check-the-story-in-3d) for a moving target, gaze, neck and handoff. Inspect `world` in the build's `blender.json` and reopen the saved file with `build --edited`. A fast planning pass has no Blender evidence.

## Check attachment, shared action and movement

Add just the commitments required by the story to the same `checks` list. For a staged comparison, check every role over the whole physical scene, including the frames when they disappear behind someone else. The following independent examples assume a courier, a runner and an orb.

```json
{
  "checks": [
    {"kind":"assembly","role":"Courier","against":["Runner"],"floor":0,"from":1,"to":80},
    {"kind":"assembly","role":"Runner","floor":0,"from":1,"to":80},
    {"kind":"align","role":"Courier","part":"right_arm","partner":"left_arm","target":"Orb","axes":"xy","limit":0.08,"from":24,"to":26},
    {"kind":"align","role":"Runner","part":"right_arm","target":"Orb","axes":"z","offset":[0.15],"limit":0.03,"from":53,"to":53},
    {"kind":"spin","target":"Orb","axis":[1,0,0],"min":0,"max":18,"tolerance":0.01,"wobble":1,"from":26,"to":52},
    {"kind":"pace","role":"Runner","part":"torso","travel":0.18,"min":0.01,"window":4,"from":41,"to":54},
    {"kind":"pace","role":"Runner","part":"head","turn":2,"from":41,"to":54}
  ]
}
```

**Attachment and collisions.** `assembly` tests the native body, shared floor and listed partners. One direction per pair suffices. A hand resting against a shirt cannot substitute for a shoulder. The test checks the upper half of every limb, samples the volume near its socket, and estimates burial on the distal half. It tests all non-trunk block pairs on the actor and all 36 pairs between actors. It ignores visibility. Use the larger actor crops and the true mesh as well as the block test for headwear, thin accessories, corners and visual tangencies.

The default limits for this rule are 0.055 studs of floor intrusion, 0.065 of joint separation, 0.075 of upper-half separation, 0.20 of internal overlap and 0.16 between actors. Overlap means depth on the least penetrating separating axis. The shoulder or hip needs at least 0.4% of the upper-half samples within 0.18 studs of the trunk. More than 30% of the distal half inside a trunk inset by 0.04 fails. These midpoint estimates use 512 points per half. Check exact surface geometry on the rig when a coarse estimate is ambiguous. Use a common physical stage for all actors. For a raised surface, specify its actual floor on the relevant interval.

**Centering.** `align` compares the sphere centre with the distal face centre of one limb, or the midpoint of two indicated limbs. `axes` selects world coordinates. The expected difference is prop minus endpoint, in the listed order. The second example places the sphere 0.15 studs above the end face. It says nothing about depth. Test signed `gap` separately for each intended hand, plus the interval of ownership after a pass. An aligned object can still float.

**Spin.** A positive rotation follows the right-hand rule around the given world axis. Limits use degrees per drawing, measured between successive samples, including through a camera cut. Signed increments survive angle wrap. The optional `wobble` limits the transverse rate. Use `min` above the tolerance if spin must continue. Split deliberate reverse motion or a replay into separate intervals. Keep rotations below a half-turn per sampled interval to avoid ambiguity. To author a signed rotation about a fixed stage axis, use [flight spin](scene.md#frame-a-detail-and-follow-a-throw). Check the last interval into the catch after reopening the blend.

**Momentum.** `pace` tests peak centre travel in studs per drawing, peak turn in degrees per drawing, or both. The optional `min` and `window` pair requires a minimum accumulated centre path in every sliding window of that length. This allows a momentary zero velocity at an apex. Match the body, head and prop to the intended exposure. A held drawing, fast accent or purposeful independent head snap needs its own range. A minimum path alone can be satisfied by jitter. Inspect spacing and reversals at full and quarter speed.

## Reproduce the checks

`tests/reference_checks.py` contains original counterexamples for wrist-only attachment, a buried limb, crossed legs, a second actor, a lowered body, two hands touching off-centre, a stalled apex, an over-fast head and a reversed spin. The fixtures include intended holds and protected joints. The Blender suite changes a grip between drawings while leaving every integer pose unchanged, reopens it and expects the export to fail. Retain one untouched take. Compare each proposed fix on the same clock and camera before replacing it.

### A fixed prop

An explicitly mounted sphere may turn while its centre remains fixed. For a suspended indicator use `{"kind":"mount","target":"ball","at":[0,0,5],"limit":0.001,"from":1,"to":72}`. The limit is the greatest 3D deviation in studs and cannot exceed 0.05. A displaced centre fails. Use a grip or moving trajectory for a carried or airborne object. A mount cannot describe an intentional freeze in mid-flight. See [scene direction](scene.md) for the separate projected limb-length check.
