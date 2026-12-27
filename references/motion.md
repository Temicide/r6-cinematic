# Motion plan

The agent writes `motion.json`. Start with the closest working example. Keep the user's source in its study folder.

| Starting point | What to borrow |
| --- | --- |
| [greeting](../examples/greeting.json) | Acting, gaze lead, a planted stance and a three-shot sequence |
| [walk](../examples/walk.json) and [dash](../examples/dash.json) | Live movement, heel and toe timing, an in-place two-step loop |
| [stop](../examples/stop.json) | Profile walk, irregular footfalls and a short step into a stop |
| [flip](../examples/flip.json) | Push, airborne centre of mass, continuous rotation and a weighted landing |
| [groove](../examples/groove.json) | Asymmetric foot plants, four beats and a dance that loops |
| [point](../examples/point.json) | Combat timing, a held tool's tip, impact and return to guard |
| [relay](../examples/relay.json) | Multiple performers, two grips, ownership and reaction across cuts |
| [trick](../examples/trick.json) | A portrait scene with a spinning prop between hands |

A short playable example with a cue and an acting side follows. Use `python3 "$R" check "$D"` for an early diagnostic. To choose a complete starting point use `python3 "$R" example greeting "$D"` with a fresh folder.

```json
{
  "name": "Signal", "mode": "both", "fps": 24, "frames": 27,
  "actors": {
    "Lead": {
      "feet": "stand",
      "keys": {
        "1":  {"hip":1.86, "look":[24,0,0], "right_arm":[10,7], "left_arm":[-3,6]},
        "5":  {"hip":1.74, "look":[-12,4,-4], "right_arm":[-9,18], "lean":9},
        "9":  {"hip":1.85, "right_arm":[61,47], "left_arm":[-12,9]},
        "12": {"lean":-4, "right_arm":[150,25], "tilt":6},
        "15": {"hip":1.8, "right_arm":[142,30], "tilt":3},
        "21": {"lean":4, "right_arm":[58,44], "left_arm":[3,7]},
        "27": {"lean":0, "hip":1.87, "right_arm":[9,8], "tilt":0}
      }
    }
  },
  "events":{"12":"Signal"},
  "beats":[{"frame":12,"read":"Show the right hand above the head.","event":"Signal","visible":["Lead.right_arm"]}]
}
```

## Coordinates

Everything is in studs, degrees and one-based frames. The actor at yaw zero looks along Blender +Y. +X is the actor's right and +Z is up. In the Roblox scene these are −Z, +X and +Y respectively. In a front view the actor's right appears on screen left. A point `[x,y,z]` becomes `[x,z,-y]`. The script handles conversion and joint pivots. Never preconvert pose rows.

`name`, role and prop names use letters, digits and underscores, starting with a letter. Use distinct names. `mode` defaults to `both`. `fps` defaults to 24, `frames` is the entire delivery length, `aspect` is width divided by height. Set `loop` and Roblox `priority` deliberately. For preview lighting use the default `stage:"ground"`, `gallery` for a lighter background or `dusk` for evening. Reuse any scenery supplied by the project. `notes` records useful decisions. Frames are integer keys quoted exactly once. Combine simultaneous channel changes.

## Actors

`actors.Role.at` is `[worldX,worldY,floorZ,yaw]`. Each actor starts at its own origin. Keep the existing coloured rig at its native size. Omit older costume fields. A live game supplies its own R6 actors. `mask` lists exported gameplay channels such as `["right_arm"]`. The full review pose remains available. Omitted joints belong to the underlying animation. Check the mask on the live base track. An arm can move in the full pose even when the gameplay clip exports only a still joint. The checker flags a static mask or an excluded contact limb.

Only change the needed channels in each pose. Curves pass through their own keys and hold the first and last values outside the range. A channel first keyed late will already have that value at F1. **Key an explicit starting value for every late entrance.** Use signed continuous angles, for example 0, 135, 235, 360 through a flip. Add enough intermediate poses to specify the direction.

| Channel inside `keys` | Meaning |
| --- | --- |
| `travel` | `[x,y,z]` in the starting stage axes. Controller displacement, removed from the in-place clip |
| `move`, `hip` | `[x,y]` local weight shift and absolute hip height, normally near 2. Lower it to compress |
| `face` | Body heading relative to the stage. Positive turns the actor toward their left |
| `lean`, `tilt`, `twist` | Positive chest motion goes forward, left and around to the left respectively |
| `look` | `[left,up,tiltLeft]` relative to facing. Without a look track the head follows the torso |
| `right_arm`, `left_arm`, `right_leg`, `left_leg` | `[forwardSwing,outwardLift,roll]`, roll optional. At rest all three are zero. Arms follow the chest. Legs follow facing |
| `right_elbow`, `left_elbow` | `[upperSwing,upperOut,amount]` guides the shoulder end while the arm angles point the block along the forearm. The third value is a distance from 0 to 1 stud. |
| `right_knee`, `left_knee` | Same principle for the thigh and shin of a free leg. Stride and permanent foot locks already own their legs. |
| `right_arm_shift` etc. | `[x,y,z]` moves a block along the facing axes after any guide. Check shoulder or hip overlap and tip contact. |
| `left_clearance`, `right_clearance` | Minimum height of the swinging sole above the stage in studs. Do not combine with a permanent lock on that leg, a stride or a flight |

Use actor `linear:["travel"]` for constant speed on selected channels. Other tracks use shape-preserving Hermite curves. `lag:{"left_arm":1.5,"look":-1}` delays one channel and leads the other in ticks, easing the shift away at protected beats. `pins` reserve drawing starts. [Timing](timing.md) explains `cadence` and `timing` at take and actor level.

### Shape a bend without resizing

In a run, watch the upper arm as the hand crosses the chest. For example, `"right_arm":[67,16,-8], "right_elbow":[22,9,0.58]` points the block along a lifted forearm and slides its base toward a lower elbow. Key the guide at entry, the change of direction and exit. Key its amount back to 0 to remove it. The controller limits the slide to keep the base joined. Use a measured shift where the guide alone misses the silhouette. Check the coloured end in front, side and shot view while the torso turns. Preserve hand contact and foot ownership.

For a curved approach, `"tangents":{"hip":{"11":{"in":-0.04,"out":0.07}}}` on the actor specifies the hip velocity into and out of an existing key at frame 11, in studs per frame. Supply all channel components for a vector tangent. A soft passage typically has the same incoming and outgoing velocity. A sudden redirect can use different slopes. Read the resulting wrist or shoe path in space.

### Support and travel

- `feet:"stand"` fixes both feet. For a stance specify `"feet":{"left_leg":[-0.54,0.10],"right_leg":[0.54,-0.12]}`. Foot positions are **sole centres** in the actor's original stage space. Append a height for a raised surface. For a wide stance use `"feet":{"left_leg":{"at":[-1.6,0],"out":32},"right_leg":{"at":[1.6,0],"out":32}}`. Each `out` is a lateral tilt of 0–45 degrees. The bottom edge rests on the floor. Check both hips and the inside edge of each shoe in side view.
- `plants` contains entries like `{"part":"left_leg","from":3,"to":10,"at":[-0.55,0.2],"yaw":5,"blend":2}`. Endpoints are inclusive. Blending uses spare ticks outside the lock. Keep same-foot intervals and blends separate. Pose the swing on the free ticks. Set `"roll":true` inside a plant to rock a two-stud leg over the edges of a fixed print. Mark `at` under an upright foot. The shin follows the hip along the direction of the print. Author `travel` as the hip advances. Keep a smooth contact interval and inspect `supportBetweenKeys` in the export checks.
- `flights:[{"from":15,"to":35,"height":3.6}]` drives a symmetric rise above the line between the body centres at launch and landing. Plant through launch and from landing. Move the roots to the required endpoints. The arc uses a block-volume proxy, so inspect the silhouette, changes in height and contact with the actual level.
  Check the whole descent. The controller keeps moving between drawings. A foot clear at both ends can still pass through the floor before the next pose. On a smooth airborne path, a plant with zero blending follows the final interval into contact and the first interval out. The exact plant endpoints stay fixed. On automatic mixed timing, the solver releases an unsafe held pose for the affected interval. Explicit exposure sheets, ones, twos and threes keep their timing. For a `between floor` warning, tuck the foot before the offending drawing or revise the exposure. Look at the last sample before the change as well as the middle of the interval.
- `stride:{"speed":16,"stance":3,"lead":"right","lift":0.34,"sweep":19}` produces one looping two-step cycle at 16 studs/s, with three supported ticks per foot. Optional `first` sets the first strike and `width` the half stance. Use `mode:"clip"` and smooth cadence. Animate the upper body, hip and weight shift. The stride supplies travel and both legs. At 24 fps a 12-frame cycle covers 8 studs. For a walk allow an interval where both feet have support.
- For a non-looping walk use `stride.steps` with keyed `travel`. Each row is a rolling support such as `{"part":"left_leg","from":1,"to":7,"at":[-0.54,1]}` in the starting stage. Start and finish with both feet supported. Leave at least one swing tick between supports on the same foot. Place the full reach, then shorten the last step and slow the travel before the stop. Check the chest settling after the feet. Use hand-keyed plants for turns.
- For a loop, author through `frames`, with a virtual closure at `frames + 1`. The extra key is optional for periodic curves and useful for continuous travel and spins. End in the starting pose relative to the root. A looping scene must return to its world origin too.

## Props and contact

Each named prop has `size:[width,depth,height]` and optional `shape` (`box`, `sphere` or `cylinder`), `color` and `glow`. Free `keys` are `[x,y,z,rx,ry,rz]` in stage world space. `linear:true` gives straight segments. `mounts` override free keys on their inclusive ranges. Each entry specifies `part:"Lead.right_arm"`, `from`, `to`, local `offset:[x,y,z]` and optional `rotate:[rx,ry,rz]`. The origin is the arm or leg tip, or the centre for head and torso. One owner at a time. Assign the next owner on the first drawing they carry it.

A prop's `flights` connect mounted or keyed endpoints, for example `[{"from":20,"to":40,"height":2.85,"turns":[1,0,1]}]`. The first and last ticks are contacts, the interior is free. Height is the rise above a straight chord at halfway. Turns are full rotations about local axes. Leave sufficient frames to read them. Split a bounce at the impact.

To match a fixed stage axis use `"spin":{"axis":[0,1,0],"turns":-1.25}` inside a flight. A positive count uses the right-hand rule. Signed fractional turns and a zero count are valid. Allow at most 120 degrees per drawing. Omit the flight's local `turns` when using `spin`. On a receiving mount, omit `rotate` to take the incoming orientation and retain it relative to the moving hand. An explicit grip rotation or a keyed endpoint must agree with the arrival. See [the throw example](scene.md#frame-a-detail-and-follow-a-throw).

```json
{
  "contacts":[
    {"a":"Lead.right_arm","b":"Switch","offset":[0,0.1,0],"from":12,"to":13,"blend":3,"release":true,"event":"Press"}
  ],
  "events":{"12":{"name":"Press","actor":"Lead","value":"On"}}
}
```

The contact moves the active limb endpoint `a` to the world point `at` or target `b`. For `b` name a prop or `Role.part`, optionally choose a target-local `offset`. `a_offset` selects another point relative to the active tip, for example the palm on the long side of a block. Use `solve:false` to check a posed contact, especially on the prop owner's hand. Stage the reach before asking the solver for a small correction. `tolerance` is in studs, default 0.045. `release:true` checks separation on the following frame. `visible` defaults to true. Verify the last approach as well.

Use `via:"Blade"` to reach with a mounted object. Then `a_offset` is local to the prop centre. A 2.6-stud rod pointing down local Z ends at `[0,0,-1.3]`. Check the far tip in the arc sheet and the rod's clearance along the full swing. Use `approach:true` for a first touch with a separated preceding drawing. A measured point does not test the full swept volume. The [FIE fencing study](https://static.fie.org/uploads/24/124021-LUNGE%20PERFORMANCE%20AND%20ITS%20DETERMINANTS.pdf#page=2) informed the example's arm lead. Its back-foot roll is a stylisation for rigid R6 legs.

## Lens, intention and cues

Each `shots` entry starts at `frame` with its own `keys`. The first starts at 1. A key is `[eyeX,eyeY,eyeZ,aimX,aimY,aimZ,verticalFov,roll]`. Use `label` for the shot purpose. Add `fit:["Lead.head","Token"]` with optional `margin:0.05` to widen the shot enough to keep both in frame. This changes the focal length by one factor over the shot. For a measured lens, preserve its composition and check the residuals.

`events` map frame strings to a name, an object like the example above, or an array for simultaneous cues. Events without an actor appear on every applicable clip. Dispatch shared game events once. `beats` contain `frame`, observable `read`, optional `visible`, `event` and `points`. `points:{"Lead.right_arm":[0.38,0.27]}` measures the projected endpoint in normalized picture coordinates from the top left. Beat `tolerance` is in picture heights, default 0.06. See [production](production.md) for matching `ref` video frames or `panel` numbers.

## Check the story in 3D

See [world checks](action.md) for heading, signed prop clearance, approach, planted support and holds on the actual Blender curves.

Add the relevant `checks` beside `shots`. Use the actual role and prop names and inclusive drawing numbers. Examples for a character named A who passes a round prop behind the chest, then a handoff to B follow. Use only facts agreed for this performance.

```json
"checks": [
  {"role":"A","kind":"x","from":1,"to":15,"target":0,"limit":0.3},
  {"role":"A","kind":"neck","from":76,"to":104,"limit":50},
  {"role":"A","kind":"back","target":"ball","from":85,"to":105},
  {"role":"B","kind":"gaze","target":"ball","from":105,"to":144,"limit":30},
  {"role":"B","kind":"handoff","target":"ball","part":"right_arm","from":140,"to":144}
]
```

- `x`, `y` and `z` check the torso in stage coordinates. `back`, `forward`, `left` and `right` measure a moving target against the actor's orientation. Confirm the facing, support and precise ownership visually too.
- `neck` checks tilt between head and chest up axes. A flip or pure yaw alone adds no bend. If the head appears broken, inspect the profile, neck pivot and local offset. Remove stacked look controls. Lead with the eyes, let the chest share a big turn, then unwind. Use a limit fitted to this pose. `gaze` is an advisory angle in degrees to a target. The dot eyes do not rotate independently.
- `handoff` means gameplay owns the **next** contact with a sphere. Check the last few free frames. The block and sphere must be separated, closing and on course to touch the acting end within the next drawing. This short extrapolation uses both velocities and the block's turn. Inspect height, depth and the gap in another view. It does not simulate the game's next action. For an actual on-screen hit, author contact and the outgoing motion instead.
