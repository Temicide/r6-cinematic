# Direct a scene from partial evidence

Choose this route when the performance depends on who enters, what is visible, which side acts, where a prop really goes or what must continue through a cut. A wide single-person shot can stay on the [measurement path](blocking.md). Start from material you have permission to adapt.

## Work from one clock

Use the [source review](source-review.md) for consecutive cut images, silent comparison playback and frame-level evidence. In a moving human trace, set `follow` to `true`, omit the fixed trace `box` and place reviewed actor boxes in `marks`. Use fresh marks for each shot.

1. Read the agreed story and the latest corrections. Watch the complete source in order. Write the intended action in plain words for each role. Distinguish a fake from a release, a step toward someone from a turn away, a catch from a near miss. Record who owns a prop before and after every exchange. A cut can precede impact.
2. Inspect numbered frames either side of every cut, including reaction shots, inserts and holds. Make the scene file yourself. Use stable identities even when screen positions swap. State where the viewer should look and which channels are measured, intentionally held or newly acted. Save the actual observations separately from guesses about depth.
3. Supply `--scene FILE` during a study, or block an existing unposed study into a fresh directory. Start with the correct clock, lens, floor, distances and actor placement. Compare complete silhouettes before polishing the hand. Keep real motion going when a camera cuts elsewhere.
4. Reopen the editable performance and review every shot in order. Evaluate actual world positions and the visible picture independently. Restore good anchors before repairing a failed interval. Verify the same cues, release and last drawing in the destination player.

## Run

Set `R` to the absolute path of `scripts/r6.py`. The study directory must contain the agreed `STORY.md` or the command must include the agreed beats and actual confirmation or delegation. Keep the direction file next to the study. Run one route.

```sh
python3 "$R" study "$D" --name Signal --mode scene --clip "$VIDEO" --fps 24 --scene "$BOARD" --build
python3 "$R" block "$D" --scene "$BOARD" --out "$D/trial-2" --build
```

When starting from a single-actor study, inspect `observations/coverage.json` where available. A failed torso read can indicate a face, a prop, the wrong crop, multiple people or simply no useful evidence. Review the actual pictures. Keep a track inside its shot. Never add a fictitious on-screen hip just to pass the reader.

## Three shots on 72 drawings

This is an original control at 24 fps. A lookout turns to a fixed indicator. A cut shows the indicator spinning. On the wide view the lookout signals with their own right arm, a visitor steps left and ducks, and nobody touches the indicator. The normalized measurements below belong to this control alone. Replace the story, cuts, coordinates, scale, roles and evidence with the actual study. Aiming at the head still requires checking that the face is turned toward the lens.

```json
{
  "actors": {
    "Lookout": {"at": [-3, 0, 0, 0], "cues": [{"from": 1, "beat": 11, "hold": 16, "to": 24, "action": "glance", "hand": "right"}, {"from": 26, "beat": 39, "hold": 46, "to": 66, "action": "signal", "hand": "right"}]},
    "Visitor": {"at": [4, 0, 0, 0], "walk": {"from": 27, "to": 50, "by": [-1, 0]}, "cues": [{"from": 46, "beat": 56, "hold": 58, "to": 71, "action": "duck"}]}
  },
  "props": {
    "ball": {"shape": "sphere", "size": [1.0, 1.0, 1.0], "keys": {"1": [0, 0, 5, 0, 0, 0], "18": [0, 0, 5, 0, 0, 0], "27": [0, 0, 5, 0, 0, 132], "72": [0, 0, 5, 0, 0, 142]}}
  },
  "shots": [
    {"frame": 1, "label": "Watch the eyes", "read": "Turn toward the signal.", "cast": {"Lookout": "face", "Visitor": "out", "ball": "out"}, "aim": {"height": "measure", "pitch": 2, "match": 0.06}},
    {"frame": 19, "label": "Signal insert", "read": "No actor. Show the indicator rotating.", "cast": {"Lookout": "out", "Visitor": "out", "ball": "detail"}, "aim": {"target": "ball", "height": 1.8, "pitch": 2}},
    {"frame": 27, "label": "Both actors", "read": "The lookout signals and the visitor lowers their head.", "cast": {"Lookout": "body", "Visitor": "body", "ball": "detail"}, "aim": {"target": ["Lookout", "Visitor", "ball"], "height": 8.2, "pitch": 7, "pan": 6}}
  ],
  "beats": [
    {"frame": 11, "who": "Lookout", "what": "Turn the head.", "read": "Lead the response with the eyes."},
    {"frame": 19, "who": "ball", "what": "Show the signal.", "read": "Start the insert on the change.", "event": "Cue"},
    {"frame": 39, "who": "Lookout", "what": "Raise the right arm.", "read": "Carry the cue in the near silhouette.", "event": "Signal"},
    {"frame": 56, "who": "Visitor", "what": "Duck after the side-step.", "read": "Brace both planted feet.", "event": "Low"}
  ],
  "checks": [
    {"kind": "heading", "role": "Lookout", "target": [0, 1], "limit": 9, "from": 1, "to": 72},
    {"kind": "plant", "pivot": "heel", "role": "Visitor", "part": "left_leg", "limit": 0.001, "height": 0.003, "from": 52, "to": 72},
    {"kind": "mount", "target": "ball", "from": 1, "to": 72, "at": [0, 0, 5], "limit": 0.001},
    {"kind": "gap", "role": "Lookout", "part": "right_arm", "target": "ball", "from": 1, "to": 72, "min": 0.2}
  ],
  "cut_note": "The two optical cuts follow the original cue list.",
  "marks": [
    {"who": "Lookout", "frame": 1, "head_box": [0.2946, 0.14067, 0.75794, 0.87823], "seen": {"head": [0.521, 0.4988]}, "hidden": ["hip"], "inferred": {"hip": [0.5204, 1.7885]}},
    {"who": "Lookout", "frame": 11, "head_box": [0.22816, 0.06308, 0.73832, 0.85999], "seen": {"head": [0.4917, 0.5008]}, "hidden": ["hip"], "inferred": {"hip": [0.5227, 1.7884]}},
    {"who": "ball", "frame": 19, "box": [0.336, 0.21, 0.664, 0.79], "seen": {"centre": [0.5, 0.5]}},
    {"who": "ball", "frame": 26, "box": [0.336, 0.21, 0.664, 0.79], "seen": {"centre": [0.5, 0.5]}},
    {"who": "Lookout", "frame": 27, "seen": {"neck": [0.71714, 0.35348], "hip": [0.71337, 0.59276]}},
    {"who": "Lookout", "frame": 56, "seen": {"neck": [0.71777, 0.35232], "hip": [0.70935, 0.58795]}},
    {"who": "Visitor", "frame": 27, "seen": {"neck": [0.2321, 0.35443], "hip": [0.24449, 0.59261]}},
    {"who": "Visitor", "frame": 56, "seen": {"neck": [0.32558, 0.4894], "hip": [0.31556, 0.63384]}}
  ],
  "visibility": [
    {"target": "Lookout.right_arm", "state": "visible", "from": 27, "to": 72, "min_length": 0.12, "minimum": 0.2}
  ]
}
```

## Carry a shot from the story into the rig

Start with the working copy in `out/source-review/direction.json` when available. Read the actual film and assign each person and prop a stable name. Give each shot a purpose. Set `cast` for every subject, including those who leave the frame. An inline `beat` can name the action and its exact drawing within the shot. Its `what` supplies a missing shot label, and the beat and shot can share a `read`. Keep separate entries in `beats` for any additional actions.

```json
{
  "frame": 1,
  "cast": {"Scout": "face", "Partner": "out", "token": "out"},
  "beat": {"frame": 9, "who": "Scout", "what": "Look over the right shoulder", "read": "Lead the turn with the eyes."},
  "aim": {"height": "measure", "pitch": 2, "match": 0.05}
}
```

The shot above needs a visible head measurement. Mark a complete head with `head_box` or a full figure with `body_box` on a body shot. A visible neck and hip together or an object `box` can also set scale. A loose tracking crop, an inferred joint and an edge hidden by the image boundary are unreliable rulers. With `height` set to `"measure"`, the camera uses the uncropped axes and one vote per drawing for a single scale across the shot. Specify a numeric height or supply camera keys when there is no reliable span. Verify the crop at both ends and at the fastest turn.

If you omit `aim.target`, the camera frames people marked `body`, `upper` or `face`. With none of those visible it can frame an object marked `detail`. Name a target explicitly for an inset, a partial entrance, a foreground obstruction or a shot combining a person with an important prop.

## Stop and react

An automatic `walk` rolls through the individual contacts, then flattens both feet over the next four drawings or the remaining time if shorter. Set `walk.settle` to a number of available drawings after arrival. Use zero for continuing heel and toe rolls. Hand-authored `stride.steps` retain their rolls unless you give `stride.settle` explicitly. At the held pose check weight, both bottom faces, leg overlap and sliding. A duck travels back through the hips so the torso can fold forward.

On automatic refinement the solver may move a rigid arm inward by at most 0.11 studs during a free transition of a generated cue. Read the exact interval in the report. Compare the shoulder from the shot, profile and overhead, including the recovery. Hand-authored arm controls, cues with contact or traces and locked beats need direct review. Reject a buried sleeve, a change to the gesture or a loss of silhouette. Use `--refinement off` with the same scene and a new output directory for a control.

## Evidence and acting

Use [hidden intervals](source-review.md#when-a-limb-disappears) for a wrist behind a body or a point hidden by a prop. Keep measured and authored intervals distinct. Check the shoulder seat, acting side and entry and exit speed on an isolated arm trace. The [arm comparison](source-review.md#a-relaxed-arm-beside-the-body) explains the automatic option and its limits.

- `actors` is a table keyed by unique role. The first three values in `at` give the floor origin in studs and the last gives yaw in degrees. Local +X is the performer's right, +Y forward, +Z up. An actor's right can be on the left of the picture. Keep body blocks at native size.
- `shots` starts at 1. Include every actor and prop in every cast. Use `face` for a facing head, `upper` for head, chest and arms, `body` for overall visibility, `detail` or `inset` for a smaller visible subject, `out` for off-screen and `hidden` for an occluded subject inside the image. `partial` leaves visibility unresolved. Add explicit limits for the visible parts and audit the rest yourself. A picture-in-picture reference can guide a separate performance. This tool does not composite pictures.
- Give each shot measured camera `keys` or an `aim`. Targets may be one subject or several. Try a measured `height` in studs at the subject, `fov` in vertical degrees, `anchor` in screen fractions, `yaw`, `pitch`, `roll`, `pan`, `dolly` and `follow` from 0 to 1. Check the resulting framing and lens changes against the source. Never move an actor to compensate for a pan.
- `marks` entries pair `frame` and `who`. Measure `seen` points in a top-left [0,1] picture. A third coordinate supplies optional depth. `box` and `head_box` are left, top, right, bottom. Put unknown joints in `hidden` and estimates in `inferred`. An estimate may lie outside the image. A head alone can guide staging without dictating the shoulders, hip or support. For ordered stills set `panels` to one delivery frame per picture and attach measured beats to those frames.
- Use `beats` to say what must read and why, with at least one per shot. `event` names a marker. Optional `focus` and `target` pair a named head or limb with an image point. `ball` on a beat gives a projected centre. A marker or a projected overlap cannot prove physical contact. Use the [world checks](action.md).
- `tracks` is optional. A track names `who`, inclusive `from` and `to`, `via`, `channels` and optionally `view`, `required`, `box` and `seat`. A human trace might use `{"who":"Guide","from":31,"to":57,"via":"human","box":[0.05,0.1,0.51,0.99],"channels":["right_arm"],"required":true}`. Use `--human-model` for a local detector if needed. Use `via` set to `marks` for hand-read points with visible torso and acting limb. A crowded shot needs an actor crop for an automatic trace. Track people separately through crossings, verify the same identity on both sides and split doubtful ranges. Keep the lens, body heading, root travel and support under explicit direction.
- `required` fails when no usable keys survive. It does not promise full coverage. Review rejected frames, intervening interpolation and sparse keys. Hidden or inferred marks do not authorize a wrist correction. An arm trace can include a solver-derived shoulder offset so the rigid block stays seated. A keyed offset on that actor stays protected. Set `seat` to false to leave that channel alone.
- For unmeasured acting choose `cues` with `from`, `beat`, optional `hold` and `to`. Use the actor's `hand`. Start with `glance`, `nod`, `brace`, `duck`, `dodge`, `reach`, `offer`, `signal`, `recoil`, `catch`, `throw`, `strike`, `load`, `land` or `lift`. A custom `target` can set an original pose. Restrict `channels` or adjust `strength`, `anticipate` and `follow`. Check entry, accent, release and recovery as a sequence. An action name alone supplies neither a contact nor a complete jump.
- For simple travel use `walk` and `by` in the actor's floor plane. The leading side steps out before the other closes. For curved travel, deliberate pivots, flight or irregular footwork author the actual keys and contacts. Explicit keys win over generated keys at the same time. A cue reserves its named channels during its phrase. A trace may fill remaining intervals. Protect a complete good arc by excluding its channels or interval. The director chooses the performance when evidence is missing.
- `visibility` checks use 15 test rays per native block or prop per drawing. A stricter target such as `Visitor.head` protects a key reaction even if the rest of the actor remains visible. `min_length` is the end-to-end projected length of one arm or leg in picture heights. Reserve it for an important silhouette. Allow foreshortening for a reach into the lens. These rays approximate coverage. Inspect the rendered face, overlap, foreground, clothing, lighting and sets independently.

## Frame a detail and follow a throw

Start each role with the intended facing, lean and travel. A first twist key late in the take can carry back to the entrance. Read the warnings and check both sides of every cut. A tracking box around a shirt is weak evidence for the lens. Measure a visible head, a prop box or the neck and hip in each shot.

- Use `"aim":{"target":"Visitor.head","height":1.3,"match":0.04}` for a measured close-up. This moves the shot by up to 4% of its width and 4% of its height at the aiming depth. It preserves camera rotation and the actor's poses. Each drawing has one vote per axis. The median displacement comes from measured head boxes, a prop centre or box, or the midpoint of a visible neck and hip. A box touching a picture edge contributes only on an uncropped axis. Inferred joints have no vote. Inspect the full shot, especially if the correction hits the limit. Use explicit keys for parallax, zoom, custom tangents or a changing error.
- Use `"aim":{"target":"ball","height":2,"lock":true}` to hold a fast insert on the subject at every drawing. This requires full follow. Check quarter frames for blur or drift. For an operator who lags the action, use ordinary follow or keyed camera motion.
- Give a prop a flight such as `"flights":[{"from":3,"to":13,"height":1.3,"spin":{"axis":[0,1,0],"turns":-1.25}}]`. This rotates the release pose by 1¼ turns around stage −Y. A tilted hand still produces the specified spin. Leave `rotate` off the receiving mount to carry the arrival orientation into the new grip. The grip follows the hand as it absorbs the catch. An explicit arrival rotation must agree. Use an ordinary mount for hand-held intervals and check the gap independently.
- Verify that example with `{"kind":"spin","target":"ball","from":3,"to":13,"axis":[0,-1,0],"min":44.98,"max":45.02,"wobble":0.05}` in `checks`. Check release, clearance and ownership separately. See [the physical checks](action.md).

## Decide what to keep

Read `observations/scene.json` for the input, `observations/points.json` for marks and traces, and `observations/report.json` for applied channels, visibility failures and world checks. These files describe the first draft. Rebuild after edits. Edit the derived `motion.json` or revise the board and reblock to a separate directory. Keep the original playback. Inspect synchronized source and rendered sequences at speed, then inspect slow and alternate views around the action. A missing hand, wrong direction, covered expression, accidental hold, unsupported landing or bad depth matters even if all the measured points pass. Keep the best verified curves and record what required manual direction.

The normal directed build also prepares a [played scene review](scene-review.md). Open the full comparison in `blocked-review/watch/index.html`. Use the matching action and timing in the original reference to guide a small edit, then compare and keep or roll back the result.
