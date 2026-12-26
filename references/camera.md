# Direct the camera from the reference

## Read first

Watch the performance, then the background alone. Start with [R6 work](movement.md). [Kaku's cutscene breakdown](https://www.youtube.com/watch?v=KHoeeFbiBXk&t=32s) has chapters for rig setup and export. Use the user's shot for framing and timing. Decide what the viewer should be looking at on the last drawing of each shot and the first drawing of the next. If the performance already works, keep a copy of its sampled transforms. Make a camera pass independently.

1. For each shot note the inclusive frame range, subject, horizon slope, near and far reference edges, angle to the actor, a point of interest in fractions of picture width and height, and apparent size. Measure the endpoints, fastest change, settlement and both sides of every cut. Mark a drawing without enough landmarks as uncertain.
2. Compare the foreground with the background. A truck or dolly changes their relationship. A zoom changes angular framing from one spot. A tilt follows the action up. A pedestal changes the height of the camera itself. Keep a still shot still. Choose the simplest combination that explains the evidence. [CG Cookie's Blender camera course](https://www.cgcookie.com/courses/directing-the-camera-in-blender) covers mounts, aim, focal length and screen direction.
3. Match the angle and silhouette on the existing blocks. Keep the working side of the line between actors. Look for an object or glance that carries attention across the cut. When the source crosses the line, preserve its orientation cue. Confirm anatomical left and right from a neutral view. Keep the near arm clear of the face on story beats.
4. Preserve the source cuts. Give each shot its own camera bound to a [Blender timeline marker](https://docs.blender.org/manual/en/5.3/animation/markers.html). Never tween two unrelated cameras across a cut. Keep the actor's weight and the prop's single trajectory running underneath. Introduce a cut, shake, roll or drift only when the reference or story calls for it.

## Shape one move

Block the mount, aim and lens separately. Check projection with the actual face, prop radius and rig bounds. Follow a smoothed travel path for running shots. Let footfalls and small head movements happen inside the frame. Reserve exact feature tracking for inserts such as a seam or an eye. A tighter crop on the stock face can turn the eye into a square. Inspect it at playback size and use the surrounding pose for context.

Read speed in the [Graph Editor](https://docs.blender.org/manual/en/5.4/editors/graph_editor/fcurves/properties.html). Use a flat handle for a true stop, continuous velocity through intermediate marks and a deliberate incoming or outgoing tangent at a moving cut. Check auto-clamped handles for unwanted stops. Compare intermediate frames for overshoot. Keep intentional character holds independent of lens movement.

## Author in motion.json

Use `shots` for the [camera keys](motion.md). The following 24-frame example holds, then trucks right while keeping the aim parallel. A nonzero final slope carries motion into a cut. The eight slope values use the same order as the camera key, per drawing. Keep roll angles continuous at ±180°.

```json
{
  "frame": 1,
  "label": "Hold, then follow the reaching hand",
  "keys": {
    "1": [0, 10, 3, 0, 0, 3, 34, 0],
    "9": [0, 10, 3, 0, 0, 3, 34, 0],
    "24": [1.5, 10, 3, 1.5, 0, 3, 34, 0]
  },
  "locks": [[1, 9]],
  "tangents": {"24": {"in": [0.12, 0, 0, 0.12, 0, 0, 0, 0]}}
}
```

`locks` checks position, angle and field of view through the hold including fractional samples. Turn off automatic fitting for a directed reference camera. Compare [tripod and moving fits](production.md) against the same targets. Find the plots under `review/`.

## Prove it

Watch each cut from at least a few drawings before to a few drawings after, then the whole clip without stopping. Compare attention, screen direction, size, rotational speed, timing and the path of straight background lines against the source. Inspect the crop on the target screen and in a narrower view. An extreme close-up needs an actual Studio near-plane check.

Read `camera.png` next to `camera.json`. The plot estimates projected speed for fixed points 5 and 18 studs from the camera and shows lens changes. It excludes jumps between shots. Inspect one-frame reversals, stalls and zoom pulses in the movie. A clean chart cannot confirm composition. Check that the exported lens has the correct position, right and up axes, vertical field of view and cut times. In Studio inspect both sides of each cut at fractional times and test return to the gameplay camera.
