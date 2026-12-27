# Repair a measured take in Blender

The `agent` option runs pose proposals and local playback checks in this workflow. It starts no other AI session. The animator still watches the source and each retained performance directly.

Use a confirmed study, a single lead, a full-rate clip and the existing rig. Start with `block STUDY --detector human --build --out STUDY/take-01`. Use an unused output directory. Keep the source study, observations and approved story together.

| Setting | Behaviour |
| --- | --- |
| `--retarget solver` | Default. Fit rigid blocks to the observations with support and clearance constraints. |
| `--retarget m11` | Experimental temporal depth and angle guides on sufficiently complete human tracks. Check the resulting supports and wrist arcs. |
| `--refinement auto` | Run the agent pass for measured human video with at least four observations in a full build. Keep the source if the optional pass is unavailable. |
| `--refinement off` | Preserve the first solve as a control. |
| `--refinement agent` | Use measured errors to propose local repairs and check them in a fresh Blender playback. |
| `--refinement m12` | Use the learned proposals alone, subject to playback checks. |
| `--refinement both` | Apply M12 first and then the agent pass on the best retained state. |

Use `--rounds 6` for up to six trials per method. The limit is 1–24. An explicit pass reports unavailable dependencies as errors. Matched recordings bypass refinement. Low-cost previews skip it. The learned guides and repair model run on CPU through OpenCV. They are experimental. See the [matched test and failure cases](human-benchmark.md).

## Read the result

1. Compare the pictures in `refinement/comparison.jpg`. White markers are measured targets. The two sets of blocks use the camera and transforms read back from Blender. The page selects a few frames. Watch the complete take at speed and slow down around each change.
2. Read `refinement/report.json`. Check the proposed limb and frame interval, the original and retained measurements, rejection reasons, unresolved findings and the identities of the source files. A run may retain zero edits. The optional second crop is a consistency check on the image evidence.
3. Keep `refinement/before-motion.json`, `before.npz` and `after.npz` for comparison. The chosen editable source is `motion.json` beside the observations. `refinement/best.blend` captures the chosen evaluation. Later hand edits require a fresh build. The journal describes only that pass.
4. The agent checks local errors, shoulder separation, motion between drawings and abrupt turns. It can adjust an endpoint, reseat a block, or change interpolation over a short interval. It tests proposed replacements against both the current best and the first playback. Protected contact frames, repeated drawings, support, the camera, neighbouring joints, unaffected curves and already accurate points constrain each change. The trial runs in a temporary folder. If a check fails, the previous best stays in place.
5. Inspect the side view and source together. A good screen position may hide a detached arm or sliding foot. Follow the centre over the loaded leg, the dip before takeoff, both soles during flight and the first grounded frame. Keep the hand moving through the hit. Compare the opposite shoulder, the release and the recovery at speed.
6. If tracking fails, correct the measurements first. If an entire beat is missing, restore its timing, root travel and support before smoothing. For a remaining local defect, hold the surrounding poses fixed, edit only the affected channel or tangent and rebuild into a fresh folder. Reject any revision that changes a reliable beat or harms the silhouette. Repeat until the shot reads from the intended lens. Check actual Studio playback, including frames between authored poses, before delivery.

The pass measures consistency with evidence, which can itself be wrong. It cannot assign story intent, infer an unseen performer or certify artistic quality. Keep the unedited take available through review.
