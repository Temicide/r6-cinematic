# What visual review fixed and missed

**Keep the geometric solver as the default.** The most useful visual corrections were local. They tightened a grip, carried a wrist through a running beat and steadied a catch. They did little for a missing actor, wrong support, hidden legs or a shot whose starting pose was already wrong. Fix those in blocking and replay the shot.

## What was compared

The initial solve used release `5f97358` with RTMW. All approaches in a table used the same video, clock, camera assumptions and actor region. The three automatic repair passes started from a copy of the exact same draft. First replays matched to within 0.000001 in the recorded matrices and lens. Each method had up to six proposals per pass. M11 is a different first solve. The visual review began with the result of numerical repair. It included the ordered source, actual Blender playback, slow interval strips and a side view. The reviewing agent chose what to edit or keep before the independent score was computed.

The checks used local recordings and measured playback. No source media is packaged here. This is a small experiment by a single reviewer. See [the method](visual.md) and [the earlier model comparison](human-benchmark.md).

### Reading the tables

Each wrist or ankle counts once per scored frame. The threshold is 5% of picture height in the reference camera. Wrist and foot are mean position errors in percent of picture height. Wrist arc is the mean error in frame-to-frame wrist displacement. Jitter measures the second difference of the endpoint error. Smaller is better for all four errors. Jitter excludes labeled holds on the drawn clips. A fast, correct swing can score well.

Swaps A / L counts frames with apparent arm or leg exchanges. Both ends must be visible, separated by more than 8% of picture height and improve their combined error by more than 8% when exchanged. Overlap counts Blender samples with more than 0.18 studs of overlap between tested non-parent blocks. There are four samples per interval and a final frame. An export means the build passed its hard checks. Visual warnings can remain. Failed builds with measured playback stay in the scores.

Seconds are totals for the local batch on an M4 Mac with 16 GB. First solves include detection, building and playback. Repair rows show additional repair and build time. The visual row counts additional review-tool processing only. It excludes the reviewer's reasoning, choice and final build. The first study includes extraction. Reruns from those frames skip extraction. Treat these figures as workload records.

## Six live performances

The [ASPset-510](https://github.com/anibali/aspset-510) test videos contain 1,403 frames at 50 Hz. There are 5,612 scored tips, 606 eligible wrist pairs, 991 eligible ankle pairs and 5,594 playback samples. The performances were held out. People and camera families also occur in earlier development studies. The reference points are independent projections of the supplied 3D joints.

The original one-step study searched the cropped picture within `[0.02, 0.04, 0.98, 0.96]`. It returned 1,236 detections. A later audit found the separate M11 command had silently used the full picture. The M11 row below is a corrective rerun on the original inset. The measured coordinates were checked for equality on every detected frame. The original M11 result appears in the full-picture comparison below.

| Approach | Tips within 5% | Exports | Wrist | Foot | Wrist arc | Jitter | Swaps A / L | Overlap | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First draft | 3839 | 5/6 | 5.513 | 7.469 | 1.196 | 1.021 | 33 / 18 | 197 | 727.9 |
| Numerical repair | 3842 | 5/6 | 5.510 | 7.469 | 1.198 | 1.025 | 33 / 18 | 197 | 190.9 |
| M12 | 3840 | 5/6 | 5.509 | 7.468 | 1.195 | 1.018 | 33 / 18 | 197 | 153.5 |
| M12 then numerical | 3844 | 5/6 | 5.505 | 7.467 | 1.196 | 1.021 | 33 / 18 | 197 | 239.5 |
| Numerical then visual | 3845 | 5/6 | 5.503 | 7.469 | 1.186 | 1.012 | 33 / 18 | 197 | 222.0 |
| M11 | 3862 | 3/6 | 5.125 | 7.566 | 1.154 | 0.994 | 33 / 33 | 197 | 935.5 |

Spine is the mean angle between projected torso axes in degrees. Balance is the mean horizontal pelvis-to-support error in percent of picture height. Heading counts frames with an estimated facing error over 90°. Front/back ambiguity remains severe. Low shoe counts quarter samples within 0.06 studs of the floor during 56 measured support intervals. Slide is the length of the horizontal range of the foot tip over each interval in studs. A toe roll can contribute to this measure. The independent support rule required five or more frames below 0.105 m relative to the estimated ground and below 0.74 m/s. Air counts candidate intervals of at least six frames with both soles over 0.17 studs and internal endpoints. The independent ankle-height test found no such sustained flight above 0.135 m. These clips cannot establish jump or landing accuracy.

| Approach | Spine ° | Balance | Low shoe | Median slide | P90 slide | Heading >90° | Air |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First draft | 3.14 | 5.35 | 4035/4416 | 0.0421 | 2.2127 | 258 | 15 |
| Numerical repair | 3.14 | 5.35 | 4035/4416 | 0.0421 | 2.2127 | 258 | 15 |
| M12 | 3.14 | 5.35 | 4035/4416 | 0.0421 | 2.2127 | 258 | 15 |
| M12 then numerical | 3.14 | 5.35 | 4035/4416 | 0.0421 | 2.2127 | 258 | 15 |
| Numerical then visual | 3.14 | 5.35 | 4035/4416 | 0.0421 | 2.2127 | 258 | 15 |
| M11 | 3.22 | 5.27 | 4029/4416 | 0.1049 | 2.3258 | 242 | 15 |

The numerical pass changed three clips. M12 changed four and the combined pass changed five. Visual review kept three targeted alternatives and the other three numerical takes. The three extra passing tips over the numerical pass correspond to one each in the grip, running and catching shots. The support measures did not improve. The fourth shot switched actors. Inspecting just one clear frame would have missed the failure.

### Framing follow-up on the same six clips

This was a development comparison after seeing the problem. The original full-frame M11 and the rerun full-frame solver received identical measured coordinates. These results are kept separate from the inset study.

| Approach | Tips within 5% | Exports | Wrist | Foot | Wrist arc | Jitter | Swaps A / L | Overlap | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First draft | 4653 | 5/6 | 2.186 | 3.756 | 0.738 | 0.791 | 0 / 17 | 246 | 1062.9 |
| M11 | 4650 | 4/6 | 1.966 | 3.797 | 0.676 | 0.697 | 0 / 21 | 0 | 763.1 |

| Approach | Spine ° | Balance | Low shoe | Median slide | P90 slide | Heading >90° | Air |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First draft | 2.05 | 3.38 | 4171/4416 | 0.061 | 0.7761 | 303 | 13 |
| M11 | 2.21 | 2.98 | 4293/4416 | 0.0 | 0.9526 | 276 | 14 |

The fourth shot recovered 270 detections instead of 103. The solver scored 1,024 of 1,080 tips on that clip, up from 245, and could export. The sixth shot gained a spurious rotation and could no longer export. The automatic search area was made consistent in `e9ba136`. Specify and retain the actor area when the shot contains more than one performer.

## Four drawn studies

These are disjoint, previously unseen intervals of one previously used source. The tests cover a turn, a gesture, a cross-body action and a dive. Independent manual labels were fixed before playback. They cover 60 of 147 frames at 25 Hz, 123 visible tips, 22 eligible wrist pairs and 15 eligible ankle pairs. There are 576 playback samples. Do not compare absolute scores between this table and the live study.

| Approach | Tips within 5% | Exports | Wrist | Foot | Wrist arc | Jitter | Swaps A / L | Overlap | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First draft | 75 | 0/4 | 5.335 | 10.803 | 3.139 | 6.476 | 0 / 0 | 246 | 104.5 |
| Numerical repair | 76 | 0/4 | 5.183 | 10.803 | 3.019 | 6.476 | 0 / 0 | 246 | 42.4 |
| M12 | 75 | 0/4 | 5.321 | 10.803 | 3.172 | 6.749 | 0 / 0 | 244 | 23.0 |
| M12 then numerical | 77 | 0/4 | 5.158 | 10.803 | 3.052 | 6.749 | 0 / 0 | 244 | 54.0 |
| Numerical then visual | 76 | 0/4 | 5.183 | 10.803 | 3.019 | 6.476 | 0 / 0 | 246 | 50.8 |
| M11 | 70 | 1/4 | 4.983 | 10.566 | 3.139 | 7.568 | 0 / 0 | 219 | 87.6 |

All six paths held 48 of 91 labeled repeat intervals to a maximum world-matrix change below 0.00015 including subframes. All moved again at 34 of 34 intended releases. That release check alone says nothing about the quality of the spacing. Visual review rejected every proposed change. A narrower cross-body movement could pass numerical checks while still reading at the wrong depth. In other shots the camera changed unexpectedly, unseen legs moved through a hold or a foot stayed planted in suspension. M11 exported only the dive. Do not treat these drafts as finished animation.

## Playback and limits

Across the original comparisons and the framing reruns, the Studio test of distinct successful exports made 205,128 part comparisons with no failures. The largest observed positional difference between delivery ticks was under 0.00943 studs. That checks the transfer of the chosen motion. It cannot judge the performance. The overlap and actor-side counts still warrant inspection. The numerical repair remains the fallback when a visual alternative fails or the evidence is insufficient.
