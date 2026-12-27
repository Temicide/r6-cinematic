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

## Turning, carrying and stepping

In a second study, six other ASPset-510 performances at 50 Hz supplied 2,001 frames with 8,004 scored tips. Releases `e9ba136` and `0df5ea2` returned the same 6,204 hits. Two performances failed export in both versions. Numerical and visual repair below began from `0df5ea2`. We locked those choices before opening the independent measurements.

| Approach | Tips within 5% | Exports | Wrist | Foot | Wrist arc | Jitter | Swaps A / L | Overlap | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First draft | 6204 | 4/6 | 2.885 | 4.397 | 0.874 | 0.881 | 0 / 9 | 1426 | 1543.2 |
| Numerical repair | 6212 | 4/6 | 2.877 | 4.396 | 0.872 | 0.882 | 0 / 9 | 1426 | 268.2 |
| Numerical then visual | 6218 | 4/6 | 2.854 | 4.396 | 0.866 | 0.879 | 0 / 9 | 1426 | 355.0 |

During the throw, the arm went across the face while the wrist in the source rose above it. Twenty selected wrist observations improved from 7.94% to 3.30% mean error. Nine were inside the threshold before the change and fifteen after. We discarded several proposed changes to a dribble because the arm passed through the torso. Even a good local fix could not repair an entire turn.

**Development replay.** We then used these six performances to improve blocking. This replay measures the effect on the examples used for design. The same 1,951 detections fed a continuous facing estimate, a closer pair of hands during sustained carries, a forward solution for alternating high knees and a separate check for a fast foot crossing a planted foot. We reviewed the reloaded Blender playback at the delivery cadence and inspected ordered images and alternate views around the critical movements.

| Measure | Earlier draft | Revised draft |
| --- | ---: | ---: |
| Successful exports | 4/6 | 6/6 |
| Tips within 5% | 6204/8004 | 6802/8004 |
| Mean wrist / foot error | 2.89 / 4.40 | 2.49 / 3.14 |
| Mean heading error | 49.47° | 13.13° |
| Heading errors above 90° | 458 | 0 |
| Wrist / ankle exchanges | 0 / 9 | 0 / 5 |
| Overlaps in 7,986 samples | 1426 | 3 |
| Median / P90 slide in studs | 0.312 / 0.848 | 0.000 / 0.670 |
| Wrist arc / jitter | 0.874 / 0.881 | 0.606 / 0.570 |
| Elapsed seconds | 1543.2 | 1704.5 |

All six revised exports passed 84,042 part comparisons in the Studio lab. The hand still releases too low on the overarm throw. On the knee exercise, foot hits rose from 404 to 698 while wrist hits fell from 571 to 517. During the long turning carry, heading improved but mean foot error rose from 2.63% to 3.09%. Inspect the weight shift and hand shape even when the export passes.

## Six further performances

We froze the revised solver and the review tools before inspecting these performances. Each take is from a different movement or attempt in the same ASPset-510 collection. People and views recur. The six performances provided 1,211 frames at 50 Hz, 4,844 tips, 769 eligible wrist pairs, 823 eligible ankle pairs and 4,826 playback samples. There were no independently marked airborne intervals. All seven methods used the same measured 2D points. We locked the visual choices before scoring the independent projections.

| Approach | Tips within 5% | Exports | Wrist | Foot | Wrist arc | Jitter | Swaps A / L | Overlap | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier draft, `0df5ea2` | 4187 | 4/6 | 1.914 | 3.408 | 0.717 | 0.827 | 0 / 20 | 384 | 882.6 |
| Revised draft | 4219 | 4/6 | 1.725 | 3.431 | 0.703 | 0.816 | 0 / 20 | 384 | 753.8 |
| Numerical repair | 4219 | 4/6 | 1.717 | 3.431 | 0.704 | 0.816 | 0 / 20 | 384 | 164.7 |
| M12 | 4219 | 4/6 | 1.718 | 3.431 | 0.703 | 0.814 | 0 / 20 | 383 | 146.9 |
| M12 then numerical | 4219 | 4/6 | 1.714 | 3.431 | 0.704 | 0.815 | 0 / 20 | 383 | 251.3 |
| Numerical then visual | 4222 | 4/6 | 1.700 | 3.431 | 0.697 | 0.811 | 0 / 20 | 384 | 422.3 |
| M11 | 4145 | 4/6 | 1.782 | 3.497 | 0.630 | 0.653 | 0 / 12 | 0 | 638.4 |

Only one of the six performances gained tip matches from the revised solver. During a turn after rolling a ball behind a planted foot, the number rose from 679 to 711 of 800. An upper arm still jumped across the torso. The reviewer inspected both views, rejected edits that caused intersections and retained a change to the left arm on frames 75–94. Measured error on those twenty wrist positions fell from 4.09% to 2.07%. The maximum fell from 17.19% to 7.89%. The arm still looks too horizontal for part of the turn. The legs, camera and protected frames stayed fixed.

The same two shots failed export on every path. A kneeling reach missed the torso target at frame 40. A running catch missed the opening torso target. All 384 overlap samples on the revised draft were in the running catch. A local wrist repair could not resolve its sustained facing error. Another performance passed export even though the hands drifted apart in depth during a two-handed swing. A passing export does not validate prop handling.

M11 had fewer apparent foot exchanges, lower jitter and better support. Its 90th percentile slide over 58 support intervals was 0.693 studs compared with 1.149 on the revised draft. It missed more measured tips and had 213 heading errors above 90° compared with 179. M12 alone removed one overlap sample. Neither recovered a failed export. Keep both as options and compare the motion before selecting a take.

Studio checked 11 distinct motion payloads from 28 successful exports. All 77,448 part comparisons passed. Byte-identical exports count once toward that playback check. The largest positional difference between ticks was 0.00786 studs. These are transfer checks of the chosen curves. They cannot judge acting quality.

### What the side view changed

After scoring the six performances above we used them for development. We kept the same 1,211 source frames, crops, reader, clock and scoring rules. The new solve exchanged the knee and ankle labels on 12 disputed drawings in the kneel. All other measured image coordinates stayed identical. No targets from the evaluation were supplied to the solver.

| Measurement | Previous draft | Updated draft |
| --- | ---: | ---: |
| Successful exports | 4/6 | 6/6 |
| Tips within 5% of frame height | 4219/4844 | 4293/4844 |
| Mean wrist / foot error, % of frame height | 1.725 / 3.431 | 1.538 / 3.158 |
| Wrist arc / residual acceleration | 0.703 / 0.816 | 0.539 / 0.582 |
| Mean torso heading error | 35.04° | 11.54° |
| Heading errors over 90° | 179 | 0 |
| Clear arm / leg exchanges | 0 / 20 | 0 / 0 |
| Overlap beyond 0.18 stud at quarter frames | 384/4826 | 0/4826 |
| Planted tip travel, 90th percentile over 58 intervals | 1.149 studs | 0.555 studs |
| Mean absolute difference in highest wrist frame | 14.0 frames | 12.75 frames |
| Local processing time | 753.8 s | 657.5 s |

**Catch.** Fixing the torso revealed a different error. The wrists overlapped in the camera while the sleeves reached in opposite directions in depth. On that intermediate solve the mean closest distance between the two end faces was 3.18 studs over frames 52–78. The local repair reduced it to 0.047 stud at quarter-frame sampling. It changes only the two arms on drawings 36–89. A separate adjustment rolls the supporting leg at 7–11 and keeps the loaded print within 0.00001 stud on those keys. The chest, head, opposite leg and lens stayed fixed across those two repairs. The left wrist now reaches its highest point at release on frame 233. The far hand is inferred. A close pair of sleeves does not prove contact with an object.

**Swing.** The biggest separation between the two sleeve ends fell from 1.295 to 0.150 stud. This cost three tip matches, from 471 to 468 of 480. We kept the more coherent grip after reviewing the side angle. The longest estimated slide on this shot rose from 0.32 to 0.34 stud.

**Dribble and kneel.** In the dribble the largest one-frame turn of the free arm across frames 66–117 fell from 34.65° to 8.85°. In the kneel the left foot tip moved 0.375 stud across frames 24–67, down from 1.729. A faster descent helped the body settle lower but doubled the largest one-frame torso movement during the entry from 0.111 to 0.221 stud.

There is still a 1.69-stud slide on one interval. A near tie between two peaks in another performance leaves a 130-frame timing error by the highest-wrist measure. Inspect local beats independently. Studio passed 50,862 block comparisons across the six final exports with a maximum between-tick difference of 0.00325 stud or less. Five exports matched their previous Studio-tested bytes exactly. We retested the changed catch. These results cover familiar fixed-camera footage. Keep a separate set of unseen performances for selection checks.

## Occluded sleeve and a loaded hip

This was a diagnostic on one already studied 200-frame, 50 Hz live-action soccer performance from ASPset-510. It is development evidence. The input measurements and cropped camera were identical. The first replay had a hand touching the trunk while its upper sleeve missed the chest. A separate planted leg snapped 34.9° in one drawing. The arm revision used the surrounding low wrist trajectory. The leg revision kept the planted end over the same print and retained each sole clearance through release. All three builds kept the same camera.

| Reopened take | Worst right wrist error | Left ankle error over frames 8–18 | Largest loaded leg turn at that beat | Endpoints within 5% |
| --- | ---: | ---: | ---: | ---: |
| Original | 13.20% | 1.98% | 34.87° | 713/800 |
| Sleeve only | 8.30% | 1.98% | 34.87° | 713/800 |
| Sleeve and leg | 8.30% | 1.39% | 7.42° | 713/800 |

Errors are in picture heights against the independently recorded joints. The worst unsupported upper-arm gap fell from 0.517 studs to zero. The old take dropped the chest 0.056 studs between drawings 11 and 12. The revised support removed that dip. The ankle centre moved horizontally by under 0.00002 studs during the prescribed plant. Each of the three Studio client playbacks passed 8,400 transform comparisons in an isolated place.

The total endpoint hit count did not change. The new right wrist was worse on drawing 53, moving from 4.90% to 7.62% error, and better on drawing 58, moving from 12.09% to 4.18%. Inspect the whole turn from the side and overhead as well as through the delivery lens. This small experiment establishes neither generalization to new footage nor the quality of a game integration.

## Directed scene controls

Two original exercises tested the scene planner and playback. Both were used for development. The input included shot decisions, measurements and the intended action. No model had to discover the plot.

- The 96-frame handoff caught a small physical separation at a camera cut and a scaled sphere being measured at its default size. Evaluating curved tracks between keys and keeping the actors moving through optical cuts reduced the absolute surface gap in the opening grip to under 0.00003 stud across 173 quarter-frame samples. Requiring a visible chest still flagged the two intervals where a raised forearm covered it.
- A 72-frame exercise used a cropped head, a spinning indicator alone, then a signal, sidestep and duck. The initial gesture foreshortened into the lens. An outward breakdown increased the shortest projected upper-to-lower arm extent from 3.7% to 14.8% of picture height. A brief gather and transfer increased hip excursion during the lift from 0.032 to 0.226 stud. The standing foot remained fixed. The hand cleared the indicator by at least 0.291 stud on the sampled grid.
- Both exercises ran at 24 fps with two actors, one sphere and cuts. A separate local player replay in Studio checked 5,376 and 4,032 transforms, including subframe samples. The event order and camera restoration matched. These are transfer checks. They say nothing about whether the acting is good. The image tracker could not follow both stylized bodies reliably, so the review used ordered pictures and the measured rig.
- A separate detector exercise used 54 drawings from an existing human development clip. The hip was declared hidden on one frame and the right wrist on another. The former frame was rejected and the latter landmark excluded. The trace supplied 15 sparse arm keys on the requested interval. This tests scope and evidence handling. It is not a held-out motion quality estimate.
- An independent reload caught a free prop turning differently between two delivery frames. Blender's automatic easing disagreed with player interpolation. Fitting the rotation and using the correct release interval reduced the largest absolute transform component difference in that scene from 0.01873 to below 0.000002. The portable builder now checks free and held props on every quarter interval, including changing offsets.

## Reviewing a change on the played cast

This is a development control. The two actors, indicator, shots, frame ranges and intended action were directed in advance. A comparison used the same 72-frame study, calibrated lens and actor poses at 24 fps. The short arm happened during a turn toward the camera. The block stayed at its original size. Consecutive frames revealed what was hard to see in the raised pose alone.

| Right hand, frames 31–39 | Shortest projected arm axis in picture heights | Peak speed in studs/s | Peak frame | Largest third difference in studs/frame³ |
| --- | ---: | ---: | ---: | ---: |
| First draft | 0.0510 | 18.29 | 35 | 0.280 |
| One new key | 0.1532 | 15.54 | 34 | 0.454 |
| Several keys | 0.1434 | 15.96 | 34 | 0.416 |
| Keys and adjusted handles | 0.1348 | 16.36 | 35 | 0.233 |

Both early edits made the arm easier to see. They also brought the speed peak forward and introduced abrupt speed changes. The third edit kept the accent and the subsequent hold at frames 39–46. Only the right arm moved, from frame 31.25 to 38.75. Review of the lens, profile and high view supported keeping that arc. The signal cue now uses a similar passing action. A new build reached 0.1346 in the same interval and peaked at frame 35. A client replay checked 4,032 transforms with zero faults and found all three markers in order.

A separate deliberately poor key drove the arm 0.262 studs into the head near frame 34.75. Keeping it failed. The rollback matched every recorded sample. These controls exercise [review, selective editing and rollback](scene-review.md). They do not establish quality on unseen performances or different cameras.

## Finding the intended subject

These are development checks of the [source review](source-review.md). They measure shot evidence and crop identity. A correct crop can still produce a bad pose, especially if the hand is hidden or the pose reader confuses the body's sides.

The three-shot study in the scene guide ran at 24 fps. Without names, the review proposed a close crop on frames 1–18, a possible object insert on 19–26 and several foreground regions on 27–72. With two head rectangles, two prop rectangles and two measured spines per person in the wide shot it followed the named crops on those ranges. No pose was inferred from the head or object. Those observations supplied identity. The story supplied the action.

Two moving patterns crossed in 31 generated frames at 320 × 180. Both runs used a starting and ending box per subject. An error below five pixels on a retained centre, no exchange of identities and rejection of the hidden actor at the crossing were required.

| Appearance | First pattern retained | Second pattern retained | Worst centre error |
| --- | ---: | ---: | ---: |
| Distinct patterns | 27/31 | 31/31 | 0.042 px |
| Identical patterns | 28/31 | 28/31 | 0.035 px |

Identical patterns lost frames 15–17. A repeat with only the opening marks required new evidence after the overlap. A separate camera control translated a textured image by six and minus four pixels with a 2% enlargement and one degree of clockwise roll. The fit recovered the shift within 0.001 in each screen fraction. A blank background supplied no camera estimate.

A 50 fps live-action study traced one actor's right arm from frame 22 to 75. The fixed and moving crops each kept the torso on 53 of 54 frames. Both omitted a marked hidden wrist and a separate hidden hip from the trace. The four reviewed moving boxes changed wrist readings by a median of 0.0055 in normalized image coordinates over 43 shared measurements. Agreement between readers cannot establish ground truth.

## A hanging arm in a directed shot

This is one exposed ASPset development clip, sampled at 50 fps. Only the acting right arm was in scope on frames 22–75. The rig faced forward while the person in the source turned in depth. I checked both a fixed crop and a following crop with the same hidden points. The wrist was withheld on frame 39 and the wrist and elbow on frames 47–67. Frame 50 also had no usable hip. Both versions used the same 32 visible arm readings. The six-block body and the camera were locked.

The angle below is the difference between the played block's projected long axis and the shoulder-to-wrist direction from the independent calibrated motion annotations. The fit used the reader output. The control used `"arm_fit": "solver"`. Speed is the highest wrist travel between adjacent drawings divided by the time step.

| Crop | Mean angle | Worst angle | Hidden mean on 47–67 | Peak wrist speed in studs/s |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 6.63° → 2.52° | 10.31° → 11.07° | 6.30° → 3.12° | 63.08 → 4.59 |
| Following | 26.47° → 3.13° | 32.95° → 10.97° | 29.60° → 4.32° | 61.36 → 4.97 |

On the following crop the original arm crossed into the torso around frame 44. The new arm hung clear. The worst distal burial reading dropped from 23.63% to zero. At 649 samples per take, the other five blocks, the camera and the arm outside the selected interval were unchanged. An isolated Studio client played all 163 frames of the following crop. All 4,564 transform comparisons passed and the camera returned.

There are tradeoffs. The fixed crop's largest independent angle increased by 0.76° even though the reader's largest angle decreased slightly. On the following crop the mean absolute error in angular speed between adjacent visible drawings rose from 0.49° to 0.60° per drawing. The return to rest competes with the last visible arm pose. Do a visual check at the boundary. This measures a single projected direction and cannot establish wrist depth, complete body motion or accuracy on new clips.

## Four drawn actions with a moving background or a cropped figure

These are development studies. They informed the solver and cannot measure generalization. Four private local references cover a rear head touch, a two-arm sweep across the body, a suspended diagonal and a change of direction near a second figure. Each study follows one neutral performer. There are no prop or partner tracks. The 147 source frames run at 25 fps. Both passes used the same crop, actor selection, human reader and automatic view with refinement off. No hand marks, exposure lists or key edits were supplied. Independent visual readings were used for scoring after each build.

| Check on the portable rig | Earlier build 1cb91ef | Revised reader and fit |
| --- | ---: | ---: |
| Completed Blender exports | 0/4 | 4/4 |
| Visible tips within 5% of picture height | 75/123 | 88/123 |
| Mean wrist error as a percentage of picture height | 5.34 | 3.90 |
| Mean ankle error on the one shot with annotated feet | 10.80 | 6.99 |
| Mean neck error | 8.39 | 6.06 |
| Repeated frame intervals with all six blocks still | 48/91 | 91/91 |
| Releases that move on the next drawing | 34/34 | 34/34 |
| Samples with deep overlap between tested parts | 246/576 | 0/576 |
| Samples with a detached arm or leg | 3/576 | 0/576 |

The earlier builds left playable intermediate takes, so the failures are included. The comparison probes the evaluated blocks every quarter frame. An overlap is more than 0.18 studs for a head and arm, two arms, an arm and leg or the legs. A gap is more than 0.035 studs from a limb to the torso. These checks do not measure whether the torso hides a sleeve. Neither run triggered the side reversal test on 22 separated arm pairs and 15 leg pairs. A hold checks the transforms on every intervening sample. Release timing alone cannot establish a convincing arc.

The sweep improved from 12 to 20 of 29 visible tips. The turn improved from 50 to 56 of 74, though its late steps still look too high. The head touch stayed at 5 of 12. The diagonal lost one of eight tips and the near block competes with the head. Watch the silhouette in motion and establish depth and support from the other shots before directing the final performance. The check does not establish a successful catch, strike or landing.

All four revised exports ran in an isolated Studio client. Across 6,174 block comparisons against the saved playback, the largest centre difference was under 0.00005 studs at source frames and 0.014 between them. This checks transfer to the player. It does not score the acting.

## A false handoff across six shots

A five-second original study tested a tight face, a reach that must miss, a throw, a spinning insert, a third actor entering the shot for a catch and a reaction. The reference used separate hand-keyed FK controls. The story fixed the cast, stations, action, shot intent and cue times. The same reviewer made and evaluated the control. The packages and story were frozen before making the source. Source transforms stayed closed until the takes and decisions were fixed. This measures performance on a controlled example. It cannot establish independent artist preference.

The unassisted single-person route stopped on the opening face in both the older solver and release `d71e27c`. The latter also missed the cut out of the insert. Directing the cast required 13 observations, 7 action cues, 24 keyed actor rows, 9 beats, camera direction and 19 physical checks. Two visual revisions brought the keyed rows to 46 and 62. All three versions were played on the same articulated control rig. The first draft and the last revision also exposed a one-sided curve error in the portable build. It withheld both exports.

| Played take | Wrist, studs | Foot, studs | Torso, degrees | Tips within 5% | Closest gap to wrong hand, studs | Reversed spin samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Directed draft | 0.554 | 0.023 | 9.30 | 728 / 1,019 | 0.902 | 100 / 100 |
| First revision | 0.543 | 0.023 | 9.38 | 595 / 1,019 | 0.150 | 0 / 100 |
| Second revision | 0.379 | 0.023 | 5.31 | 684 / 1,019 | 0.151 | 0 / 100 |

The 150 drawings at 30 Hz gave 597 quarter-frame samples. The world errors average both sides across the scheduled body shots, including cropped limbs. The projection check uses whole drawings and tips inside the reference frustum, without an occlusion mask. It includes lens differences. The reference missed by 0.176 studs at frame 40. The last take missed at 40.25 and kept the intended owner through release on 67 and catch on 92. Projected prop error fell from 10.0% to 6.8% of picture height. The wrist angle on the feint, the head tilt and the catch recovery still differed. **The world motion improved while fewer endpoints met the screen threshold.** Keep both measurements.

### Engineering checks after opening the results

These replays used an exposed example. Changing only the first throw to [world spin](scene.md#frame-a-detail-and-follow-a-throw) removed all 100 reversed intervals. The portable build still rejected an unexpected actor in the opening crop. On the revised board the new handles removed a 0.077-stud error just before the moving catch. A measured horizontal reframe and a locked insert retained the same physical scores. No additional actor poses were changed. The updated portable build took 77 seconds on a 16 GB M4 during other local work. The separate rig review took 157 seconds and stopped for visual sign-off.

The exported scene passed 9,000 local runtime comparisons. Two real-time plays on stock rigs in an isolated Studio client each displayed all 150 drawings, crossed all six shots, fired the four events once and restored the camera. The client checked 12,000 deterministic and 23,980 live transforms against evaluated motion. This checks a standalone player. Integration with gameplay, network replication, audio and final production approval require their own tests.

## Keeping a planted reaction readable

These are development controls. The cast, actions, reference marks and story were supplied. This measures whether the same directions yield a better editable first draft.

- A short insert cut was missed at drawing 82 of a 150-drawing sequence. The revised cut proposal recovered it and left the other 31 entries in a 1,406-drawing development set unchanged. Some entries reuse the same footage. A subtler transition at drawing 16 in another example remained undetected.
- On 238 generated holds across 15 actions, both sides and seven approach conditions, 36 exceeded a 0.35-stud balance margin before the change and zero did afterwards. The test projects the two-to-one weighted torso and head centre onto the horizontal bounds of the supporting corners. It is a screening measure for stationary poses. The original and revised drafts both passed their assembly checks. The new walk ending kept all eight bottom corners down during the tested holds.
- In a 72-drawing rehearsal the first face shot failed a size check at drawing 11. A single shot scale of 1.611 studs from two head boxes replaced a guess of 1.91. The source face was blank and the signal lacked markings. Neither expression nor spin direction could be recovered from those pixels alone.
- In the same rehearsal, switching automatic refinement on moved one arm by at most 0.0734 studs during recovery. Projected overlap at torso depth on drawings 65 and 66 rose from 0.108 and 0.089 studs to 0.181 and 0.165. All 285 evaluated Blender samples preserved the other actor, prop, camera, rotations and unaffected positions exactly. The lower half of the adjusted arm stayed outside the torso. The difference is subtle on playback.
- The isolated client rehearsal used a stock colour-coded cast and a plain sphere. Two keyboard activations fired the three cues in order, removed the cast and returned the player camera. A subsequent movement input travelled 6.13 studs. The longest render interval was 79.5 ms under concurrent compute load. The original game trigger, production avatars and textured prop were outside that test.

Inspect the clip and both takes when judging weight, anticipation and timing. Tracking on the wide shot was inconclusive. A passed assembly test or a set of readable screenshots cannot establish artistic quality or successful input recovery.

## Checking support through a camera move

In a local 48-drawing seated study the lens followed the torso. The profile showed that every block left the floor between two hand plants. Reopened Blender playback put the gap from 11.25 through 19.75 with a peak of 0.893 studs at 14.75. The first suggested slow view missed both edges. Including the surrounding loads expanded it to 7–24. The paired test decoded 48 full-speed frames and 69 quarter-frame samples. In the revised take the supporting arm stayed on the plane. This comparison checks the review tools on an exposed example. It does not demonstrate automatic detection of the intended contact.

A separate two-actor rehearsal checked each performer over 285 samples. Neither actor left the plane completely. The measurements describe the six blocks and their orientation. Use the real set for surface shape and height and the reference for acting intent.
