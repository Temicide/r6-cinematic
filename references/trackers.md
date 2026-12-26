# Point tracking versus the R6 reader

The reader at commit [3dbe7a0](https://github.com/Temicide/r6-cinematic/commit/3dbe7a07aad2f01c06f7b5a3e97cd429d061a460) supplied identical observations to each tracker. The comparison fixes shot boundaries, subject selection, lens hints, the pose solver and support checks. It uses matching RGB frames up to 512 pixels on the long side and the same measured seed joints at the same frames. Each tracker propagates up to 15 frames forward and backward without crossing a cut. An additional run uses verified seeds to separate bad initialization from tracking drift.

Seventeen studies cover 592 frames of known-pose and recorded motion including sprints, dives, turns, crossing limbs, overhead swings, overlapping actors and moving cameras. The reader measured 535 frames. A separate 112 frames of gameplay from four clips have 390 visible hand and foot annotations. These are local studies. The footage and trackers are absent from this project.

The numbers measure the endpoints of the resulting R6 motion projected through its camera, in percent of picture height. Jitter is the second difference of the position error excluding cuts. An exchange is counted only when the targets are at least 10% of image height apart and reversing their assignment saves over 10% of image height in total error. Support counts use the 190 expected loaded ticks on the controls with labelled contacts. Slide is the mean range of the loaded edge across each support window in studs.

| Automatic start, 17 studies | Wrist | Foot | Jitter | Wrist exchanges / 515 | Foot exchanges / 391 | Loaded | Extra | Slide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original solver | 7.740 | 5.825 | 2.176 | 7 | 5 | 188 | 5 | 0.017 |
| BootsTAPIR | 9.449 | 7.362 | 2.847 | 8 | 13 | 45 | 4 | 0.834 |
| AllTracker | 8.205 | 6.420 | 2.306 | 12 | 19 | 165 | 3 | 0.347 |

| Four gameplay excerpts | Wrist | Foot | Jitter |
| --- | ---: | ---: | ---: |
| Original solver | 13.727 | 12.230 | 4.785 |
| BootsTAPIR | 14.318 | 12.597 | 5.109 |
| AllTracker | 12.737 | 12.309 | 5.008 |

A point on a sleeve can stay on the same piece of cloth while the centre of the rigid hand moves away. Watch the far arm disappear across the torso, the wrist on reappearance and the loaded corner of the shoe. With verified seeds, using AllTracker on the hands alone improved mean wrist error on the 17 studies from 6.648 to 5.822. It added six likely exchanges. Its gain on four gameplay excerpts did not justify changing the automatic reader. Keep the R6 solver and correct a missed joint directly when possible.

On an Apple M4 with 16 GB and Metal, the additional tracking passes across all 21 clips cost about 224 seconds for BootsTAPIR and 377 seconds for AllTracker. Peak sampled driver allocations were about 3,347 and 4,335 MiB. They exclude costs of the original reader and final rig solve. Runtime depends on the number of seeds, crop and window sizes.

[BootsTAPIR code and linked checkpoints](https://github.com/google-deepmind/tapnet#license-and-disclaimer) use Apache 2.0. [AllTracker code](https://github.com/aharley/alltracker) and [the model card](https://huggingface.co/aharley/alltracker) specify MIT. Each retains its own notice and conditions. No tracker dependency or checkpoint is required for normal installation.
