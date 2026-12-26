# Human and drawn motion studies

The release uses measured fitting and [bounded playback repair](refinement.md). M11 and M12 remain opt-in. Recovering the correct person and the correct support phase matters more than a small improvement in the average wrist path. These studies use original six-block motion, one performer per shot. The inputs, artist rigs, private renders and third-party weights stay outside the repository.

## Repeat the three open studies

Use the [optional whole-body reader](blocking.md#optional-human-detector) and original WebM files from the following pages. Each command verifies the input hash. The crops, clock, labels, camera masks and support intervals are fixed in [the driver](../tests/volleyball.py) and [annotations](../tests/volleyball_labels.py). The annotations measure visible landmarks, with gaps for uncertain points. The driver decodes locally, compares projected endpoints on a played six-part rig and checks the export. It requires no account, Blender or Studio.

- **Serve** uses Shev123's [Paris Volley – Chaumont, 18 February 2014, 27](https://commons.wikimedia.org/wiki/File:Paris_Volley_-_Chaumont,_18_February_2014_-_27-_Bloc.webm), CC0. Decode frames 81–130 counting from zero. Crop (1170,56) to (1920,856).
- **Second** uses Shev123's [Paris Volley Resovia, 24 October 2013, 28](https://commons.wikimedia.org/wiki/File:Paris_Volley_Resovia,_24_October_2013_-_28.webm), CC0. Decode frames 10–54. Crop (0,300) to (830,1080).
- **Pass** uses Alexis Jazz's [Beach volleyball in slow motion, 8 times slower](https://commons.wikimedia.org/wiki/File:Beach_volleyball_in_slow_motion,_8_times_slower.webm), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sample every fifth frame from 392 through 557. Crop (920,390) to (2150,1890). The adapted coordinate annotations retain CC BY 4.0. Changes include cropping, retiming and point measurement.

```sh
python tests/volleyball.py serve /media/serve.webm --automatic --out ../check-serve
python tests/volleyball.py second /media/second.webm --automatic --out ../check-second
python tests/volleyball.py pass /media/pass.webm --automatic --out ../check-pass
```

The automatic flag omits the detector, region and camera-side hints **inside the prepared crops**. Omit the flag to use the guided setting. All run at 24 fps. These are development examples with a selected subject, so the scores do not estimate accuracy on arbitrary footage. Error and jitter are mean Euclidean distances in percent of image height. Jitter measures the second difference of the position error. Camera residual compares motion with the scene background.

| Study | Observed | Wrist | Ankle | Jitter | Camera residual | Closest strike / target | Warnings | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serve | 50/50 | 1.261 | 4.236 | 1.090 | 0.632 | 42/42 | 4 | 47.6 |
| Second | 45/45 | 1.871 | 3.641 | 1.891 | 0.672 | 30/30 | 5 | 29.1 |
| Pass | 34/34 | 1.780 | 4.276 | 1.262 | 0.520 | — | 2 | 12.4 |

Apple M4 with 16 GB, other work in progress. All three passed export checks. The closest strike on the second serve still missed the intended point by 5.66% of image height. The measured supporting shoe travelled 0.227 studs during the first pass stance. The seven labelled support intervals across both serves had negligible whole-frame travel. Check the intervening frames too.

## Human reconstruction experiments on the Mac

Two drawn and two live-action development excerpts, 139 frames in total, used the same subject regions and final R6 evaluation. The drawn clips were jump and plant drills. Live action was the serve and pass above. The partial variants used RTMW-x observations and independent rigid directions from the available network outputs. The table measures downstream motion. It cannot rank the full mesh pipelines.

| Reader or experiment | Frames measured | Wrist | Ankle | Jitter | Blocking errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTMW-x with palm evidence | 139 | 1.858 | 5.165 | 1.853 | 0 |
| ExMR body with HaMeR features, partial | 139 | 1.629 | 4.805 | 1.926 | 2 |
| GVHMR with ViT-H features, partial | 139 | 1.782 | 4.683 | 1.972 | 1 |
| MediaPipe | 102 | 4.405 | 5.004 | 2.368 | 2 |
| Apple Vision | 96 | 10.079 | 10.111 | 3.383 | 3 |

ExMR's two failures were in the drawn excerpts. The measured solve preserved all 25 labelled held transitions. The HaMeR feature pass on 278 hand crops took 30.2 s plus 4.7 s loading. The GVHMR feature pass took 23.7 s plus 7.4 s loading. Both used about 3.1 GiB of Metal driver memory. These are stage timings. The ExMR study lacked SAM 3D Body features. Both variants lacked the registered body assets required for full reconstruction.

FlowHMR's 460M-parameter core ran on Metal after moving the positional buffers to the correct device. With placeholder features, 20 steps took 0.80 s for 30 frames and 1.12 s for 63 frames, reaching 2,187 MiB of driver allocation. **There is no FlowHMR video accuracy result.** Access to [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3) and the registered body assets was unavailable. The [Mac port](https://github.com/toyxyz/toyxyz_RGBMocap/blob/macos_support/docs/MACOS.md) describes the experimental route.

Check the [ExMR licence](https://github.com/twehrbein/ExMR/blob/main/LICENSE), [GVHMR project registration terms](https://github.com/zju3dv/GVHMR/blob/07baa88d928103957f43689edb19abf5a8fba2f5/LICENSE) and [FlowHMR weight terms](https://huggingface.co/fafsaf1/flowhmr-0.46B/blob/main/LICENSE) independently. They restrict particular uses including commercial use or production. None of those model implementations or weights ship here. The [RTMW-x file in the ExMR repository](https://huggingface.co/twehrbein/ExMR) has its own Apache 2.0 notice.

Four separate developmental builds also ran on both the standalone and project rigs. A Studio playback check sampled six blocks at seven instants per frame. All 5,838 transform checks passed. The largest position difference was 0.0074 studs. This checks delivery fidelity. Reference likeness and acting require separate review.

## M11 and M12 data

**M11** uses the 3D joint tracks from [ASPset-510](https://github.com/anibali/aspset-510), [CC0 archive](https://archive.org/details/aspset510). Training, validation and test have disjoint athlete groups, with 390, 60 and 60 clips respectively. They contain 81,097, 15,096 and 13,708 frames at 50 Hz. The sports motion is measured. Rigid directions, support targets, synthetic views and missing observations are generated. No corresponding professional R6 performances were available. The temporal model uses windows of 33 frames. After 30,000 steps, the 4,800-window test gave mean tip error 0.0534 against 0.1309 on the noisy input, in torso-normalised coordinates. Support F1 was 0.887. Hidden endpoints were harder at 0.1574.

**M12** uses original generated controls. The training threshold required 120 distinct clean sequences, 4,000 frames, 24 choreography families split 16/4/4 by family, at least five controls per family, eight defect types with at least 1,000 training examples each, and at least 15% clean training windows. Controls had to pass motion checks and independent replay of part and camera transforms in Blender at quarter-frame intervals. The corpus retained 154 of 168 controls, with 7,821 frames. Injected pops, drift, tremor, lag, straightened arcs, swaps, slides and overshoot have paired inverse repairs. A separate check verifies the affected interval, retained joints and known endpoints. There are 20,068 training windows including 4,124 clean, 2,367 validation windows and 2,381 test windows. No reviewed reference clip contributed corrections.

After 12,000 steps the validation threshold of 0.995 caught 1,647 of 1,834 damaged test windows and falsely flagged 9 of 547 clean ones. Mean normalised tip error changed from 0.288 to 0.053. About 1.74% of damaged windows got worse. These numbers describe synthetic damage. Both temporal models trained in two private CPU sessions each with restored training state. Their exported ONNX weights run on CPU. The training labels do not establish the quality of professional acting.

## Frozen Blender comparison

Before seeing the new challenge clips, freeze the models, retargeter and threshold. Exclude the references from training, calibration and correction collection. Label visible wrists, feet, supports, contacts and holds before looking at the candidates. The set has three excerpts of one drawn source (windup, chase, guard) and two live-action excerpts ([defensive cover](https://commons.wikimedia.org/wiki/File:La_Rochette_Volley_-_Laon_Volley,_14_d%C3%A9cembre_2013_-_10.webm) and [attack](https://commons.wikimedia.org/wiki/File:Paris_Volley_Resovia,_24_October_2013_-_31_-_Fin_du_permier_set.webm)). It totals 245 frames. We marked the torso on 142 frames. 137 frames have at least one visible wrist or ankle. There are 227 wrist and 188 ankle labels. It is a small test with correlated samples.

| Excerpt | Frames | Torso frames | Endpoint frames | Wrists | Ankles | Endpoints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windup | 52 | 30 | 30 | 52 | 10 | 62 |
| Chase | 45 | 29 | 29 | 39 | 55 | 94 |
| Guard | 30 | 4 | 4 | 8 | 4 | 12 |
| Cover | 68 | 38 | 38 | 69 | 74 | 143 |
| Attack | 50 | 41 | 36 | 59 | 45 | 104 |

A previous write-up omitted two ankle labels in the denominator. The saved measurements included both. The counts below use the complete annotation set.

All four repair arms used the same serialised starting take. Blender readback of poses, lens and field of view was identical at every starting sample. The separate M11 comparison reused the same observations. Measurements use the evaluated camera and six blocks from the actual Blender files. Frame strips and full side-by-side playback use matching views. Wrist and ankle errors, arc velocity error and jitter are percentages of picture height. Counts under 5% refer to all 415 visible endpoints. Time covers playback evaluation and proposals across all five shots, excluding the shared solve and rendering the comparison movies.

| Method | Wrist | Ankle | Wrist arc | Jitter | Under 5% | Kept / tried | Hard errors | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First solve | 10.677 | 12.728 | 4.065 | 6.243 | 209 | 0/0 | 2 | 6.12 |
| Agent | 10.672 | 12.728 | 4.049 | 6.224 | 209 | 4/17 | 2 | 31.21 |
| M12 | 10.671 | 12.728 | 4.061 | 6.258 | 209 | 3/13 | 2 | 24.47 |
| M12 then agent | 10.666 | 12.728 | 4.044 | 6.240 | 209 | 7/30 | 2 | 52.22 |
| Separate M11 solve | 10.641 | 12.571 | 3.821 | 6.033 | 210 | 0/0 | 1 | 5.82 |

The first solve took 86.5 s including ingest. The M11 solve took 90.2 s on the prepared inputs. The combined method changed the drawn wrist error from 8.110 to 8.086 and live wrist error from 12.6624 to 12.6621. None of the four repair arms lost an endpoint that was inside tolerance. M11 gained five and lost four. The evidence is too weak to promote either learned model.

- The solver measured 172/245 frames. It lost the server after three observations, kept the defensive stance too narrow, and confused the runner at a crossing. The windup reached on frame 44, with a 14.2% hand error. The live attack reached on frame 22 instead of 24, with a 20.7% error on frame 24. Its recovery ankle error was 25.2%. A nearly static take can score well on slide while missing a jump entirely.
- The four repair arms preserved 47/54 held transitions. On separated pairs they had 3/77 likely wrist and 10/62 likely ankle exchanges. They reproduced none of the 30 expected airborne frames. The torso error was 9.37%, lean error 8.84 degrees and lateral pelvis-to-feet error 2.13%. Subtracting pelvis drift left 8.50% endpoint error. This last metric discounts common motion in the image.
- At 965 quarter-frame samples there were 11 with a limb gap over 0.035 studs and 139 with interpenetration over 0.18 studs. Mean horizontal sole-centre range over the labelled stances was 0.102 studs, with no lifted sample in 381 expected supports. M11 reduced the counts to 5 and 91, averaged 0.079 studs of slide and lifted 17/381 supports. It recovered only two expected air frames.

**Follow-up on the same clips.** After reviewing the results, a new person path, wider fixed stance and caption-aware hold detector recovered 228/245 observations and 51/54 holds. The endpoint count rose to 305/415 and the live strike reached frame 24. Mean sole travel increased to 0.214 studs and overlap reached 245/965 samples. The flight was still missing. These are development observations after looking at the failure cases. They cannot replace the frozen scores.

**Second development pass.** The reader checks the direction of a running approach, limits prolonged swaps and retries an implausible forearm with a second crop. The solver checks clearance at crossings and restores a missing initial arm pose within the same shot. With the numerical repair pass we measured 235/245 frames, 307/415 endpoints within tolerance, 51/54 held transitions and 0 hard errors. Mean wrist and ankle errors were 2.74% and 4.72% of picture height. We saw 2/77 likely wrist exchanges, 1/62 ankle exchanges, 1/965 samples over the gap limit and 73/965 over the overlap limit. Mean sole travel was 0.102 studs. The live attack recovered all 15 labelled air frames and landed on frame 34. Both drawn jumps still missed their airborne intervals. The live wrist briefly followed the wrong path through a crossing before impact. A clean export does not certify the performance.

## Does training on more kinds of movement help?

We trained a second M11 on a 50/50 mix of windows from [ASPset-510](https://github.com/anibali/aspset-510) and the [CMU Graphics Lab motion capture database](https://mocap.cs.cmu.edu/). The new material includes turns, gestures, dance, fighting and floor work. The sources contain measured human motion. The R6 directions, support labels and synthetic image errors come from the training code. Neither run contains an artist's corrected R6 performances.

Both models used 30,000 training steps. The new run restored step 5,000 in a fresh private Kaggle CPU session. ASPset contributed 390 training, 60 validation and 60 test clips. CMU contributed 469, 91 and 129 respectively, with distinct performers across sets. We used the same 4,800 sampled 33-frame windows per test collection for both models. Windows can overlap. The test clips stayed local.

| Unseen motion | Training data | Tip error | Depth error | Torso direction error | Support F1 | Jitter |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CMU | Sports | 0.0653 | 0.4336 | 11.80° | 0.760 | 0.0958 |
| CMU | Mixed | 0.0649 | 0.2956 | 7.69° | 0.763 | 0.1100 |
| ASPset | Sports | 0.0534 | 0.2066 | 6.47° | 0.887 | 0.0790 |
| ASPset | Mixed | 0.0575 | 0.2184 | 6.48° | 0.858 | 0.0987 |

These numbers describe the temporal model in isolation. Distances use projected spine lengths. Tip error measures the wrist and ankle positions in the image. Depth uses the absolute error toward the camera. Jitter measures the second difference of the image error. Lower is better except for support F1.

**Decision from Blender.** We also replayed the same five previously reviewed clips with the same detector, solver and cameras, changing only the motion guide. Before the repair pass, the solver alone placed 306 of 415 labelled tips within tolerance. The first M11 placed 305 and the mixed model placed 306. Each learned guide introduced one hard error, while the solver passed. All three preserved 51 of 54 labelled holds. The mixed model's depth gains did not justify making it the default. This playback comparison uses development clips and supplies no new blind result.

The data used in this project was obtained from [mocap.cs.cmu.edu](https://mocap.cs.cmu.edu/). The database was created with funding from NSF EIA-0196217. We read the [converted BVH recordings](https://github.com/una-dinosauria/cmu-mocap/blob/09a07f54f3bbb58797325f009282d0b2048a2871/READMEFIRST.txt) locally. The repository excludes those recordings, participant data and the experimental mixed model.
