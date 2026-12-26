# How the reference tests work

Run from the repository root with the runtime requirements installed.

```sh
python tests/benchmark.py greeting stop groove walk dash point trick flip --out scores.json
python tests/benchmark.py greeting stop groove --automatic
```

The first command uses the listed hints. The second removes them. Both render the original example as JPEG frames at 360 pixels high, then use only the pixels, delivery clock, aspect, shot boundaries and any listed hints to solve a new single-actor take. A separate test encodes the wave as a video and discovers the cuts from the compressed pictures. These are development controls using the same block proportions and renderer. They are a useful regression test, with easier conditions than footage of a real game. They are not a population accuracy estimate.

## First measured baseline

CPU inference with the synthetic base weights, Python 3.12 and OpenCV 4.14. The table reports median Euclidean distances between the original and recovered **played** endpoints, as percentages of frame height. Horizontal displacement uses the actual aspect ratio. Every tick counts, including an occluded hand. The worst column is the largest error across hands, feet, head and torso at any tick. The observations column counts frames where the detector produced a pose. It does not require every joint to be visible.

| Example | Hints | Observed | R hand | L hand | R foot | L foot | Worst | Visual checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greeting | Front, stand | 72/72 | 1.27% | 1.18% | 1.76% | 2.56% | 7.36% | 0 |
| Stop | Right, travel | 37/37 | 1.17% | 1.54% | 1.15% | 1.31% | 6.07% | 3 |
| Groove | Front | 48/48 | 1.21% | 2.19% | 1.59% | 2.17% | 6.43% | 3 |
| Walk | None | 24/24 | 1.25% | 2.84% | 2.17% | 1.87% | 9.66% | 2 |
| Dash | None | 12/12 | 3.55% | 4.95% | 3.52% | 5.07% | 9.25% | 1 |
| Point | None | 48/48 | 1.87% | 0.82% | 1.06% | 1.84% | 6.54% | 2 |
| Trick | None | 60/60 | 1.34% | 0.83% | 0.94% | 1.19% | 3.92% | 4 |
| Flip | None | 62/62 | 1.89% | 3.84% | 1.79% | 2.03% | 18.18% | 2 |

All eight candidates passed the hard geometry and timing checks in this run. Seventeen visual checks remained. The largest error is the far hand during the flip. Inspect the chart and the individual pictures before judging an occluded action. The JSON includes the median, 90th percentile, maximum, worst frame, and 90th percentile step disagreement across adjacent frames inside a shot. Exact numbers depend on library versions.

## Contact regression

The current benchmark also tests world motion on the walk, dash and braking controls. It reveals the original load windows to the evaluator after the solve. At each original support tick the evaluator rolls the lowest edge back to the centre of a neutral floor print and measures its bounding range in stage studs. It also reports the maximum sole-height error. An omitted print still counts. A quiet foot in a following camera can fail this check.

The earlier walk recovered the pose in the picture but slid 2.23 studs during the first right-foot support. In the revised test, all twelve source windows across the three clips stayed within 0.001 stud on whole frames, without camera, speed or support hints. The tests also rebuild the exported joint transforms between keys. Check the input clocks separately. A stationary foot over a longer interval than the reference can score zero drift during the measured support but leave the ground late.

The lunge control adds a stationary rear foot and three shorter prints. Read `support_timing` in the JSON for matched, missing and extra foot ticks, counted separately per leg. The full-rate regression checks all 85 original foot ticks on the lunge, including each release. The control also has a prop in the picture. Its motion is excluded from the recovered single-actor take.

## Passing hands and foot contact

Run `python tests/view_sweep.py --out views.json` for a separate 48-clip stress test. Two sets of moving cameras vary height, lens, view angle, stance width, lead and speed. In some clips the arms deliberately lead on the same side as the legs. This catches a solver that switches the wrists to impose a familiar running pattern. The test hides camera transforms, individual poses and contact labels from the solver.

| Reader | Walk hand | Dash hand | Walk foot | Dash foot | Loaded ticks recovered | Extra | Clips with over 0.1 stud drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original at `3dbe7a0` | 2.56% | 7.76% | 2.78% | 4.24% | 791/912 | 57 | 37/48 |
| With stride reader | 1.46% | 3.94% | 1.79% | 2.49% | 897/912 | 42 | 11/48 |

Each hand or foot column averages the larger of the two side medians for each clip in units of frame height. The largest tip error fell from 51.47% to 12.68%. The largest print drift fell from 2.52 to 0.38 studs. Both runs passed all hard checks, which would have missed the wrist exchange on their own. These views informed development. Longer shots, rotated costumes and fast camera changes need separate tests. Run the same two test files against the older scripts and assets to repeat the comparison.

## What else to inspect

- Match the visible motion in real time, then inspect the contact on the preceding and following frames. Confirm that the camera never covers up a wrong turn or early handoff.
- At a weight transfer, read the pelvis over the print in a fixed view. Run through the loop seam, the transition back to live movement and any early interruption.
- Check that an improvement to median error still preserves the peak pose and the speed through the accent. Inspect large misses even when the median improves.
- For a new detector, measure missing poses and incorrect identities on difficult footage you have the right to use. Keep that media private. Add a small original synthetic reproduction for each regression where possible.

The command reports geometric errors through its exit status. For automatic quality assertions, run `python scripts/r6.py test`. The suite checks the hand trajectory, inversion, landing window, fixed supports, compressed clip clock, stale observations, malformed guides and failed-build behaviour.
