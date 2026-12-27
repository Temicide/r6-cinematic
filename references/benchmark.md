# Check the recorded motion importer

Run these commands from the package directory.

```sh
python tests/benchmark.py greeting stop groove walk dash point trick flip --out scores.json
python tests/release_checks.py
```

The first command takes the world matrices and lens from each original example, imports them into a new editable take and plays that take numerically. The examples cover gestures, weight transfer, locomotion, a jump and an inversion. Temporary reference pictures help with diagnosis. The solver gets the complete recorded matrices. A small error here says nothing about finding joints in video.

- The comparison covers the end of each limb, the head and torso through the original camera. The unit is picture height. Every frame counts. The maximum error must stay below 0.01% of picture height. Review the marked frame for each part.
- Check the clock, cuts, supports and warnings. The pivot measurement compares a local corner on the original loaded edge with the same point on the played foot, after removing the common starting offset. It measures added slip. Existing drift in the input can survive a perfect round trip. Inspect its whole arc and the transition to the free foot. A good two-dimensional match can still hide a depth error.
- Use `python scripts/r6.py test --blender` with a configured master to check the evaluated rig between keys. Check Studio during actual gameplay, including loop seams, respawns and interruptions.

The second command verifies the packaged models and source inventory. It runs locally and needs no model download. For video, see the [human and anime comparisons](human-benchmark.md) and the [paired visual direction study](direction.md). Evaluate new performances on unseen authorized material. Record missed poses as well as measured ones.
