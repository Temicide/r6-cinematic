# Timing on ones, twos and threes

At 24 fps an exposure of one tick lasts 41.67 ms. Two last 83.33 ms and three last 125 ms. Uniform ones, twos and threes allow 24, 12 and 8 distinct drawings each second. Keep the delivery clock fixed. The frame displayed at F is at `(F − 1) / fps` seconds. A 48-frame take at 24 fps lasts 2 seconds. Its last drawing starts at 47/24.

**Choose the shape before the exposure.** Trace the action endpoint and the hips through the continuous pass. Tight spacing suggests slow movement. Widening gaps suggest acceleration. A sharp reversal can be recoil or a misplaced breakdown. Look through the final lens, then from the side. Moving the camera can mask a hitch. See [Animation Mentor on spacing](https://www.animationmentor.com/blog/tutorial-animate-with-timing-and-spacing-in-mind/) and [Bouncing Ball's exposure examples](https://www.bouncingball.fr/en/blog/animating-on-ones-twos-threes/).

## Work a phrase

1. Find the first intention, strongest silhouette, contact, first free pose and recovery. Note support, gaze and ownership before picking a rhythm. Follow legible reasons from the reference. A source encoded at 60 fps may repeat 24 fps art unevenly.
2. Try threes in quiet anticipation, twos in a readable turn, ones through the rapid change, then a slightly longer pose where the viewer should look. Keep rolling ground support smooth. If a hand jumps between opposite sides of the target, add a breakdown before lengthening a hold.
3. View `review/timing.mp4` at speed with the same camera on both versions. In `spacing-*.png` grey shows the continuous path and colour shows the exposed distances. Track the local peaks. Check both neighbours of cuts, contacts and the loop seam. Use the stronger version. A quiet acting beat may need continuous breathing.

```json
{
  "cadence": "smooth",
  "timing": [[9, 20, [3, 2, 1, 1, 2, 3]], [25, 30, 2]],
  "pins": [15]
}
```

With no other anchors inside F9–20 the visible drawing starts are 9, 12, 14, 15, 16 and 18. The next range exposes each drawing twice. Outside these ranges the rig moves continuously. Ranges are inclusive, never overlap, and lists must sum exactly to their interval. An explicit list permits a longer intentional still. A protected frame splits a hold. Read the **resulting** starts and durations in `review/timing.json` under `display`.

- `smooth` interpolates at runtime. `ones` changes on every authored tick and holds between ticks. `twos` and `threes` repeat drawings. `mixed` starts with one to three ticks based on endpoint displacement and rotation using a common camera. In automatic mixed mode without explicit timing, authored pose keys also start drawings. Use role-specific `timing` or `cadence` to direct a second character independently.
- Shot starts, events, beats, pins, contact and grip transitions, launch and landing protect the relevant frames. The end of a non-looping action is protected too. A carried object follows the owner's drawing. Coupled contacts synchronize when needed. The camera glides up to a cut, then switches. Controller movement can carry a held local pose through the air.
- `out/timing-suggestion.json` from study is an estimate. Compare the actor inside the measurement box with the background, especially near pans, holds, fast moves and the edges. Consult `out/spacing.json` for uncertain frames. Correct by eye. Avoid copying another character's timing or extending an empty background into a hold.
- In Blender the keys for held poses use Constant interpolation. Inspect the active keys in the Dope Sheet. In Roblox the export uses Constant easing with Out on the outgoing pose, which the local Animator test held to the next key. The additional duration key never repeats the final marker.
- In a game, test the actual clip at speed and after a time jump. A client may skip a drawing between renders. Check that the cue fires once and the action still reads. A cinematic accent alone should never freeze live player controls.

For a calibrated example run `example greeting`. Its 72 ticks contain 43 singles, 10 doubles and 3 triples. The brief glance and wave move on shorter exposures, with more time to read the rest. Try `smooth` on a copy and keep the shot, poses and event frames fixed for comparison.
