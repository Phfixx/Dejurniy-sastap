# Check-in 1: Look & Point (team Dejurniy sastap)

**Date:** 2026-12-05 · `project.py --no-viewer` runs headless (5 s on the team laptop) and writes
`results.csv` (84 rows: 7 distances × 4 scenes × 3 branches). Every number below is
copied from `results.csv` / the script's printout.

## First sweep (team laptop, Windows, GPU rendering)

Pointing error = the angle between the arm's line (shoulder → palm) and the shoulder → ball line,
measured in the physics after the arm settles. Hit = the line passes within 0.15 m (the ball's radius)
of the ball's centre.

| distance, m | ours: mean / max error, deg (hits) | twin: mean / max error, deg (hits) | oracle: mean / max error, deg (hits) |
| --- | --- | --- | --- |
| 0.80 | 2.4 / 2.8 (4/4) | 14.4 / 15.3 (0/4) | 4.0 / 4.2 (4/4) |
| 1.00 | 2.9 / 3.1 (4/4) | 12.7 / 13.3 (0/4) | 3.8 / 4.0 (4/4) |
| 1.25 | 3.4 / 3.8 (4/4) | 10.9 / 11.5 (0/4) | 3.7 / 3.9 (4/4) |
| 1.50 | 4.5 / 5.0 (4/4) | 9.8 / 10.4 (0/4) | 3.7 / 3.8 (4/4) |
| 2.00 | 4.0 / 6.4 (3/4) | 8.3 / 8.8 (0/4) | 3.6 / 3.7 (4/4) |
| 2.50 | 4.9 / 5.4 (0/3) | 7.3 / 7.8 (0/3) | 3.7 / 4.0 (1/4) |
| 3.00 | ball not seen | ball not seen | 3.9 / 5.3 (0/4) |

The robot stood in all 84 runs. Distance from the ball's width: +20 % to +141 % too far.
Draft CHECK: **PASS** (smallest gap 4.8°, scene 0, 1.5 m).

## Two machines, one answer

The same script also ran on a Linux machine with software rendering (`results_cloud_cpu.csv`).
The oracle column (no picture involved) agrees within 0.4°. Up to 1.5 m the ball's width
in pixels is the same on both machines; the centroid differs slightly, which moves the
yours and twin means by up to 0.5°. From 2 m on the ball is only 2–4 px wide, and rendering
(anti-aliasing at the ball's edge) changes it by a pixel: in one scene at 2 m the width is
2 px on the laptop and 3 px on Linux, so the distance error is +141 % on the laptop and +61 % on Linux, and the
mean at 2.5 m moves by 2.0°.
The CHECK verdict and its smallest gap (4.8°) are the same on both machines. This is week 12's
"only the margins carry across machines", seen in our own data.

## Against the prediction (dated 2026-12-05, before the first run)

- **Twin never hits: confirmed** (0 of 23 runs in which the ball was seen). Its angle error
  was larger than we predicted (12.7° at 1 m against our ≈ 11°; 7.3° at 2.5 m against our ≈ 5°).
- **Ours under 3° everywhere: wrong.** Under 3° only up to 1 m. The mean goes up to 4.9°
  and the max to 6.4°. Part of the reason is below: the floor (oracle) is already about 3.7°.
- **Ours hits every time: wrong from 2 m on** (3/4 at 2 m, 0/3 at 2.5 m).

## What we found that we did not expect

1. **The distance from size is always too far, yet pointing barely cares.** The colour
   threshold drops the dark edge pixels, so the blob is narrower than the ball and the distance
   comes out 20–141 % too far. Even so, ours beats the twin by 4.8° or more up to 1.5 m.
   *Having* a distance matters much more than having an exact one.
2. **The floor is the body, not the servo.** A diagnostic run (oracle, 4 cases, Linux
   machine) showed the shoulder joints track their targets within about 0.7°. But the pelvis
   moves about 16 mm while the arm rises, and the IK was solved on the pose *before* the arm
   moved. Applying the same commanded angles to the final body pose leaves 2.5–3.2° of error.
   *Hypothesis, to test in week 14.*
3. **At 64 px the look itself fails beyond about 2.5 m.** At 3 m the ball covers fewer than
   4 matching pixels, so `find_ball` returns nothing.
4. **Ours beats the oracle at 0.8–1.25 m.** This is two biases cancelling (aiming too far
   compensates part of the body's lean), not a better method. The report must say so.

## Plan for week 14 (check-in 2)

- Freeze the CHECK rule above (commit it before the final runs).
- **Test hypothesis 2 with a second twin pair:** *re-aim* (after settling, solve the IK
  again from the measured body pose and command again, 2 rounds) against *aim once*. Only
  the re-aim step differs.
- Remove the width bias: either 128 px pictures or the blob's area instead of its width.
  Report the distance error before and after.
- More scenes (8) for the final run.
