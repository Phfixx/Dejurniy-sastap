# Check-in 1: Look & Point (team Dejurniy sastap)

**Date:** 2026-12-05 · `project.py --no-viewer` runs headless in about 80 s and writes
`results.csv` (84 rows: 7 distances × 4 scenes × 3 branches). Every number below is
copied from `results.csv` / the script's printout.

## First sweep

Pointing error = the angle between the arm's line (shoulder → palm) and the shoulder → ball line,
measured in the physics after the arm settles. Hit = the line passes within 0.15 m (the ball's radius)
of the ball's centre.

| distance, m | ours: mean / max error, deg (hits) | twin: mean / max error, deg (hits) | oracle: mean / max error, deg (hits) |
| --- | --- | --- | --- |
| 0.80 | 2.7 / 3.1 (4/4) | 14.7 / 15.7 (0/4) | 4.0 / 4.2 (4/4) |
| 1.00 | 2.7 / 3.1 (4/4) | 12.5 / 13.4 (0/4) | 3.8 / 4.0 (4/4) |
| 1.25 | 3.3 / 3.7 (4/4) | 10.8 / 11.3 (0/4) | 3.7 / 3.9 (4/4) |
| 1.50 | 4.0 / 4.7 (4/4) | 9.3 / 9.7 (0/4) | 3.7 / 3.8 (4/4) |
| 2.00 | 3.6 / 5.0 (3/4) | 8.2 / 8.7 (0/4) | 3.6 / 3.7 (4/4) |
| 2.50 | 2.9 / 3.7 (1/2) | 7.3 / 7.4 (0/2) | 3.8 / 4.2 (1/4) |
| 3.00 | ball not seen | ball not seen | 4.3 / 5.5 (0/4) |

The robot stood in all 84 runs. Draft CHECK: **PASS** (smallest gap 4.8°, scene 0, 1.5 m).

## Against the prediction (dated 2026-12-05, before this run)

- **Twin never hits: confirmed** (0 of 22 seen runs). Its angle error was larger than we
  predicted (12.5° at 1 m against our ≈ 11°; 7.3° at 2.5 m against our ≈ 5°).
- **Ours under 3° everywhere: wrong.** The mean is 2.7–4.0°, the max 5.0°. The reason is
  below: the floor (oracle) is already about 3.7°.
- **Ours hits every time: wrong from 2 m on** (3/4 at 2 m, 1/2 at 2.5 m).

## What we found that we did not expect

1. **The distance from size is biased, yet pointing barely cares.** The blob is always about
   2 px narrower than the ball (10 px instead of 12 at 0.8 m), because the threshold drops
   the dark edge pixels. So the distance comes out +20 % to +61 % too far. Even a 61 % error
   still cuts the twin's 9–10° to 4–5°. *Having* a distance matters much more than having
   an exact one.
2. **The floor is the body, not the servo.** A diagnostic run (oracle, 4 cases) showed the
   shoulder joints track their targets within about 0.7°. But the pelvis moves about 16 mm
   while the arm rises, and the IK was solved on the pose *before* the arm moved. Applying
   the same commanded angles to the final body pose leaves 2.5–3.2° of error. *Hypothesis,
   to test in week 14.*
3. **At 64 px the look itself fails beyond about 2.5 m.** At 3 m the ball covers fewer than
   4 matching pixels, so `find_ball` returns nothing (12 of 84 rows: "ball not seen").
4. Ours beats the oracle at 0.8–1.25 m. This is two biases cancelling (aiming too far
   compensates part of the body's lean), not a better method. The report must say so.

## Plan for week 14 (check-in 2)

- Freeze the CHECK rule above (commit it before the final runs).
- **Test hypothesis 2 with a second twin pair:** *re-aim* (after settling, solve the IK
  again from the measured body pose and command again, 2 rounds) against *aim once*. Only
  the re-aim step differs.
- Remove the width bias: either 128 px pictures or the blob's area instead of its width.
  Report the distance error before and after.
- More scenes (8) for the final run.
