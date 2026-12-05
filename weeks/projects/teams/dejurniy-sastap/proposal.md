# Project proposal: Look & Point

**Team:** Dejurniy sastap · **Members:** Parpiyev Azizbek (U2310203), Ibragimov Otabek (U2310094), Bahromov Azam (U2310053), Asqarov Jorabek (U2310040) · **Catalogue entry:** P11, its stretch (point a hand at the ball from the camera's estimate alone) · **Date:** 2026-12-05

## 1. The question (one sentence)

> When the G1 has found a ball with its head camera and points its straight arm at it,
> does the arm's line actually pass through the ball, or does the missing distance (the
> camera sees a direction, not a depth, and the shoulder sits about 0.22 m below and
> beside the camera) make it point *parallel* to the ball instead of *at* it, and does
> reading the distance from the ball's size in the picture fix that?

The quantities that answer it:
- the **pointing error**, degrees: the angle between the arm's line (shoulder to palm) and
  the line from the shoulder to the ball's centre, measured in the physics after the arm
  has settled;
- the **miss distance**, metres: how far the arm's line passes from the ball's centre.
  The arm "hits" when this is under the ball's radius (0.15 m).

How it differs from the other P11 team (TriVision, "colour, light & distance"): they ask
when the *detector* breaks. We keep the detector working and ask what happens *after* it,
when a 2-D picture has to become a 3-D arm movement. Our variable is the depth the
camera cannot see, and the offset between the eye and the hand.

## 2. The prediction (written before the first real run)

> **Twin (direction only):** the arm's line runs parallel to the camera's ray, so it
> misses by roughly the camera–shoulder offset at every distance: about 0.2 m, which is
> more than the ball's radius, so it **never hits**. Its angle error shrinks with distance,
> about atan(0.22 / d): **≈ 11° at 1 m, ≈ 8° at 1.5 m, ≈ 4° at 3 m**.
>
> **Ours (distance from the ball's size):** **under 3° at every distance from 0.8 to 3 m**,
> and the line passes through the ball every time. The reason: at 64 px a 0.15 m ball
> is 3–12 px across, so the distance estimate is off by maybe 10–20 %. That error only
> moves the aim point along the ray, which costs about a degree of parallax. The arm's
> servos sagging under gravity should add 1–2°, the same for both.

Reason: geometry. The head camera is at (0.08, 0, 1.28) m and the left shoulder at
(0, 0.10, 1.08) m in the standing pose (measured with `mj_forward` on the stand keyframe).

## 3. The twin

The same look, the same picture and the same arm IK. Exactly one thing differs: the
distance used to turn the camera's direction into a 3-D target. **Ours** uses the distance
read from the ball's pixel size. **The twin** assumes the ball is very far (50 m), which
is what "point where you are looking" means. Both branches start from the same saved
simulator state after the same look.

A third row, the **oracle**, points at the true ball position. It is not the twin. It is
the floor: the error left over from IK and the servos alone.

## 4. The experiment

- **Starts from:** `weeks/11-pixels-and-language/lab.py` (`find_ball`, the waist P
  controller), `soc4180.agent.Body` (the four-ball scene, `step`, `ramp`, `standing`),
  `soc4180.vision` (`place_ball`, `angles_of_uv`), and the arm IK of
  `soc4180.actions._reach_pose` (damped least squares on the arm joints).
- **Steps of one run:** 1. look: turn the waist until the ball is centred, 2 s;
  2. estimate the direction and size from one 64 × 64 picture; 3. point: arm IK, ramp
  1.5 s, settle 1 s; 4. measure the error, the miss distance, and whether it still stands.
- **Sweep:** ball distance 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0 m.
- **Repeats:** 4 scenes (seeds 0–3), each a different ball direction (azimuth ±0.6 rad,
  elevation −0.25..0.2 rad, mixing left-arm and right-arm cases). The physics is
  deterministic, so the scenes are there to vary the geometry.
- One run takes a few seconds; the whole sweep (7 × 4 × 3 branches) takes a few minutes
  on a laptop. Measured in week 12: no (we start late, in week 13).

## 5. The check rule (draft; frozen in week 14)

> PASS if, in every scene and at every distance up to 1.5 m, ours misses by at least 3°
> less than the twin.

## 6. Risks and the fallback

- **The arm cannot reach the direction** (a joint limit, for example a ball far to the side
  pointed at with the near arm). We record `ik_residual` and report those runs separately.
- **At 3 m the ball is about 3 px across**, so the size estimate may be coarse. That is a
  result in itself: the depth error grows with distance while its cost in degrees shrinks.
  We report both.
- **Fallback:** if the arm part fails, answer the smaller question with the oracle-free
  geometry only: the predicted aim point against the true ball, in metres.
