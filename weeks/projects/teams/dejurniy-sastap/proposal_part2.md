# Proposal, part 2: can PPO learn what geometry misses?

**Team:** Dejurniy sastap · **Date:** 2026-12-06 · written and committed **before** any
policy was evaluated on the test scenes below.

## Why a part 2

Part 1 (`proposal.md`, `checkin1.md`) answered its question: pointing with a distance read
from the ball's size cuts the twin's 10-15° parallax error to about 2.5-5°. It also found
two errors that the geometry cannot see:

1. the distance from the ball's width is always too far (+20 % to +141 %), because the
   colour threshold drops the dark edge pixels;
2. the body leans while the arm rises (the pelvis moves about 16 mm), but the IK is solved
   on the pose before the arm moves. Even pointing at the *true* ball position (the oracle)
   misses by about 3.7°.

Both are mostly **systematic**: the same sign every time, and smooth in what the robot sees.
A learned correction should be able to cancel them. That is what part 2 tests, with
reinforcement learning (weeks 7-9).

## 1. The question

> Given only what the robot itself knows (the ball's centre and width in its 64 x 64
> picture, its waist angle, which arm it uses, and the geometric pointer's shoulder angles),
> can a PPO policy learn a small correction to the shoulder angles that makes the G1 point
> more accurately than the geometric pointer of part 1?

The quantity: the pointing error (degrees), measured exactly as in part 1.

## 2. The policy (the learner)

- **Episode:** one point. Look (unchanged, 2 s), take one picture, compute the geometric aim
  (part 1's `yours`), then the policy outputs 3 numbers in [-1, 1], scaled to a correction
  of at most ±0.15 rad (±8.6°) on shoulder pitch, roll and yaw. The arm ramps there (1.5 s),
  settles (1 s), and the error is measured. One step, then the episode ends.
- **Observation (8 numbers):** u, v, width in pixels, waist angle, side (+1 left, -1 right),
  the 3 geometric shoulder angles. No simulator truth.
- **Reward:** minus the pointing error in degrees, divided by 5. (The simulator measures it;
  the policy never sees the ball's true position.)
- **Training balls:** azimuth ±(0.25-0.6) rad, elevation -0.25..0.2 rad, distance
  0.8-2.0 m, drawn from training seeds that never produce a test scene.
- **PPO** (stable-baselines3, as in weeks 8-9), MLP policy, **3 training seeds** (0, 1, 2).

## 3. The twin

Part 1's geometric pointer (`yours` of part 1): the same look, the same picture, the same
estimate and the same IK, starting from the same saved simulator state. **The one change:
the learned correction is added or not.** The oracle row stays as a reference.

## 4. The test

8 held-out scenes (100-107) × 5 distances (0.8, 1.0, 1.25, 1.5, 2.0 m) = **40 test runs**
per policy. Deterministic policy (no sampling). Runs in which the ball is not seen count
for neither side. The test scenes are used once, for the final run.

## 5. The prediction (written before any test run)

> The geometric pointer's mean error on the 40 test runs: **about 3.5°** (part 1 measured
> 2.4-4.5° at these distances). PPO: **about 1.5-2°**, because most of the error is
> systematic, and three learned numbers can cancel a systematic error. It will **not** go
> below about 1°: the picture is quantised to whole pixels, and that part of the error is
> random. It will help least at 2 m, where the ball is 2-4 px wide.

## 6. The check rule (frozen with this commit)

> PASS if, for each of the 3 training seeds, PPO's mean error over the 40 test runs is at
> least 1.0° below the geometric pointer's.
