"""Look & Point, part 2: can PPO learn what the geometry misses?

    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py train --seed 0            # one policy, ~5 min, 4 cores busy
    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py train --seed 0 --resume   # after a crash: continue
    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py train --seed 1
    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py train --seed 2
    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py test --no-viewer          # 40 test runs, results_rl.csv, CHECK
    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py test                      # ... then a replay: geometry vs PPO
    uv run --extra rl weeks/projects/teams/dejurniy-sastap/rl.py video --distance 1.0      # headless recording

Training keeps --envs CPU cores fully busy (default 4) for the whole run: expect the CPU to
run hot, as in a stress test. Use --envs 2 for a cooler, slower run.

QUESTION (proposal_part2.md). Part 1's geometric pointer misses by 2.5-5 deg, mostly for
two systematic reasons: the distance from the ball's width is always too far, and the
body leans while the arm rises. Given only what the robot knows, can a PPO policy learn
a small correction to the shoulder angles that points more accurately?

THE EPISODE (one step, a "contextual bandit"):
    look (part 1, unchanged) -> one picture -> the geometric aim and its IK (part 1)
    -> the policy adds a correction of at most +-0.15 rad to shoulder pitch, roll, yaw
    -> ramp 1.5 s, settle 1 s -> reward = -(pointing error in degrees) / 5.
OBSERVATION (8 numbers, all known to the robot): u, v, width/10, waist angle, side,
the 3 geometric shoulder angles. The simulator's ball position is used ONLY to compute
the reward (training) and the error (test), never as an input.

THE TWIN: part 1's geometric pointer from the same saved state; the ONE change is whether
the learned correction is added. Training balls come from their own random generator;
the 8 test scenes (100-107) are never trained on.

Speed: each look (2 s of simulation + 20 pictures) is reused for REUSE consecutive
episodes, each restarting from the same saved state, so that most of the time goes into
the 0.1 s pointing step. Needs `uv sync --extra rl`.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import project as P  # noqa: E402  (part 1: look, estimate, IK, measure)

import mujoco  # noqa: E402

MODELS = HERE / "models"
MAX_CORR = 0.15                       # rad: the largest correction per shoulder joint
REUSE = 8                             # episodes per look (each from the same saved state)
TEST_SCENES = tuple(range(100, 108))  # held out: never trained on
TEST_DISTANCES = (0.8, 1.0, 1.25, 1.5, 2.0)
TRAIN_DIST = (0.8, 2.0)               # m: the training range
CHECK_MARGIN = 1.0                    # deg
CHECK_RULE = (f"PASS if, for each training seed, PPO's mean error over the {len(TEST_SCENES) * len(TEST_DISTANCES)} "
              f"test runs is at least {CHECK_MARGIN:.1f} deg below the geometric pointer's")


# =============================================================================
# 1. One pointing problem: look once, keep the state, the observation, the geometric angles.
# =============================================================================
class Problem:
    """A ball has been looked at. Holds the saved state, what the robot saw and the geometric aim."""

    def __init__(self, body, renderer, az, el, dist, show=None):
        hidden = {n: (math.pi + 0.3 * k, 0.0, 2.0) for k, n in enumerate(("green", "blue", "yellow"))}
        body.reset({P.TARGET: (az, el, dist), **hidden})
        self.seen = P.look(body, renderer, show)
        self.look_frames = list(body.frames)
        d = body.data
        self.waist = float(d.qpos[body.act_q[body.act("waist_yaw")]])
        self.side = "left" if self.waist >= 0 else "right"
        self.state = P.save_state(body)
        if self.seen is None:
            return
        target, self.est_dist = P.estimate(body, self.seen, "yours")
        self.geo, self.ik_resid = P.aim_ik(body.model, d.qpos.copy(), self.side, target)
        u, v, width, _ = self.seen
        names = [f"{self.side}_{j}" for j in P.SHOULDER_JOINTS]
        self.names = names
        self.obs = np.array([u, v, width / 10.0, self.waist, 1.0 if self.side == "left" else -1.0,
                             *[self.geo[n] for n in names]], np.float32)

    def run(self, body, correction, show=None):
        """Point with the geometric angles plus a correction (3 numbers in [-1, 1]). Returns (error, miss)."""
        P.load_state(body, self.state)
        body.frames = list(self.look_frames)
        angles = dict(self.geo)
        for n, c in zip(self.names, np.clip(correction, -1, 1)):
            angles[n] = self.geo[n] + MAX_CORR * float(c)
        body.ramp(angles, seconds=1.5)
        for _ in range(50):
            body.step(0.02)
            if show:
                show()
        return P.measure(body, self.side)


# =============================================================================
# 2. The environment PPO trains in.
# =============================================================================
def make_env_class():
    import gymnasium as gym

    class PointEnv(gym.Env):
        """One step per episode: observe what the robot saw, output a correction, get -error/5."""

        observation_space = gym.spaces.Box(-5.0, 5.0, (8,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

        def __init__(self, seed=0):
            super().__init__()
            self.rng = np.random.default_rng(50_000 + seed)   # training balls: never a test scene
            self.body = self.renderer = None
            self.problem, self.left = None, 0

        def _new_problem(self):
            while True:
                az = self.rng.uniform(0.25, 0.6) * self.rng.choice((-1, 1))
                el = self.rng.uniform(-0.25, 0.2)
                dist = self.rng.uniform(*TRAIN_DIST)
                p = Problem(self.body, self.renderer, float(az), float(el), float(dist))
                if p.seen is not None:
                    return p

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if self.body is None:
                self.body, self.renderer = P.make_body()
            if self.left == 0:
                self.problem, self.left = self._new_problem(), REUSE
            self.left -= 1
            return self.problem.obs.copy(), {}

        def step(self, action):
            err, miss = self.problem.run(self.body, action)
            return self.problem.obs.copy(), -err / 5.0, True, False, {"error_deg": err, "miss_m": miss}

    return PointEnv


def _env_fn(seed):
    def f():
        from stable_baselines3.common.monitor import Monitor
        return Monitor(make_env_class()(seed))
    return f


# =============================================================================
# 3. Training.
# =============================================================================
def train(seed, steps, n_envs, resume=False):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.errs, self.rows, self.t0 = [], [], time.time()

        def _on_step(self):
            self.errs += [i["error_deg"] for i in self.locals["infos"] if "error_deg" in i]
            return True

        def _on_rollout_end(self):
            if self.errs:
                row = (self.num_timesteps, round(float(np.mean(self.errs)), 3), round(time.time() - self.t0))
                self.rows.append(row)
                print(f"  seed {seed}: {row[0]:6d} steps   mean error {row[1]:5.2f} deg   {row[2]:4d} s", flush=True)
                self.errs = []
                self.model.save(latest)                    # a crash loses at most one rollout
                write_log(self.rows)

    MODELS.mkdir(exist_ok=True)
    latest = MODELS / f"ppo_s{seed}_latest.zip"
    log_path = MODELS / f"ppo_s{seed}_training.csv"

    def write_log(rows):
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["steps", "mean_error_deg", "seconds"])
            w.writerows(rows)

    # each restart draws new training balls, so a resumed run never repeats the same ones
    restart = 0
    if resume and latest.exists():
        with open(log_path) as f:
            old_rows = [(int(a), float(b), int(c)) for a, b, c in list(csv.reader(f))[1:]]
        restart = len(old_rows)
    fns = [_env_fn(1000 * seed + 100 * restart + k) for k in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if n_envs > 1 else DummyVecEnv(fns)
    log = Log()
    if resume and latest.exists():
        model = PPO.load(latest, env=venv, device="cpu")
        log.rows = old_rows
        done = model.num_timesteps
        print(f"resuming PPO seed {seed} from {done} steps: {max(0, steps - done)} to go, {n_envs} environments")
        model.learn(total_timesteps=max(0, steps - done), callback=log, reset_num_timesteps=False)
    else:
        model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0,
                    n_steps=max(16, 512 // n_envs), batch_size=128, n_epochs=10, learning_rate=3e-4,
                    gamma=0.0, gae_lambda=1.0, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0))
        print(f"training PPO seed {seed}: {steps} steps, {n_envs} environments")
        model.learn(total_timesteps=steps, callback=log)
    venv.close()
    model.save(MODELS / f"ppo_s{seed}.zip")
    write_log(log.rows)
    latest.unlink(missing_ok=True)
    print(f"saved {MODELS / f'ppo_s{seed}.zip'}")


# =============================================================================
# 4. The test: geometry (the twin) vs each PPO seed, from the same saved state.
# =============================================================================
def load_policies():
    from stable_baselines3 import PPO
    out = {}
    for path in sorted(p for p in MODELS.glob("ppo_s*.zip") if not p.stem.endswith("_latest")):
        model = PPO.load(path, device="cpu")
        out[path.stem] = (lambda m: (lambda obs: m.predict(obs, deterministic=True)[0]))(model)
    return out


def scene_problem(body, renderer, scene, dist, show=None):
    az, el = P.scene_direction(scene)
    return Problem(body, renderer, az, el, dist, show)


def test(policies, out_path, scenes=TEST_SCENES):
    body, renderer = P.make_body()
    branches = {"geometry": lambda obs: np.zeros(3, np.float32), **policies}
    rows, t0 = [], time.time()
    for dist in TEST_DISTANCES:
        for sc in scenes:
            p = scene_problem(body, renderer, sc, dist)
            for name, pol in branches.items():
                row = {"branch": name, "scene": sc, "distance_m": dist, "arm": p.side}
                if p.seen is None:
                    row.update(error_deg="", miss_m="", hit=0, corr_deg="", standing="", note="ball not seen")
                else:
                    a = np.asarray(pol(p.obs), float)
                    err, miss = p.run(body, a)
                    row.update(error_deg=round(err, 2), miss_m=round(miss, 3), hit=int(miss < P.BALL_RADIUS),
                               corr_deg=" ".join(f"{math.degrees(MAX_CORR * c):+.1f}" for c in np.clip(a, -1, 1)),
                               standing=int(body.standing), note="")
                rows.append(row)
        print(f"  {dist} m done ({time.time() - t0:.0f} s)", flush=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path}: {len(rows)} rows")
    return rows, list(branches)


def summarise(rows, names):
    print(f"\n{'distance':>8} | " + " | ".join(f"{n:^17}" for n in names))
    print(f"{'m':>8} | " + " | ".join(f"{'mean/max  hits':^17}" for _ in names))
    for dist in TEST_DISTANCES:
        cells = []
        for n in names:
            e = [r for r in rows if r["branch"] == n and r["distance_m"] == dist and r["error_deg"] != ""]
            cells.append((f"{np.mean([r['error_deg'] for r in e]):4.1f}/{max(r['error_deg'] for r in e):4.1f}  "
                          f"{sum(r['hit'] for r in e)}/{len(e)}").center(17) if e else f"{'-':^17}")
        print(f"{dist:8.2f} | " + " | ".join(cells))
    means = {}
    for n in names:
        e = [r["error_deg"] for r in rows if r["branch"] == n and r["error_deg"] != ""]
        means[n] = float(np.mean(e))
    print(f"{'all':>8} | " + " | ".join(f"{means[n]:^17.2f}" for n in names))
    falls = sum(1 for r in rows if r["standing"] == 0)
    print(f"runs where the robot fell: {falls}")
    seeds = [n for n in names if n != "geometry"]
    if not seeds:
        print("\nno trained policies in models/: run `rl.py train --seed 0` first")
        return
    gaps = {n: means["geometry"] - means[n] for n in seeds}
    ok = all(g >= CHECK_MARGIN for g in gaps.values())
    worst = min(gaps, key=gaps.get)
    print(f"\nCHECK {'PASS' if ok else 'FAIL'}: {CHECK_RULE} -- "
          f"smallest gap {gaps[worst]:.2f} deg ({worst}), over {len(seeds)} seed(s)")


# =============================================================================
# 5. Replay and video: the same ball, geometry then PPO.
# =============================================================================
def record_pair(policy, scene, dist):
    body, renderer = P.make_body()
    p = scene_problem(body, renderer, scene, dist)
    out = []
    for name, pol in (("geometry", None), ("PPO", policy)):
        a = np.zeros(3) if pol is None else np.asarray(pol(p.obs), float)
        err, miss = p.run(body, a)
        print(f"{name:8s}: error {err:.2f} deg, miss {miss:.3f} m ({'hit' if miss < P.BALL_RADIUS else 'miss'})")
        out.append((name, list(body.frames), p.side))
    return body, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("train", "test", "video"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--envs", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                    help="parallel simulations; each one keeps a CPU core fully busy")
    ap.add_argument("--resume", action="store_true", help="continue from models/ppo_s<seed>_latest.zip after a crash")
    ap.add_argument("--out", default=str(HERE / "results_rl.csv"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--scene", type=int, default=TEST_SCENES[0])
    ap.add_argument("--distance", type=float, default=1.0)
    ap.add_argument("--video-path", default=str(HERE / "rl_1m.mp4"))
    ap.add_argument("--scenes", type=int, nargs="+", default=None, help="debugging only: other scenes than the test set")
    args = ap.parse_args(argv)
    try:
        import stable_baselines3  # noqa: F401
    except ImportError:
        print("This part needs stable-baselines3: run `uv sync --extra rl` once, then try again.")
        return 1

    if args.mode == "train":
        train(args.seed, args.steps, args.envs, args.resume)
        return 0

    policies = load_policies()
    if args.mode == "video":
        import mediapy
        from soc4180.render import _new_renderer
        name = next(iter(policies))
        body, runs = record_pair(policies[name], args.scene, args.distance)
        r, cam, frames_out = _new_renderer(body.model, 640, 480), mujoco.MjvCamera(), []
        for label, frames, side in runs:
            left = side == "left"
            cam.lookat[:] = [0.45, 0.25 if left else -0.25, 1.05]
            cam.distance, cam.azimuth, cam.elevation = 2.6, (130.0 if left else 230.0), -10.0
            for q in frames[::2]:
                body.data.qpos[:] = q
                body.data.mocap_pos[:] = body.balls
                mujoco.mj_forward(body.model, body.data)
                s, u = P.arm_line(body.model, body.data, side)
                r.update_scene(body.data, camera=cam)
                P.add_line(r.scene, s, s + 2.5 * u, (1, 1, 0, 1) if label == "geometry" else (0, 1, 1, 1))
                frames_out.append(r.render().copy())
        mediapy.write_video(args.video_path, frames_out, fps=15)
        print(f"wrote {args.video_path}: geometry (yellow line), then {name} (cyan line)")
        return 0

    print(f"policies: {', '.join(policies) or 'none'}\nCHECK RULE {CHECK_RULE}\n")
    scenes = tuple(args.scenes) if args.scenes else TEST_SCENES
    if args.scenes:
        print(f"DEBUG: scenes {scenes} instead of the test set; not a test result\n")
    rows, names = test(policies, args.out, scenes)
    summarise(rows, names)
    if not args.no_viewer and policies and not P.soc4180.is_colab():
        name = next(iter(policies))
        body, runs = record_pair(policies[name], args.scene, args.distance)
        print(f"\nreplaying scene {args.scene}, {args.distance} m: geometry, then {name}; close the window to stop")
        for label, frames, side in runs:
            print(f"  {label}")
            P.replay(body, frames, {"arm": side})
    return 0


if __name__ == "__main__":
    sys.exit(main())
