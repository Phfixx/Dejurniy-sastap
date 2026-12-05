"""Look & Point (P11 stretch): does the G1 point AT the ball, or only parallel to it?

    uv run weeks/projects/teams/dejurniy-sastap/project.py --no-viewer        # the sweep, results.csv, table, CHECK
    uv run weeks/projects/teams/dejurniy-sastap/project.py                    # the sweep, then a replay in the viewer
    uv run weeks/projects/teams/dejurniy-sastap/project.py --replay twin --distance 1.0 --scene 0
    uv run weeks/projects/teams/dejurniy-sastap/project.py --video demo.mp4 --distance 1.0   # headless recording

QUESTION. The head camera gives the ball's DIRECTION, not its distance. The arm starts at
the shoulder, about 0.22 m below and beside the camera. If the robot points "where it
looks", the arm's line runs parallel to the camera's ray and passes beside the ball.
Does reading the distance from the ball's size in the picture fix that?

ONE RUN.
    1. look   : the waist turns until the ball is in the middle of the picture
                (week 11's find_ball + P controller, unchanged), 2 s.
    2. see    : from ONE 64 x 64 picture, the ball's direction (centroid -> angles) and
                its width in pixels.
    3. aim    : direction + a distance -> a 3-D point (the camera's pose comes from the
                robot's own joint angles, as in every lab).
    4. point  : arm IK (damped least squares, as soc4180.actions._reach_pose) puts the
                straight arm's line, shoulder -> palm, through that point; the servos
                ramp there in 1.5 s and settle 1 s, in the full physics.
    5. measure: the angle between the arm's line and the true shoulder -> ball line,
                and how far the line passes from the ball's centre (a hit: < 0.15 m,
                the ball's radius).

THE BRANCHES (all start from the SAME saved state after the SAME look and picture):
    yours  : distance from the ball's width in pixels:  d = R / sin(atan(w/2 / f))
    twin   : distance = 50 m ("point where you look"). The ONE change: the distance.
    oracle : the true ball position. Not the twin: the floor left by IK and servos.

The robot never uses the simulator's ball position except in `oracle` and in the
measurement of step 5.

Course code reused: find_ball, the waist P controller and the scene from
weeks/11-pixels-and-language/lab.py; Body from soc4180.agent; place_ball and
angles_of_uv from soc4180.vision; the DLS arm IK idea, PALM and STRAIGHT from
soc4180.actions. Needs `uv sync --extra rl` (soc4180.vision imports torch).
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

import soc4180  # noqa: F401  (sets the GL backend before mujoco loads)
import mujoco

HERE = pathlib.Path(__file__).resolve().parent

# =============================================================================
# 1. The question, the prediction (written 2026-12-05, before the first real run)
#    and the CHECK rule.
# =============================================================================
QUESTION = ("Does the G1's straight arm point AT a ball it found with its head camera, "
            "or only parallel to it, and does the ball's pixel size as a distance fix it?")
PREDICTION = ("Twin: misses by ~0.2 m at every distance (never hits), ~11 deg at 1 m, ~4 deg "
              "at 3 m. Ours: under 3 deg at every distance 0.8-3 m, hits every time.")
CHECK_MAX_DIST = 1.5      # m: the rule covers every distance up to this
CHECK_MARGIN = 3.0        # deg: ours must miss by at least this much less than the twin
CHECK_RULE = (f"PASS if, in every scene and at every distance <= {CHECK_MAX_DIST} m, "
              f"ours misses by at least {CHECK_MARGIN:.0f} deg less than the twin")

# =============================================================================
# 2. Seeing: week 11's find_ball, plus the blob's width.
# =============================================================================
TARGET = "red"            # the ball the robot is told to look at
RESOLUTION = 64           # camera picture, pixels square (week 11)
THRESHOLD = 0.25          # week 11
MIN_PIXELS = 4            # week 11
GAIN = 0.8                # week 11: waist turn per radian of azimuth, per 0.1 s
BALL_RADIUS = 0.15        # m: soc4180.agent.Body's balls
FAR = 50.0                # m: the twin's "distance" (point where you look)


def find_ball(image, rgb):
    """Week 11's colour-distance centroid. Returns (u, v, width_px, n_pixels) or None."""
    pixels = image.astype(float) / 255.0
    distance = np.linalg.norm(pixels - np.asarray(rgb), axis=-1)
    rows, cols = np.nonzero(distance < THRESHOLD)
    if len(rows) < MIN_PIXELS:
        return None
    h, w = distance.shape
    u = (cols.mean() + 0.5) / w * 2 - 1
    v = (rows.mean() + 0.5) / h * 2 - 1
    width = float(cols.max() - cols.min() + 1)          # across: shading darkens the bottom, not the sides
    return u, v, width, len(rows)


def distance_from_width(width_px, res=RESOLUTION):
    """A sphere of radius R at distance d subtends a half-angle asin(R / d). With a 90 deg
    camera the focal length is res / 2 pixels (tan 45 = 1)."""
    half_angle = math.atan((width_px / 2) / (res / 2))
    return BALL_RADIUS / math.sin(half_angle)


# =============================================================================
# 3. The arm: aim the straight arm's line (shoulder -> palm) through a point.
# =============================================================================
STRAIGHT = 1.45                       # soc4180.actions: the G1's elbow is straightest here
PALM = np.array([0.10, 0.0, 0.0])     # soc4180.actions: a palm point in the wrist_yaw_link frame
SHOULDER_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw")


def arm_line(model, data, side):
    """(shoulder point, unit direction shoulder -> palm) in the world."""
    s = data.xpos[model.body(f"{side}_shoulder_pitch_link").id].copy()
    b = model.body(f"{side}_wrist_yaw_link").id
    palm = data.xpos[b] + data.xmat[b].reshape(3, 3) @ PALM
    u = palm - s
    return s, u / np.linalg.norm(u)


def aim_ik(model, qpos, side, point, iterations=300):
    """Shoulder angles that put the straight arm's line through `point`, on a scratch copy.

    Damped least squares on the three shoulder joints (the elbow is held straight): each
    iteration asks the palm to move onto the line from the shoulder to the point, at its
    current distance from the shoulder. Returns ({joint: angle}, residual in degrees)."""
    sc = mujoco.MjData(model)
    sc.qpos[:] = qpos
    names = [f"{side}_{j}_joint" for j in SHOULDER_JOINTS]
    jids = [model.joint(n).id for n in names]
    qa = [int(model.jnt_qposadr[j]) for j in jids]
    va = [int(model.jnt_dofadr[j]) for j in jids]
    lo, hi = model.jnt_range[jids, 0], model.jnt_range[jids, 1]
    sc.qpos[int(model.jnt_qposadr[model.joint(f"{side}_elbow_joint").id])] = STRAIGHT
    b = model.body(f"{side}_wrist_yaw_link").id
    jp = np.zeros((3, model.nv))
    for _ in range(iterations):
        mujoco.mj_kinematics(model, sc)
        mujoco.mj_comPos(model, sc)
        s = sc.xpos[model.body(f"{side}_shoulder_pitch_link").id]
        palm = sc.xpos[b] + sc.xmat[b].reshape(3, 3) @ PALM
        want = np.asarray(point) - s
        goal = s + np.linalg.norm(palm - s) * want / np.linalg.norm(want)
        e = goal - palm
        if np.linalg.norm(e) < 1e-4:
            break
        mujoco.mj_jac(model, sc, jp, None, palm, b)
        J = jp[:, va]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(3), e)
        sc.qpos[qa] = np.clip(sc.qpos[qa] + dq, lo, hi)
    mujoco.mj_kinematics(model, sc)
    s, u = arm_line(model, sc, side)
    want = np.asarray(point) - s
    resid = math.degrees(math.acos(np.clip(u @ want / np.linalg.norm(want), -1, 1)))
    angles = {f"{side}_{j}": float(sc.qpos[a]) for j, a in zip(SHOULDER_JOINTS, qa)}
    angles[f"{side}_elbow"] = STRAIGHT
    return angles, resid


# =============================================================================
# 4. One run: look once, then branch.
# =============================================================================
BRANCHES = ("yours", "twin", "oracle")


def scene_direction(scene):
    """The ball's direction for a scene (seeded): azimuth, elevation from the head camera."""
    rng = np.random.default_rng(1000 + scene)
    az = rng.uniform(0.25, 0.6) * (1 if scene % 2 == 0 else -1)     # even scenes left, odd right
    el = rng.uniform(-0.25, 0.2)
    return float(az), float(el)


def setup(body, scene, distance):
    az, el = scene_direction(scene)
    hidden = {n: (math.pi + 0.3 * k, 0.0, 2.0) for k, n in enumerate(("green", "blue", "yellow"))}
    body.reset({TARGET: (az, el, distance), **hidden})


def look(body, renderer, show=None):
    """Week 11's look: turn the waist until the ball is centred. Returns the last sighting or None."""
    from soc4180.vision import CAMERA, COLOURS

    rgb = np.asarray(COLOURS[TARGET])
    w = body.act("waist_yaw")
    lo, hi = body.model.actuator_ctrlrange[w]

    def picture():
        renderer.update_scene(body.data, camera=CAMERA)
        return renderer.render()

    for _ in range(20):
        seen = find_ball(picture(), rgb)
        if seen is None:
            return None
        body.data.ctrl[w] = float(np.clip(body.data.ctrl[w] + GAIN * math.atan(-seen[0]), lo, hi))
        for _ in range(5):
            body.step(0.02)
            if show:
                show()
    mujoco.mj_forward(body.model, body.data)
    return find_ball(picture(), rgb)


def estimate(body, seen, branch):
    """The 3-D point the robot will point at, from the camera's sighting (or the truth for oracle)."""
    from soc4180.vision import CAMERA, angles_of_uv

    m, d = body.model, body.data
    if branch == "oracle":
        return body.balls[0].copy(), float("nan")
    u, v, width, _ = seen
    dist = distance_from_width(width) if branch == "yours" else FAR
    az, el = angles_of_uv(np.array([u, v]))
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
    pos, R = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
    ray = np.array([-math.cos(el) * math.sin(az), math.sin(el), -math.cos(el) * math.cos(az)])  # camera frame
    return pos + R @ (dist * ray), dist


def point(body, side, target, show=None):
    angles, resid = aim_ik(body.model, body.data.qpos.copy(), side, target)
    body.ramp(angles, seconds=1.5)                    # ramp, then hold 0.5 s
    for _ in range(50):                               # settle 1 s more
        body.step(0.02)
        if show:
            show()
    return resid


def measure(body, side):
    m, d = body.model, body.data
    mujoco.mj_forward(m, d)
    s, u = arm_line(m, d, side)
    to_ball = body.balls[0] - s
    err = math.degrees(math.acos(np.clip(u @ to_ball / np.linalg.norm(to_ball), -1, 1)))
    along = float(u @ to_ball)
    miss = float(np.linalg.norm(to_ball - along * u)) if along > 0 else float("inf")
    return err, miss


def save_state(body):
    d = body.data
    return d.time, d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.ctrl.copy()


def load_state(body, st):
    d = body.data
    d.time, d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = st[0], st[1], st[2], st[3], st[4]
    d.qacc_warmstart[:] = 0
    mujoco.mj_forward(body.model, d)
    body.frames = []


def run_scene(body, renderer, scene, distance, branches=BRANCHES, show=None):
    """One look, then each branch from the same state. Returns a list of rows."""
    from soc4180.vision import CAMERA

    setup(body, scene, distance)
    seen = look(body, renderer, show)
    look_frames = list(body.frames)                     # kept so a replay shows the look too
    m, d = body.model, body.data
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
    true_dist = float(np.linalg.norm(body.balls[0] - d.cam_xpos[cid]))
    waist = float(d.qpos[body.act_q[body.act("waist_yaw")]])
    side = "left" if waist >= 0 else "right"            # the ball is on the side the waist turned to
    base = save_state(body)
    rows = []
    for br in branches:
        load_state(body, base)
        body.frames = list(look_frames)
        row = {"branch": br, "scene": scene, "distance_m": distance, "arm": side,
               "true_dist_m": round(true_dist, 3), "waist_deg": round(math.degrees(waist), 1)}
        if seen is None and br != "oracle":
            row.update(est_dist_m="", dist_err_pct="", width_px="", ik_resid_deg="", error_deg="",
                       miss_m="", hit=0, standing=int(body.standing), note="ball not seen")
            rows.append(row)
            continue
        target, est = estimate(body, seen, br)
        resid = point(body, side, target, show)
        err, miss = measure(body, side)
        row.update(est_dist_m=("" if math.isnan(est) else round(est, 3)),
                   dist_err_pct=("" if br != "yours" else round(100 * (est - true_dist) / true_dist, 1)),
                   width_px=("" if seen is None else seen[2]), ik_resid_deg=round(resid, 2),
                   error_deg=round(err, 2), miss_m=round(miss, 3), hit=int(miss < BALL_RADIUS),
                   standing=int(body.standing), note="")
        rows.append(row)
    return rows


# =============================================================================
# 5. The method: sweep, results.csv, table, CHECK. Then a replay.
# =============================================================================
def table(rows, distances):
    print(f"\n{'distance':>8} | " + " | ".join(f"{b:^24}" for b in BRANCHES))
    print(f"{'m':>8} | " + " | ".join(f"{'err mean/max deg  hits':^24}" for _ in BRANCHES))
    for dist in distances:
        cells = []
        for b in BRANCHES:
            rs = [r for r in rows if r["branch"] == b and r["distance_m"] == dist and r["error_deg"] != ""]
            if not rs:
                cells.append(f"{'-':^24}")
                continue
            e = [r["error_deg"] for r in rs]
            cells.append(f"{np.mean(e):6.1f} /{max(e):5.1f}    {sum(r['hit'] for r in rs)}/{len(rs)}".center(24))
        print(f"{dist:8.2f} | " + " | ".join(cells))


def check(rows):
    ok, worst = True, None
    for r in rows:
        if r["branch"] != "yours" or r["distance_m"] > CHECK_MAX_DIST:
            continue
        t = next(x for x in rows if x["branch"] == "twin" and x["scene"] == r["scene"]
                 and x["distance_m"] == r["distance_m"])
        if r["error_deg"] == "" or t["error_deg"] == "":
            return False, "a ball was not seen"
        gap = t["error_deg"] - r["error_deg"]
        if worst is None or gap < worst[0]:
            worst = (gap, r["scene"], r["distance_m"])
        ok &= gap >= CHECK_MARGIN
    return ok, f"smallest gap {worst[0]:.1f} deg (scene {worst[1]}, {worst[2]} m)"


def make_body():
    from soc4180.agent import Body
    from soc4180.render import _new_renderer
    body = Body()
    return body, _new_renderer(body.model, RESOLUTION, RESOLUTION)


def add_line(scn, a, b, rgba):
    """Draw a line segment in a scene (the arm's line, extended), for the replay and the video."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, 3.0, np.asarray(a, float), np.asarray(b, float))
    scn.ngeom += 1


def record(body, renderer, scene, distance, branch):
    """Run one branch and keep its frames (qpos) for the replay."""
    rows = run_scene(body, renderer, scene, distance, branches=(branch,))
    return rows[0], list(body.frames)


def replay(body, frames, row):
    m, d = body.model, body.data
    side = row["arm"]
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    with soc4180.launch_viewer(m, d, passive=True) as viewer:
        while viewer.is_running() and time.time() < deadline:
            for q in frames:
                if not viewer.is_running() or time.time() > deadline:
                    break
                d.qpos[:] = q
                d.mocap_pos[:] = body.balls
                mujoco.mj_forward(m, d)
                s, u = arm_line(m, d, side)
                viewer.user_scn.ngeom = 0
                add_line(viewer.user_scn, s, s + 4.0 * u, (1, 1, 0, 1))
                viewer.sync()
                time.sleep(17 * m.opt.timestep)
            time.sleep(1.0)


def video(body, frames, row, path):
    import mediapy
    from soc4180.render import _new_renderer
    m, d = body.model, body.data
    r = _new_renderer(m, 640, 480)
    cam = mujoco.MjvCamera()                          # from the side of the pointing arm
    left = row["arm"] == "left"
    cam.lookat[:] = [0.45, 0.25 if left else -0.25, 1.05]
    cam.distance, cam.azimuth, cam.elevation = 2.6, (130.0 if left else 230.0), -10.0
    out = []
    for q in frames[::2]:
        d.qpos[:] = q
        d.mocap_pos[:] = body.balls
        mujoco.mj_forward(m, d)
        s, u = arm_line(m, d, row["arm"])
        r.update_scene(d, camera=cam)
        add_line(r.scene, s, s + 2.5 * u, (1, 1, 0, 1))
        out.append(r.render().copy())
    mediapy.write_video(path, out, fps=int(round(1 / (34 * m.opt.timestep))))
    print(f"wrote {path} ({len(out)} frames)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--distances", type=float, nargs="+", default=[0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--replay", choices=BRANCHES, default=None, help="only replay one run (no sweep)")
    ap.add_argument("--video", default=None, help="only record one run to this .mp4 (no sweep, no viewer)")
    ap.add_argument("--distance", type=float, default=1.0, help="the replayed/recorded run's distance")
    ap.add_argument("--scene", type=int, default=0, help="the replayed/recorded run's scene")
    args = ap.parse_args(argv)
    try:
        body, renderer = make_body()
    except ImportError:
        print("This project needs torch: run `uv sync --extra rl` once, then try again.")
        return 1

    if args.video:
        for br in (args.replay,) if args.replay else ("twin", "yours"):
            row, frames = record(body, renderer, args.scene, args.distance, br)
            print(f"{br}: error {row['error_deg']} deg, miss {row['miss_m']} m")
            video(body, frames, row, args.video.replace(".mp4", f"_{br}.mp4"))
        return 0
    if args.replay:
        row, frames = record(body, renderer, args.scene, args.distance, args.replay)
        print(f"{args.replay}: scene {args.scene}, {args.distance} m: error {row['error_deg']} deg, "
              f"miss {row['miss_m']} m ({'hit' if row['hit'] else 'miss'})")
        replay(body, frames, row)
        return 0

    print(f"QUESTION   {QUESTION}\nPREDICTION {PREDICTION}\nCHECK RULE {CHECK_RULE}\n")
    rows, t0 = [], time.time()
    for dist in args.distances:
        for sc in args.scenes:
            rows += run_scene(body, renderer, sc, dist)
        print(f"  {dist} m done ({time.time() - t0:.0f} s)", flush=True)
    fields = list(rows[0].keys())
    with open(args.out, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
        csv.writer(f).writerows([[r[k] for k in fields] for r in rows])
    print(f"wrote {args.out}: {len(rows)} rows, {len(args.scenes)} scenes per cell, {time.time() - t0:.0f} s")
    falls = sum(1 for r in rows if not r["standing"])
    print(f"runs where the robot fell: {falls}")
    table(rows, args.distances)
    yours = [r for r in rows if r["branch"] == "yours" and r["dist_err_pct"] != ""]
    if yours:
        print(f"\ndistance from the ball's width: error {min(r['dist_err_pct'] for r in yours):+.0f} % .. "
              f"{max(r['dist_err_pct'] for r in yours):+.0f} %")
    ok, why = check(rows)
    print(f"\nCHECK {'PASS' if ok else 'FAIL'}: {CHECK_RULE} -- {why}")

    if not args.no_viewer and not soc4180.is_colab():
        row, frames = record(body, renderer, args.scene, args.distance, "yours")
        print("\nreplaying 'yours' (the yellow line is the arm, extended); close the window to stop")
        replay(body, frames, row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
