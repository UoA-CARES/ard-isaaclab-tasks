#!/usr/bin/env python3
"""Thumb-tip placement test in Isaac Lab: every trial of the plan on the simulated MASA hand.

    python scripts/thumb_precision/thumb_core.py             # once: the plan (IK)
    python scripts/thumb_precision/run_sim.py --headless     # -> outputs/thumb_precision/sim_<time>.json (+ .npz)
    python scripts/thumb_precision/run_sim.py --headless --video     # the same, plus sim_<time>.mp4

Without --headless a window opens, and after the measurement the hands hold their poses until it is closed.
--video films the first trial of each target with a camera in its env, from the little-finger side, and puts
the close-ups side by side, 30 frames per second of sim time. Each one shows the thumb tip to aim point distance.

One env per trial, all at once. Each env starts at the open hand (all joints 0) and gets the command stream the
real hand gets in run_real.py: a straight line in joint space to the trial's pose at --speed (the joint that
moves furthest sets the time, every joint arrives together), with a stop at the plan's pre-pose (a wait
before the final approach), then the pose is held. --settle s after the
arrival, the measured joints are averaged over --measure s. Forward kinematics on those joints gives the
thumb tip and the aim point (thumb_core.py); the PhysX link poses give them too, as a check.

The hand is the training tasks' (HAND_V2_LEFT_CONFIG: PD drives with stiffness 1.0 and damping 0.1, gravity,
self-collision, the 20 deg tilt), with the real hand's joint limits from the robot config, and the contact
offset and default friction of Isaac-ARD-Repose-Cube-Masa-Direct-v0. No randomization.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import sysconfig
import time
import traceback

# --video: Isaac Sim's cameras (OmniGraph) are built for numpy 1.x and fail on the numpy 2.4.6 in env_isaaclab
# ("Unable to write from unknown dtype"). So this run loads the numpy 1.26 that Isaac Sim ships, before anything else.
if "--video" in sys.argv:
    parts = ("isaacsim", "kit", "data", "Kit", "Isaac-Sim", "*", "exts", "*", "omni.kit.pip_archive-*", "pip_prebundle")
    bundle = glob.glob(os.path.join(sysconfig.get_paths()["purelib"], *parts))
    if bundle:
        sys.path.insert(0, bundle[0])
        import numpy  # noqa: F401
        sys.path.pop(0)

from isaaclab.app import AppLauncher  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thumb_core as core  # noqa: E402  (plain numpy: fine before the app starts)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--plan", default=core.PLAN_PATH)
parser.add_argument("--speed", type=float, default=30.0, help="deg/s of the joint that moves furthest")
parser.add_argument("--settle", type=float, default=2.0, help="s from the arrival to the measurement")
parser.add_argument("--measure", type=float, default=0.5, help="s over which the joints are averaged")
parser.add_argument("--dt", type=float, default=1 / 120, help="physics step (s), as the direct task")
parser.add_argument("--out", default=None, help="result file (default: outputs/thumb_precision/sim_<time>.json)")
parser.add_argument("--video", action="store_true", help="also film each target's first trial (<result>.mp4)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.enable_cameras or args.video  # a headless run renders only with the cameras on
# before the app starts (Kit replaces sys.exit): the plan, and that it fits the robot config
hand = core.Hand()
plan = core.load_plan(args.plan)
if plan["meta"]["joint_names"] != hand.joints:
    sys.exit("The plan was made for other joints than the robot config has now: make the plan again.")
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402

from ard_tasks.tasks.direct.masa_hand.hand_v2_left_config import HAND_V2_LEFT_CONFIG  # noqa: E402

CONTACT_OFFSET_M = 0.002  # robot_contact_offset of the direct task (the USD sets none)
# --video
TILE = (384, 288)  # size of each close-up (px)
HEADER = 32  # height of the text line above the close-ups (px)
VIEW_M = (0.0, 0.12, -0.04)  # camera position from the aim point (palm frame, m): little-finger side, out from the palm
FPS = 30  # frames per second of sim time
WARMUP = 20  # renders after the cameras are aimed, before the first frame
PHASES = ("moving", "settling", "measuring", "done")  # before the arrival, the measurement start, its end, after


@configclass
class SceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    robot: ArticulationCfg = HAND_V2_LEFT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class VideoSceneCfg(SceneCfg):
    light = AssetBaseCfg(  # the same light, with a dark background so the white hand stands out
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, visible_in_primary_ray=False)
    )
    camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera", data_types=["rgb"], width=TILE[0], height=TILE[1],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 0.35)),  # 0.35 m: not the next env
    )  # fmt: skip


class Video:
    """--video: each target's first trial filmed by the camera in its env, the close-ups side by side in one mp4."""

    def __init__(self, sim, scene, robot, palm, trials, targets, phases, out):
        import imageio.v2 as imageio
        from PIL import ImageFont

        first = {}
        for k, trial in enumerate(trials):
            first.setdefault(trial["target"], k)
        self.envs = [first[i] for i in sorted(first)]  # in plan order
        self.names = [targets[trials[k]["target"]]["name"] for k in self.envs]
        # each camera looks at its trial's aim point in the goal pose (palm frame, m)
        goals = [core.tip_and_aim(hand, np.array(targets[t["target"]]["q"]), targets[t["target"]])[1] for t in trials]
        self.goals = torch.tensor(np.array(goals), device=robot.device, dtype=torch.float32)
        self.sim, self.camera, self.robot, self.palm = sim, scene["camera"], robot, palm
        self.path, self.aimed = os.path.splitext(out)[0] + ".mp4", False
        self.times = torch.stack(phases, dim=1).cpu().numpy()  # arrival, measurement start and end (s), per env
        self.every = max(1, round(1 / (FPS * sim.get_physics_dt())))  # physics steps per frame
        self.cols = min(5, len(self.envs))
        self.rows = -(-len(self.envs) // self.cols)
        self.font = ImageFont.load_default(size=15)
        self.writer = imageio.get_writer(self.path, fps=FPS, quality=8)

    def aim(self):
        """Point the cameras. Done at the first frame, once physics has stepped, so the link poses are current."""
        data = self.robot.data
        pos, rot = data.body_pos_w[:, self.palm], matrix_from_quat(data.body_quat_w[:, self.palm])
        look = pos + (rot @ self.goals[..., None])[..., 0]
        # Isaac Lab's TiledCamera (unlike Camera) writes new poses to Fabric only, which the renderer does not read
        self.camera._view._sync_usd_on_fabric_write = True
        self.camera.set_world_poses_from_view(look + rot @ torch.tensor(VIEW_M, device=look.device), look)
        for _ in range(WARMUP):
            self.sim.render()
        self.aimed = True

    def add(self, t, dist):
        """One frame at sim time t (s). dist: thumb tip to aim point of every env (m)."""
        from PIL import Image, ImageDraw

        if not self.aimed:
            self.aim()
        self.sim.render()
        (w, h), rgb = TILE, self.camera.data.output["rgb"][self.envs].cpu().numpy()
        canvas = np.full((HEADER + self.rows * h, self.cols * w, 3), 30, dtype=np.uint8)
        for i, tile in enumerate(rgb):
            r, c = divmod(i, self.cols)
            canvas[HEADER + r * h : HEADER + (r + 1) * h, c * w : (c + 1) * w] = tile
        image = Image.fromarray(canvas)
        draw = ImageDraw.Draw(image)
        header = f"t = {t:.2f} s    each close-up: target, thumb tip to aim point, phase"
        draw.text((8, 8), header, fill="white", font=self.font)
        for i, k in enumerate(self.envs):
            phase = PHASES[np.searchsorted(self.times[k], t, side="right")]
            r, c = divmod(i, self.cols)
            xy, text = (c * w + 8, HEADER + r * h + 6), f"{self.names[i]}\n{dist[k] * 1e3:.1f} mm, {phase}"
            x0, y0, x1, y1 = draw.multiline_textbbox(xy, text, font=self.font)
            draw.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(30, 30, 30))
            draw.multiline_text(xy, text, fill="white", font=self.font)
        self.writer.append_data(np.asarray(image))

    def close(self):
        self.writer.close()


def main():
    meta, targets, trials = plan["meta"], plan["targets"], plan["trials"]
    n = len(trials)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = args.out or os.path.join(core.OUT_DIR, f"sim_{stamp}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=args.dt,
            device=args.device,
            physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        )
    )
    sim.set_camera_view((-0.6, -0.7, 0.44), (0.0, 0.1, -0.01))
    scene = InteractiveScene((VideoSceneCfg if args.video else SceneCfg)(num_envs=n, env_spacing=0.5))
    sim.reset()
    robot = scene["robot"]
    device = robot.device

    # plan order <-> PhysX order (PhysX lists joints level by level, not in the robot config's order)
    to_sim = [robot.joint_names.index(name) for name in meta["joint_names"]]
    limits = robot.root_physx_view.get_dof_limits().to(device)
    limits[:, to_sim, 0] = torch.tensor(meta["lower"], device=device, dtype=limits.dtype)
    limits[:, to_sim, 1] = torch.tensor(meta["upper"], device=device, dtype=limits.dtype)
    robot.write_joint_position_limit_to_sim(limits)
    offsets = robot.root_physx_view.get_contact_offsets().clone()
    offsets[:] = CONTACT_OFFSET_M
    robot.root_physx_view.set_contact_offsets(offsets, torch.arange(n, device="cpu"))

    def sim_order(q_plan):
        q = torch.zeros((n, robot.num_joints), device=device)
        q[:, to_sim] = q_plan
        return q

    home = torch.tensor([meta["home"]] * n, device=device)
    goal = torch.tensor([targets[t["target"]]["q"] for t in trials], device=device)
    paths = [core.trial_path(plan, targets[t["target"]]) for t in trials]  # the poses each env moves through
    times = [core.path_times(points, np.deg2rad(args.speed), wait) for points, wait in paths]
    arrive = torch.tensor([tm[-1][1] for tm in times], device=device)  # s, per env
    start, stop = arrive + args.settle, arrive + args.settle + args.measure

    root = robot.data.default_root_state.clone()
    root[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(root[:, 7:])
    robot.write_joint_state_to_sim(sim_order(home), torch.zeros((n, robot.num_joints), device=device))
    robot.set_joint_position_target(sim_order(home))
    scene.reset()

    # the thumb tip and each env's aim point, fixed to their links (link frame, m)
    palm, thumb = robot.body_names.index(meta["base_link"]), robot.body_names.index(meta["thumb_tip"]["link"])
    key_body = torch.tensor([robot.body_names.index(targets[t["target"]]["link"]) for t in trials], device=device)
    thumb_xyz = torch.tensor(meta["thumb_tip"]["xyz"], device=device)
    aims = [np.add(g["xyz"], g["standoff_m"] * np.array(g["normal"])) for g in (targets[t["target"]] for t in trials)]
    aim_xyz = torch.tensor(np.array(aims), device=device, dtype=torch.float32)
    envs = torch.arange(n, device=device)
    video = Video(sim, scene, robot, palm, trials, targets, (arrive, start, stop), out) if args.video else None

    def physx_points():
        """Thumb tip and aim point in the palm frame, from the PhysX link poses."""
        pos, rot = robot.data.body_pos_w, matrix_from_quat(robot.data.body_quat_w)
        tip = pos[:, thumb] + rot[:, thumb] @ thumb_xyz
        aim = pos[envs, key_body] + (rot[envs, key_body] @ aim_xyz[..., None])[..., 0]
        to_palm = lambda p: (rot[:, palm].transpose(1, 2) @ (p - pos[:, palm])[..., None])[..., 0]  # noqa: E731
        return to_palm(tip), to_palm(aim)

    print(f"[INFO] {n} trials in parallel, {float(stop.max()):.1f} s of sim time")
    dt, t, log = sim.get_physics_dt(), 0.0, {"t": [], "q_cmd": [], "q_meas": []}
    sums = {k: torch.zeros(s, device=device) for k, s in (("q", goal.shape), ("q2", goal.shape), ("tip", (n, 3)),
                                                          ("aim", (n, 3)), ("count", (n, 1)))}  # fmt: skip
    wall = time.time()
    while t <= float(stop.max()) + dt and simulation_app.is_running():
        q_cmd = [core.path_command(points, tm, t) for (points, _), tm in zip(paths, times)]
        q_cmd = torch.tensor(np.array(q_cmd), device=device, dtype=torch.float32)
        robot.set_joint_position_target(sim_order(q_cmd))
        scene.write_data_to_sim()
        sim.step(render=video is None)  # --video renders only its frames (below)
        t += dt
        scene.update(dt)
        q_meas = robot.data.joint_pos[:, to_sim]
        log["t"].append(t)
        log["q_cmd"].append(q_cmd.cpu().numpy())
        log["q_meas"].append(q_meas.cpu().numpy())
        window = ((t >= start) & (t < stop)).float()[:, None]
        if window.any():
            tip, aim = physx_points()
            for key, value in (("q", q_meas), ("q2", q_meas**2), ("tip", tip), ("aim", aim), ("count", 1.0)):
                sums[key] += window * value
        if video is not None and len(log["t"]) % video.every == 0:
            tip, aim = physx_points()
            video.add(t, (tip - aim).norm(dim=1).cpu().numpy())
    print(f"[INFO] simulated in {time.time() - wall:.1f} s")
    count = sums["count"].clamp(min=1.0)
    q_mean = (sums["q"] / count).cpu().numpy()
    q_std = (sums["q2"] / count - (sums["q"] / count) ** 2).clamp(min=0.0).sqrt().cpu().numpy()
    tip_px, aim_px = (sums["tip"] / count).cpu().numpy(), (sums["aim"] / count).cpu().numpy()

    out_trials, fk_gap = [], 0.0
    for k, trial in enumerate(trials):
        tip_fk, aim_fk = core.tip_and_aim(hand, q_mean[k], targets[trial["target"]])
        fk_gap = max(fk_gap, np.linalg.norm(tip_fk - tip_px[k]), np.linalg.norm(aim_fk - aim_px[k]))
        out_trials.append({
            **trial, "q_cmd": targets[trial["target"]]["q"], "q_meas": q_mean[k].tolist(), "q_std": q_std[k].tolist(),
            "samples": int(sums["count"][k].item()), "physx_tip": tip_px[k].tolist(), "physx_aim": aim_px[k].tolist(),
        })  # fmt: skip
    print(f"[CHECK] forward kinematics vs PhysX link poses: largest difference {fk_gap * 1e3:.3f} mm")

    actuator = HAND_V2_LEFT_CONFIG.actuators["fingers"]
    result = {
        "meta": {
            "source": "sim", "created": stamp, "plan": os.path.abspath(args.plan), "plan_created": meta["created"],
            "speed_deg_s": args.speed, "settle_s": args.settle, "measure_s": args.measure, "physics_dt": dt,
            "stiffness": actuator.stiffness, "damping": actuator.damping, "effort_limit": actuator.effort_limit_sim,
            "contact_offset_m": CONTACT_OFFSET_M, "fk_vs_physx_max_m": float(fk_gap),
        },
        "joint_names": meta["joint_names"],
        "trials": out_trials,
    }  # fmt: skip
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    series = os.path.splitext(out)[0] + ".npz"  # time series: t (S,), q_cmd and q_meas (S, trials, joints), rad
    np.savez_compressed(series, **{k: np.asarray(v, dtype=np.float32) for k, v in log.items()})
    core.print_summary(hand, plan, result)
    print(f"\nSaved {out}\n  and {series}")
    if video is not None:
        video.close()
        print(f"  and {video.path}")

    while simulation_app.is_running() and not args.headless:  # with a window: hold the poses until it is closed
        robot.set_joint_position_target(sim_order(goal))
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    # simulation_app.close() hangs in Isaac Sim's own shutdown (shutdown_and_release_framework; play.py has a
    # watchdog for the same hang). Everything is saved by now, so end the process directly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
