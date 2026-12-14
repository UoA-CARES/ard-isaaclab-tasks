#!/usr/bin/env python3
"""The follow test of follow_test.py, on the sim hand: how late is the sim joint behind its target?

The real hand waits ~80-100 ms and then follows the target closely (follow_test 2026-12-14_17-51-51: onset ~ lag).
The sim joint drive is a spring (stiffness) and a damper (damping): it starts at once but follows a moving target
damping / stiffness seconds behind (0.1 / 1.0 = 100 ms at the nominal gains). This test measures that, with the
same targets and the same analysis as the real test, so the two can be compared, and picks the sim settings:
  damping   the joint drives' damping (stiffness stays as the robot config, 1.0)
  delay     the env's dead time (cfg.action_delay_steps), physics steps of 1/60 s

The targets go through the env's own chain (_apply_action: the 100 deg/s walk, the 300 deg/s motor guard, the
delay buffer) with no policy filter (act_moving_average 1.0), one target per physics step (60 Hz, as the real
test). The cube is moved away; the gain and joint-limit randomization are off. Times: a target sent at step i
is t_send = i / 60 s, the joints after that physics step are at (i + 1) / 60 s.

    python scripts/sim_stream/sim_follow_test.py --headless
    python scripts/sim_stream/sim_follow_test.py --headless --configs 0.1:0 0.02:4 --joints index_pip --no-all

Output: outputs/sim_stream/sim_follow_<time>/results.csv (one row per config, joint and block), printed tables.
"""

import argparse
import os
import sys
import time

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import follow_test as ft  # noqa: E402  (the targets and the analysis, no ROS)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--configs", nargs="+", default=["0.1:0", "0.05:0", "0.02:0", "0.01:0", "0.02:4"],
                    help="damping:delay_steps pairs (default: the nominal 0.1 and lower damping, no delay; 0.02 with 4)")
parser.add_argument("--joints", nargs="*", default=ft.DEFAULT_JOINTS, help="joints tested one at a time")
parser.add_argument("--no-all", action="store_true", help="leave out the all_fingers test")
parser.add_argument("--speeds", type=float, nargs="+", default=[30, 60, 120, 240, 360], help="deg/s")
parser.add_argument("--cycles", type=int, default=3)
parser.add_argument("--steps", type=int, default=2)
parser.add_argument("--amp", type=float, default=40.0)
parser.add_argument("--margin", type=float, default=3.0)
parser.add_argument("--palm-max", type=float, default=31.0)
parser.add_argument("--task", default="Isaac-ARD-Repose-Cube-Masa-OpenAI-FF-Direct-v0")
parser.add_argument("--agent", default="rl_games_cfg_entry_point")
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
CONFIGS = [(float(c.split(":")[0]), int(c.split(":")[1])) for c in args.configs]
OUT = os.path.abspath(args.out) if args.out else os.path.join(
    REPO, "outputs", "sim_stream", time.strftime("sim_follow_%Y-%m-%d_%H-%M-%S"))
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import ard_tasks.tasks  # noqa: E402, F401
from isaaclab.utils.buffers import DelayBuffer  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

EXIT = {"code": 1}


@hydra_task_config(args.task, args.agent)
def main(env_cfg, agent_cfg: dict):
    EXIT["code"] = run(env_cfg)


def run(env_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.act_moving_average = 1.0  # the targets go to the walk as they are (the real test has no policy filter)
    env_cfg.events.robot_joint_stiffness_and_damping = None
    env_cfg.events.robot_joint_pos_limits = None
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    env.reset()
    hand, dt, dev = uenv.hand, uenv.physics_dt, uenv.device
    rate = 1.0 / dt
    act = uenv.actuated_dof_indices
    sim_names = [hand.joint_names[i] for i in act]
    real_hand = ft.core.Hand()
    to_sim = [real_hand.joints.index(n) for n in sim_names]  # sim actuated order -> columns of the real order
    lower, upper = uenv.hand_dof_lower_limits[0, act], uenv.hand_dof_upper_limits[0, act]
    stiff = hand.data.joint_stiffness[0, act].cpu().numpy()
    print(f"[sim_follow] physics dt {dt:.4f} s, stiffness {np.unique(stiff.round(3))}, "
          f"walk {uenv.cfg.joint_target_slew_deg_s} deg/s, motor cap {uenv.cfg.motor_max_velocity_deg_s} deg/s")
    # the cube far away (it falls to the ground plane); the env is never stepped, so it does not reset
    pose = uenv.object.data.default_root_state[:, :7].clone()
    pose[:, :3] = uenv.scene.env_origins + torch.tensor([1.0, 0.0, 0.0], device=dev)
    uenv.object.write_root_pose_to_sim(pose)
    pargs = argparse.Namespace(rate=rate, margin=args.margin, palm_max=args.palm_max, amp=args.amp,
                               speeds=args.speeds, cycles=args.cycles, steps=args.steps,
                               joints=args.joints, no_all=args.no_all)
    os.makedirs(OUT, exist_ok=True)
    all_rows = []
    for damping, delay in CONFIGS:
        cname = f"d{damping:g}_delay{delay}"
        hand.write_joint_damping_to_sim(torch.full((1, len(act)), damping, device=dev), joint_ids=act)
        uenv.cfg.action_delay_steps = (delay, delay)
        uenv.target_delay = DelayBuffer(delay, 1, dev) if delay > 0 else None
        print(f"\n[sim_follow] {cname}: damping {damping}, dead time {delay} steps ({delay * dt * 1e3:.0f} ms)")
        for name, active in ft.tests_of(pargs):
            rows, blocks, lo, hi, amp = ft.make_profile(real_hand, active, pargs)
            rows = np.vstack([rows, np.repeat(rows[-1:], int(round(ft.TAIL_S * rate)), axis=0)])
            q0 = torch.tensor(rows[0][to_sim], dtype=torch.float, device=dev)
            # start: the joints at the first target, at rest, every target buffer on it
            full = hand.data.default_joint_pos.clone()
            full[0, act] = q0
            hand.write_joint_state_to_sim(full, torch.zeros_like(full))
            for buf in (uenv.prev_targets, uenv.cur_targets, uenv.hand_dof_targets):
                buf[0, act] = q0
            if uenv.target_delay is not None:
                uenv._draw_target_delay(None)
            real_q = []
            for q in rows:
                tgt = torch.tensor(q[to_sim], dtype=torch.float, device=dev)
                uenv.actions = (2.0 * (tgt - lower) / (upper - lower) - 1.0).unsqueeze(0)  # unscale: scale() gives tgt
                uenv._apply_action()
                uenv.scene.write_data_to_sim()
                uenv.sim.step(render=False)
                uenv.scene.update(dt=dt)
                qs = hand.data.joint_pos[0, act].cpu().numpy()
                r = np.zeros(len(real_hand.joints))
                r[to_sim] = qs
                real_q.append(r)
            n = len(rows)
            meta = {"test": name, "active": active, "joints": real_hand.joints, "blocks": blocks, "rate": rate,
                    "lo": lo.tolist(), "hi": hi.tolist(), "amp": amp, "damping": damping, "delay_steps": delay,
                    "stiffness": float(np.median(stiff)), "sim": True}
            d = {"meta": json.dumps(meta), "t_send": np.arange(n) * dt, "target": rows,
                 "real_t": (np.arange(n) + 1) * dt, "real_q": np.array(real_q)}
            np.savez_compressed(os.path.join(OUT, f"{cname}_{name}.npz"), **d)
            res = ft.analyse({k: np.asarray(v) for k, v in d.items()})
            for r in res:
                r["config"] = cname
            ft.print_rows(res)
            all_rows += res
    cols = ["config"] + [c for c in ft.COLS if not any(c.startswith(st + "_") for st in ft.STAGES) and c != "motor"]
    with open(os.path.join(OUT, "results.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in all_rows:
            f.write(",".join(ft.fmt(r.get(c, "")) for c in cols) + "\n")
    print(f"\n[sim_follow] saved {OUT}")
    return 0


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(EXIT["code"])  # simulation_app.close() hangs in this Isaac Sim
