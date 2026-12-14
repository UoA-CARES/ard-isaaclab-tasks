#!/usr/bin/env python3
"""Sim-to-real fingertip test of the speed-cap policies: which cap makes the real hand follow the sim best?

For each policy (one per motor speed cap), the sim plays the policy and the real hand copies the sim hand's
joints, as in stream_play.py. Each trial starts from a sim reset and ends at the first goal reached, or when the
sim ends the attempt (8 s without a goal, or the cube falls). After every trial you accept it or do it again.

    conda activate env_isaaclab
    python scripts/sim_stream/speed_l2.py --headless --send                  # all 8 policies, 10 trials each
    python scripts/sim_stream/speed_l2.py --headless --send --caps v160 v200 # only these
    python scripts/sim_stream/speed_l2.py --headless --send --out <folder>   # continue a session that stopped

Prompts (answer y or n):
  - before the first trial of each policy, and before a trial is done again: zero the hand? With y the script
    waits until you have zeroed it (for example "Zero all" in the hand's GUI), then checks the hand again.
  - after each trial: accept it (y), or do it again (n). The trial is played again with the same seed: the same
    start pose and goal (the motion then differs a little: the sim's physics is not exactly repeatable).

Recorded, every 1/60 s (one row per target sent to the hand), in <out>/<policy>_trialNN.npz:
  t_send       when the target was sent (s, this PC's clock, from the start of the session)
  sim_q        the sim's joints of that physics step (rad); sim_step its number in the trial (NaN/-1 for moves)
  target       what was sent: sim_q, capped per step and clipped to the real joint limits
  real_q       the newest real joints at t_send (rad); real_t when they arrived (same clock as t_send);
               real_stamp their ROS header time (the hand computer's clock)
  tips_sim, tips_real  the 5 fingertips (thumb, index, middle, ring, little), (n, 5, 3) in metres, in the sim's
               frame (hand_root): forward kinematics of sim_q and real_q with the same hand model (the stack's
               URDF and its <finger>_tip points)
  l2           |tips_sim - tips_real| per row and fingertip (m)
The L2 result uses the rows that stream the policy (kind 0) with a real measurement at most REAL_MAX_AGE_S old.

The result (summary.json, summary.csv, printed at the end): per policy the mean L2 of each fingertip over all
accepted trials, and their mean. The policy with the smallest mean is the selected speed cap.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import sysconfig

ROS_NETWORKS = {
    # the robot computer's network: the values of the `jazzy` shell function in ~/.bashrc
    "robot": {"ROS_DISCOVERY_SERVER": "172.24.192.43:11811", "ROS_SUPER_CLIENT": "TRUE", "ROS_DOMAIN_ID": "42"},
    # tests: own domain, this computer only, no discovery server
    "test": {"ROS_DOMAIN_ID": "99", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"},
}
BRIDGE = os.path.join(sysconfig.get_paths()["purelib"], "isaacsim", "exts", "isaacsim.ros2.bridge")


def start_with_ros_env(network):
    """Start this script again with the bridge's ROS 2 libraries and the chosen network (only once). As stream_play.py."""
    if os.environ.get("SIM_STREAM_ROS") == network:
        return
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ROS_", "RMW_", "AMENT_", "COLCON_", "FASTRTPS_", "FASTDDS_")) and k != "CMAKE_PREFIX_PATH"}
    for var in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        kept = [p for p in env.get(var, "").split(":") if p and "/opt/ros" not in p]
        if var == "LD_LIBRARY_PATH":
            kept.append(os.path.join(BRIDGE, "jazzy", "lib"))
        if kept:
            env[var] = ":".join(kept)
        else:
            env.pop(var, None)
    env.update(ROS_DISTRO="jazzy", RMW_IMPLEMENTATION="rmw_fastrtps_cpp", SIM_STREAM_ROS=network, **ROS_NETWORKS[network])
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--ros", choices=sorted(ROS_NETWORKS), default="robot")
start_with_ros_env(_pre.parse_known_args()[0].ros)

import json  # noqa: E402
import math  # noqa: E402
import queue  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from isaaclab.app import AppLauncher  # noqa: E402
from run_settings import run_lag_settings  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the policies of the 2026-12-11 speed cap runs (outputs/masa_oai_pads_speed_sweep_2026-12-11), best checkpoints
RUN_PATTERN = "outputs/masa_oai_pads_{label}_local_seed42_2026-12-11/output/logs/rl_games/*/*/nn/masa_hand_openai_ff.pth"
# later runs with their own folder: the real hand's speed chain (pid3 walk 100 deg/s, routed motor guard 300)
RUN_PATTERNS = {
    "walk100": "outputs/masa_oai_pads_walk100_local_seed42_2026-12-14/output/logs/rl_games/*/*/nn/masa_hand_openai_ff.pth",
    # and the real hand's lag: dead time 3-5 physics steps, joint damping 0.02 (see run_settings.py)
    "delay": "outputs/masa_oai_pads_delay_local_seed42_2026-12-15/output/logs/rl_games/*/*/nn/masa_hand_openai_ff.pth",
}
LABELS = ["v80", "v120", "v160", "v200", "v240", "v280", "v320", "unlimited", "walk100", "delay"]
FINGERS = ["thumb", "index", "middle", "ring", "little"]
JOINTS_STALE_S = 0.15  # the stack sends joint states at about 60 Hz
LAW_STALE_S = 0.5  # the controller publishes its state every tick
LISTEN_S = 1.0  # listen at least this long before the first check, so that other publishers are seen
WAIT_S = 10.0  # how long to wait for the robot's topics
QUEUE_FRAMES = 9  # targets made ahead of the sender (150 ms): the sim runs at most this far ahead
SETTLE_S = 1.0  # after the move to the start pose, hold it this long before the policy starts
TAIL_S = 0.5  # after the trial's last sim step, hold it this long (recorded, not in the L2 result)
REAL_MAX_AGE_S = 0.05  # rows whose newest real measurement is older than this are left out of the L2 result
STREAM, RAMP, HOLD, SETTLE, TAIL = 0, 1, 2, 3, 4
KINDS = "0 stream (the policy), 1 move to the start pose, 2 hold (the sim was late), 3 hold before the start, 4 hold after the end"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--caps", nargs="+", default=LABELS, choices=LABELS, help="policies to test, in this order (default: all)")
parser.add_argument("--trials", type=int, default=10, help="accepted trials per policy (default 10)")
parser.add_argument("--out", default=None, help="session folder; an existing one is continued (default: a new one in outputs/sim_stream)")
parser.add_argument("--task", default="Isaac-ARD-Repose-Cube-Masa-OpenAI-FF-Direct-v0")
parser.add_argument("--agent", default="rl_games_cfg_entry_point")
parser.add_argument("--send", action="store_true", help="send targets to the real hand (default: dry run)")
parser.add_argument("--ros", choices=sorted(ROS_NETWORKS), default="robot",
                    help="ROS network: robot (default), or test (domain 99, this computer only)")
parser.add_argument("--ns", default="/robot_hand", help="the hand's ROS namespace")
parser.add_argument("--home-speed", type=float, default=30.0, help="deg/s of the moves to the start pose (default 30)")
parser.add_argument("--seed", type=int, default=42, help="trial k uses seed + k, the same for every policy (default 42)")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()

# checks before the app starts (Kit replaces sys.exit)
POLICIES = {}  # label -> (checkpoint, motor cap in deg/s or None, motor routing, target walk deg/s or 0, lag settings)
for label in args.caps:
    pattern = RUN_PATTERNS.get(label, RUN_PATTERN.format(label=label))
    found = glob.glob(os.path.join(REPO, pattern))
    if len(found) != 1:
        sys.exit(f"{label}: expected one checkpoint for {pattern}, found {found}")
    with open(os.path.join(os.path.dirname(os.path.dirname(found[0])), "params", "env.yaml")) as f:
        recorded = f.read()
    limited = re.search(r"^limit_motor_speed:\s*(\S+)\s*$", recorded, re.M).group(1) == "true"
    cap = float(re.search(r"^motor_max_velocity_deg_s:\s*(\S+)\s*$", recorded, re.M).group(1))
    if label not in RUN_PATTERNS and ((label == "unlimited") == limited or (limited and float(label[1:]) != cap)):
        sys.exit(f"{label}: its env.yaml says limit_motor_speed {limited}, cap {cap}")
    routing = re.search(r"^motor_routing:\s*(\S+)\s*$", recorded, re.M)  # runs before 2026-12-14: none
    slew = re.search(r"^joint_target_slew_deg_s:\s*(\S+)\s*$", recorded, re.M)
    tag = re.search(r"^robot_cfg:\n(?: .*\n)*?  init_state:\n    pos: .*\n    - (\S+)\n    - (\S+)\n    - (\S+)\n", recorded, re.M)
    if tag is None or any(float(x) for x in tag.groups()):
        sys.exit(f"{found[0]} was trained in the old sim frame")
    POLICIES[label] = (found[0], cap if limited else None, bool(routing and routing.group(1) == "true"),
                       float(slew.group(1)) if slew else 0.0, run_lag_settings(recorded))
OUT = os.path.abspath(args.out) if args.out else os.path.join(REPO, "outputs", "sim_stream", time.strftime("speed_l2_%Y-%m-%d_%H-%M-%S"))

# the env builds the routing matrix; each policy then gets the speed chain it was trained with (see run)
hydra_args.append("env.motor_routing=true")
hydra_args.append("env.joint_target_slew_deg_s=0")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")  # also puts its rclpy (Jazzy, Python 3.11) on sys.path
simulation_app.update()
import omni.replicator.core as rep  # noqa: E402

rep.set_global_seed = lambda seed: None  # as stream_play.py: seeding Replicator fails with the bridge, headless

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import torch  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402

from isaaclab.utils.buffers import DelayBuffer  # noqa: E402
from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import ard_tasks.tasks  # noqa: E402, F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "thumb_precision"))
import thumb_core  # noqa: E402  (the stack's URDF, forward kinematics and fingertip points)

try:  # as play.py: checkpoints saved with numpy 2 need the numpy 2 names if numpy 1 is loaded
    import numpy._core  # noqa: F401
except ModuleNotFoundError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.multiarray"] = np.core.multiarray


class HandLink(Node):
    """ROS side: sends the targets (only with --send) and reads the real hand's state. As stream_play.py, but it
    keeps the arrival time and the header time of the newest joint state."""

    def __init__(self, ns, joints, send):
        super().__init__("sim_stream_speed_l2")
        self.joints, self.send = joints, send
        self.lock = threading.Lock()
        self.joint_pos, self.joint_time, self._stamp = None, -1e9, None
        self.torque, self.law, self.law_time = None, None, -1e9
        self.target_topic = f"{ns}/target_joint_states_urdf"
        self.pub = self.create_publisher(JointState, self.target_topic, 10) if send else None
        self.create_subscription(JointState, f"{ns}/joint_states_urdf", self._on_joints, 1)
        self.create_subscription(JointState, f"{ns}/controller_state", self._on_controller, 1)
        self.create_subscription(
            Bool, f"{ns}/torque_enabled", self._on_torque, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def _on_joints(self, msg):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self._stamp:
            return  # an old measurement sent again
        at = {n: i for i, n in enumerate(msg.name)}
        try:
            pos = np.array([msg.position[at[n]] for n in self.joints])
        except (KeyError, IndexError):
            return
        if np.all(np.isfinite(pos)):
            with self.lock:
                self.joint_pos, self.joint_time, self._stamp = pos, time.monotonic(), stamp

    def _on_controller(self, msg):
        self.law, self.law_time = msg.header.frame_id, time.monotonic()

    def _on_torque(self, msg):
        self.torque = msg.data

    def newest(self):
        """(joints, arrival time on time.monotonic, header time in s), or None before the first joint state."""
        with self.lock:
            if self.joint_pos is None:
                return None
            return self.joint_pos.copy(), self.joint_time, self._stamp[0] + 1e-9 * self._stamp[1]

    def measured(self):
        """The real joints (rad), or None if they are not fresh."""
        with self.lock:
            fresh = time.monotonic() - self.joint_time <= JOINTS_STALE_S
            return self.joint_pos.copy() if fresh and self.joint_pos is not None else None

    def problems(self):
        """Why streaming cannot start now. Empty list: ready."""
        now, out = time.monotonic(), []
        if now - self.joint_time > JOINTS_STALE_S:
            out.append(f"no fresh joint states of all {len(self.joints)} joints: is the stack running?")
        if self.torque is not True:
            out.append("torque is off")
        if now - self.law_time > LAW_STALE_S:
            out.append("the controller is not running")
        elif self.law == "compliant":
            out.append("the law is 'compliant', which ignores targets")
        if self.count_subscribers(self.target_topic) == 0:
            out.append("nobody listens to the targets: start urdf_target_adapter")
        if self.count_publishers(self.target_topic) > 1:
            out.append("another program also publishes targets")
        return out

    def stop_reason(self, run_law):
        now = time.monotonic()
        if now - self.joint_time > JOINTS_STALE_S:
            return "joint states stopped"
        if self.torque is not True:
            return "torque went off"
        if now - self.law_time > LAW_STALE_S:
            return "the controller stopped"
        if self.law != run_law:
            return f"the law changed to {self.law}"
        return None

    def publish(self, target):
        if self.pub is None:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.joints)
        msg.position = target.tolist()
        self.pub.publish(msg)


class Sender(threading.Thread):
    """One trial: sends one target every dt, on its own clock, from a queue that the sim fills, and logs each
    tick. Each step is capped at max_step and clipped to the joint limits. An empty queue (the sim was late)
    sends the last target again. With --send, it stops when the hand's state is not right any more."""

    def __init__(self, link, dt, max_step, lower, upper, first, run_law, t0):
        super().__init__(daemon=True)
        self.link, self.dt, self.max_step, self.lower, self.upper = link, dt, max_step, lower, upper
        self.last, self.run_law, self.t0 = first.copy(), run_law, t0
        self.frames = queue.Queue(maxsize=QUEUE_FRAMES)
        self.halt, self.reason = threading.Event(), None
        self.late = self.holds = 0
        self.log = {k: [] for k in ("t_send", "kind", "sim_step", "sim_q", "target", "real_q", "real_t", "real_stamp")}

    def run(self):
        next_t = time.monotonic()
        nan = np.full(len(self.last), np.nan)
        while not self.halt.is_set():
            next_t += self.dt
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -self.dt:  # more than one tick behind: count it and start the clock again
                self.late += 1
                next_t = time.monotonic()
            try:
                frame, kind, step, sim_q = self.frames.get_nowait()
            except queue.Empty:
                frame, kind, step, sim_q = self.last, HOLD, -1, None
                self.holds += 1
            if self.link.send:
                reason = self.link.stop_reason(self.run_law)
                if reason:
                    self.reason = reason
                    break
            target = np.clip(self.last + np.clip(frame - self.last, -self.max_step, self.max_step), self.lower, self.upper)
            self.link.publish(target)
            t_send = time.monotonic()
            self.last = target
            real = self.link.newest()
            log = self.log
            log["t_send"].append(t_send - self.t0)
            log["kind"].append(kind)
            log["sim_step"].append(step)
            log["sim_q"].append(nan if sim_q is None else sim_q)
            log["target"].append(target)
            log["real_q"].append(nan if real is None else real[0])
            log["real_t"].append(np.nan if real is None else real[1] - self.t0)
            log["real_stamp"].append(np.nan if real is None else real[2])
        self.halt.set()

    def feed(self, frame, kind, step=-1, sim_q=None):
        """Queue one target; blocks while the queue is full (so the sim runs in real time). False: stopped."""
        while not self.halt.is_set():
            try:
                self.frames.put((frame, kind, step, sim_q), timeout=0.05)
                return True
            except queue.Full:
                pass
        return False

    def drain(self):
        """Wait until every queued target is sent (or the sender stopped)."""
        while not self.halt.is_set() and not self.frames.empty():
            time.sleep(0.005)


def ramp(start, end, max_step):
    """Targets on a straight line from start to end; the joint that moves furthest moves at max_step per tick."""
    n = int(math.ceil(np.abs(end - start).max() / max_step)) if np.abs(end - start).max() > 0 else 0
    return [start + (end - start) * (k / n) for k in range(1, n + 1)]


def yes_no(question):
    while True:
        try:
            answer = input(f"{question} [y/n] ").strip().lower()
        except EOFError:
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


class Fingertips:
    """The 5 fingertips from joint angles: the stack's URDF and forward kinematics, with its <finger>_tip points,
    moved into the sim's frame by a rigid transform fitted to the sim's links (fit_to_sim)."""

    def __init__(self, names):
        self.hand = thumb_core.Hand()
        from robot_hand.kinematics.forward import ForwardKinematics, LinkPoint  # on sys.path since Hand()

        self.names = list(names)
        missing = set(self.names) - set(self.hand.model.driven_joints)
        if missing:
            raise ValueError(f"joints the URDF does not have: {sorted(missing)}")
        points = [LinkPoint.at(f, *self.hand.tips[f"{f}_tip"]) for f in FINGERS]
        self.fk = ForwardKinematics(self.hand.model, points)
        self.R, self.t = np.eye(3), np.zeros(3)

    def links(self, q):
        state = self.fk.evaluate(dict(zip(self.names, q)))
        return dict(zip(state.links.names, state.links.position))

    def fit_to_sim(self, q, sim_links):
        """Fit the transform URDF root -> sim frame on the links both have (dict name -> sim position).
        Returns the largest leftover distance (m) and the number of links: the check that both models agree."""
        fk = self.links(q)
        common = [n for n in sim_links if n in fk and n != self.hand.model.root]  # the sim's root is the tag frame
        a, b = np.array([fk[n] for n in common]), np.array([sim_links[n] for n in common])
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        d = np.sign(np.linalg.det(vt.T @ u.T))
        self.R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        self.t = cb - self.R @ ca
        self.fit_errors = dict(zip(common, np.linalg.norm(a @ self.R.T + self.t - b, axis=1)))
        return float(max(self.fit_errors.values())), len(common)

    def __call__(self, rows):
        """(n, 21) joint angles -> (n, 5, 3) fingertips in the sim frame (m); NaN rows stay NaN."""
        out = np.full((len(rows), len(FINGERS), 3), np.nan)
        for i, q in enumerate(rows):
            if np.all(np.isfinite(q)):
                out[i] = self.fk.evaluate(dict(zip(self.names, q))).points.position @ self.R.T + self.t
        return out


def trial_l2(data):
    """Rows used for the L2 result, and the mean L2 per fingertip (m) over them."""
    use = (data["kind"] == STREAM) & np.isfinite(data["l2"]).all(1) & (data["t_send"] - data["real_t"] <= REAL_MAX_AGE_S)
    return use, (data["l2"][use].mean(0) if use.any() else np.full(len(FINGERS), np.nan))


def summarize(out_dir, labels):
    """Mean L2 per fingertip over all accepted trials of each policy; writes summary.json and summary.csv."""
    rows = {}
    for label in labels:
        files = sorted(glob.glob(os.path.join(out_dir, f"{label}_trial[0-9][0-9].npz")))
        if not files:
            continue
        l2 = [trial_l2(dict(np.load(f)))[0:2] for f in files]
        pooled = np.concatenate([dict(np.load(f))["l2"][use] for f, (use, _) in zip(files, l2)])
        per_tip = pooled.mean(0) if len(pooled) else np.full(len(FINGERS), np.nan)
        rows[label] = {"trials": len(files), "rows": int(len(pooled)),
                       "mean_l2_mm": dict(zip(FINGERS, (per_tip * 1e3).round(2).tolist())),
                       "mean_of_5_mm": round(float(per_tip.mean() * 1e3), 2)}
    done = {k: v for k, v in rows.items() if np.isfinite(v["mean_of_5_mm"])}
    best = min(done, key=lambda k: done[k]["mean_of_5_mm"]) if done else None
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"policies": rows, "selected": best, "real_max_age_s": REAL_MAX_AGE_S}, f, indent=1)
    with open(os.path.join(out_dir, "summary.csv"), "w") as f:
        f.write("policy,trials,rows," + ",".join(f"{n}_mm" for n in FINGERS) + ",mean_of_5_mm\n")
        for k, v in rows.items():
            f.write(f"{k},{v['trials']},{v['rows']}," + ",".join(str(v["mean_l2_mm"][n]) for n in FINGERS)
                    + f",{v['mean_of_5_mm']}\n")
    return rows, best


EXIT = {"code": 1}  # the hydra decorator drops main's return value


@hydra_task_config(args.task, args.agent)
def main(env_cfg, agent_cfg: dict):
    EXIT["code"] = run(env_cfg, agent_cfg)


def run(env_cfg, agent_cfg):
    first_ckpt = POLICIES[args.caps[0]][0]
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
    agent_cfg["params"]["seed"] = args.seed
    env_cfg.seed = args.seed
    env_cfg.log_dir = os.path.dirname(os.path.dirname(first_ckpt))
    os.makedirs(OUT, exist_ok=True)

    # the env and the agent, as play.py; the 8 runs differ only in the speed cap (their env.yaml), which is set per policy
    env = gym.make(args.task, cfg=env_cfg)
    rl_device = agent_cfg["params"]["config"]["device"]
    env_params = agent_cfg["params"]["env"]
    env = RlGamesVecEnvWrapper(env, rl_device, env_params.get("clip_observations", math.inf),
                               env_params.get("clip_actions", math.inf), env_params.get("obs_groups"),
                               env_params.get("concate_obs_groups", True))
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: RlGamesGpuEnv(config_name, num_actors, **kw))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: env})
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = first_ckpt
    agent_cfg["params"]["config"]["num_actors"] = 1
    runner = Runner()
    runner.load(agent_cfg)
    agent = runner.create_player()

    uenv = env.unwrapped
    hand = uenv.hand
    names = list(uenv.cfg.actuated_joint_names)  # URDF names, as the stack's adapter wants
    idx = [hand.joint_names.index(n) for n in names]
    lower = uenv.hand_dof_lower_limits[0, idx].cpu().numpy().astype(float)  # the real hand's limits (robot config)
    upper = uenv.hand_dof_upper_limits[0, idx].cpu().numpy().astype(float)
    dt = uenv.physics_dt
    routing_matrix = uenv.motor_routing  # built (env.motor_routing=true); a policy uses it or not
    home_step = np.deg2rad(args.home_speed) * dt

    # sim joints after every physics step (decimation steps per policy step)
    frames = []
    scene_update = uenv.scene.update

    def update_and_record(dt):  # Isaac Lab calls it with dt= as a keyword
        scene_update(dt)
        frames.append(hand.data.joint_pos[0, idx].cpu().numpy().astype(float))

    uenv.scene.update = update_and_record

    def sim_pose():
        return hand.data.joint_pos[0, idx].cpu().numpy().astype(float)

    # fingertips: the stack's kinematics, placed in the sim frame and checked against the sim's own links
    tips = Fingertips(names)
    env.reset()
    env.step(torch.zeros((1, uenv.cfg.action_space), device=rl_device))  # joints and link poses of the same step
    origin = uenv.scene.env_origins[0].cpu().numpy()
    sim_links = dict(zip(hand.body_names, hand.data.body_pos_w[0].cpu().numpy() - origin))
    worst, n_links = tips.fit_to_sim(sim_pose(), sim_links)
    print(f"[l2] the stack's kinematics vs the sim's links: {n_links} links, largest difference {worst * 1e3:.2f} mm")
    if worst > 0.002:
        print("[l2] the hand models differ by more than 2 mm: stop. Per link (mm): " + ", ".join(
            f"{n} {e * 1e3:.1f}" for n, e in sorted(tips.fit_errors.items(), key=lambda x: -x[1])))
        return 1

    rclpy.init()
    link = HandLink(args.ns, names, args.send)
    executor = SingleThreadedExecutor()
    executor.add_node(link)
    threading.Thread(target=executor.spin, daemon=True).start()
    print(f"[l2] ROS network '{args.ros}' (domain {os.environ.get('ROS_DOMAIN_ID')}); targets on {link.target_topic}"
          + ("" if args.send else "  -- DRY RUN: nothing is sent"))
    print(f"[l2] session folder {OUT}")
    time.sleep(LISTEN_S)
    state = {"law": None}

    def hand_ready():
        """With --send: wait for the hand; True when it is ready (and remember its law)."""
        if not args.send:
            return True
        while True:
            deadline = time.monotonic() + WAIT_S
            while link.problems() and time.monotonic() < deadline:
                time.sleep(0.1)
            problems = link.problems()
            if not problems:
                state["law"] = link.law
                return True
            print("[l2] the hand is not ready:\n  - " + "\n  - ".join(problems))
            if not yes_no("Check the hand again?"):
                return False

    def ask_zero():
        if yes_no("Zero the hand now?"):
            input("Zero the hand now (for example 'Zero all' in its GUI). Press Enter when it is done. ")
            return hand_ready()
        return True

    t0 = time.monotonic()

    def play_trial(seed, max_step):
        """One trial. Returns (data dict, outcome text), or (None, reason) if it could not start."""
        uenv.seed(seed)
        with torch.inference_mode():  # the env's tensors were made in inference mode by env.step
            obs = env.reset()
        if isinstance(obs, dict):
            obs = obs["obs"]
        frames.clear()
        start = sim_pose()
        first = link.measured() if args.send else None
        first = start if first is None else first
        sender = Sender(link, dt, max_step, lower, upper, first, state["law"], t0)
        sender.start()
        for f in ramp(first, start, home_step):
            sender.feed(f, RAMP)
        for _ in range(int(round(SETTLE_S / dt))):
            sender.feed(start, SETTLE)
        outcome, step, last = None, 0, start
        max_steps = int(math.ceil(uenv.max_episode_length * uenv.cfg.decimation)) + 10
        try:
            while outcome is None and not sender.halt.is_set():
                frames.clear()
                with torch.inference_mode():
                    obs = agent.obs_to_torch(obs)
                    actions = agent.get_action(obs, is_deterministic=agent.is_deterministic)
                    obs, _, _, _ = env.step(actions)
                for q in frames:
                    sender.feed(q, STREAM, step, q)
                    step, last = step + 1, q
                if bool(uenv.goal_resets[0]):
                    outcome = "goal reached"
                elif bool(uenv.reset_terminated[0]):
                    outcome = "cube fell"
                elif bool(uenv.reset_buf[0]):
                    outcome = "time limit"
                elif step >= max_steps:
                    outcome = "time limit (script)"
        except KeyboardInterrupt:
            outcome = "Ctrl+C"
        sender.drain()
        for _ in range(int(round(TAIL_S / dt))):
            sender.feed(last, TAIL)
        sender.drain()
        time.sleep(2 * dt)
        sender.halt.set()
        sender.join(timeout=1.0)
        if sender.reason:
            outcome = f"STOPPED: {sender.reason}"
        data = {k: np.array(v) for k, v in sender.log.items()}
        data["kind"] = data["kind"].astype(np.int8)
        data["tips_sim"] = tips(data["sim_q"])
        data["tips_real"] = tips(data["real_q"])
        data["l2"] = np.linalg.norm(data["tips_sim"] - data["tips_real"], axis=2)
        data["holds"], data["late"] = sender.holds, sender.late
        return data, outcome

    if args.send and not hand_ready():
        return 1
    if args.send:
        print(f"[l2] the hand is ready (law '{state['law']}'). Each trial: it moves to the sim's start pose at"
              f" {args.home_speed:g} deg/s, then copies the sim. Ctrl+C in a trial ends that trial.")
        if not yes_no("Start?"):
            return 0

    code = 0
    try:
        for label in args.caps:
            ckpt, cap, routing, slew, lag = POLICIES[label]
            done = len(glob.glob(os.path.join(OUT, f"{label}_trial[0-9][0-9].npz")))
            if done >= args.trials:
                print(f"[l2] {label}: {done} trials already accepted")
                continue
            agent.restore(ckpt)
            agent.reset()
            uenv.motor_max_step = None if cap is None else math.radians(cap) * dt  # the speed cap of this policy
            uenv.cfg.limit_motor_speed = cap is not None
            uenv.motor_routing = routing_matrix if routing else None  # per motor (tendon routing) or per joint
            uenv.target_walk_step = math.radians(slew) * dt if slew > 0 else None  # the pid3-like walk, or none
            lo, hi = lag["action_delay_steps"]  # the dead time of this policy's run (none before 2026-12-15)
            uenv.cfg.action_delay_steps = (lo, hi)
            uenv.target_delay = DelayBuffer(hi, uenv.num_envs, uenv.device) if hi > 0 else None
            hand.data.default_joint_damping[:] = lag["damping"]  # the drives' damping, which the reset event scales
            hand.write_joint_damping_to_sim(hand.data.default_joint_damping)
            uenv.event_manager.get_term_cfg("robot_joint_stiffness_and_damping").params[
                "damping_distribution_params"] = lag["damping_range"]
            max_step = np.inf if cap is None else np.deg2rad(cap) * dt  # unlimited: only the hand's driver limits it
            print(f"\n[l2] ===== {label}: {ckpt}\n[l2] speed cap {'none' if cap is None else f'{cap:g} deg/s'}"
                  f"{' per motor' if routing else ' per joint'}{f', target walk {slew:g} deg/s' if slew else ''};"
                  f" dead time {lo}-{hi} steps, damping {lag['damping']:g} x{lag['damping_range'][0]:g}-{lag['damping_range'][1]:g};"
                  f" trials {done + 1} to {args.trials}")
            if not ask_zero():
                return 1
            k, attempt = done, 0
            while k < args.trials:
                if args.send and not hand_ready():
                    return 1
                seed = args.seed + k
                print(f"[l2] {label} trial {k + 1}/{args.trials} (seed {seed})")
                data, outcome = play_trial(seed, max_step)
                use, per_tip = trial_l2(data)
                stream = data["kind"] == STREAM
                real_ok = np.isfinite(data["real_t"][stream]) & (data["t_send"][stream] - data["real_t"][stream] <= REAL_MAX_AGE_S)
                print(f"[l2]   {outcome}; {stream.sum() * dt:.1f} s of policy, real data in {real_ok.mean() * 100 if stream.any() else 0:.0f}%"
                      f" of it; sim late {data['holds']} ticks")
                print("[l2]   mean L2 (mm): " + ", ".join(f"{n} {v * 1e3:.1f}" for n, v in zip(FINGERS, per_tip))
                      + f"; mean {per_tip.mean() * 1e3:.1f}")
                accept = yes_no("Accept this trial? (n: do it again)")
                meta = {"policy": label, "checkpoint": ckpt, "cap_deg_s": cap, "motor_routing": routing,
                        "joint_target_slew_deg_s": slew, "action_delay_steps": [lo, hi],
                        "damping": lag["damping"], "damping_range": list(lag["damping_range"]), "trial": k, "seed": seed, "outcome": outcome,
                        "accepted": accept, "send": args.send, "ros": args.ros, "dt": dt, "home_speed_deg_s": args.home_speed,
                        "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"), "fingers": FINGERS, "joints": names, "kinds": KINDS,
                        "fk_to_sim_R": tips.R.tolist(), "fk_to_sim_t": tips.t.tolist(), "fk_vs_sim_max_m": worst}
                name = f"{label}_trial{k:02d}" if accept else f"{label}_trial{k:02d}_rejected{attempt}"
                np.savez(os.path.join(OUT, name + ".npz"), meta=json.dumps(meta), **data)
                if accept:
                    k, attempt = k + 1, 0
                    summarize(OUT, LABELS)
                else:
                    attempt += 1
                    if not ask_zero():
                        return 1
    except KeyboardInterrupt:
        print("\n[l2] stopped; the accepted trials are saved")
        code = 1
    finally:
        rows, best = summarize(OUT, LABELS)
        if rows:
            print("\n[l2] mean fingertip L2, sim to real (mm), accepted trials:")
            print(f"  {'policy':10s}{'trials':>7s}" + "".join(f"{n:>8s}" for n in FINGERS) + f"{'mean':>8s}")
            for k, v in rows.items():
                print(f"  {k:10s}{v['trials']:7d}" + "".join(f"{v['mean_l2_mm'][n]:8.1f}" for n in FINGERS)
                      + f"{v['mean_of_5_mm']:8.1f}")
            print(f"[l2] closest to the sim: {best}   (results in {OUT})")
    executor.shutdown()
    link.destroy_node()
    rclpy.shutdown()
    return code


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
    code = EXIT["code"]
    # simulation_app.close() hangs in this Isaac Sim, so end the process here (everything is saved)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
