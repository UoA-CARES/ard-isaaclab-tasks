#!/usr/bin/env python3
"""Play a trained policy in Isaac Lab and stream the sim hand's movement to the real MASA hand.

This is not the deployment (scripts/real_deploy): the policy sees only the sim, and the real hand copies
the sim hand's joints. No cube tracker is needed.

    conda activate env_isaaclab
    python scripts/sim_stream/stream_play.py --headless                # dry run: the sim plays, nothing is sent
    python scripts/sim_stream/stream_play.py --headless --send         # the real hand copies the sim
    python scripts/sim_stream/stream_play.py --headless --ros test     # tests: ROS domain 99, this computer only

What is sent: the sim's measured joint positions after every physics step (60 Hz, as the task's dt of 1/60),
as JointState on <ns>/target_joint_states_urdf (radians, URDF names), through Isaac Sim's ROS 2 bridge
(isaacsim.ros2.bridge, with its own ROS 2 Jazzy libraries for Isaac's Python 3.11).

At the start and after every sim reset (cube dropped, time up), the sim waits and the real hand moves to the
sim's new pose at --home-speed. Every sent step is capped at --max-speed (default: the run's motor cap, from
params/env.yaml next to the checkpoint) and clipped to the real hand's joint limits.

Needed with --send, as for deploy_window.py: the hand's control stack (torque on, a law that follows targets,
not 'compliant') and urdf_target_adapter.

ROS network: --ros robot (default) uses the robot computer's discovery server, with the values of the `jazzy`
shell function. Do not run `jazzy` first: it leaves conda. The script sets the ROS variables itself and then
starts again, because LD_LIBRARY_PATH is only read when a program starts.

Ctrl+C (or closing the window) stops the stream: the hand holds the last target. Each run is saved in
outputs/sim_stream/stream_<time>.npz: sent targets and measured real joints, 60 Hz.

--video also records stream_<time>.mp4 (30 fps; the sim is rendered once per policy step, 20 Hz): the real camera image with the sim hand over it, in orange with
--alpha transparency and an outline. A sim camera is put at the real camera's pose (the cube tracker's /tf
camera_color_optical_frame -> hand_root, averaged over 1 s at the start; the camera must not move during the run),
with the tracker's calibration. Isaac renders with the principal point in the image centre, so each render is
warped onto the calibration (overlay.render_correction); the sim ground is hidden in the render (it still collides).
The real image is undistorted with the same calibration. Each video frame pairs
the newest real image with the sim step that was sent to the hand last. Needs the cube tracker running and the
forearm tag in view (ros2 launch cube_perception perception.launch.py).
"""

from __future__ import annotations

import argparse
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
    """Start this script again with the bridge's ROS 2 libraries and the chosen network (only once)."""
    if os.environ.get("SIM_STREAM_ROS") == network:
        return
    # drop a sourced system ROS: its Python 3.12 packages clash with the bridge's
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

# --video: Isaac Sim's cameras (OmniGraph) are built for numpy 1.x and fail on the numpy 2.4.6 in env_isaaclab
# ("Unable to write from unknown dtype"). So load the numpy 1.26 that Isaac Sim ships, before anything else (as run_sim.py).
if "--video" in sys.argv:
    import glob

    _parts = ("isaacsim", "kit", "data", "Kit", "Isaac-Sim", "*", "exts", "*", "omni.kit.pip_archive-*", "pip_prebundle")
    _bundle = glob.glob(os.path.join(sysconfig.get_paths()["purelib"], *_parts))
    if _bundle:
        sys.path.insert(0, _bundle[0])
        import numpy  # noqa: F401
        sys.path.pop(0)

import math  # noqa: E402
import queue  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from isaaclab.app import AppLauncher  # noqa: E402
from run_settings import lag_hydra_args, run_lag_settings  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CHECKPOINT = "/home/lee/code/simulation_improving/ard-isaaclab-tasks/outputs/masa_oai_pads_v240_local_seed42_2026-12-10/output/logs/rl_games/masa_hand_openai_ff/2026-12-10_23-00-26/nn/masa_hand_openai_ff.pth"
OUT_DIR = os.path.join(REPO, "outputs", "sim_stream")
JOINTS_STALE_S = 0.15  # the stack sends joint states at about 60 Hz
LAW_STALE_S = 0.5  # the controller publishes its state every tick
LISTEN_S = 1.0  # listen at least this long before the checks, so that other publishers are seen
WAIT_S = 10.0  # how long to wait for the robot's topics
QUEUE_FRAMES = 9  # targets made ahead of the sender (150 ms): the sim runs at most this far ahead
STREAM, RAMP, HOLD = 0, 1, 2  # kind of each sent target (HOLD: the sim was late, the last target again)
VIDEO_FPS = 30  # --video: frames per second of the mp4 (the sim layer changes once per policy step, 20 Hz)
TF_SAMPLES = 60  # --video: tracker poses of hand_root averaged for the camera pose (1 s)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="rl_games checkpoint (.pth); default: the pads v240 run")
parser.add_argument("--task", default="Isaac-ARD-Repose-Cube-Masa-OpenAI-FF-Direct-v0")
parser.add_argument("--agent", default="rl_games_cfg_entry_point")
parser.add_argument("--send", action="store_true", help="send targets to the real hand (default: dry run)")
parser.add_argument("--ros", choices=sorted(ROS_NETWORKS), default="robot",
                    help="ROS network: robot (default), or test (domain 99, this computer only)")
parser.add_argument("--ns", default="/robot_hand", help="the hand's ROS namespace")
parser.add_argument("--home-speed", type=float, default=30.0,
                    help="deg/s of the moves to the sim pose, at the start and after a sim reset (default 30)")
parser.add_argument("--max-speed", type=float, default=None, help="deg/s cap of each sent step (default: the run's motor cap)")
parser.add_argument("--duration", type=float, default=None, help="stop after this many seconds (default: at Ctrl+C)")
parser.add_argument("--seed", type=int, default=None, help="env seed (default: the agent config's)")
parser.add_argument("--video", action="store_true", help="also record the sim hand over the real camera image (mp4)")
parser.add_argument("--alpha", type=float, default=0.5, help="--video: opacity of the sim hand, 0 to 1 (default 0.5)")
parser.add_argument("--image-topic", default="/camera/camera/color/image_raw", help="--video: the real camera's images")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
args.enable_cameras = args.enable_cameras or args.video  # a headless run renders only with the cameras on

# checks before the app starts (Kit replaces sys.exit)
args.checkpoint = os.path.abspath(args.checkpoint)
if not os.path.isfile(args.checkpoint):
    sys.exit(f"no checkpoint at {args.checkpoint}")
env_yaml = os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)), "params", "env.yaml")
if not os.path.isfile(env_yaml):
    sys.exit(f"no {env_yaml}: the motor cap of the run is not known")
with open(env_yaml) as f:
    recorded = f.read()
found = re.search(r"^motor_max_velocity_deg_s:\s*([0-9.eE+-]+)\s*$", recorded, re.M)
if found is None:
    sys.exit(f"no motor_max_velocity_deg_s in {env_yaml}")
# Up to commit 48a8efd the forearm tag (the hand's root link) was not at the sim's origin. A policy trained then
# gets its inputs in another frame here, and would move the hands wrongly.
tag = re.search(r"^robot_cfg:\n(?: .*\n)*?  init_state:\n    pos: .*\n    - (\S+)\n    - (\S+)\n    - (\S+)\n", recorded, re.M)
if tag is None or any(float(x) for x in tag.groups()):
    sys.exit(f"{args.checkpoint}\nwas trained in the old sim frame (the tag is not at the origin in {env_yaml}):"
             " use a policy trained after commit 48a8efd")
run_cap = float(found.group(1))
args.max_speed = run_cap if args.max_speed is None else args.max_speed
# the env as the run was trained: its motor cap (unless given on the command line)
if not any(a.startswith("env.motor_max_velocity_deg_s=") for a in hydra_args):
    hydra_args.append(f"env.motor_max_velocity_deg_s={run_cap}")
# runs before 2026-12-14 have no motor_routing: their cap was per joint
routing = re.search(r"^motor_routing:\s*(\S+)\s*$", recorded, re.M)
if not any(a.startswith("env.motor_routing=") for a in hydra_args):
    hydra_args.append(f"env.motor_routing={'true' if routing and routing.group(1) == 'true' else 'false'}")
# runs before 2026-12-14 have no joint_target_slew_deg_s: no target walk
slew = re.search(r"^joint_target_slew_deg_s:\s*(\S+)\s*$", recorded, re.M)
if not any(a.startswith("env.joint_target_slew_deg_s=") for a in hydra_args):
    hydra_args.append(f"env.joint_target_slew_deg_s={slew.group(1) if slew else 0}")
# runs before 2026-12-15: no dead time, joint damping 0.1 randomized x0.3-3 (see run_settings.py)
for key, value in lag_hydra_args(run_lag_settings(recorded)).items():
    if not any(a.startswith(f"env.{key}=") for a in hydra_args):
        hydra_args.append(f"env.{key}={value}")
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")  # also puts its rclpy (Jazzy, Python 3.11) on sys.path
simulation_app.update()
# The bridge also loads Replicator. DirectRLEnv.seed then seeds it, which fails in the headless app (no
# /Replicator/SDGPipeline graph). Without the bridge Replicator is not loaded and this seed is skipped, so skip it.
import omni.replicator.core as rep  # noqa: E402

rep.set_global_seed = lambda seed: None

import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import torch  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402
from sensor_msgs.msg import Image, JointState  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402
from pxr import UsdGeom  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import TiledCamera, TiledCameraCfg  # noqa: E402

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import ard_tasks.tasks  # noqa: E402, F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overlay  # noqa: E402

# as play.py: checkpoints saved with numpy 2 need the numpy 2 names if numpy 1 is loaded
try:
    import numpy._core  # noqa: F401
except ModuleNotFoundError:
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.multiarray"] = np.core.multiarray


class HandLink(Node):
    """ROS side: sends the targets (only with --send) and reads the real hand's state."""

    def __init__(self, ns, joints, send):
        super().__init__("sim_stream")
        self.joints, self.send = joints, send
        self.lock = threading.Lock()
        self.joint_pos, self.joint_time, self._stamp = None, -1e9, None
        self.torque, self.law, self.law_time = None, None, -1e9
        self.target_topic = f"{ns}/target_joint_states_urdf"
        # without --send there is no publisher, so nothing can reach the hand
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


class CameraFeed(Node):
    """--video: the real camera's newest image, and the cube tracker's pose of hand_root in the camera frame."""

    def __init__(self, image_topic):
        super().__init__("sim_stream_camera")
        self.lock = threading.Lock()
        self.raw, self.image_time, self.tf_samples = None, -1e9, []
        # raw: only the images that go into the video are turned into arrays
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data, raw=True)
        self.create_subscription(TFMessage, "/tf", self._on_tf, 20)

    def _on_image(self, raw):
        with self.lock:
            self.raw, self.image_time = raw, time.monotonic()

    def _on_tf(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id == "hand_root" and len(self.tf_samples) < TF_SAMPLES:
                r, t = tf.transform.rotation, tf.transform.translation
                self.tf_samples.append((overlay.quat_xyzw_to_matrix([r.x, r.y, r.z, r.w]), np.array([t.x, t.y, t.z])))

    def latest(self):
        """The newest image as an RGB array, or None if there is none from the last 0.5 s."""
        with self.lock:
            raw, fresh = self.raw, time.monotonic() - self.image_time <= 0.5
        if raw is None or not fresh:
            return None
        msg = deserialize_message(raw, Image)
        img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        return img[..., ::-1].copy() if msg.encoding == "bgr8" else img


class Sender(threading.Thread):
    """Sends one target every dt, on its own clock, from a queue that the sim fills.

    Each step is capped at max_step and the targets are clipped to the joint limits. An empty queue (the sim was
    late) sends the last target again. With --send, it stops when the hand's state is not right any more."""

    def __init__(self, link, dt, max_step, lower, upper, first, run_law):
        super().__init__(daemon=True)
        self.link, self.dt, self.max_step, self.lower, self.upper = link, dt, max_step, lower, upper
        self.last, self.run_law = first.copy(), run_law
        self.frames = queue.Queue(maxsize=QUEUE_FRAMES)
        self.halt, self.reason = threading.Event(), None
        self.late = self.holds = 0
        self.sent_index = None  # --video: the sim step (or render) of the newest target sent
        self.log_t, self.log_target, self.log_real, self.log_kind = [], [], [], []

    def run(self):
        t0 = next_t = time.monotonic()
        while not self.halt.is_set():
            next_t += self.dt
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -self.dt:  # more than one tick behind: count it and start the clock again
                self.late += 1
                next_t = time.monotonic()
            try:
                frame, kind, index = self.frames.get_nowait()
            except queue.Empty:
                frame, kind, index = self.last, HOLD, None
                self.holds += 1
            if self.link.send:
                reason = self.link.stop_reason(self.run_law)
                if reason:
                    self.reason = reason
                    break
            target = np.clip(self.last + np.clip(frame - self.last, -self.max_step, self.max_step), self.lower, self.upper)
            self.link.publish(target)
            self.last = target
            if index is not None:
                self.sent_index = index
            real = self.link.measured()
            self.log_t.append(time.monotonic() - t0)
            self.log_target.append(target)
            self.log_real.append(real if real is not None else np.full(len(target), np.nan))
            self.log_kind.append(kind)
        self.halt.set()

    def feed(self, frame, kind, wait=None, index=None):
        """Queue one target; blocks while the queue is full (so the sim runs in real time). False: stopped."""
        while not self.halt.is_set():
            try:
                self.frames.put((frame, kind, index), timeout=0.05)
                return True
            except queue.Full:
                if wait is not None:
                    wait()  # keep the window alive while the sim waits
        return False


def ramp(start, end, max_step):
    """Targets on a straight line from start to end; the joint that moves furthest moves at max_step per tick."""
    n = int(math.ceil(np.abs(end - start).max() / max_step)) if np.abs(end - start).max() > 0 else 0
    return [start + (end - start) * (k / n) for k in range(1, n + 1)]


def save_log(sender, names, meta, base):
    path = base + ".npz"
    n = len(sender.log_t)
    np.savez(path, t=np.array(sender.log_t), target=np.array(sender.log_target).reshape(n, len(names)),
             real=np.array(sender.log_real).reshape(n, len(names)), kind=np.array(sender.log_kind, dtype=np.int8),
             joints=np.array(names), meta=json.dumps(meta))
    return path


def start_camera_feed():
    """--video: the camera node in its own thread. Waits for images and TF_SAMPLES tracker poses of hand_root."""
    feed = CameraFeed(args.image_topic)
    executor = SingleThreadedExecutor()
    executor.add_node(feed)
    threading.Thread(target=executor.spin, daemon=True).start()
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline and (feed.latest() is None or len(feed.tf_samples) < TF_SAMPLES):
        time.sleep(0.1)
    problems = []
    if feed.latest() is None:
        problems.append(f"no images on {args.image_topic}: start the camera (ros2 launch cube_perception perception.launch.py)")
    if len(feed.tf_samples) < TF_SAMPLES:
        problems.append("no pose of hand_root on /tf: start the cube tracker and show it the forearm tag")
    return feed, executor, problems


def add_overlay_camera(width, height, K):
    """--video: a sim camera with the real camera's calibration, made in the env's scene (before the sim starts)."""
    cfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/OverlayCamera", data_types=["rgb", "distance_to_image_plane"],
        width=width, height=height,
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K.ravel().tolist(), width, height, clipping_range=(0.02, 5.0)))
    env_class = gym.envs.registration.load_env_creator(gym.spec(args.task).entry_point)
    setup_scene = env_class._setup_scene

    def setup_scene_with_camera(self):
        setup_scene(self)
        self.overlay_camera = TiledCamera(cfg)
        self.scene.sensors["overlay_camera"] = self.overlay_camera

    env_class._setup_scene = setup_scene_with_camera


EXIT = {"code": 1}  # the hydra decorator drops main's return value


@hydra_task_config(args.task, args.agent)
def main(env_cfg, agent_cfg: dict):
    EXIT["code"] = run(env_cfg, agent_cfg)


def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
    agent_cfg["params"]["seed"] = args.seed if args.seed is not None else agent_cfg["params"]["seed"]
    env_cfg.seed = agent_cfg["params"]["seed"]
    env_cfg.log_dir = os.path.dirname(os.path.dirname(args.checkpoint))
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, time.strftime("stream_%Y-%m-%d_%H-%M-%S"))  # the run's .npz (and .mp4)

    rclpy.init()
    if args.video:  # the camera first: the sim camera needs the image size and the calibration
        feed, feed_executor, problems = start_camera_feed()
        if problems:
            print("[stream] cannot record the video:\n  - " + "\n  - ".join(problems))
            return 1
        real = feed.latest()
        height, width = real.shape[:2]
        K, dist = overlay.load_intrinsics(width, height)
        R_cam_root, t_cam_root = overlay.mean_pose(feed.tf_samples)
        print(f"[stream] camera {width}x{height}; hand_root {np.linalg.norm(t_cam_root) * 100:.1f} cm from the camera"
              f" (mean of {len(feed.tf_samples)} tracker poses)")
        add_overlay_camera(width, height, K)  # rendered once per policy step (the task's render_interval)

    # the env and the agent, as play.py
    env = gym.make(args.task, cfg=env_cfg)
    rl_device = agent_cfg["params"]["config"]["device"]
    env_params = agent_cfg["params"]["env"]
    env = RlGamesVecEnvWrapper(env, rl_device, env_params.get("clip_observations", math.inf),
                               env_params.get("clip_actions", math.inf), env_params.get("obs_groups"),
                               env_params.get("concate_obs_groups", True))
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: RlGamesGpuEnv(config_name, num_actors, **kw))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: env})
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = args.checkpoint
    agent_cfg["params"]["config"]["num_actors"] = 1
    runner = Runner()
    runner.load(agent_cfg)
    agent = runner.create_player()
    agent.restore(args.checkpoint)
    agent.reset()

    uenv = env.unwrapped
    hand = uenv.hand
    names = list(uenv.cfg.actuated_joint_names)  # URDF names, as the stack's adapter wants
    idx = [hand.joint_names.index(n) for n in names]
    lower = uenv.hand_dof_lower_limits[0, idx].cpu().numpy().astype(float)  # the real hand's limits (robot config)
    upper = uenv.hand_dof_upper_limits[0, idx].cpu().numpy().astype(float)
    dt = uenv.physics_dt
    max_step, home_step = np.deg2rad(args.max_speed) * dt, np.deg2rad(args.home_speed) * dt
    print(f"[stream] policy {args.checkpoint}")
    print(f"[stream] motor cap of the run {run_cap:g} deg/s; physics dt {dt:.5f} s ({1 / dt:.0f} Hz targets);"
          f" step cap {args.max_speed:g} deg/s; moves to the sim pose at {args.home_speed:g} deg/s")

    # sim joints after every physics step (decimation steps per policy step), each with its own index
    frames, next_index, video = [], iter(range(1 << 62)).__next__, None
    scene_update = uenv.scene.update

    def update_and_record(dt):
        scene_update(dt)
        index = next_index()
        frames.append((index, hand.data.joint_pos[0, idx].cpu().numpy().astype(float)))
        if video is not None and uenv._sim_step_counter % env_cfg.sim.render_interval == 0:
            grab_render(index)  # this physics step was rendered

    def grab_render(index):
        out = camera.data.output
        mask = torch.isfinite(out["distance_to_image_plane"][0, ..., 0])  # the hand and the cube (the ground is hidden)
        video.add_render(index, out["rgb"][0].cpu().numpy(), mask.cpu().numpy())

    def render_now():
        """--video: render the sim as it is now (after a reset, or at the start); returns the render's index."""
        index = next_index()
        uenv.sim.render()
        camera.update(0.0, force_recompute=True)
        grab_render(index)
        return index

    uenv.scene.update = update_and_record

    def sim_pose():
        return hand.data.joint_pos[0, idx].cpu().numpy().astype(float)

    def keep_window_alive():
        if uenv.sim.has_gui():
            uenv.sim.render()  # draws only, no physics step

    # ROS
    link = HandLink(args.ns, names, args.send)
    executor = SingleThreadedExecutor()
    executor.add_node(link)
    threading.Thread(target=executor.spin, daemon=True).start()
    print(f"[stream] ROS network '{args.ros}' (domain {os.environ.get('ROS_DOMAIN_ID')}); targets on {link.target_topic}"
          + ("" if args.send else "  -- DRY RUN: nothing is sent"))

    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
    _ = agent.get_batch_size(obs, 1)
    if agent.is_rnn:
        agent.init_rnn()
    start = sim_pose()

    start_index = None
    if args.video:
        camera = uenv.overlay_camera
        root_pos, root_quat = hand.data.root_pos_w[0].cpu().numpy(), hand.data.root_quat_w[0].cpu().numpy()
        cam_pos, cam_quat = overlay.camera_in_world(R_cam_root, t_cam_root, root_pos, root_quat)
        # Isaac cannot render the calibration's principal point (nor fx != fy): it renders with the principal point
        # in the image centre and one focal length. Each render is warped onto the calibration (exact for a pinhole).
        K_render = camera.data.intrinsic_matrices[0].cpu().numpy().astype(float)
        K_render[:2, 2] -= 0.5  # Isaac Lab counts pixels from their edge, OpenCV from their centre
        correction = overlay.render_correction(K, K_render)
        shift = K[:2, 2] - K_render[:2, 2]
        print(f"[stream] the sim camera renders with its centre at ({K_render[0, 2]:.1f}, {K_render[1, 2]:.1f}) px, the"
              f" calibration has ({K[0, 2]:.1f}, {K[1, 2]:.1f}) px: renders are moved by ({shift[0]:+.1f}, {shift[1]:+.1f}) px")
        ground = uenv.sim.stage.GetPrimAtPath("/World/ground")
        if ground.IsValid():
            UsdGeom.Imageable(ground).MakeInvisible()  # not drawn, still collides: only the hand and the cube are drawn
        # Isaac Lab's TiledCamera (unlike Camera) writes new poses to Fabric only, which the renderer does not read
        camera._view._sync_usd_on_fabric_write = True
        camera.set_world_poses(torch.tensor(np.array([cam_pos]), dtype=torch.float32, device=uenv.device),
                               torch.tensor(np.array([cam_quat]), dtype=torch.float32, device=uenv.device), convention="ros")
        if hasattr(uenv, "goal_markers"):
            uenv.goal_markers.set_visibility(False)  # the floating target cube is not part of the hand
        for _ in range(20):  # let the renderer settle at the new pose
            uenv.sim.render()

    run_law = None
    if args.send:
        time.sleep(LISTEN_S)
        deadline = time.monotonic() + WAIT_S
        while link.problems() and time.monotonic() < deadline:
            keep_window_alive()
            time.sleep(0.1)
        problems = link.problems()
        if problems:
            print("[stream] cannot start:\n  - " + "\n  - ".join(problems))
            return 1
        first = link.measured()
        run_law = link.law
        print(f"[stream] the hand is ready (law '{run_law}'). It will move to the sim's start pose at"
              f" {args.home_speed:g} deg/s (largest move {np.rad2deg(np.abs(start - first).max()):.0f} deg),"
              " then copy the sim. Ctrl+C stops; the hand then holds the last target.")
        try:
            answer = input("Start? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("[stream] not started")
            return 0
    else:
        first = link.measured()
        first = start if first is None else first

    sender = Sender(link, dt, max_step, lower, upper, first, run_law)
    episodes, t_start, next_report, last = 0, time.monotonic(), time.monotonic() + 2.0, first
    if args.video:
        video = overlay.OverlayVideo(
            base + ".mp4", width, height, K, dist, VIDEO_FPS, args.alpha, feed.latest, lambda: sender.sent_index,
            lambda: [f"{time.monotonic() - t_start:5.1f} s   episode {episodes + 1}", "orange: sim    image: real"],
            correction)
        start_index = render_now()
    sender.start()
    if video is not None:
        video.start()
    try:
        for f in ramp(first, start, home_step):
            if not sender.feed(f, RAMP, keep_window_alive, start_index):
                break
        last = start
        while simulation_app.is_running() and not sender.halt.is_set():
            frames.clear()
            with torch.inference_mode():
                obs = agent.obs_to_torch(obs)
                actions = agent.get_action(obs, is_deterministic=agent.is_deterministic)
                obs, _, dones, _ = env.step(actions)
                if len(dones) > 0 and agent.is_rnn and agent.states is not None:
                    for s in agent.states:
                        s[:, dones, :] = 0.0
            for i, f in frames:
                if not sender.feed(f, STREAM, keep_window_alive, i):
                    break
                last = f
            if bool(uenv.reset_buf[0]):  # the sim reset the episode: its hand jumped to a new pose
                episodes += 1
                new = sim_pose()
                new_index = render_now() if video is not None else None
                print(f"[stream] sim reset (episode {episodes + 1}): the hand moves to the new pose"
                      f" ({np.rad2deg(np.abs(new - last).max()):.0f} deg) while the sim waits")
                for f in ramp(last, new, home_step):
                    if not sender.feed(f, RAMP, keep_window_alive, new_index):
                        break
                last = new
            now = time.monotonic()
            if now >= next_report:
                next_report = now + 2.0
                line = f"[stream] {now - t_start:6.1f} s | episode {episodes + 1} | sim late {sender.holds} ticks"
                if sender.log_real and np.all(np.isfinite(sender.log_real[-1])):
                    err = np.rad2deg(np.abs(sender.log_real[-1] - sender.log_target[-1]))
                    line += f" | real to target: max {err.max():.1f} deg ({names[int(err.argmax())]})"
                print(line, flush=True)
            if args.duration is not None and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        print("[stream] Ctrl+C")
    sender.halt.set()
    sender.join(timeout=1.0)
    if sender.reason:
        print(f"[stream] STOPPED: {sender.reason}. The hand holds the last target.")
    meta = {"checkpoint": args.checkpoint, "task": args.task, "send": args.send, "ros": args.ros, "ns": args.ns,
            "dt": dt, "run_motor_cap_deg_s": run_cap, "max_speed_deg_s": args.max_speed,
            "home_speed_deg_s": args.home_speed, "episodes": episodes + 1, "late_ticks": sender.late,
            "hold_ticks": sender.holds, "stop_reason": sender.reason, "kinds": "0 stream, 1 move to the sim pose, 2 hold"}
    path = save_log(sender, names, meta, base)
    print(f"[stream] {len(sender.log_t)} targets in {sender.log_t[-1] if sender.log_t else 0:.1f} s;"
          f" sim late {sender.holds} ticks, sender late {sender.late} ticks; saved {path}")
    if video is not None:
        saved = video.close()
        print(f"[stream] video: {video.frames} frames at {VIDEO_FPS} fps ({video.no_real} without a real image)"
              + (f"; saved {video.path}" if saved else "; NOT saved (ffmpeg failed)"))
    if args.video:
        feed_executor.shutdown()
        feed.destroy_node()
    executor.shutdown()
    link.destroy_node()
    rclpy.shutdown()
    return 1 if sender.reason else 0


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
