"""Run a trained MASA OpenAI policy outside Isaac Sim.

Everything that must match the simulation is in this file:

  * the fingertip positions, from the measured joints and the URDF;
  * the 43-number observation and the network;
  * the target smoothing and the speed cap (60 Hz, three times per policy step).

Frame and units
  hand_root  the cube tracker's frame, and the sim's env frame: the centre of the forearm tag, y to the
             fingertips, z out of the tag (up), x to the little finger. Metres. There is no other frame here.
Quaternions are (w, x, y, z) here, as in Isaac Lab. ROS and scipy use (x, y, z, w).
"""

from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

# One worker thread, also outside the main thread (the policy runs in the ROS thread, where
# torch.set_num_threads does not apply). With the default, a small network waits for its own
# workers: 12 ms per step instead of 1 ms. Must be set before torch is imported; a bigger
# network can use more: OMP_NUM_THREADS=4 ~/deploy_venv/bin/python3 ...
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import torch
except ImportError:
    sys.exit("PyTorch not found: use ~/deploy_venv/bin/python3")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
WORKSPACE = os.path.dirname(REPO)  # holds robot-hand-control-stack and Sim2realhandnode
STACK_PYTHON = os.path.join(WORKSPACE, "robot-hand-control-stack", "robot_hand")
URDF = os.path.join(STACK_PYTHON, "models", "hand_v2_left", "hand_v2_left.urdf")
POLICY_DIR = os.path.join(REPO, "outputs", "real_deploy")

# The forearm tag in the arm_bottom link's frame, as it was added to the sim's USD.
MARKER_LINK = "arm_bottom"
MARKER_POS = np.array([0.016, 0.0, -0.0331])
MARKER_QUAT = np.array([0.0, np.sqrt(0.5), -np.sqrt(0.5), 0.0])


# ---------------------------------------------------------------- quaternions (w, x, y, z)
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=float)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis / np.linalg.norm(axis)])


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_distance(q, goal):
    """Angle between two orientations (rad), as the sim computes it."""
    rel = quat_mul(q, quat_conj(goal))
    return 2.0 * np.arcsin(min(np.linalg.norm(rel[1:]), 1.0))


def random_goal(rng):
    """A target orientation, sampled as in training: about x, then about y."""
    a, b = rng.uniform(-np.pi, np.pi, 2)
    return quat_mul(quat_axis_angle([1, 0, 0], a), quat_axis_angle([0, 1, 0], b))


def turned_goal(cube_quat, angle):
    """The cube's present orientation turned about the vertical axis (an easy target)."""
    goal = quat_mul(quat_axis_angle([0, 0, 1], angle), cube_quat)
    return goal if goal[0] >= 0 else -goal  # the sim's goals all have w >= 0


# ---------------------------------------------------------------- fingertips
class Fingertips:
    """Fingertip link origins in hand_root, from measured joints. Reuses the stack's kinematics."""

    def __init__(self, names, urdf=URDF):
        if STACK_PYTHON not in sys.path:
            sys.path.append(STACK_PYTHON)
        from robot_hand.kinematics.forward import ForwardKinematics
        from robot_hand.kinematics.urdf import RobotModel

        self.fk = ForwardKinematics(RobotModel.from_file(urdf))
        self.names = list(names)
        self.marker_rot = quat_to_matrix(MARKER_QUAT)

    def in_root(self, joints: dict):
        links = self.fk.evaluate(joints, None, MARKER_LINK).links
        tips = np.array([links.position[links.names.index(n)] for n in self.names])
        return (tips - MARKER_POS) @ self.marker_rot


# ---------------------------------------------------------------- policy
def trained_in_hand_root(meta):
    """Was the tag (the sim hand's root link) at the sim's origin, not turned? Up to commit 48a8efd it was not:
    those policies need their inputs in the old sim frame, which this code does not give."""
    return not any(meta["root_pos"]) and list(meta["root_quat"]) == [1.0, 0.0, 0.0, 0.0]


class Network:
    """A policy file (.pt): observation in, action out. It does not matter which RL algorithm made it.

    The file is a TorchScript module: float32 observation (1, obs_dim) -> action (1, 21) in [-1, 1].
    Everything that belongs to the algorithm (input scaling, choosing the action, clipping) is inside it.
    An optional reset() clears its memory (recurrent networks). meta.json in the same file holds the
    task's settings (export_policy.task_settings).
    """

    def __init__(self, path):
        extra = {"meta.json": ""}
        self.module = torch.jit.load(path, map_location="cpu", _extra_files=extra).eval()
        self.meta = json.loads(extra["meta.json"])
        if not trained_in_hand_root(self.meta):
            raise ValueError(f"{os.path.basename(path)} was trained in the old sim frame"
                             f" (tag at {self.meta['root_pos']}, not at the origin)")
        for _ in range(20):  # warm up: PyTorch optimizes the network in its first calls (40 ms once)
            self(np.zeros(self.meta["obs_dim"]))
        self.reset()

    def reset(self):
        if hasattr(self.module, "reset"):
            self.module.reset()

    def __call__(self, obs):
        with torch.inference_mode():
            return self.module(torch.from_numpy(np.asarray(obs, dtype=np.float32))[None])[0].numpy().astype(float)


class HandPolicy:
    """One policy and its state. Per 20 Hz policy step: step_policy(), then step_target() three times.

    reset() must be called first, with the measured joints: the targets start there, so there is no jump.
    """

    def __init__(self, path):
        self.net = Network(path)
        self.meta = m = self.net.meta
        self.joints = list(m["joint_names"])
        self.lower = np.array(m["lower"])
        self.upper = np.array(m["upper"])
        self.dt = m["physics_dt"]
        self.decimation = m["decimation"]
        self.alpha = m["act_moving_average"]
        self.max_step = np.deg2rad(m["motor_max_velocity_deg_s"]) * self.dt
        # trained with the target walk: the sim's walk and motor guard are the real hand's own (pid3 slew
        # and the driver's guard), so the targets go out unguarded, as the sim's policy targets
        self.hand_limits_speed = m.get("joint_target_slew_deg_s", 0.0) > 0
        self.tips = Fingertips(m["fingertip_names"])
        self.in_hand_pos = np.array(m["in_hand_pos"])
        self.goal = np.array([1.0, 0.0, 0.0, 0.0])
        self.reset(np.zeros(len(self.joints)))

    def reset(self, joint_pos):
        self.net.reset()
        self.prev_target = np.clip(np.asarray(joint_pos, dtype=float), self.lower, self.upper)
        self.action = np.zeros(len(self.joints))
        self.cube_quat = None  # sign kept from one step to the next

    # ------------------------------------------------------------ cube
    def keep_sign(self, q):
        """Keeps the cube quaternion's sign continuous (q and -q are the same rotation, but not the
        same network input); the first one has w >= 0, as after a sim reset."""
        flip = q[0] < 0 if self.cube_quat is None else np.dot(q, self.cube_quat) < 0
        self.cube_quat = -q if flip else q
        return self.cube_quat

    def cube_distance(self, cube_pos):
        return float(np.linalg.norm(cube_pos - self.in_hand_pos))

    # ------------------------------------------------------------ control
    def observe(self, joint_pos, cube_pos, cube_quat):
        tips = self.tips.in_root(dict(zip(self.joints, joint_pos)))
        rel = quat_mul(cube_quat, quat_conj(self.goal))
        obs = np.concatenate([tips.ravel(), cube_pos, rel, self.action])
        if len(obs) != self.meta["obs_dim"]:
            raise ValueError(f"this policy needs {self.meta['obs_dim']} inputs, but the observation here has {len(obs)}")
        return obs

    def step_policy(self, joint_pos, cube_pos, cube_quat):
        """20 Hz. Measured joints (rad, self.joints order) and tracker pose -> observation. Sets the action."""
        obs = self.observe(joint_pos, cube_pos, self.keep_sign(cube_quat))
        self.action = self.net(obs)
        return obs

    def step_target(self):
        """60 Hz. Next joint targets (rad): smoothed, inside the limits, under the speed cap."""
        target = 0.5 * (self.action + 1.0) * (self.upper - self.lower) + self.lower
        target = self.alpha * target + (1.0 - self.alpha) * self.prev_target
        step = np.clip(target, self.lower, self.upper) - self.prev_target
        # one factor for the whole hand, as in the sim's _apply_action (only without the target walk)
        overshoot = 1.0 if self.hand_limits_speed else np.abs(step).max() / self.max_step
        self.prev_target = self.prev_target + step / max(overshoot, 1.0)
        return self.prev_target


def policy_files(folder=POLICY_DIR):
    """{'v160': path} of the exported policies, in natural order (v80 before v160). Files that Network
    refuses (trained in the old sim frame) are left out."""
    names = [f[:-3] for f in os.listdir(folder) if f.endswith(".pt")] if os.path.isdir(folder) else []
    natural = lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n)]
    files = {}
    for n in sorted(names, key=natural):
        path = os.path.join(folder, n + ".pt")
        try:
            Network(path)
            files[n] = path
        except ValueError as e:
            print(f"Left out: {e}")
    return files
