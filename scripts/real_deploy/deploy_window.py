#!/usr/bin/env python3
"""Run a trained MASA policy on the real hand, with a window that shows the real and the target cube.

    jazzy                                                     # ROS 2, robot computer's network
    ~/deploy_venv/bin/python3 scripts/real_deploy/deploy_window.py          # dry run: nothing is sent to the hand
    ~/deploy_venv/bin/python3 scripts/real_deploy/deploy_window.py --send   # the hand moves when RUN or HOME is clicked

Not inside the Isaac conda env: ROS 2 needs the system Python. ~/deploy_venv is the system Python plus
PyTorch (python3 -m venv --system-site-packages ~/deploy_venv, then pip install torch). Also needed:
  * the hand's control stack, with torque on and a law that follows targets (not 'compliant');
  * the frame adapter:  ros2 run robot_hand urdf_target_adapter --ros-args -p config_file_path:=<robot.yaml>
  * the cube tracker:   ros2 launch cube_perception perception.launch.py   (also in a `jazzy` terminal)
  * exported policies:  export_policy.py
  * ffmpeg, for the camera video of each run (<run>.mp4 next to <run>.npz); without it there is no video

STOP (button, Space or Esc) holds the last target. TORQUE OFF makes the hand limp.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

from policy_core import (
    POLICY_DIR, WORKSPACE, HandPolicy, policy_files, quat_to_matrix, random_goal, rotation_distance, turned_goal,
)  # fmt: skip

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Bool
    from std_srvs.srv import SetBool
    from tf2_msgs.msg import TFMessage
    from vision_msgs.msg import Detection3DArray
except ImportError as e:
    sys.exit(f"{e}. Run `jazzy` first and use the system Python, not the Isaac conda env.")

from PyQt5.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPolygonF, QTransform
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)  # fmt: skip

FACES = os.path.join(WORKSPACE, "Sim2realhandnode", "cube_perception", "config", "cube_faces.json")
RUN_DIR = os.path.join(POLICY_DIR, "runs")
VIDEO_FPS = 30  # the camera gives 60; every second image is enough to watch a run
OBJECT = "cube"  # the tracker's name of the object
HAND_FRAME = "hand_root"

# --- stop and readiness limits
JOINTS_STALE_S = 0.15  # 3 policy steps
CUBE_LOST_S = 0.5  # since the cube was last measured (the tracker holds a pose for 0.2 s)
LAW_STALE_S = 0.5  # the controller publishes its state every tick
CUBE_MAX_DIST_M = 0.12  # from the in-hand point; the sim allows 0.24, training stayed within about 0.05
CUBE_START_DIST_M = 0.06  # to start: a cube on the open fingers is at about 0.04, on the palm at 0.09
HOME_SPEED_DEG_S = 30.0
EASY_TURN_DEG = 90.0

# --- loop rate. The loop must give 60 targets per second: the speed cap is per tick, so a slower loop
# also moves the hand slower than in training.
LATE_TICK_S = 0.025  # a longer gap between two ticks counts as late (normal: 0.0167)
GAP_WARN_S = 0.050  # shown in red: a gap of a whole policy step
LOOP_WARN_HZ = 57.0  # shown in red below this
LOOP_STOP_HZ = 50.0  # the run stops if the rate stays below this ...
LOOP_STOP_S = 1.0  # ... for this long (set LOOP_STOP_HZ to 0 to switch the stop off)


class RateMeter:
    """Events per second over the last second, with the gap since the previous event."""

    def __init__(self):
        self.times = deque()

    def add(self, now):
        gap = now - self.times[-1] if self.times else 0.0
        self.times.append(now)
        return gap

    def hz(self, now):
        while self.times and now - self.times[0] > 1.0:
            self.times.popleft()
        n = len(self.times)
        return (n - 1) / (now - self.times[0]) if n > 1 and now > self.times[0] else 0.0


class RunLog:
    """One run: 60 Hz targets and measured joints, 20 Hz observations, actions and cube poses."""

    def __init__(self, policy_name, joints, sent):
        self.t0 = time.monotonic()
        self.name = time.strftime("%Y-%m-%d_%H-%M-%S") + f"_{policy_name}" + ("" if sent else "_dry")
        self.joints, self.sent = list(joints), sent
        self.ticks, self.steps = [], []

    def save(self, reason, successes, loop):
        """In its own thread, so the control loop does not wait for the disk."""
        threading.Thread(target=self._write, args=(reason, successes, loop)).start()

    def _write(self, reason, successes, loop):
        os.makedirs(RUN_DIR, exist_ok=True)
        out = {"meta": json.dumps({"joint_names": self.joints, "sent": self.sent, "stopped": reason,
                                   "successes": successes, **loop})}
        for rows, keys in ((self.ticks, ("tick_t", "target", "joint_pos", "joint_vel")),
                           (self.steps, ("step_t", "obs", "action", "cube_pos_root", "cube_quat_root", "goal_env",
                                         "loop_hz", "cube_hz", "joint_hz", "policy_ms"))):
            for i, key in enumerate(keys):
                out[key] = np.array([r[i] for r in rows])
        np.savez_compressed(os.path.join(RUN_DIR, self.name + ".npz"), **out)


class VideoRecorder:
    """The camera images of one run, as <run>.mp4 next to the run's .npz, with the REAL and TARGET cube
    views of the window in the top left corner.

    Video time is run time (step_t and tick_t in the .npz): frame i is the first image after i / VIDEO_FPS s,
    repeated if no new image came. ffmpeg encodes in its own process at low priority, so the 60 Hz loop
    does not wait for it.
    """

    def __init__(self):
        self.ffmpeg = shutil.which("ffmpeg")
        if self.ffmpeg is None:
            print("Note: ffmpeg is not installed, so the runs have no video (sudo apt install ffmpeg).")
        self.run = None  # [queue, t0, last slot] while recording
        self.faces = load_faces()
        self.cubes = (None, None)  # REAL and TARGET rotations as last drawn by the window (it sets them)

    def start(self, name, t0):
        if self.ffmpeg is None:
            return
        self.run = run = [queue.Queue(), t0, -1]
        threading.Thread(target=self._write, args=(run[0], os.path.join(RUN_DIR, name + ".mp4"))).start()

    def add(self, raw, now):
        """From the camera thread. Never waits: if the encoder is 2 s behind, images are left out."""
        run = self.run
        if run is None:
            return
        q, t0, last = run
        slot = int((now - t0) * VIDEO_FPS)
        if slot <= last or q.qsize() > 2 * VIDEO_FPS:
            return
        run[2] = slot
        q.put((raw, slot, self.cubes))

    def stop(self):
        run, self.run = self.run, None
        if run is not None:
            run[0].put(None)  # the writer encodes what is queued, then closes the file

    def _write(self, q, path):
        proc, size, written, failed = None, None, 0, False
        cubes = panels = None
        while (item := q.get()) is not None:
            if failed:
                continue
            raw, slot, new_cubes = item
            msg = deserialize_message(raw, Image)
            fmt = {"rgb8": "rgb24", "bgr8": "bgr24"}.get(msg.encoding)
            if fmt is None or size not in (None, (msg.width, msg.height, fmt)):
                continue
            if proc is None:
                size = (msg.width, msg.height, fmt)
                os.makedirs(RUN_DIR, exist_ok=True)
                proc = subprocess.Popen(
                    ["nice", "-n", "10", "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt,
                     "-s", f"{msg.width}x{msg.height}", "-r", str(VIDEO_FPS), "-i", "-", "-c:v", "libx264",
                     "-preset", "veryfast", "-threads", "2", "-pix_fmt", "yuv420p", path],
                    stdin=subprocess.PIPE)
            image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
            image = image.reshape(msg.height, msg.width, 3).copy()
            if new_cubes is not cubes:  # the window gives new ones 20 times per second
                cubes, panels = new_cubes, self._panels(new_cubes, msg.height * 3 // 8)
                panels = panels[:, :, ::-1] if fmt == "bgr24" else panels
            image[:panels.shape[0], :panels.shape[1]] = panels
            data = image.tobytes()
            try:
                for _ in range(written, slot + 1):
                    proc.stdin.write(data)
                written = slot + 1
            except OSError:  # ffmpeg stopped (its error is in the terminal); empty the queue
                failed = True
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.wait()

    def _panels(self, cubes, side):
        """REAL and TARGET side by side, as in the window: an RGB array of side x (2 side + 4)."""
        img = QImage(2 * side + 4, side, QImage.Format_RGB888)
        img.fill(QColor("#101214"))
        p = QPainter(img)
        for i, (title, rot, empty) in enumerate((("REAL", cubes[0], "the cube is not tracked"),
                                                 ("TARGET", cubes[1], "no target"))):
            p.save()
            p.translate(i * (side + 4), 0)
            CubeView.draw(p, side, side, title, self.faces, rot, empty)
            p.restore()
        p.end()
        bits = img.constBits()
        bits.setsize(img.sizeInBytes())
        return np.frombuffer(bits, np.uint8).reshape(side, img.bytesPerLine())[:, :img.width() * 3] \
            .reshape(side, img.width(), 3).copy()


class DeployNode(Node):
    """Measured state in, joint targets out at 60 Hz. The window calls the public methods.

    mode: idle | homing | running | success (target reached, waiting for a click)
    """

    def __init__(self, send, ns="/robot_hand", policy="v160"):
        super().__init__("masa_deploy")
        self.send, self.ns = send, ns
        self.lock = threading.RLock()
        self.rng = np.random.default_rng()
        self.files = policy_files()
        if not self.files:
            raise FileNotFoundError(f"no exported policy in {POLICY_DIR}: run export_policy.py")
        self.mode, self.message = "idle", "ready"
        self.auto_next, self.target_kind = False, "easy"
        self.goal, self.successes, self.log = None, 0, None
        self.video = VideoRecorder()
        self.tick_count = 0
        self.loop, self.cube_rate, self.joint_rate = RateMeter(), RateMeter(), RateMeter()
        # this run: late ticks, longest gap (s), since when the loop is too slow, policy step time (ms)
        self.late_ticks, self.longest_gap, self.slow_since = 0, 0.0, None
        self.policy_ms, self.policy_ms_max = 0.0, 0.0
        # measured state; times are arrival times on this computer's own clock
        self.joint_pos = self.joint_vel = None
        self.joint_time, self._joint_stamp = -1e9, None
        self.cube_pos = self.cube_quat = None  # hand_root, (w, x, y, z)
        self.cube_time = -1e9  # last time it was measured, not held
        self.torque, self.law, self.law_time, self.run_law = None, None, -1e9, None
        self.cam_rot = self.cam_pos = None  # hand_root in the camera frame
        self.load_policy(policy if policy in self.files else next(iter(self.files)))

        self.target_topic = f"{ns}/target_joint_states_urdf"
        # without --send there is no publisher and no service client, so nothing can reach the hand
        self.pub = self.create_publisher(JointState, self.target_topic, 10) if send else None
        self.torque_client = self.create_client(SetBool, f"{ns}/set_global_torque") if send else None
        self.create_subscription(JointState, f"{ns}/joint_states_urdf", self._on_joints, 1)
        self.create_subscription(JointState, f"{ns}/controller_state", self._on_controller, 1)
        self.create_subscription(
            Bool, f"{ns}/torque_enabled", self._on_torque,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Detection3DArray, "/object_tracker/poses", self._on_poses, 1)
        self.create_subscription(TFMessage, "/tf", self._on_tf, 20)
        self.create_timer(self.policy.dt, self._tick)

    # ------------------------------------------------------------ input
    def _on_joints(self, msg):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self._joint_stamp:
            return  # an old measurement sent again
        at = {n: i for i, n in enumerate(msg.name)}
        try:
            idx = [at[n] for n in self.policy.joints]
            pos = np.array([msg.position[i] for i in idx])
        except (KeyError, IndexError):
            return
        if not np.all(np.isfinite(pos)):
            return
        vel = np.array([msg.velocity[i] for i in idx]) if len(msg.velocity) == len(msg.name) else np.full(len(idx), np.nan)
        with self.lock:
            self.joint_pos, self.joint_vel = pos, vel
            self.joint_time, self._joint_stamp = time.monotonic(), stamp
            self.joint_rate.add(self.joint_time)

    def _on_controller(self, msg):
        self.law, self.law_time = msg.header.frame_id, time.monotonic()

    def _on_torque(self, msg):
        self.torque = msg.data

    def _on_poses(self, msg):
        for det in msg.detections:
            if det.id == OBJECT and msg.header.frame_id == HAND_FRAME:
                p, q = det.results[0].pose.pose.position, det.results[0].pose.pose.orientation
                with self.lock:
                    self.cube_pos, self.cube_quat = np.array([p.x, p.y, p.z]), np.array([q.w, q.x, q.y, q.z])
                    if det.results[0].hypothesis.score > 0.9:
                        self.cube_time = time.monotonic()
                        self.cube_rate.add(self.cube_time)

    def _on_tf(self, msg):
        for tf in msg.transforms:
            if tf.child_frame_id == HAND_FRAME:
                r, t = tf.transform.rotation, tf.transform.translation
                with self.lock:
                    self.cam_rot, self.cam_pos = quat_to_matrix([r.w, r.x, r.y, r.z]), np.array([t.x, t.y, t.z])

    # ------------------------------------------------------------ checks
    def cube_seen(self, now):
        return self.cube_pos is not None and now - self.cube_time <= CUBE_LOST_S

    def problems(self, cube=True):
        """Why RUN (or, with cube=False, HOME) is refused now. Empty list: ready."""
        now, out = time.monotonic(), []
        if now - self.joint_time > JOINTS_STALE_S:
            out.append("no fresh joint states of all 21 joints: is the stack running?")
        if cube:
            if not self.cube_seen(now):
                out.append("the cube is not tracked")
            elif self.cube_distance() > CUBE_START_DIST_M:
                out.append(f"the cube is {self.cube_distance() * 100:.1f} cm from the in-hand point"
                           f" (at most {CUBE_START_DIST_M * 100:.0f}): put it on the fingers")
        if self.send:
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

    def _stop_reason(self, now, cube):
        if now - self.joint_time > JOINTS_STALE_S:
            return "joint states stopped"
        if cube and not self.cube_seen(now):
            return "the cube is lost"
        if cube and self.cube_distance() > CUBE_MAX_DIST_M:
            return f"the cube is {self.cube_distance() * 100:.0f} cm from the in-hand point"
        if self.send:
            if self.torque is not True:
                return "torque went off"
            if now - self.law_time > LAW_STALE_S:
                return "the controller stopped"
            if self.law != self.run_law:
                return f"the law changed to {self.law}"
        return None

    def cube_distance(self):
        return self.policy.cube_distance(self.policy.frame.pos_to_env(self.cube_pos))

    def rotation_error(self):
        """Angle between the cube and the target (rad), or None."""
        if self.cube_quat is None or self.goal is None:
            return None
        return rotation_distance(self.policy.frame.quat_to_env(self.cube_quat), self.goal)

    # ------------------------------------------------------------ commands (called by the window)
    def load_policy(self, name):
        with self.lock:
            if self.mode != "idle":
                return
            self.policy, self.policy_name = HandPolicy(self.files[name]), name

    def new_target(self):
        with self.lock:
            if self.target_kind == "easy":
                if self.cube_quat is None:
                    self.message = "no cube yet: the easy target needs its orientation"
                    return False
                turn = np.deg2rad(EASY_TURN_DEG) * self.rng.choice([-1.0, 1.0])
                self.goal = turned_goal(self.policy.frame.quat_to_env(self.cube_quat), turn)
            else:
                self.goal = random_goal(self.rng)
            self.policy.goal = self.goal
            return True

    def run(self):
        with self.lock:
            if self.mode not in ("idle", "success"):
                return
            problems = self.problems()
            if problems:
                self.message = "RUN refused: " + "; ".join(problems)
                return
            self.run_law = self.law
            reached = self.goal is not None and self.rotation_error() <= self.policy.meta["success_tolerance"]
            if (self.goal is None or reached) and not self.new_target():
                return
            self.policy.goal = self.goal
            if self.mode == "idle":  # a new run starts at the measured joints; a continued one goes on
                self.policy.reset(self.joint_pos)
                self.successes, self.tick_count = 0, 0
                self.late_ticks, self.longest_gap, self.slow_since, self.policy_ms_max = 0, 0.0, None, 0.0
                self.log = RunLog(self.policy_name, self.policy.joints, self.send)
                self.video.start(self.log.name, self.log.t0)
            self.tick_count -= self.tick_count % self.policy.decimation  # begin with a policy step
            self.mode, self.message = "running", "running"

    def home(self):
        """Slowly to the open hand (all joints 0), the pose the sim's episodes start from."""
        with self.lock:
            if self.mode != "idle" or not self.send:
                return
            problems = self.problems(cube=False)
            if problems:
                self.message = "HOME refused: " + "; ".join(problems)
                return
            self.run_law = self.law
            self.home_target = np.clip(self.joint_pos, self.policy.lower, self.policy.upper)
            self.mode, self.message = "homing", "moving to the open hand"

    def stop(self, reason="stopped by you"):
        with self.lock:
            if self.mode == "idle":
                return
            if self.log is not None:
                self.video.stop()
                self.log.save(reason, self.successes, {"late_ticks": self.late_ticks,
                                                       "longest_gap_ms": self.longest_gap * 1e3,
                                                       "policy_ms_max": self.policy_ms_max})
                self.log = None
            holds = " The hand holds its last target." if self.send and "torque" not in reason else ""
            self.mode, self.message = "idle", f"STOPPED: {reason}.{holds}"

    def stop_by_user(self):
        self.stop()

    def torque_off(self):
        self.stop("torque off")
        if self.torque_client is not None:
            self.torque_client.call_async(SetBool.Request(data=False))

    # ------------------------------------------------------------ 60 Hz loop
    def _tick(self):
        now = time.monotonic()
        with self.lock:
            gap = self.loop.add(now)
            if self.mode == "running":
                self.late_ticks += gap > LATE_TICK_S
                self.longest_gap = max(self.longest_gap, gap)
                self._run_tick(now)
            elif self.mode == "homing":
                self._home_tick(now)
            elif self.mode == "success":
                # still watched while paused: after a torque drop or a law change the hand may have
                # moved, so the next RUN must start at the measured joints again
                reason = self._stop_reason(now, cube=False)
                if reason:
                    self.stop(reason)

    def _too_slow(self, now):
        """The reason to stop if the loop stays too slow, else None."""
        hz = self.loop.hz(now)
        if hz >= LOOP_STOP_HZ:
            self.slow_since = None
        elif self.slow_since is None:
            self.slow_since = now
        elif now - self.slow_since > LOOP_STOP_S:
            return f"the loop is too slow: {hz:.0f} Hz"
        return None

    def _run_tick(self, now):
        reason = self._stop_reason(now, cube=True) or self._too_slow(now)
        if reason:
            self.stop(reason)
            return
        p = self.policy
        if self.tick_count % p.decimation == 0:
            # as in the sim: first the success check, then the observation with the (new) target
            if self.rotation_error() <= p.meta["success_tolerance"]:
                self.successes += 1
                if not self.auto_next:
                    self.mode, self.message = "success", "TARGET REACHED. Click RUN to go on with a new target."
                    return
                self.new_target()
            start = time.perf_counter()
            obs = p.step_policy(self.joint_pos, self.cube_pos, self.cube_quat)
            self.policy_ms = (time.perf_counter() - start) * 1e3
            self.policy_ms_max = max(self.policy_ms_max, self.policy_ms)
            self.log.steps.append((now - self.log.t0, obs, p.action, self.cube_pos, self.cube_quat, self.goal,
                                   self.loop.hz(now), self.cube_rate.hz(now), self.joint_rate.hz(now), self.policy_ms))
        target = p.step_target()
        self.tick_count += 1
        if not np.all(np.isfinite(target)):
            self.stop("the policy gave a target that is not a number")
            return
        self.log.ticks.append((now - self.log.t0, target.copy(), self.joint_pos, self.joint_vel))
        self._publish(target)

    def _home_tick(self, now):
        reason = self._stop_reason(now, cube=False)
        if reason:
            self.stop(reason)
            return
        # every joint arrives at the same time
        largest = np.abs(self.home_target).max()
        step = np.deg2rad(HOME_SPEED_DEG_S) * self.policy.dt
        self.home_target = self.home_target * max(0.0, 1.0 - step / largest) if largest > 0 else self.home_target
        self._publish(self.home_target)
        if np.abs(self.home_target).max() == 0.0:
            self.mode, self.message = "idle", "HOME: the hand is open. Put the cube on the fingers."

    def _publish(self, target):
        if self.pub is None:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.policy.joints
        msg.position = target.tolist()
        self.pub.publish(msg)


class ViewNode(Node):
    """Keeps the newest camera image. Own thread, and not decoded until the window draws it."""

    def __init__(self, topic, video):
        super().__init__("masa_deploy_view")
        self.raw, self.time, self.video = None, -1e9, video
        self.create_subscription(Image, topic, self._on_image, qos_profile_sensor_data, raw=True)

    def _on_image(self, raw):
        self.raw, self.time = raw, time.monotonic()
        self.video.add(raw, self.time)


# ---------------------------------------------------------------- window
FACE_COLORS = {1: "#d24b4b", 2: "#3f9b57", 3: "#3d6fc6", 4: "#e0b62e", 5: "#8b5cc0", 6: "#e6e6e6"}


def load_faces(path=FACES):
    """[(tag id, corners 4x3 (top-left first, clockwise), normal, centre)], cube frame, metres."""
    with open(path) as f:
        faces = json.load(f)["faces"].values()
    out = []
    for face in faces:
        r = np.array(face["R_cube_marker"])
        right, up, normal = r[:, 0], r[:, 1], r[:, 2]
        centre, h = 0.025 * normal, 0.025
        corners = np.array([centre + h * (a * right + b * up) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
        out.append((int(face["id"]), corners, normal, centre))
    return out


class CubeView(QWidget):
    """Draws a cube with the real cube's tag numbers. The small triangle points to the tag's top."""

    def __init__(self, title, faces):
        super().__init__()
        self.title, self.faces, self.rot, self.empty = title, faces, None, ""
        self.setMinimumSize(300, 300)

    def show_cube(self, rot, empty=""):
        self.rot, self.empty = rot, empty
        self.update()

    def paintEvent(self, _):
        self.draw(QPainter(self), self.width(), self.height(), self.title, self.faces, self.rot, self.empty)

    @staticmethod
    def draw(p, w, h, title, faces, rot, empty=""):
        """On any QPainter, in the rectangle (0, 0, w, h). Also used for the run videos, off the window thread."""
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(QRectF(0, 0, w, h), QColor("#1f2328"))
        p.setPen(QColor("white"))
        p.setFont(QFont("Sans", 13, QFont.Bold))
        p.drawText(12, 26, title)
        if rot is None:
            p.setFont(QFont("Sans", 11))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, empty)
            return
        depth = np.array([0, 0, 0.22])
        scale = 0.44 * min(w, h) * depth[2] / 0.0433  # 0.0433 m: centre to corner
        unit = QPolygonF([QPointF(0, 0), QPointF(100, 0), QPointF(100, 100), QPointF(0, 100)])
        for tag, corners, normal, centre in faces:
            to_face = rot @ centre + depth
            facing = -np.dot(rot @ normal, to_face) / np.linalg.norm(to_face)
            if facing <= 0:
                continue  # turned away
            pts = corners @ rot.T + depth
            quad = QPolygonF([QPointF(w / 2 + scale * x / z, h / 2 + scale * y / z)
                              for x, y, z in pts])
            color = QColor(FACE_COLORS.get(tag, "#999999"))
            p.setBrush(color)
            p.setPen(QColor("#101214"))
            p.drawPolygon(quad)
            to_quad = QTransform()
            if facing < 0.2 or not QTransform.quadToQuad(unit, quad, to_quad):
                continue  # too flat to read the number
            p.save()
            p.setTransform(to_quad, True)  # on top of the painter's own offset (a video panel's place)
            ink = QColor("#101214") if color.lightness() > 120 else QColor("white")
            p.setPen(ink)
            font = QFont("Sans", weight=QFont.Bold)
            font.setPixelSize(52)
            p.setFont(font)
            p.drawText(QRectF(0, 6, 100, 94), Qt.AlignCenter, str(tag))
            p.setBrush(ink)
            p.drawPolygon(QPolygonF([QPointF(50, 5), QPointF(42, 18), QPointF(58, 18)]))
            p.restore()


class ImageView(QWidget):
    def __init__(self, title):
        super().__init__()
        self.title, self.image = title, None
        self.setMinimumSize(420, 300)

    def show_image(self, image):
        self.image = image
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1f2328"))
        p.setPen(QColor("white"))
        if self.image is None:
            p.setFont(QFont("Sans", 11))
            p.drawText(self.rect(), Qt.AlignCenter, "no camera image")
        else:
            img = self.image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            p.drawImage((self.width() - img.width()) // 2, (self.height() - img.height()) // 2, img)
        p.setFont(QFont("Sans", 13, QFont.Bold))
        p.drawText(12, 26, self.title)


# If the camera's pose is not known: looking along the fingers and 50 deg down (hand_root axes).
DEFAULT_VIEW = np.array([[1, 0, 0], [0, -np.sin(np.deg2rad(50)), -np.cos(np.deg2rad(50))],
                         [0, np.cos(np.deg2rad(50)), -np.sin(np.deg2rad(50))]])


def view_rotation(cam_rot, cam_pos, cube_pos):
    """Rotation hand_root -> drawing. From the camera's place, turned to look straight at the cube."""
    if cam_rot is None:
        return DEFAULT_VIEW
    d = cam_rot @ cube_pos + cam_pos
    d = d / np.linalg.norm(d)
    v, c = np.cross(d, [0, 0, 1]), d[2]
    if c < -0.99:
        return cam_rot
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3) + k + k @ k / (1 + c)) @ cam_rot


class Window(QWidget):
    def __init__(self, node: DeployNode, view: ViewNode):
        super().__init__()
        self.node, self.view, self._shown = node, view, None
        self.setWindowTitle("MASA hand: run a policy")
        faces = load_faces()

        self.banner = QLabel(alignment=Qt.AlignCenter)
        self.banner.setText("SENDING TO THE REAL HAND" if node.send else "DRY RUN: nothing is sent to the hand")
        self.banner.setStyleSheet("padding:6px; font-weight:bold; color:%s; background:%s" %
                                  (("white", "#b3261e") if node.send else ("#1f2328", "#e0b62e")))
        self.policies = QComboBox()
        self.policies.addItems(list(node.files))
        self.policies.setCurrentText(node.policy_name)
        self.policies.currentTextChanged.connect(self.choose_policy)
        self.kinds = QComboBox()
        self.kinds.addItem(f"easy target: {EASY_TURN_DEG:g} deg turn about vertical", "easy")
        self.kinds.addItem("random target (as in training)", "random")
        self.kinds.currentIndexChanged.connect(lambda: setattr(node, "target_kind", self.kinds.currentData()))
        self.auto = QCheckBox("automatic next target")
        self.auto.toggled.connect(lambda on: setattr(node, "auto_next", on))
        top = QHBoxLayout()
        for w in (QLabel("policy"), self.policies, self.kinds, self.auto):
            top.addWidget(w)
        top.addStretch(1)

        self.camera = ImageView("CAMERA")
        self.real, self.target = CubeView("REAL", faces), CubeView("TARGET", faces)
        panels = QHBoxLayout()
        panels.addWidget(self.camera, 4)
        panels.addWidget(self.real, 3)
        panels.addWidget(self.target, 3)

        self.numbers = {}
        grid = QGridLayout()
        for i, key in enumerate(("rotation error", "cube (sim frame)", "distance to in-hand point", "successes",
                                 "hand", "tracker", "law", "loop",
                                 "late ticks (this run)", "cube pose rate", "joint rate", "policy step")):
            grid.addWidget(QLabel(key), i // 4 * 2, i % 4)
            self.numbers[key] = QLabel("-")
            self.numbers[key].setStyleSheet("font-size:16px; font-weight:bold")
            grid.addWidget(self.numbers[key], i // 4 * 2 + 1, i % 4)

        self.message = QLabel(wordWrap=True)
        self.message.setStyleSheet("font-size:15px; padding:4px")
        self.message.setMinimumHeight(52)
        self.buttons = {}
        row = QHBoxLayout()
        for text, color, slot in (("HOME", "#4a5563", node.home), ("RUN", "#2e7d45", node.run),
                                  ("STOP (Space)", "#b3261e", node.stop_by_user), ("NEW TARGET", "#4a5563", node.new_target),
                                  ("TORQUE OFF", "#7a1f1a", node.torque_off)):
            b = QPushButton(text)
            b.setStyleSheet("QPushButton {font-size:18px; font-weight:bold; padding:14px; color:white; background:%s}"
                            "QPushButton:disabled {background:#9aa0a6; color:#dddddd}" % color)
            b.clicked.connect(lambda _=False, f=slot: f())
            self.buttons[text] = b
            row.addWidget(b)

        layout = QVBoxLayout(self)
        layout.addWidget(self.banner)
        layout.addLayout(top)
        layout.addLayout(panels, 1)
        layout.addLayout(grid)
        layout.addWidget(self.message)
        layout.addLayout(row)
        # no widget takes the keyboard, so Space always means STOP
        for w in [self.policies, self.kinds, self.auto, *self.buttons.values()]:
            w.setFocusPolicy(Qt.NoFocus)
        QApplication.instance().installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Space, Qt.Key_Escape):
            self.node.stop_by_user()
            return True
        return super().eventFilter(obj, event)

    def choose_policy(self, name):
        self.node.load_policy(name)
        if self.node.goal is not None:
            self.node.policy.goal = self.node.goal

    def closeEvent(self, event):
        self.node.stop("window closed")
        event.accept()

    # ------------------------------------------------------------
    def refresh(self):
        n, now = self.node, time.monotonic()
        with n.lock:
            mode, message, law, torque = n.mode, n.message, n.law, n.torque
            joints_ok, seen = now - n.joint_time <= JOINTS_STALE_S, n.cube_seen(now)
            cube_pos, cube_quat, goal = n.cube_pos, n.cube_quat, n.goal
            cam_rot, cam_pos, frame, error = n.cam_rot, n.cam_pos, n.policy.frame, n.rotation_error()
            dist = n.cube_distance() if seen else None
            problems = n.problems() if mode == "idle" else []
            successes, tolerance = n.successes, n.policy.meta["success_tolerance"]
            loop_hz, cube_hz, joint_hz = n.loop.hz(now), n.cube_rate.hz(now), n.joint_rate.hz(now)
            late, gap, policy_ms, policy_ms_max = n.late_ticks, n.longest_gap, n.policy_ms, n.policy_ms_max
            in_hand = frame.pos_to_root(n.policy.in_hand_pos)

        # both cubes from the same viewpoint
        view = view_rotation(cam_rot, cam_pos, cube_pos if seen else in_hand)
        self.real.show_cube(view @ quat_to_matrix(cube_quat) if seen else None, "the cube is not tracked")
        self.target.show_cube(view @ quat_to_matrix(frame.quat_to_root(goal)) if goal is not None else None,
                              "click NEW TARGET or RUN")
        n.video.cubes = (self.real.rot, self.target.rot)  # the same views go into the run video
        self._show_camera(now)

        text = {
            "rotation error": f"{np.degrees(error):.0f} deg (goal {np.degrees(tolerance):.0f})" if seen and error is not None else "-",
            "cube (sim frame)": "({:.3f}, {:.3f}, {:.3f})".format(*frame.pos_to_env(cube_pos)) if seen else "-",
            "distance to in-hand point": f"{dist * 100:.1f} cm" if dist is not None else "-",
            "successes": str(successes),
            "hand": ("OK" if joints_ok else "no joint states") + (", torque on" if torque else ", torque off"),
            "tracker": "tracking" if seen else "lost",
            "law": (law or "-") if now - n.law_time <= LAW_STALE_S else "not running",
            "loop": f"{loop_hz:.1f} Hz (needs 60)",
            "late ticks (this run)": f"{late}, longest gap {gap * 1e3:.0f} ms",
            "cube pose rate": f"{cube_hz:.0f} Hz",
            "joint rate": f"{joint_hz:.0f} Hz",
            "policy step": f"{policy_ms:.1f} ms (max {policy_ms_max:.1f})",
        }
        bad = {"loop": loop_hz < LOOP_WARN_HZ, "late ticks (this run)": gap > GAP_WARN_S}
        for key, value in text.items():
            self.numbers[key].setText(value)
            style = "font-size:16px; font-weight:bold" + ("; color:#b3261e" if bad.get(key) else "")
            if self.numbers[key].styleSheet() != style:
                self.numbers[key].setStyleSheet(style)
        if mode == "idle" and problems:
            message += "\nRUN is not possible yet: " + "; ".join(problems)
        self.message.setText(message)

        idle = mode == "idle"
        self.policies.setEnabled(idle)
        self.buttons["HOME"].setEnabled(idle and n.send)
        self.buttons["RUN"].setEnabled(mode in ("idle", "success") and not (idle and problems))
        self.buttons["NEW TARGET"].setEnabled(mode != "homing")
        self.buttons["TORQUE OFF"].setEnabled(n.send)

    def _show_camera(self, now):
        raw, t = self.view.raw, self.view.time
        if raw is None or now - t > 1.0:
            if self._shown is not None:
                self.camera.show_image(None)
            self._shown = None
        elif self._shown is None or t - self._shown > 0.1:  # at most 10 images per second
            msg = deserialize_message(raw, Image)
            fmt = {"rgb8": QImage.Format_RGB888, "bgr8": QImage.Format_BGR888}.get(msg.encoding)
            if fmt is not None:
                self.camera.show_image(QImage(bytes(msg.data), msg.width, msg.height, msg.step, fmt).copy())
            self._shown = t


def spin(node):
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def loop():
        try:
            executor.spin()
        except (ExternalShutdownException, KeyboardInterrupt):
            pass

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return executor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--send", action="store_true", help="send targets to the hand (default: dry run)")
    parser.add_argument("--policy", default="v160", help="policy shown first (default v160)")
    parser.add_argument("--ns", default="/robot_hand", help="the hand's ROS namespace")
    parser.add_argument("--image-topic", default="/camera/camera/color/image_raw")
    args = parser.parse_args()
    if not os.environ.get("ROS_DISCOVERY_SERVER"):
        print("Note: ROS_DISCOVERY_SERVER is not set. Run `jazzy` first if the hand is on another computer.")

    rclpy.init()
    node = DeployNode(args.send, args.ns, args.policy)
    view = ViewNode(args.image_topic, node.video)
    app = QApplication(sys.argv[:1])
    window = Window(node, view)
    window.resize(1250, 780)
    window.show()
    executors = [spin(node), spin(view)]
    try:
        app.exec_()
    finally:
        node.stop("window closed")
        for e in executors:
            e.shutdown()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
