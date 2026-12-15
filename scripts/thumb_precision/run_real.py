#!/usr/bin/env python3
"""Thumb-tip placement test on the real MASA hand over ROS 2: the trials of the plan, one after another.

    python scripts/thumb_precision/thumb_core.py      # once: the plan (IK)
    jazzy                                             # ROS 2 on the robot computer's network
    python3 scripts/thumb_precision/run_real.py                                      # dry run: checks, sends nothing
    python3 scripts/thumb_precision/run_real.py --send                               # every trial of the plan
    python3 scripts/thumb_precision/run_real.py --send --targets index_tip --repeats 1   # a short first try

-> outputs/thumb_precision/real_<time>.json (+ .npz), in run_sim.py's format.

--video also records the camera (cube_perception's D435: ros2 launch cube_perception camera.launch.py) as
real_<time>.mp4, with the trial, its phase and the thumb tip to aim point distance on each image. Needs ffmpeg.

Not inside the Isaac conda env: ROS 2 needs the system Python (or ~/deploy_venv). On the robot computer: the
hand's control stack, with torque on and a law that follows targets (not 'compliant'), and the frame adapter:

    ros2 run robot_hand urdf_target_adapter --ros-args -p config_file_path:=<robot.yaml>

Each trial gets run_sim.py's command stream: from the open hand (all joints 0), a straight line in joint space to
the trial's pose at --speed (the joint that moves furthest sets the time, every joint arrives together), with a
stop at the plan's pre-pose (a wait, so the thumb catches up before the final approach), then the pose is held.
--settle s after the arrival, the measured joints (joint_states_urdf) are averaged over --measure s.
Then the hand goes back to the open hand the same way (without the wait) and rests there --rest s. Before the
first trial, it moves from where it is to the open hand. The targets go to /robot_hand/target_joint_states_urdf
(radians, URDF names), as real_hand_pose.py sends them.

The run stops at once if the joint states stop, the torque goes off, or the controller stops or changes its law,
and on Ctrl+C. The hand then holds the last target sent, and the trials measured so far are saved.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thumb_core as core  # noqa: E402

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Bool
except ImportError as e:
    sys.exit(f"{e}. Run `jazzy` first and use the system Python, not the Isaac conda env.")

STATE_TOPIC = "/robot_hand/joint_states_urdf"  # measured pose, radians, URDF names
TARGET_TOPIC = "/robot_hand/target_joint_states_urdf"  # targets, radians, URDF names (read by urdf_target_adapter)
CONTROLLER_TOPIC = "/robot_hand/controller_state"  # published every controller tick; frame_id = active control law
TORQUE_TOPIC = "/robot_hand/torque_enabled"  # latched Bool from the driver
LISTEN_S = 1.0  # listen at least this long before the checks, so that other programs on the topics are seen
WAIT_S = 10.0  # how long to wait for the robot's topics
JOINTS_STALE_S = 0.15  # stop when no new joint state comes for this long (as deploy_window.py)
LAW_STALE_S = 0.5  # the controller publishes its state every tick
IMAGE_TOPIC = "/camera/camera/color/image_raw"  # --video: the D435's colour images (as deploy_window.py)
VIDEO_FPS = 30  # the camera gives 60; every second image is enough to watch a trial


class Stop(Exception):
    """The run must stop at once. The message says why."""


class HandNode(Node):
    """The hand's state in, joint targets out. Without send there is no publisher, so nothing can reach the hand."""

    def __init__(self, joints, send):
        super().__init__("thumb_precision")
        self.joints = list(joints)
        self.q, self.q_time, self._stamp = None, -np.inf, None  # newest measured pose (rad), its arrival time
        self.stamps = deque(maxlen=60)  # time stamps (s) of the last joint states, for their rate
        self.record = None  # while a list: every new pose is added to it as (arrival time, q)
        self.law, self.law_time, self.torque = None, -np.inf, None
        self.pub = self.create_publisher(JointState, TARGET_TOPIC, 10) if send else None
        self.create_subscription(JointState, STATE_TOPIC, self._on_joints, 10)
        self.create_subscription(JointState, CONTROLLER_TOPIC, self._on_controller, 10)
        self.create_subscription(
            Bool, TORQUE_TOPIC, self._on_torque, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )

    def _on_joints(self, msg):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self._stamp:
            return  # an old measurement sent again
        at = {n: i for i, n in enumerate(msg.name)}
        try:
            q = np.array([msg.position[at[n]] for n in self.joints])
        except (KeyError, IndexError):
            return  # not every joint of the plan
        if not np.all(np.isfinite(q)):
            return
        now = time.monotonic()
        self.q, self.q_time, self._stamp = q, now, stamp
        self.stamps.append(stamp[0] + stamp[1] * 1e-9)
        if self.record is not None:
            self.record.append((now, q))

    def _on_controller(self, msg):
        self.law, self.law_time = msg.header.frame_id, time.monotonic()

    def _on_torque(self, msg):
        self.torque = msg.data

    def spin_until(self, t):
        while (left := t - time.monotonic()) > 0:
            rclpy.spin_once(self, timeout_sec=left)

    def state_rate(self):
        """Joint states per second, over the last ones received."""
        t = self.stamps
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def problems(self):
        """Why the hand must not be moved now; empty when it is ready. A target sent while the controller is
        stopped, the torque is off or the law ignores targets is stored, and the hand jumps to it later."""
        now, out = time.monotonic(), []
        if now - self.q_time > JOINTS_STALE_S:
            out.append(f"no fresh joint states of all {len(self.joints)} joints on {STATE_TOPIC}:"
                       " is the stack running?")  # fmt: skip
        if now - self.law_time > LAW_STALE_S:
            out.append(f"nothing on {CONTROLLER_TOPIC}: the controller is not running")
        elif self.law == "compliant":
            out.append("the control law is 'compliant', which ignores targets")
        if self.torque is not True:
            out.append(f"torque is not on ({TORQUE_TOPIC}: {'nothing received' if self.torque is None else 'off'})")
        if self.count_subscribers(TARGET_TOPIC) == 0:
            out.append(f"nobody listens on {TARGET_TOPIC}: start urdf_target_adapter on the robot computer")
        if self.count_publishers(TARGET_TOPIC) > int(self.pub is not None):
            out.append(f"another program publishes on {TARGET_TOPIC}: stop it first")
        return out

    def stop_reason(self, law):
        """Why a run that started with this control law must stop now, or None."""
        now = time.monotonic()
        if now - self.q_time > JOINTS_STALE_S:
            return "the joint states stopped"
        if self.torque is not True:
            return "the torque went off"
        if now - self.law_time > LAW_STALE_S:
            return "the controller stopped"
        if self.law != law:
            return f"the control law changed to '{self.law}'"
        return None

    def publish(self, q):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joints
        msg.position = [float(v) for v in q]
        self.pub.publish(msg)


def to_rgb(msg):
    """An rgb8 or bgr8 Image message as an RGB array (height, width, 3)."""
    image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
    image = image.reshape(msg.height, msg.width, 3)
    return np.ascontiguousarray(image[..., ::-1] if msg.encoding == "bgr8" else image)


class Camera(Node):
    """--video: the camera images of the run as an mp4, with the trial, its phase and the distance from the thumb
    tip to the aim point (forward kinematics of the newest measured joints) written on them.

    Own node and thread, and ffmpeg encodes in its own process at low priority, so the target loop never waits for
    the video (as deploy_window.py). Video time is run time: frame i is the first image after i / VIDEO_FPS s,
    repeated if no new image came.
    """

    def __init__(self, topic, hand, hand_node):
        super().__init__("thumb_precision_camera")
        self.topic, self.hand, self.hand_node = topic, hand, hand_node
        self.raw, self.stamps = None, deque(maxlen=60)  # newest image (serialized), arrival times of the last ones
        self.status = ("", None, [])  # what the images show: title, target or None, [(from time, phase)]
        self.run, self.path = None, None  # run: [queue, start time, last frame] while recording
        self.create_subscription(Image, topic, self._on_image, qos_profile_sensor_data, raw=True)
        self.spinner = SingleThreadedExecutor()
        self.spinner.add_node(self)
        self.spinning = threading.Thread(target=self._spin, daemon=True)
        self.spinning.start()

    def _spin(self):
        try:
            self.spinner.spin()
        except (ExternalShutdownException, KeyboardInterrupt):
            pass

    def _on_image(self, raw):
        now = time.monotonic()
        self.raw = raw
        self.stamps.append(now)
        run = self.run
        if run is None:
            return
        jobs, t0, last = run
        frame = int((now - t0) * VIDEO_FPS)
        if frame <= last or jobs.qsize() > 2 * VIDEO_FPS:  # never waits: if the encoder is 2 s behind, skip images
            return
        run[2] = frame
        jobs.put((raw, frame, self.status, self.hand_node.q))

    def problems(self):
        """Why the run cannot be filmed; empty when it can."""
        if not self.stamps or time.monotonic() - self.stamps[-1] > 1.0:
            return [f"no images on {self.topic}: start the camera"
                    " (ros2 launch cube_perception camera.launch.py) or leave out --video"]  # fmt: skip
        encoding = deserialize_message(self.raw, Image).encoding
        return [] if encoding in ("rgb8", "bgr8") else [f"the camera sends {encoding}; --video needs rgb8 or bgr8"]

    def describe(self):
        """The camera's image size and rate. Also saves its newest image, to check what it sees."""
        from PIL import Image as Picture

        msg = deserialize_message(self.raw, Image)
        t, path = self.stamps, os.path.join(core.OUT_DIR, "camera_view.png")
        rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0
        os.makedirs(core.OUT_DIR, exist_ok=True)
        Picture.fromarray(to_rgb(msg)).save(path)
        return f"Camera: {msg.width}x{msg.height} at {rate:.0f} Hz. What it sees now: {path}"

    def show(self, title, target=None, phases=()):
        """What the next images show. phases: [(from time (time.monotonic()), name)]."""
        self.status = (title, target, list(phases))

    def start(self, path):
        self.path = path
        self.run = run = [queue.Queue(), time.monotonic(), -1]
        self.writer = threading.Thread(target=self._write, args=(run[0], run[1], path))
        self.writer.start()

    def stop(self):
        """Ends the recording. Waits until the queued images are encoded."""
        run, self.run = self.run, None
        if run is not None:
            run[0].put(None)
            self.writer.join()

    def _write(self, jobs, t0, path):
        from PIL import Image as Picture
        from PIL import ImageDraw, ImageFont

        proc, size, written = None, None, 0
        while (job := jobs.get()) is not None:
            raw, frame, (title, target, phases), q = job
            msg = deserialize_message(raw, Image)
            if msg.encoding not in ("rgb8", "bgr8") or size not in (None, (msg.width, msg.height)):
                continue
            if proc is None:
                size, font = (msg.width, msg.height), ImageFont.load_default(size=max(14, msg.height // 28))
                proc = subprocess.Popen(
                    ["nice", "-n", "10", "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{msg.width}x{msg.height}", "-r", str(VIDEO_FPS), "-i", "-", "-c:v", "libx264",
                     "-preset", "veryfast", "-threads", "2", "-pix_fmt", "yuv420p", path],
                    stdin=subprocess.PIPE)  # fmt: skip
            t = frame / VIDEO_FPS
            now = [name for start, name in phases if start <= t0 + t]
            lines = [f"t = {t:.1f} s   {title}" + (f"   {now[-1]}" if now else "")]
            if target is not None and q is not None:
                tip, aim = core.tip_and_aim(self.hand, q, target)
                lines.append(f"thumb tip to aim point: {np.linalg.norm(tip - aim) * 1e3:.1f} mm")
            picture = Picture.fromarray(to_rgb(msg))
            draw, text = ImageDraw.Draw(picture), "\n".join(lines)
            x0, y0, x1, y1 = draw.multiline_textbbox((12, 10), text, font=font)
            draw.rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), fill=(30, 30, 30))
            draw.multiline_text((12, 10), text, fill="white", font=font)
            data = picture.tobytes()
            try:
                for _ in range(written, frame + 1):
                    proc.stdin.write(data)
                written = frame + 1
            except OSError:  # ffmpeg stopped (its error is in the terminal); the run goes on without video
                break
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.wait()

    def close(self):
        self.stop()
        self.spinner.shutdown()
        self.spinning.join(timeout=2.0)  # its thread must end before ROS does, or the process aborts at exit
        self.destroy_node()


def drive(node, points, wait, args, law, hold_s, log=None):
    """Targets on straight lines in joint space through points (rad) at --speed, every joint arriving together,
    waiting wait s at each point in between, then the last point for hold_s more: run_sim.py's command stream.
    Returns when it began (time.monotonic()) and the arrival (s after that)."""
    times = core.path_times(points, np.deg2rad(args.speed), wait)
    arrive = times[-1][1]
    t0 = time.monotonic()
    while (t := time.monotonic() - t0) <= arrive + hold_s:
        reason = node.stop_reason(law)
        if reason:
            raise Stop(reason)
        q_cmd = core.path_command(points, times, t)
        node.publish(q_cmd)
        if log is not None:
            log.append((t, q_cmd, node.q))
        node.spin_until(t0 + (np.floor(t * args.rate) + 1) / args.rate)  # to the next tick; a missed one is skipped
    return t0, arrive


def measure(node, plan, trial, args, law, log):
    """One trial: from the open hand to the trial's pose, held; the measured joints averaged over the window."""
    target = plan["targets"][trial["target"]]
    node.record = []
    try:
        t0, arrive = drive(node, *core.trial_path(plan, target), args, law, args.settle + args.measure, log)
    finally:
        record, node.record = node.record, None
    begin = t0 + arrive + args.settle
    window = np.array([q for t, q in record if begin <= t < begin + args.measure])
    if len(window) == 0:
        raise Stop("no joint states came while measuring")
    return {**trial, "q_cmd": target["q"], "q_meas": window.mean(axis=0).tolist(),
            "q_std": window.std(axis=0).tolist(), "samples": len(window)}  # fmt: skip


def run(node, hand, plan, trials, home, args, camera=None):
    """The trials, each from and back to the open hand. Saves what was measured, also when the run stops early."""
    law, rate, results, series, reason = node.law, node.state_rate(), [], [], ""
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    out = args.out or os.path.join(core.OUT_DIR, f"real_{stamp}.json")
    show = camera.show if camera is not None else lambda *_: None
    if camera is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        camera.start(os.path.splitext(out)[0] + ".mp4")
    try:
        print("Moving to the open hand ...")
        show("to the open hand")
        drive(node, [np.clip(node.q, hand.lower, hand.upper), home], 0.0, args, law, args.rest)
        for k, trial in enumerate(trials):
            log = []
            target, now = plan["targets"][trial["target"]], time.monotonic()
            points, wait = core.trial_path(plan, target)
            times = core.path_times(points, np.deg2rad(args.speed), wait)
            title = f"trial {k + 1}/{len(trials)}: {target['name']}, repeat {trial['repeat'] + 1}"
            ends = now + times[-1][1] + np.array([0, args.settle, args.settle + args.measure])
            stops = [(now + t1, "at the pre-pose") for _, t1 in times[:-1]]
            stops += [(now + t0, "final approach") for t0, _ in times[1:]]
            show(title, target, sorted([(now, "moving"), *stops, *zip(ends, ("settling", "measuring", "done"))]))
            results.append(measure(node, plan, trial, args, law, log))
            series += [(len(results) - 1, *row) for row in log]
            err = core.trial_errors(hand, plan, results[-1])
            print(f"[{k + 1}/{len(trials)}] {plan['targets'][trial['target']]['name']:16s}"
                  f" thumb {err['thumb_error_mm']:5.2f}  finger {err['finger_error_mm']:5.2f}"
                  f"  relative {err['relative_error_mm']:5.2f} mm")  # fmt: skip
            now, title = time.monotonic(), f"{title} (measured: {err['relative_error_mm']:.1f} mm)"
            back = core.path_times(points[::-1], np.deg2rad(args.speed), 0.0)[-1][1]
            show(title, target, [(now, "back to the open hand"), (now + back, "rest")])
            drive(node, points[::-1], 0.0, args, law, args.rest)  # back to the open hand, the same way
    except Stop as e:
        reason = str(e)
    except (KeyboardInterrupt, ExternalShutdownException):
        reason = "stopped by you (Ctrl+C)"
    finally:
        if camera is not None:
            camera.stop()
            print(f"Video: {camera.path}" if os.path.exists(camera.path) else "No video: no images came.")
    if reason:
        holds = "" if "torque" in reason else " The hand holds the last target sent."
        print(f"\nSTOPPED: {reason}.{holds} {len(results)} of {len(trials)} trials measured.")
    if not results:
        print("Nothing to save.")
        return 1

    meta = plan["meta"]
    result = {
        "meta": {
            "source": "real", "created": stamp, "plan": os.path.abspath(args.plan), "plan_created": meta["created"],
            "speed_deg_s": args.speed, "settle_s": args.settle, "measure_s": args.measure, "rest_s": args.rest,
            "rate_hz": args.rate, "control_law": law, "joint_state_hz": rate,
            "trials_chosen": len(trials), "stop_reason": reason,  # "" when every chosen trial was measured
        },
        "joint_names": meta["joint_names"],
        "trials": results,
    }  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    # time series: trial (S,) index into "trials", t (S,) s since that trial began, q_cmd and q_meas (S, joints) rad
    path = os.path.splitext(out)[0] + ".npz"
    index, t, q_cmd, q_meas = zip(*series)
    np.savez_compressed(path, trial=np.array(index, dtype=np.int32), t=np.array(t, dtype=np.float32),
                        q_cmd=np.array(q_cmd, dtype=np.float32), q_meas=np.array(q_meas, dtype=np.float32))  # fmt: skip
    core.print_summary(hand, plan, result)
    print(f"\nSaved {out}\n  and {path}")
    return 1 if reason else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--send", action="store_true", help="move the real hand (default: dry run, nothing is sent)")
    parser.add_argument("--plan", default=core.PLAN_PATH)
    parser.add_argument("--targets", nargs="+", metavar="NAME", help="only these targets, e.g. index_tip")
    parser.add_argument("--repeats", type=int, default=None, help="only the first N repeats of the plan")
    parser.add_argument("--speed", type=float, default=30.0, help="deg/s of the joint that moves furthest")
    parser.add_argument("--settle", type=float, default=2.0, help="s from the arrival to the measurement")
    parser.add_argument("--measure", type=float, default=0.5, help="s over which the joints are averaged")
    parser.add_argument("--rest", type=float, default=1.0, help="s at the open hand before each trial")
    parser.add_argument("--rate", type=float, default=50.0, help="targets per second (as real_hand_pose.py)")
    parser.add_argument("--out", default=None, help="result file (default: outputs/thumb_precision/real_<time>.json)")
    parser.add_argument("--video", action="store_true", help="also record the camera as <result>.mp4")
    parser.add_argument("--image-topic", default=IMAGE_TOPIC, help=f"camera images for --video (default {IMAGE_TOPIC})")
    args = parser.parse_args()
    if min(args.speed, args.measure, args.rate) <= 0 or min(args.settle, args.rest) < 0:
        parser.error("--speed, --measure and --rate must be above 0, --settle and --rest at least 0")
    if args.video and shutil.which("ffmpeg") is None:
        sys.exit("--video needs ffmpeg: sudo apt install ffmpeg")

    hand = core.Hand()
    plan = core.load_plan(args.plan)
    targets = plan["targets"]
    if plan["meta"]["joint_names"] != hand.joints:
        sys.exit("The plan was made for other joints than the robot config has now: make the plan again.")
    usable = {targets[t["target"]]["name"] for t in plan["trials"]}
    if set(args.targets or []) - usable:
        sys.exit(f"Not usable targets of the plan: {sorted(set(args.targets) - usable)}. Usable: {sorted(usable)}")
    trials = [t for t in plan["trials"] if (not args.targets or targets[t["target"]]["name"] in args.targets)
              and (args.repeats is None or t["repeat"] < args.repeats)]  # fmt: skip
    if not trials:
        sys.exit("No trials chosen.")
    home = np.array(plan["meta"]["home"])
    paths = [core.trial_path(plan, targets[t["target"]]) for t in trials]
    poses = np.array([p for points, _ in paths for p in points[1:]])
    if np.any(poses < hand.lower) or np.any(poses > hand.upper):
        sys.exit("Some poses of the plan are outside the robot config's joint limits now: make the plan again.")
    arrive = np.array([core.path_times(points, np.deg2rad(args.speed), wait)[-1][1] for points, wait in paths])
    minutes = (2 * arrive + args.settle + args.measure + args.rest).sum() / 60  # the way back has no wait: a bit less
    print(f"{len(trials)} trials of {args.plan}, about {minutes:.1f} min at {args.speed:g} deg/s")

    rclpy.init()
    node = HandNode(hand.joints, args.send)
    camera = Camera(args.image_topic, hand, node) if args.video else None

    def check():
        return node.problems() + (camera.problems() if camera is not None else [])

    try:
        start = time.monotonic()
        node.spin_until(start + LISTEN_S)
        while (problems := check()) and time.monotonic() < start + WAIT_S:
            node.spin_until(time.monotonic() + 0.1)
        if node.q is not None:
            far = np.abs(node.q - home)
            print(f"Joint states come at {node.state_rate():.0f} Hz. The hand is {np.rad2deg(far.max()):.0f} deg from"
                  f" the open hand ({hand.joints[int(np.argmax(far))]}).")  # fmt: skip
        if problems:
            print("Not ready" + (", nothing sent" if args.send else "") + ":\n  " + "\n  ".join(problems))
            return 1
        print(f"Ready: control law '{node.law}', torque on, urdf_target_adapter listening.")
        if camera is not None:
            print(camera.describe())
        if not args.send:
            print("Dry run, nothing sent. Add --send to move the real hand.")
            return 0
        if input("Move the real hand? It goes to the open hand first. [y/N] ").strip().lower() != "y":
            print("Cancelled, nothing sent.")
            return 0
        node.spin_until(time.monotonic() + 0.3)  # the newest state, after the wait at the prompt
        if problems := check():
            print("Not ready any more, nothing sent:\n  " + "\n  ".join(problems))
            return 1
        return run(node, hand, plan, trials, home, args, camera)
    except (KeyboardInterrupt, EOFError, ExternalShutdownException):
        print("\nCancelled, nothing sent.")
        return 1
    finally:
        if camera is not None:
            camera.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
