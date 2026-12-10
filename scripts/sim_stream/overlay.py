"""Overlay video for stream_play.py --video: the sim hand, rendered from the real camera's pose, over the real image.

No Isaac and no ROS in this file: camera maths, image composition and the ffmpeg writer.

Frames
  camera     the real camera's optical frame (x right, y down, z forward), as the cube tracker uses it.
  hand_root  the cube tracker's frame (centre of the forearm tag). In the sim it is the robot's root link:
             the USD's root link sits on the tag centre (hand_v2_left_config.py).
The tracker publishes /tf camera_color_optical_frame -> hand_root, that is hand_root in the camera frame.

The sim camera is a pinhole with the tracker's calibration (camera_intrinsics.npz, scaled to the image size as the
tracker scales it). The real image is undistorted with the same calibration, so both are the same ideal camera.

Isaac Sim cannot render the calibration's principal point (Isaac Lab drops it with a warning) nor fx != fy: it renders
with the principal point in the image centre and the mean focal length. That moved the sim layer about 10 px left of
the real image. render_correction() maps each render pixel to where the calibrated camera sees it; for a pinhole
this is exact at every depth. Checked on 2026-12-09 with the live camera: after it, the sim and the real STag
centres differ by 0.2 px, and the silhouette of a test plate in the sim matches the calibrated projection.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np

INTRINSICS = "/home/lee/code/simulation_improving/Sim2realhandnode/cube_perception/config/camera_intrinsics.npz"
CALIB_SIZE = (1280, 720)  # image size (width, height) of camera_intrinsics.npz
SIM_COLOR = np.array([255, 120, 0], dtype=np.float32)  # orange (RGB): the sim hand


def load_intrinsics(width, height, path=INTRINSICS):
    """The tracker's calibration, scaled to this image size as the tracker does. Returns K (3x3) and dist (5)."""
    d = np.load(path)
    scale = width / CALIB_SIZE[0]
    if round(CALIB_SIZE[1] * scale) != height:
        raise ValueError(f"the image is {width}x{height}; the calibration fits 16:9 images only")
    K = d["camera_matrix"].astype(float).copy()
    K[:2] *= scale
    return K, d["dist_coeffs"].astype(float).ravel()


def quat_xyzw_to_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_wxyz_to_matrix(q):
    w, x, y, z = q
    return quat_xyzw_to_matrix([x, y, z, w])


def matrix_to_quat_wxyz(R):
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    m = np.asarray(R, dtype=float)
    t = np.trace(m)
    if t > 0:
        s = 2.0 * np.sqrt(1.0 + t)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def render_correction(K, K_render):
    """2x3 affine: render pixel -> pixel of the calibrated camera K. Both in OpenCV pixel coordinates
    (pixel centres at integers). A pinhole with another focal length and principal point is the same image
    scaled and shifted, so this is exact for every depth."""
    sx, sy = K[0, 0] / K_render[0, 0], K[1, 1] / K_render[1, 1]
    return np.array([[sx, 0.0, K[0, 2] - sx * K_render[0, 2]], [0.0, sy, K[1, 2] - sy * K_render[1, 2]]])


def mean_pose(samples):
    """Mean of (R, t) samples: mean translation, mean rotation projected back onto a rotation (SVD)."""
    t = np.mean([s[1] for s in samples], axis=0)
    u, _, vt = np.linalg.svd(np.sum([s[0] for s in samples], axis=0))
    R = u @ vt
    if np.linalg.det(R) < 0:
        R = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return R, t


def camera_in_world(R_cam_root, t_cam_root, root_pos_w, root_quat_w):
    """The camera's pose in the sim world, from hand_root in the camera frame (tracker /tf) and the sim root pose.

    Returns position (3) and quaternion (w, x, y, z) of the optical frame (ROS convention: z forward, y down)."""
    R_root_cam = R_cam_root.T  # camera axes in hand_root
    p_root_cam = -R_cam_root.T @ t_cam_root  # camera origin in hand_root
    R_w_root = quat_wxyz_to_matrix(root_quat_w)
    return R_w_root @ p_root_cam + np.asarray(root_pos_w), matrix_to_quat_wxyz(R_w_root @ R_root_cam)


class OverlayVideo:
    """Writes <path>: the undistorted real image, with the sim hand over it in orange (alpha) and its outline.

    A thread makes one frame every 1/fps s from what is there at that moment: the newest real image, and the newest
    sim render whose sim step was already sent to the hand (so both show the same moment of the stream).
    correction: render_correction() of the sim camera, applied to each render (None: renders are used as they are)."""

    def __init__(self, path, width, height, K, dist, fps, alpha, get_real, get_sent_index, get_text, correction=None):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not installed (sudo apt install ffmpeg)")
        self.path, self.size, self.fps, self.alpha = path, (width, height), fps, alpha
        self.get_real, self.get_sent_index, self.get_text = get_real, get_sent_index, get_text
        self.correction = correction
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K, dist, None, K, (width, height), cv2.CV_16SC2)
        self.lock = threading.Lock()
        self.renders = {}  # sim index -> (rgb uint8 HxWx3, mask bool HxW)
        self.frames = self.no_real = 0
        self.halt = threading.Event()
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             path], stdin=subprocess.PIPE)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def add_render(self, index, rgb, mask):
        if self.correction is not None:
            rgb = cv2.warpAffine(rgb, self.correction, self.size, flags=cv2.INTER_LINEAR)
            mask = cv2.warpAffine(mask.astype(np.float32), self.correction, self.size, flags=cv2.INTER_LINEAR) >= 0.5
        with self.lock:
            self.renders[index] = (rgb, mask)
            for old in [i for i in self.renders if i < index - 120]:  # 2 s of sim steps
                del self.renders[old]

    def render_at(self, index):
        """The newest render at or before this sim index, or None."""
        with self.lock:
            known = [i for i in self.renders if index is not None and i <= index]
            return self.renders[max(known)] if known else None

    def compose(self, real, render, text):
        out = cv2.remap(real, self.map1, self.map2, cv2.INTER_LINEAR)
        if render is not None:
            sim, mask = render
            tinted = 0.5 * sim[mask].astype(np.float32) + 0.5 * SIM_COLOR
            out[mask] = ((1.0 - self.alpha) * out[mask] + self.alpha * tinted).astype(np.uint8)
            edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            out[edge] = SIM_COLOR.astype(np.uint8)
        for i, line in enumerate(text):
            y = 28 + 26 * i
            cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def start(self):
        self.thread.start()

    def _run(self):
        next_t = time.monotonic()
        black = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        while not self.halt.is_set():
            next_t += 1.0 / self.fps
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            real = self.get_real()
            if real is None or real.shape[:2] != (self.size[1], self.size[0]):
                real = black
                self.no_real += 1
            frame = self.compose(real, self.render_at(self.get_sent_index()), self.get_text())
            try:
                self.proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                break
            self.frames += 1

    def close(self):
        self.halt.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.wait(timeout=30)
        return os.path.isfile(self.path)
