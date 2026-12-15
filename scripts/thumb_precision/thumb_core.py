#!/usr/bin/env python3
"""Thumb-tip placement test: keypoints, inverse kinematics, the trial plan and the error measures.

Classical control only: inverse kinematics gives one hand pose per keypoint, and joint position control
(the sim's PD drives, the real hand's control law) holds it. No learning.

Shared by run_sim.py (Isaac Lab) and run_real.py (the real hand over ROS 2): plain numpy, no sim, no ROS.
Run this file first. It writes the plan, and both runners then send exactly the same joint targets:

    python scripts/thumb_precision/thumb_core.py                    # -> outputs/thumb_precision/plan.json
    python scripts/thumb_precision/thumb_core.py --standoff-mm 5    # aim at least 5 mm out from each keypoint

The test
  1. A keypoint is a point on another finger: its tip, or the middle of a phalanx pad. It is fixed to that
     finger's link, so it moves with that finger's joints.
  2. Inverse kinematics finds one hand pose per keypoint. The thumb and the keypoint's finger (its flexion
     joints, plus the palm joint for ring and little) are solved together: the thumb tip lands exactly on the
     aim point, the thumb points into the surface (as far as it can), and the joints stay near the middle of
     their range and at least --margin-deg inside their limits. Every other joint stays at 0 (open hand).
     The aim point is the keypoint moved out along its surface normal (the standoff) until the thumb just
     touches: 1.5 mm between the colliders. No other links may come closer than 1.5 mm. A keypoint with no
     such pose is left out of the trials.
  3. The way there is a straight line in joint space from the open hand, with one stop: the pre-pose, where the
     thumb is still at least 5 mm from every link. The hand waits there so the thumb catches up, then makes
     the short final approach. On the way, links may pass 0.5 mm close. The real
     thumb leaves its straight line while it moves (thumb_mcp1 lags, thumb_mcp2 is pulled ahead), so the move
     to the pre-pose must also stay clear with that error (--thumb-error-deg). A target is still tested, but
     marked "hard", if no pre-pose allows this, or if the final approach is half the way or more (the thumb
     is near a link for most of its way: cramped).
  4. A runner sends these poses as joint position targets, waits, and measures the joints. Forward kinematics
     turns the measured joints into thumb tip and keypoint positions, with the same code in sim and on the
     real hand (the stack's URDF and forward kinematics, as its link_state_publisher uses).

Error measures, per trial (all in mm)
  thumb error     measured thumb tip to where it was sent (the aim point at the commanded pose)
  finger error    measured aim point to where it should be (the same point): the other finger's own error
  relative error  measured thumb tip to measured aim point: what decides whether the thumb touches the keypoint

Frames and units: positions in metres in the palm_1 link frame (the stack's link_states base). Joint angles
in radians in the URDF frame (the sim's joint positions, the stack's joint_states_urdf).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
STACK_PYTHON = os.path.join(os.path.dirname(REPO), "robot-hand-control-stack", "robot_hand")
URDF = os.path.join(STACK_PYTHON, "models", "hand_v2_left", "hand_v2_left.urdf")
ROBOT_YAML = os.path.join(STACK_PYTHON, "config", "robots", "left_hand_v2.yaml")
OUT_DIR = os.path.join(REPO, "outputs", "thumb_precision")
PLAN_PATH = os.path.join(OUT_DIR, "plan.json")

BASE = "palm_1"  # every position is in this link's frame
FINGERS = ("index", "middle", "ring", "little")
# A keypoint on a finger: (link suffix, xyz [m], outward surface normal), in the link's frame: x along the
# finger, y the flexion axis, -z the palm side. The pads were measured on the meshes (hand_v2_left/meshes):
# the distal pad is 7-7.5 mm below the link axis, the middle and proximal pads 9 mm. The tips are read from
# the robot config instead (link_states: <finger>_tip), so they follow the stack's definition.
KEYPOINT_KINDS = {
    "tip": ("dp", None, (1.0, 0.0, 0.0)),  # the far end of the distal phalanx
    "dp_pad": ("dp", (0.012, 0.001, -0.0075), (0.0, 0.0, -1.0)),  # middle of the distal pad
    "ip_pad": ("ip", (0.014, 0.001, -0.009), (0.0, 0.0, -1.0)),  # middle of the middle phalanx pad
    "pp_pad": ("pp", (0.022, 0.001, -0.009), (0.0, 0.0, -1.0)),  # middle of the proximal phalanx pad
}
REACH_TOL_M = 0.0005  # an IK residual above this means the keypoint is out of reach
# Collision check of the plan, on the links' convex hulls (the sim's colliders): links must stay this far apart.
# The thumb's distal phalanx and the keypoint's link are the exception: the thumb is sent to just touch, with
# this gap between their hulls. A slanted thumb's end meets the surface before its tip point does, so the plan
# moves each target's aim point out along the normal (its standoff) until the gap is this. Both are 1.5 mm:
# PhysX cooks each hull down to 64 vertices, which can make it up to about 1 mm bigger (convert_masa_hand.py),
# and at 0.5 mm some planned poses touched in the sim.
CLEARANCE_M = 0.0015
CONTACT_GAP_M = 0.0015
# The runners move in straight lines in joint space (open hand, pre-pose, pose). On the way, links may pass this close.
PATH_CLEARANCE_M = 0.0005
# The pre-pose. On the real hand (2026-12-09 runs), while the thumb moves, thumb_mcp1 lags its command by up to
# 15-17 deg and thumb_mcp2 is pulled up to 13-25 deg ahead of its own (their tendons are coupled); at rest both
# are within a few degrees. So the thumb stops short of the finger, waits for its joints to catch up, and only
# then makes the final approach, which is short, so its error stays small. (A pre-pose with the finger already
# at its final pose does not work: the thumb then runs into the bent finger on its way in.)
PRE_GAP_M = 0.005  # at the pre-pose, the thumb keeps this far from every link
PRE_BACK = (0.15, 0.25, 0.35, 0.5, 0.7)  # part of the move left for the final approach, tried in order
PRE_HARD_BACK = 0.5  # a final approach this long (part of the move) or longer marks the target hard: cramped
PRE_WAIT_S = 1.0  # wait at the pre-pose (s)
THUMB_ERROR_DEG = 10.0  # the thumb error the move to the pre-pose must survive (at 15, 7 of the 14 targets are hard)


# ---------------------------------------------------------------- robot config
def load_robot_config(path=ROBOT_YAML):
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    return doc.get("/**", {}).get("ros__parameters", doc)  # same unwrapping as the stack's loader


def joint_limits(params):
    """URDF joint names in the robot config's order, and their limits (rad): the limits the real controller
    clamps targets to, and the ones the sim env writes to PhysX (via model.json)."""
    aliases = params.get("urdf_joint_aliases") or {}
    names, lower, upper = [], [], []
    for finger in params["fingers"].values():
        for name, joint in finger["joints"].items():
            names.append(aliases.get(name, name))
            lower.append(np.deg2rad(joint["range_deg"][0]))
            upper.append(np.deg2rad(joint["range_deg"][1]))
    return names, np.array(lower), np.array(upper)


# ---------------------------------------------------------------- kinematics
class Hand:
    """The left MASA hand: the stack's URDF and forward kinematics, and the robot config's joint limits."""

    def __init__(self, urdf=URDF, robot_yaml=ROBOT_YAML):
        if STACK_PYTHON not in sys.path:
            sys.path.append(STACK_PYTHON)
        from robot_hand.kinematics.forward import ForwardKinematics
        from robot_hand.kinematics.urdf import RobotModel

        self.urdf, self.robot_yaml = urdf, robot_yaml
        self.model = RobotModel.from_file(urdf)
        self.fk = ForwardKinematics(self.model)
        params = load_robot_config(robot_yaml)
        self.joints, self.lower, self.upper = joint_limits(params)
        missing = set(self.joints) - set(self.model.driven_joints)
        if missing:
            raise ValueError(f"joints of {robot_yaml} that the URDF does not have: {sorted(missing)}")
        self.tips = {n: (p["link"], tuple(p["xyz"])) for n, p in params["link_states"]["points"].items()}
        self.thumb_tip = self.tips["thumb_tip"]  # (link, xyz)
        self.index = {n: i for i, n in enumerate(self.model.links)}
        # per link: the joints between it and the base, as (joint index, the link the joint turns, axis)
        self.chain = {}
        for link in self.model.links:
            steps, at = [], link
            while at != BASE and at in self.model.parent_joint:
                joint = self.model.parent_joint[at]
                if joint.is_movable:
                    steps.append((self.joints.index(joint.name), self.index[joint.child], joint.axis))
                at = joint.parent
            self.chain[link] = steps

    def frames(self, q):
        """Positions (L, 3) and rotations (L, 3, 3) of every link in the palm frame, for joint angles q (rad)."""
        links = self.fk.evaluate(dict(zip(self.joints, q)), None, BASE).links
        return links.position, links.rotation

    def point(self, frames, link, xyz):
        pos, rot = frames
        i = self.index[link]
        return pos[i] + rot[i] @ np.asarray(xyz, dtype=float)

    def direction(self, frames, link, d):
        return frames[1][self.index[link]] @ np.asarray(d, dtype=float)

    def point_jacobian(self, frames, link, xyz):
        """(3, J): how the point moves per radian of each joint. A joint turns about its axis through the
        origin of the link it moves."""
        pos, rot = frames
        p = self.point(frames, link, xyz)
        jac = np.zeros((3, len(self.joints)))
        for j, child, axis in self.chain[link]:
            jac[:, j] = np.cross(rot[child] @ axis, p - pos[child])
        return jac

    def direction_jacobian(self, frames, link, d):
        """(3, J): how a direction fixed to the link turns per radian of each joint."""
        pos, rot = frames
        v = self.direction(frames, link, d)
        jac = np.zeros((3, len(self.joints)))
        for j, child, axis in self.chain[link]:
            jac[:, j] = np.cross(rot[child] @ axis, v)
        return jac


@dataclass(frozen=True)
class Keypoint:
    name: str  # e.g. "index_dp_pad"
    finger: str
    kind: str  # a key of KEYPOINT_KINDS
    link: str
    xyz: tuple
    normal: tuple  # outward, in the link's frame


def keypoints(hand, fingers=FINGERS, kinds=tuple(KEYPOINT_KINDS)):
    out = []
    for finger in fingers:
        for kind in kinds:
            suffix, xyz, normal = KEYPOINT_KINDS[kind]
            link = f"{finger}_{suffix}"
            if xyz is None:
                tip_link, xyz = hand.tips[f"{finger}_tip"]
                if tip_link != link:
                    raise ValueError(f"{finger}_tip is on {tip_link}, not {link}: update KEYPOINT_KINDS")
            out.append(Keypoint(f"{finger}_{kind}", finger, kind, link, tuple(xyz), tuple(normal)))
    return out


def aim_point(hand, frames, key, standoff):
    """The keypoint moved standoff (m) out along its surface normal."""
    return hand.point(frames, key.link, key.xyz) + standoff * hand.direction(frames, key.link, key.normal)


# ---------------------------------------------------------------- inverse kinematics
def ik_joints(hand, finger):
    """Joints the IK may move for a keypoint on this finger: the thumb, the finger's flexion joints, and the palm
    joint for the fingers on palm_2 (ring, little). The finger's sideways joint (mcp1) stays at 0: turned
    sideways, a finger runs into its neighbour."""
    names = [n for n in hand.joints if n.startswith("thumb_") or (n.startswith(finger + "_") and n != finger + "_mcp1")]
    if finger in ("ring", "little"):
        names.append("palm_abd_add")
    return np.array(sorted(hand.joints.index(n) for n in names))


def _ik_tasks(hand, frames, key, standoff):
    """Position error (aim point - thumb tip) and its Jacobian; pointing error (-normal - thumb axis) and its
    Jacobian. The thumb points along thumb_dp's x axis."""
    link, xyz = hand.thumb_tip
    e_pos = aim_point(hand, frames, key, standoff) - hand.point(frames, link, xyz)
    j_aim = hand.point_jacobian(frames, key.link, key.xyz) + standoff * hand.direction_jacobian(
        frames, key.link, key.normal
    )
    j_pos = hand.point_jacobian(frames, link, xyz) - j_aim
    e_dir = -hand.direction(frames, key.link, key.normal) - hand.direction(frames, link, (1, 0, 0))
    j_dir = hand.direction_jacobian(frames, link, (1, 0, 0)) + hand.direction_jacobian(frames, key.link, key.normal)
    return e_pos, j_pos, e_dir, j_dir


def _descend(hand, key, standoff, q, active, lo, hi, rest, w_dir, w_rest, iters):
    """Damped least squares, clamped to [lo, hi]. With w_dir = w_rest = 0: position only, smallest step."""
    q = q.copy()
    for _ in range(iters):
        e_pos, j_pos, e_dir, j_dir = _ik_tasks(hand, hand.frames(q), key, standoff)
        if w_dir == 0.0 and w_rest == 0.0:
            jac = j_pos[:, active]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-8 * np.eye(3), e_pos)
        else:
            a = np.vstack([j_pos[:, active], w_dir * j_dir[:, active], w_rest * np.eye(len(active))])
            b = np.concatenate([e_pos, w_dir * e_dir, w_rest * (rest - q)[active]])
            dq = np.linalg.solve(a.T @ a + 1e-7 * np.eye(len(active)), a.T @ b)
        new = np.clip(q[active] + np.clip(dq, -0.1, 0.1), lo[active], hi[active])
        step = np.abs(new - q[active]).max()
        q[active] = new
        if step < 1e-6:
            break
    return q


def _read_stl(path):
    """Triangles (T, 3, 3) of a binary STL file."""
    with open(path, "rb") as f:
        data = f.read()
    count = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    if len(data) != 84 + 50 * count:
        raise ValueError(f"{path}: not a binary STL file")
    rows = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return rows["v"].astype(float)


class Colliders:
    """The links' convex hulls in their own frames: the sim's colliders (the USD's are convex hulls of the
    visual meshes, see scripts/convert_masa_hand.py). The arm is left out.

    Like PhysX, it skips each link with its parent, and the pairs that overlap or are within 1 mm at the open
    hand (the USD filters these: the palm hulls fill the hollows where the finger bases sit)."""

    def __init__(self, hand, spacing=0.0025):
        from scipy.spatial import ConvexHull

        from robot_hand.kinematics.spatial import origin_transform  # on sys.path since Hand()

        rng = np.random.default_rng(0)
        self.hand, self.hulls = hand, {}
        for link in ET.parse(hand.urdf).getroot().iter("link"):
            mesh, origin = link.find("visual/geometry/mesh"), link.find("visual/origin")
            name = link.get("name")
            if mesh is None or name.startswith("arm"):
                continue
            path = os.path.join(os.path.dirname(hand.urdf), "meshes", os.path.basename(mesh.get("filename")))
            scale = [float(s) for s in mesh.get("scale", "1 1 1").split()]
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0] * 3
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0] * 3
            pose = origin_transform(xyz, rpy)
            points = (_read_stl(path).reshape(-1, 3) * scale) @ pose[:3, :3].T + pose[:3, 3]
            hull = ConvexHull(points)
            faces = np.unique(np.round(hull.equations, 9), axis=0)  # n . x + d <= 0 inside
            corners = points[hull.vertices]
            center = corners.mean(axis=0)
            self.hulls[name] = (faces, _surface_points(points[hull.simplices], spacing, rng), center,
                                np.linalg.norm(corners - center, axis=1).max())  # fmt: skip
        self.skip = {frozenset((j.parent, j.child)) for j in hand.model.joints.values()}
        open_hand = self.gaps(hand.frames(np.zeros(len(hand.joints))))
        self.skip |= {pair for pair, gap in open_hand.items() if gap < 0.001}
        self.open_gaps = {pair: gap for pair, gap in open_hand.items() if pair not in self.skip}

    def needed(self, pair, clearance=CLEARANCE_M):
        """The gap a pair must keep: clearance, or less if the pair is closer than that at the open hand."""
        return min(clearance, self.open_gaps.get(pair, np.inf) - 1e-4)

    def path_hit(self, q_start, q_end, steps=20):
        """The first pair that comes closer than PATH_CLEARANCE_M on the straight line from q_start to q_end, as
        'link/link', or '' if none does."""
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            gaps = self.gaps(self.hand.frames(q_start + s * (q_end - q_start)))
            for pair, gap in gaps.items():
                if gap < self.needed(pair, PATH_CLEARANCE_M):
                    return "/".join(sorted(pair))
        return ""

    def thumb_error_gap(self, q_start, q_end, error, steps=10):
        """The smallest gap (m) between a thumb link and another link on the straight line from q_start to q_end,
        with the thumb off it as on the real hand: thumb_mcp1 behind its command by up to `error` (rad) and
        thumb_mcp2 ahead of its own by as much, neither by more than thumb_mcp1 has moved so far."""
        m1, m2 = self.hand.joints.index("thumb_mcp1"), self.hand.joints.index("thumb_mcp2")
        worst = 0.005  # 5 mm: nothing near
        for s in np.linspace(0.0, 1.0, steps + 1)[1:]:
            q = q_start + s * (q_end - q_start)
            lag = min(error, abs(q[m1] - q_start[m1]))
            q[m1] -= np.sign(q_end[m1] - q_start[m1]) * lag
            q[m2] += lag
            gaps = self.gaps(self.hand.frames(np.clip(q, self.hand.lower, self.hand.upper)))
            worst = min([worst] + [gap for pair, gap in gaps.items() if is_thumb_pair(pair)])
        return worst

    def gaps(self, frames):
        """{frozenset of two links: gap (m)} for the pairs that are not skipped and are near each other. A gap is
        the overlap depth when negative, and a lower bound of the distance when positive."""
        placed = {}
        for name, (faces, points, center, radius) in self.hulls.items():
            i = self.hand.index[name]
            rot, pos = frames[1][i], frames[0][i]
            normals = faces[:, :3] @ rot.T
            placed[name] = (np.column_stack([normals, faces[:, 3] - normals @ pos]), points @ rot.T + pos,
                            rot @ center + pos, radius)  # fmt: skip
        names, out = list(placed), {}
        for k, a in enumerate(names):
            for b in names[k + 1 :]:
                pair = frozenset((a, b))
                (fa, pa, ca, ra), (fb, pb, cb, rb) = placed[a], placed[b]
                if pair in self.skip or np.linalg.norm(ca - cb) > ra + rb + 0.005:
                    continue
                out[pair] = min(_depth(fa, pb, ca, ra), _depth(fb, pa, cb, rb))
        return out


def is_thumb_pair(pair):
    """A thumb link and a link of something else."""
    return sum(link.startswith("thumb_") for link in pair) == 1


def pre_pose(hand, colliders, q, thumb_error):
    """Where a trial stops before its final approach to pose q: a point on the straight line from the open hand.
    The shortest final approach (PRE_BACK) where the thumb is at least PRE_GAP_M from every link, and both moves
    are clear (PATH_CLEARANCE_M). Returns (pre-pose, info); info["hard"]: the move to the pre-pose is not clear
    with the thumb error (rad), or the final approach is PRE_HARD_BACK or longer. (None, {}) if no pre-pose works."""
    home, found = np.zeros(len(hand.joints)), None
    for back in PRE_BACK:
        pre = (1.0 - back) * q
        gaps = colliders.gaps(hand.frames(pre))
        if any(gap < PRE_GAP_M for pair, gap in gaps.items() if is_thumb_pair(pair)):
            continue
        if colliders.path_hit(home, pre, steps=10) or colliders.path_hit(pre, q, steps=10):
            continue
        error_gap = colliders.thumb_error_gap(home, pre, thumb_error)
        info = {"pre_back": back, "thumb_error_gap_mm": float(error_gap * 1e3),
                "hard": bool(error_gap < 0 or back >= PRE_HARD_BACK)}  # fmt: skip
        if not info["hard"]:
            return pre, info
        found = found or (pre, info)
    return found or (None, {})


def _surface_points(triangles, spacing, rng):
    """Points spread over triangles, about one per spacing x spacing."""
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(edge1, edge2), axis=1)
    pick = rng.choice(len(triangles), size=max(int(4 * area.sum() / spacing**2), 1), p=area / area.sum())
    u, v = rng.random((2, len(pick)))
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    points = triangles[pick, 0] + u[:, None] * edge1[pick] + v[:, None] * edge2[pick]
    _, keep = np.unique(np.floor(points / spacing).astype(np.int64), axis=0, return_index=True)
    return points[keep]


def _depth(faces, points, center, radius):
    """Signed gap between a hull (its faces) and another hull's surface points, from the points near it."""
    near = points[np.linalg.norm(points - center, axis=1) < radius + 0.005]
    if len(near) == 0:
        return 0.005
    return float((near @ faces[:, :3].T + faces[:, 3]).max(axis=1).min())


def solve_pose(hand, colliders, key, min_standoff, rng, margin, thumb_error, restarts=12, tries=4):
    """One hand pose (rad, hand.joints order) for the keypoint, and how good it is (info["standoff_m"]: the
    standoff that leaves CONTACT_GAP_M between the thumb and the keypoint's link, at least min_standoff)."""
    active = ik_joints(hand, key.finger)
    lo, hi = hand.lower + margin, hand.upper - margin
    if np.any(lo[active] > hi[active]):
        raise ValueError(f"--margin-deg {np.rad2deg(margin):.1f} leaves no room for some joints")
    rest = 0.5 * (lo + hi)  # preferred posture: every joint mid-range
    contact = frozenset((hand.thumb_tip[0], key.link))
    candidates = []
    for k in range(restarts):
        q = np.zeros(len(hand.joints))
        q[active] = rest[active] if k == 0 else rng.uniform(lo[active], hi[active])
        standoff = min_standoff
        for _ in range(5):  # solve, then move the aim point out until the thumb just clears the surface
            q = _descend(hand, key, standoff, q, active, lo, hi, rest, w_dir=0.01, w_rest=0.002, iters=200)
            q = _descend(hand, key, standoff, q, active, lo, hi, rest, w_dir=0.0, w_rest=0.0, iters=50)
            frames = hand.frames(q)
            gaps = colliders.gaps(frames)
            contact_gap = gaps.pop(contact, np.inf)
            if contact_gap >= CONTACT_GAP_M - 1e-4:
                break
            standoff += CONTACT_GAP_M - contact_gap
        e_pos, _, _, _ = _ik_tasks(hand, frames, key, standoff)
        thumb_axis = hand.direction(frames, hand.thumb_tip[0], (1, 0, 0))
        approach = np.degrees(np.arccos(np.clip(-thumb_axis @ hand.direction(frames, key.link, key.normal), -1, 1)))
        closest = min(gaps, key=lambda pair: gaps[pair] - colliders.needed(pair)) if gaps else None
        info = {
            "standoff_m": float(standoff),
            "ik_residual_mm": float(np.linalg.norm(e_pos) * 1e3),
            "approach_deg": float(approach),  # angle between the thumb's axis and the surface normal
            "min_clearance_mm": float(gaps[closest] * 1e3) if closest else 5.0,  # 5: nothing near
            "closest_pair": "/".join(sorted(closest)) if closest else "",
            "contact_gap_mm": float(min(contact_gap, 0.005) * 1e3),
        }
        info["collides"] = bool(
            (closest is not None and gaps[closest] < colliders.needed(closest)) or contact_gap < CONTACT_GAP_M - 5e-4
        )
        info["path_hit"] = ""
        # reachable first, then no collision, then pointing into the surface, then close to the rest posture
        score = (
            info["ik_residual_mm"] > REACH_TOL_M * 1e3,
            info["collides"],
            round(approach, 1),
            float(np.linalg.norm((q - rest)[active])),
        )
        candidates.append((score, q, info))
    # the best pose with a clear way there (pre_pose), preferring one that is not hard; at most `tries` poses
    candidates.sort(key=lambda c: c[0])
    hard = None
    for score, q, info in [c for c in candidates if c[0][:2] == (False, False)][:tries]:
        pre, extra = pre_pose(hand, colliders, q, thumb_error)
        if pre is None:
            info["path_hit"], info["collides"] = "no clear pre-pose", True
            continue
        info.update(extra, pre=pre.tolist())
        if not info["hard"]:
            return q, info
        hard = hard or (q, info)
    return hard or (candidates[0][1], candidates[0][2])


# ---------------------------------------------------------------- the plan
def make_plan(hand, keys, min_standoff, repeats, seed, margin, thumb_error):
    """Targets (one pose per keypoint) and trials (each usable target `repeats` times; the order is shuffled
    within each repeat, so slow drift on the real hand does not line up with one finger). A target is usable
    when the thumb reaches the keypoint with no links colliding."""
    rng = np.random.default_rng(seed)
    colliders = Colliders(hand)
    targets = []
    for key in keys:
        q, info = solve_pose(hand, colliders, key, min_standoff, rng, margin, thumb_error)
        frames = hand.frames(q)
        targets.append({
            "name": key.name, "finger": key.finger, "kind": key.kind, "link": key.link,
            "xyz": list(key.xyz), "normal": list(key.normal),
            "q": q.tolist(),
            "aim": aim_point(hand, frames, key, info["standoff_m"]).tolist(),  # where the thumb tip is sent
            "reachable": info["ik_residual_mm"] <= REACH_TOL_M * 1e3,
            **info,
        })  # fmt: skip
    usable = [i for i, t in enumerate(targets) if t["reachable"] and not t["collides"]]
    trials = []
    for r in range(repeats):
        for i in rng.permutation(usable):
            trials.append({"id": len(trials), "target": int(i), "repeat": r})
    meta = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "urdf": hand.urdf, "robot_yaml": hand.robot_yaml,
        "joint_names": hand.joints, "lower": hand.lower.tolist(), "upper": hand.upper.tolist(),
        "home": [0.0] * len(hand.joints),  # the open hand: every trial starts and ends here
        "base_link": BASE, "thumb_tip": {"link": hand.thumb_tip[0], "xyz": list(hand.thumb_tip[1])},
        "min_standoff_m": min_standoff, "contact_gap_m": CONTACT_GAP_M, "clearance_m": CLEARANCE_M,
        "margin_deg": float(np.rad2deg(margin)), "repeats": repeats, "seed": seed,
        "pre_gap_m": PRE_GAP_M, "pre_wait_s": PRE_WAIT_S, "thumb_error_deg": float(np.rad2deg(thumb_error)),
    }  # fmt: skip
    return {"meta": meta, "targets": targets, "trials": trials}


def load_plan(path=PLAN_PATH):
    if not os.path.exists(path):
        sys.exit(f"No plan at {path}. Make one first: python scripts/thumb_precision/thumb_core.py")
    with open(path) as f:
        return json.load(f)


def trial_path(plan, target):
    """The poses a trial moves through (rad), from the open hand to the target's pose, and the wait (s) at each pose
    in between. Plans made before pre-poses: [open hand, pose]."""
    points = [plan["meta"]["home"]] + ([target["pre"]] if "pre" in target else []) + [target["q"]]
    return [np.array(p) for p in points], plan["meta"].get("pre_wait_s", 0.0)


def path_times(points, speed, wait):
    """(start, end) time (s) of each move: a straight line in joint space at speed (rad/s of the joint that moves
    furthest, so every joint arrives together), with wait s between the moves. The last end is the arrival."""
    times, t = [], 0.0
    for a, b in zip(points, points[1:]):
        took = np.abs(b - a).max() / speed
        times.append((t, t + took))
        t += took + wait
    return times


def path_command(points, times, t):
    """The joint targets at t s after the start of the moves (path_times)."""
    for (t0, t1), a, b in zip(times, points, points[1:]):
        if t <= t0:
            return a  # waiting before this move
        if t < t1:
            return a + (b - a) * ((t - t0) / (t1 - t0))
    return points[-1]


# ---------------------------------------------------------------- measures
def target_keypoint(target):
    return Keypoint(target["name"], target["finger"], target["kind"], target["link"],
                    tuple(target["xyz"]), tuple(target["normal"]))  # fmt: skip


def tip_and_aim(hand, q, target):
    """Thumb tip and aim point (palm frame, m) for joint angles q (rad, hand.joints order)."""
    frames = hand.frames(q)
    return hand.point(frames, *hand.thumb_tip), aim_point(hand, frames, target_keypoint(target), target["standoff_m"])


ERRORS = {"thumb_error_mm": "thumb error", "finger_error_mm": "finger error", "relative_error_mm": "relative error"}


def trial_errors(hand, plan, trial):
    """The three distances (mm) for one measured trial (a dict with "target" and "q_meas")."""
    target = plan["targets"][trial["target"]]
    tip, aim = tip_and_aim(hand, np.array(trial["q_meas"]), target)
    sent = np.array(target["aim"])
    return {
        "thumb_error_mm": float(np.linalg.norm(tip - sent) * 1e3),
        "finger_error_mm": float(np.linalg.norm(aim - sent) * 1e3),
        "relative_error_mm": float(np.linalg.norm(tip - aim) * 1e3),
    }


def stats(values):
    v = np.asarray(values, dtype=float)
    return {"mean": v.mean(), "median": np.median(v), "p95": np.percentile(v, 95), "max": v.max()}


def print_summary(hand, plan, result):
    """Per target (mean over repeats) and overall: the three distances, and the joint error."""
    errors = [trial_errors(hand, plan, t) for t in result["trials"]]
    names = [plan["targets"][t["target"]]["name"] for t in result["trials"]]
    header = f"{'target':16s} {'thumb error':>12s} {'finger error':>13s} {'relative error':>15s}"
    print(f"\n{header} {'worst joint error':>24s}")
    for target in plan["targets"]:
        rows = [k for k, n in enumerate(names) if n == target["name"]]
        if not rows:
            print(f"{target['name']:16s} {'not tested':>12s}")
            continue
        dq = np.mean([np.array(result["trials"][k]["q_meas"]) - np.array(target["q"]) for k in rows], axis=0)
        worst = int(np.argmax(np.abs(dq)))
        mean = {key: np.mean([errors[k][key] for k in rows]) for key in ERRORS}
        name = target["name"] + (" *" if target.get("hard") else "")
        print(f"{name:16s} {mean['thumb_error_mm']:10.2f}mm {mean['finger_error_mm']:11.2f}mm"
              f" {mean['relative_error_mm']:13.2f}mm {hand.joints[worst]:>14s}"
              f" {np.rad2deg(dq[worst]):+6.2f}deg")  # fmt: skip
    if any(t.get("hard") for t in plan["targets"]):
        print("* hard: cramped, or the move to its pre-pose is not clear with the real thumb's error (see the plan)")
    print(f"\nall {len(errors)} trials (mm):   mean  median    p95    max")
    for key, label in ERRORS.items():
        s = stats([e[key] for e in errors])
        print(f"  {label:16s} {s['mean']:7.2f} {s['median']:7.2f} {s['p95']:6.2f} {s['max']:6.2f}")


# ---------------------------------------------------------------- command line
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fingers", nargs="+", default=list(FINGERS), choices=FINGERS)
    parser.add_argument("--keypoints", nargs="+", default=list(KEYPOINT_KINDS), choices=list(KEYPOINT_KINDS))
    parser.add_argument("--standoff-mm", type=float, default=0.0,
                        help="aim at least this far out from each keypoint, along its surface normal (the plan"
                        " adds more where the thumb would otherwise run into the surface)")
    parser.add_argument("--repeats", type=int, default=3, help="trials per keypoint")
    parser.add_argument("--margin-deg", type=float, default=5.0, help="IK keeps joints this far inside the limits")
    parser.add_argument("--thumb-error-deg", type=float, default=THUMB_ERROR_DEG,
                        help="thumb error the move to the pre-pose must stay clear with (else the target is 'hard')")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--urdf", default=URDF)
    parser.add_argument("--robot-yaml", default=ROBOT_YAML)
    parser.add_argument("-o", "--out", default=PLAN_PATH)
    args = parser.parse_args()

    hand = Hand(args.urdf, args.robot_yaml)
    keys = keypoints(hand, args.fingers, args.keypoints)
    print(f"Solving IK for {len(keys)} keypoints (about 20 s each)...")
    plan = make_plan(hand, keys, args.standoff_mm / 1e3, args.repeats, args.seed, np.deg2rad(args.margin_deg),
                     np.deg2rad(args.thumb_error_deg))  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(plan, f, indent=1)

    header = f"{'target':16s} {'use':>4s} {'standoff':>8s} {'approach':>8s} {'clearance':>9s}"
    header += f" {'pre':>4s} {'error gap':>9s}"
    print(f"\n{header}  pose (deg, joints not at 0)")
    for t in plan["targets"]:
        pose = ", ".join(f"{n}={np.rad2deg(v):.0f}" for n, v in zip(hand.joints, t["q"]) if abs(v) > 1e-6)
        use = "far" if not t["reachable"] else "path" if t["path_hit"] else "hit" if t["collides"] else \
            "hard" if t.get("hard") else "yes"  # fmt: skip
        pre = f"{t['pre_back'] * 100:3.0f}% {t['thumb_error_gap_mm']:7.1f}mm" if "pre" in t else f"{'-':>4s} {'-':>9s}"
        print(f"{t['name']:16s} {use:>4s} {t['standoff_m'] * 1e3:6.1f}mm {t['approach_deg']:7.0f}d"
              f" {t['min_clearance_mm']:7.1f}mm {pre}  {pose}")  # fmt: skip
    print("Not tested: far (the thumb cannot reach it), hit (links collide in every pose found), path (links"
          " collide on the way there from the open hand). hard: tested, but the move to the pre-pose is not clear"
          f" with the real thumb's error ({args.thumb_error_deg:g} deg), or the final approach is"
          f" {PRE_HARD_BACK:.0%} of the move or more (cramped).")
    print("pre: part of the thumb's move left for the final approach; error gap: smallest gap between the thumb and"
          " another link on the way to the pre-pose, with that error (5.0: nothing near)")
    print(f"standoff: aim point to keypoint, so the thumb just touches ({CONTACT_GAP_M * 1e3:.1f} mm gap between"
          f" the hulls); clearance: smallest gap between other links ({CLEARANCE_M * 1e3:.1f} mm needed, or the"
          " open hand's gap if smaller)")
    print(f"\n{len(plan['trials'])} trials ({args.repeats} per usable keypoint) written to {args.out}")


if __name__ == "__main__":
    main()
