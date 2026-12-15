# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MASA Hand OpenAI cube-repose environment (reduced policy observations, full-state critic).

IsaacLab's Shadow Hand OpenAI task on the MASA hand. The env machinery is the Shadow Hand
task's (``shadow_hand_env.py``) with three additions: the real hand's joint limits
(``model.json``), a reset that keeps the sideways joints at the default pose, and a target
speed limit like the real hand's driver (on in this task, see ``_apply_action``). The robot,
joint and fingertip names, and scene layout differ too (see ``masa_hand_openai_env_cfg.py``).
All env machinery is defined here so this single file
is the complete environment and the ARD reward edit target: ``compute_reward`` is
the only method ARD rewrites (see ``ard_meta.yaml``); it returns the total reward
plus a dict of its named components, which ``_get_rewards`` logs to TensorBoard.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_conjugate, quat_from_angle_axis, quat_mul, sample_uniform, saturate
from isaaclab.sensors import Camera
from isaaclab.utils.buffers import DelayBuffer
from .camera_config import CAMERA_0, CAMERA_1, CAMERA_2, CAMERA_3
from ard_tasks.utils.reward_logging import log_reward_components, reset_episode_log

if TYPE_CHECKING:
    from .masa_hand_openai_env_cfg import MasaHandOpenAIEnvCfg


class MasaHandOpenAIEnv(DirectRLEnv):
    cfg: MasaHandOpenAIEnvCfg

    def __init__(self, cfg: MasaHandOpenAIEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.num_hand_dofs = self.hand.num_joints

        # buffers for position targets
        self.hand_dof_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.prev_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)

        # list of actuated joints
        self.actuated_dof_indices = list()
        for joint_name in cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        self.actuated_dof_indices.sort()

        # finger bodies
        self.finger_bodies = list()
        for body_name in self.cfg.fingertip_body_names:
            self.finger_bodies.append(self.hand.body_names.index(body_name))
        self.finger_bodies.sort()
        self.num_fingertips = len(self.finger_bodies)

        # the real hand's robot config (robot-hand-control-stack export), for the joint limits below
        with open(self.cfg.sim_model_path) as f:
            sim_model = json.load(f)
        # speed guard in _apply_action: the motor speed cap, applied per motor (cfg.motor_routing) or per joint
        self.motor_max_step = (
            math.radians(self.cfg.motor_max_velocity_deg_s) * self.physics_dt if self.cfg.limit_motor_speed else None
        )
        # the real hand's tendon routing (model.json, from the stack's robot config): motor step =
        # motor_routing @ joint step, one row per motor, columns in the actuated joint order
        self.motor_routing = None
        if self.cfg.motor_routing:
            column = {self.hand.joint_names[i]: c for c, i in enumerate(self.actuated_dof_indices)}
            rows = []
            for finger in sim_model["fingers"]:
                for gains in finger["routing_matrix"]:
                    row = torch.zeros(len(self.actuated_dof_indices), device=self.device)
                    for joint, gain in zip(finger["joints"], gains):
                        row[column[joint]] = gain
                    rows.append(row)
            self.motor_routing = torch.stack(rows)
        # target walk in _apply_action (the real hand's pid3 command slew), per physics step; None: off
        self.target_walk_step = (
            math.radians(self.cfg.joint_target_slew_deg_s) * self.physics_dt
            if self.cfg.joint_target_slew_deg_s > 0
            else None
        )
        # the real hand's dead time (cfg.action_delay_steps): the drives get hand_dof_targets this many physics
        # steps late; None: off
        self.target_delay = (
            DelayBuffer(self.cfg.action_delay_steps[1], self.num_envs, self.device)
            if self.cfg.action_delay_steps[1] > 0
            else None
        )
        if self.target_delay is not None:
            self._draw_target_delay(None)

        # joint limits: the real hand's robot config (model.json), which its controller clamps
        # targets to. The URDF, and so the USD, differ on ring_mcp1, little_mcp1, middle_mcp1 and
        # thumb_pip (URDF lets the thumb bend 90 deg backwards; the real hand stops at 0).
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        for joint in sim_model["joints"]:
            joint_pos_limits[:, self.hand.joint_names.index(joint["urdf_name"])] = torch.tensor(
                joint["limits_rad"], device=self.device
            )
        self.hand.write_joint_position_limit_to_sim(joint_pos_limits)
        # also the defaults: joint-limit randomization (OpenAI EventCfg) starts from them at every reset
        self.hand.data.default_joint_pos_limits[:] = joint_pos_limits
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # track goal resets
        self.reset_goal_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # used to compare object position
        self.in_hand_pos = self.object.data.default_root_state[:, 0:3].clone()
        self.in_hand_pos[:, 2] = 0.00386
        # default goal positions
        self.goal_rot = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.goal_rot[:, 0] = 1.0
        self.goal_pos = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.goal_pos[:, :] = torch.tensor([0.2011, 0.25462, 0.12386], device=self.device)
        # initialize goal marker
        self.goal_markers = VisualizationMarkers(self.cfg.goal_object_cfg)

        # track successes
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)
        # steps in a row with the object within `success_tolerance`; success after `success_hold_steps`
        self.hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.success_hold_steps = max(1, round(self.cfg.success_hold_time_s / self.step_dt))

        # unit tensors
        self.x_unit_tensor = torch.tensor([1, 0, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.y_unit_tensor = torch.tensor([0, 1, 0], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))
        self.z_unit_tensor = torch.tensor([0, 0, 1], dtype=torch.float, device=self.device).repeat((self.num_envs, 1))

    def _setup_scene(self):
        # add hand, in-hand object, and goal object
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self.cfg.object_cfg)
        # add ground plane, 0.556 m under the STag marker (z = 0 is the marker, not the ground)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(), translation=(0.0, 0.0, -0.55614))
        # add cameras if enabled
        if self.cfg.enable_cameras:
            self.cameras = {
                "camera_0": Camera(CAMERA_0),
                "camera_1": Camera(CAMERA_1),
                "camera_2": Camera(CAMERA_2),
                "camera_3": Camera(CAMERA_3),
            }
            # Register with interactive scene so sensors update
            for cam in self.cameras.values():
                self.scene.sensors[cam.cfg.prim_path] = cam
        
        # clone and replicate (no need to filter for this environment)
        self.scene.clone_environments(copy_from_source=False)
        # add articulation to scene - we must register to scene to randomize with EventManager
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        self.cur_targets[:, self.actuated_dof_indices] = scale(
            self.actions,
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        self.cur_targets[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.cur_targets[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.prev_targets[:, self.actuated_dof_indices]
        )
        self.cur_targets[:, self.actuated_dof_indices] = saturate(
            self.cur_targets[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        # Without the target walk (runs before 2026-12-14): the motor speed guard acts on the
        # policy's targets. On in this task (cfg.limit_motor_speed is True).
        if self.motor_max_step is not None and self.target_walk_step is None:
            self.cur_targets[:, self.actuated_dof_indices] = self._speed_guard(
                self.prev_targets[:, self.actuated_dof_indices], self.cur_targets[:, self.actuated_dof_indices]
            )

        self.prev_targets[:, self.actuated_dof_indices] = self.cur_targets[:, self.actuated_dof_indices]

        # hand_dof_targets: what the joint drives get. With the target walk, the real hand's chain in its
        # order: the control law (pid3) walks each joint's target toward the policy's target at most
        # cfg.joint_target_slew_deg_s, then the driver's guard caps the motors.
        if self.target_walk_step is None:
            self.hand_dof_targets[:, self.actuated_dof_indices] = self.cur_targets[:, self.actuated_dof_indices]
        else:
            last = self.hand_dof_targets[:, self.actuated_dof_indices]
            walked = last + torch.clamp(
                self.cur_targets[:, self.actuated_dof_indices] - last, -self.target_walk_step, self.target_walk_step
            )
            if self.motor_max_step is not None:
                walked = self._speed_guard(last, walked)
            self.hand_dof_targets[:, self.actuated_dof_indices] = walked

        drive_targets = self.hand_dof_targets[:, self.actuated_dof_indices]
        if self.target_delay is not None:
            drive_targets = self.target_delay.compute(drive_targets)
        self.hand.set_joint_position_target(drive_targets, joint_ids=self.actuated_dof_indices)

    def _draw_target_delay(self, env_ids: Sequence[int] | None):
        """New dead time (physics steps, from cfg.action_delay_steps) for these envs, with an empty history:
        until it fills, the drives get the newest target."""
        n = self.num_envs if env_ids is None else len(env_ids)
        lo, hi = self.cfg.action_delay_steps
        self.target_delay.reset(env_ids)
        self.target_delay.set_time_lag(torch.randint(lo, hi + 1, (n,), dtype=torch.int, device=self.device), env_ids)

    def _speed_guard(self, last: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        """Like the real hand's driver (robot_hand VelocityGuard): scale the whole target step from `last`
        to `new` down by one factor so no motor moves faster than the motor speed cap. With
        cfg.motor_routing the motor steps come from the tendon routing (a shared extensor moves by the
        sum of its joints' steps, so a whole-finger curl gets 300 / 3 = 100 deg/s per joint); without
        it each joint counts as its own motor."""
        step = new - last
        motor_step = step if self.motor_routing is None else step @ self.motor_routing.T
        overshoot = motor_step.abs().amax(dim=-1) / self.motor_max_step
        return last + step / torch.clamp(overshoot, min=1.0).unsqueeze(-1)

    def _get_observations(self) -> dict:
        return {"policy": self.compute_reduced_observations(), "critic": self.compute_full_state()}

    def _get_rewards(self) -> torch.Tensor:
        """Framework hook. NOT an ARD edit target — ``compute_reward`` below is.

        Calls the reward workspace, publishes every component it returned to
        TensorBoard (via ``extras["log"]``), and hands the total back to the RL
        algorithm.
        """
        total_reward, reward_components = self.compute_reward()
        log_reward_components(self, total_reward, reward_components)
        return total_reward

    def compute_reward(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """<<< ARD EDIT TARGET >>> — the reward workspace.

        All reward shaping, dense/sparse signals, and termination bonuses are
        computed here, from `self.*` environment state only. Returns two things:

        1. `total_reward`: the per-env reward the policy optimises, shape (num_envs,).
        2. `reward_components`: a dict naming each individual term that went into
           the total, each also shape (num_envs,). The framework logs the mean of
           each one as `Episode/components_<name>`, so every component stays observable
           across training and can be rescaled or discarded next iteration. Use the
           same key set on every step.

        The fixed evaluation metric (`fitness_function`) is logged from
        `_get_dones`, outside this method, and must not be touched here.
        """
        # reward scales (Shadow Hand OpenAI values)
        dist_reward_scale = -10.0
        rot_reward_scale = 1.0
        rot_eps = 0.1
        action_penalty_scale = -0.0002
        reach_goal_bonus = 250
        fall_penalty = -50

        dist_rew = self.goal_dist * dist_reward_scale
        rot_rew = 1.0 / (torch.abs(self.rot_dist) + rot_eps) * rot_reward_scale
        action_penalty = torch.sum(self.actions**2, dim=-1) * action_penalty_scale

        total_reward = dist_rew + rot_rew + action_penalty
        # success bonus: object orientation within `success_tolerance` of the goal this step
        goal_bonus = torch.where(
            self.goal_resets.bool(),
            torch.full_like(total_reward, float(reach_goal_bonus)),
            torch.zeros_like(total_reward),
        )
        # fall penalty: object drifted past `fall_dist` from the in-hand position
        fall_pen = torch.where(
            self.goal_dist >= self.cfg.fall_dist,
            torch.full_like(total_reward, float(fall_penalty)),
            torch.zeros_like(total_reward),
        )
        total_reward = total_reward + goal_bonus + fall_pen

        return total_reward, {
            "dist": dist_rew,
            "rot": rot_rew,
            "action_penalty": action_penalty,
            "goal_bonus": goal_bonus,
            "fall_penalty": fall_pen,
        }

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        # Distances reused by rewards, dones, and success metrics. Stored on self
        # so `_get_rewards` can read them without recomputing, and without holding
        # any task/fitness logic that must survive reward purging.
        self.goal_dist = torch.norm(self.object_pos - self.in_hand_pos, p=2, dim=-1)
        self.rot_dist = rotation_distance(self.object_rot, self.goal_rot)

        # hold check: object orientation within `success_tolerance` for `success_hold_steps` in a row
        in_tolerance = torch.abs(self.rot_dist) <= self.cfg.success_tolerance
        self.hold_steps = torch.where(in_tolerance, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        self.goal_held = self.hold_steps >= self.success_hold_steps

        # reset when cube has fallen
        out_of_reach = self.goal_dist >= self.cfg.fall_dist

        if self.cfg.max_consecutive_success > 0:
            # Reset progress (episode length buf) on goal envs if max_consecutive_success > 0
            self.episode_length_buf = torch.where(
                self.goal_held,
                torch.zeros_like(self.episode_length_buf),
                self.episode_length_buf,
            )
            max_success_reached = self.successes >= self.cfg.max_consecutive_success

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.max_consecutive_success > 0:
            time_out = time_out | max_success_reached

        # Update successes, goal resets, and the ARD fitness metric OUTSIDE the
        # reward so `compute_reward` can be regenerated without touching them.
        self._update_success_metrics(out_of_reach, time_out)
        return out_of_reach, time_out

    def _update_success_metrics(self, out_of_reach: torch.Tensor, time_out: torch.Tensor) -> None:
        """Update success counters, goal resets, and the ARD fitness metric.

        Kept OUT of ``compute_reward`` (the ARD edit target). Runs at the end of
        ``_get_dones``, before ``_get_rewards``, and prepares ``self.goal_resets``
        for the reward's success bonus. ``self.goal_resets`` is an independent
        tensor, so the goal-pose reset below (which zeroes ``self.reset_goal_buf``)
        does not clear the flags the reward still needs to read.
        """
        # Envs whose object orientation was held at the goal long enough, this step.
        self.goal_resets = torch.where(
            self.goal_held,
            torch.ones_like(self.reset_goal_buf),
            self.reset_goal_buf,
        )
        self.successes = self.successes + self.goal_resets
        self.reset_goal_buf = self.goal_resets.clone()

        # Consecutive-success running average over envs terminating this step.
        resets = out_of_reach | time_out
        num_resets = torch.sum(resets)
        finished_cons_successes = torch.sum(self.successes * resets.float())
        self.consecutive_successes[:] = torch.where(
            num_resets > 0,
            self.cfg.av_factor * finished_cons_successes / num_resets
            + (1.0 - self.cfg.av_factor) * self.consecutive_successes,
            self.consecutive_successes,
        )

        # Fixed ARD evaluation metric (mirrors cartpole's `fitness_function` key).
        # Starting a fresh dict here also gives `_get_rewards` a clean per-step log
        # to add the reward components to; `_get_dones` runs first each step.
        log = reset_episode_log(self)
        log["consecutive_successes"] = self.consecutive_successes.mean()
        log["fitness_function"] = self.consecutive_successes.mean()

        # Sample fresh goals for envs that just reached their target.
        goal_env_ids = self.reset_goal_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(goal_env_ids) > 0:
            self._reset_target_pose(goal_env_ids)

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        assert env_ids is not None  # for type checker: _ALL_INDICES is untyped
        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)

        # reset goals
        self._reset_target_pose(env_ids)

        # reset object
        object_default_state = self.object.data.default_root_state.clone()[env_ids]
        pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), 3), device=self.device)
        pos_noise = pos_noise * torch.tensor(self.cfg.reset_position_noise, device=self.device)
        # global object positions
        object_default_state[:, 0:3] = (
            object_default_state[:, 0:3] + pos_noise + self.scene.env_origins[env_ids]
        )

        rot_noise = sample_uniform(-1.0, 1.0, (len(env_ids), 2), device=self.device)  # noise for X and Y rotation
        object_default_state[:, 3:7] = randomize_rotation(
            rot_noise[:, 0], rot_noise[:, 1], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids]
        )

        object_default_state[:, 7:] = torch.zeros_like(self.object.data.default_root_state[env_ids, 7:])
        self.object.write_root_pose_to_sim(object_default_state[:, :7], env_ids)
        self.object.write_root_velocity_to_sim(object_default_state[:, 7:], env_ids)

        # reset hand
        delta_max = self.hand_dof_upper_limits[env_ids] - self.hand.data.default_joint_pos[env_ids]
        delta_min = self.hand_dof_lower_limits[env_ids] - self.hand.data.default_joint_pos[env_ids]

        dof_pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), self.num_hand_dofs), device=self.device)
        rand_delta = delta_min + (delta_max - delta_min) * 0.5 * dof_pos_noise
        dof_pos = self.hand.data.default_joint_pos[env_ids] + self.cfg.reset_dof_pos_noise * rand_delta
        # MASA only: the sideways joints start exactly at the default pose (see
        # cfg.reset_noise_free_joint_names), and every joint starts inside its limits
        noise_free = [self.hand.joint_names.index(n) for n in self.cfg.reset_noise_free_joint_names]
        dof_pos[:, noise_free] = self.hand.data.default_joint_pos[env_ids][:, noise_free]
        dof_pos = torch.clamp(dof_pos, self.hand_dof_lower_limits[env_ids], self.hand_dof_upper_limits[env_ids])

        dof_vel_noise = sample_uniform(-1.0, 1.0, (len(env_ids), self.num_hand_dofs), device=self.device)
        dof_vel = self.hand.data.default_joint_vel[env_ids] + self.cfg.reset_dof_vel_noise * dof_vel_noise

        self.prev_targets[env_ids] = dof_pos
        self.cur_targets[env_ids] = dof_pos
        self.hand_dof_targets[env_ids] = dof_pos
        if self.target_delay is not None:
            self._draw_target_delay(env_ids)

        self.hand.set_joint_position_target(dof_pos, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)

        self.successes[env_ids] = 0
        self._compute_intermediate_values()

    def _reset_target_pose(self, env_ids):
        # reset goal rotation
        rand_floats = sample_uniform(-1.0, 1.0, (len(env_ids), 2), device=self.device)
        new_rot = randomize_rotation(
            rand_floats[:, 0], rand_floats[:, 1], self.x_unit_tensor[env_ids], self.y_unit_tensor[env_ids]
        )

        # update goal pose and markers
        self.goal_rot[env_ids] = new_rot
        goal_pos = self.goal_pos + self.scene.env_origins
        self.goal_markers.visualize(goal_pos, self.goal_rot)

        self.reset_goal_buf[env_ids] = 0
        self.hold_steps[env_ids] = 0

    def _compute_intermediate_values(self):
        # data for hand
        self.fingertip_pos = self.hand.data.body_pos_w[:, self.finger_bodies]
        self.fingertip_rot = self.hand.data.body_quat_w[:, self.finger_bodies]
        self.fingertip_pos -= self.scene.env_origins.repeat((1, self.num_fingertips)).reshape(
            self.num_envs, self.num_fingertips, 3
        )
        self.fingertip_velocities = self.hand.data.body_vel_w[:, self.finger_bodies]

        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # data for object
        self.object_pos = self.object.data.root_pos_w - self.scene.env_origins
        self.object_rot = self.object.data.root_quat_w
        self.object_velocities = self.object.data.root_vel_w
        self.object_linvel = self.object.data.root_lin_vel_w
        self.object_angvel = self.object.data.root_ang_vel_w

    def compute_reduced_observations(self):
        # Per https://arxiv.org/pdf/1808.00177.pdf Table 2
        #   Fingertip positions
        #   Object Position, but not orientation
        #   Relative target orientation
        obs = torch.cat(
            (
                self.fingertip_pos.view(self.num_envs, self.num_fingertips * 3),
                self.object_pos,
                quat_mul(self.object_rot, quat_conjugate(self.goal_rot)),
                self.actions,
            ),
            dim=-1,
        )

        return obs


    def compute_full_state(self):
        states = torch.cat(
            (
                # hand
                unscale(self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits),
                self.cfg.vel_obs_scale * self.hand_dof_vel,
                # object
                self.object_pos,
                self.object_rot,
                self.object_linvel,
                self.cfg.vel_obs_scale * self.object_angvel,
                # goal
                self.in_hand_pos,
                self.goal_rot,
                quat_mul(self.object_rot, quat_conjugate(self.goal_rot)),
                # fingertips
                self.fingertip_pos.view(self.num_envs, self.num_fingertips * 3),
                self.fingertip_rot.view(self.num_envs, self.num_fingertips * 4),
                self.fingertip_velocities.view(self.num_envs, self.num_fingertips * 6),
                # actions
                self.actions,
            ),
            dim=-1,
        )
        return states

    def render(self):
        """
        Render env and collect frames from cameras if enabled. If not, fall back to old render method.
        """

        # if cameras are not enabled, go back to default render
        if not self.cfg.enable_cameras:
            return super().render()

        # extract frames from cameras into a dict
        frames = {}
        for cam_name, cam in self.cameras.items():
            rgb_tensor = cam.data.output["rgb"][0]
            frames[cam_name] = rgb_tensor.cpu().numpy().astype(np.uint8)

        return frames


@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower


@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)


@torch.jit.script
def randomize_rotation(rand0, rand1, x_unit_tensor, y_unit_tensor):
    return quat_mul(
        quat_from_angle_axis(rand0 * np.pi, x_unit_tensor), quat_from_angle_axis(rand1 * np.pi, y_unit_tensor)
    )


@torch.jit.script
def rotation_distance(object_rot, target_rot):
    # Orientation alignment for the cube in hand and goal cube
    quat_diff = quat_mul(object_rot, quat_conjugate(target_rot))
    return 2.0 * torch.asin(torch.clamp(torch.norm(quat_diff[:, 1:4], p=2, dim=-1), max=1.0))  # changed quat convention
