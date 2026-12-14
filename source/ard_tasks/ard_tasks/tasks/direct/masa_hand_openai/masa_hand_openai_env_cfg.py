# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg

from ard_tasks.utils.events import randomize_rigid_body_material_cached

from ..masa_hand.hand_v2_left_config import (
    HAND_V2_LEFT_CONFIG,
    HAND_V2_LEFT_SIM_MODEL_PATH,
)


@configclass
class EventCfg:
    """Configuration for randomization (IsaacLab's Shadow Hand OpenAI EventCfg).

    Shadow's ``robot_tendon_properties`` term is left out: the MASA USD has no PhysX tendons.
    Shadow's single hand-friction term is split by material, like the real hand: rubber-like
    pads on the phalanges, smooth 3D-printed plastic everywhere else.
    """

    # -- robot
    # The USD sets no contact offset, so PhysX uses 2 * g * dt^2: 5.45 mm at this dt, while neighbouring
    # fingers are 2.1 mm apart. Fixed to Shadow's value: physics 30% faster, with no sign of fingers
    # passing through each other more. Set here because spawn.collision_props skips instanced colliders.
    robot_contact_offset = EventTerm(
        func=mdp.randomize_rigid_body_collider_offsets,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_offset_distribution_params": (0.002, 0.002),
        },
    )
    # Friction ranges are estimates until measured on the real hand (slide angle: static = tan(angle)).
    # PhysX averages the two materials in a contact, so hand-cube friction = (hand + cube) / 2.
    robot_rubber_material = EventTerm(
        func=randomize_rigid_body_material_cached,
        mode="reset",
        min_step_count_between_reset=720,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["palm_.*", ".*_(pp|ip|dp)"]),
            "static_friction_range": (1.0, 1.5),
            "dynamic_friction_range": (0.8, 1.2),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )
    robot_plastic_material = EventTerm(
        func=randomize_rigid_body_material_cached,
        mode="reset",
        min_step_count_between_reset=720,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_mcp", "arm_.*"]),
            "static_friction_range": (0.25, 0.45),
            "dynamic_friction_range": (0.2, 0.35),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )
    robot_joint_stiffness_and_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.75, 3.0),
            # (0.3, 3.0) before 2026-12-15; narrower with the dead time, so the sim is never much slower than the real hand
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    robot_joint_pos_limits = EventTerm(
        func=mdp.randomize_joint_parameters,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "lower_limit_distribution_params": (0.00, 0.01),
            "upper_limit_distribution_params": (0.00, 0.01),
            "operation": "add",
            "distribution": "gaussian",
        },
    )

    # -- object
    object_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": (0.25, 0.45),
            "dynamic_friction_range": (0.2, 0.35),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 250,
            "make_consistent": True,
        },
    )
    object_scale_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # -- scene
    reset_gravity = EventTerm(
        func=mdp.randomize_physics_scene_gravity,
        mode="interval",
        is_global_time=True,
        interval_range_s=(36.0, 36.0),  # time_s = num_steps * (decimation * dt)
        params={
            "gravity_distribution_params": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.4]),
            "operation": "add",
            "distribution": "gaussian",
        },
    )


@configclass
class MasaHandOpenAIEnvCfg(DirectRLEnvCfg):
    """IsaacLab's ShadowHandOpenAIEnvCfg settings on the MASA hand, tilted like the real setup."""

    # env
    decimation = 3
    episode_length_s = 8.0
    action_space = 21
    observation_space = 43  # (openai: fingertip pos 15 + object pos 3 + relative rot 4 + actions 21)
    state_space = 152  # (full obs 152; no fingertip forces: the real hand has no force sensors)

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 60,
        render_interval=decimation,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
        ),
    )
    # robot: arm level, palm tilted 20 deg with the fingertips down, like the real hand's setup
    # joint damping 0.02 (hand_v2_left_config: 0.1, as the runs before 2026-12-15): the sim joint then follows a
    # moving target only damping / stiffness = 20 ms behind, like the real joint once it moves; the real hand's
    # wait is the dead time below (action_delay_steps). Measured: scripts/sim_stream/sim_follow_test.py.
    robot_cfg: ArticulationCfg = HAND_V2_LEFT_CONFIG.replace(
        actuators={"fingers": HAND_V2_LEFT_CONFIG.actuators["fingers"].replace(damping=0.02)}
    )
    # real hand's joint limits (robot-hand-control-stack export)
    sim_model_path: str = HAND_V2_LEFT_SIM_MODEL_PATH
    # the real hand's motor speed limit: the driver's cap, XC330 max_velocity_deg_s in the robot's stack
    # config (300 since 2026-12; the runs before 2026-12-14 used 240), see MasaHandOpenAIEnv._apply_action.
    # The cap can be overridden on train.py (`env.motor_max_velocity_deg_s=240.0`).
    limit_motor_speed: bool = True
    motor_max_velocity_deg_s: float = 300.0
    # apply the cap per motor through the real hand's tendon routing (model.json routing_matrix),
    # like the driver's VelocityGuard. False: per joint, as in the runs before 2026-12-14
    # (`env.motor_routing=false`).
    motor_routing: bool = True
    # like the real hand's control law (pid3 command_slew_deg_s on the robot): each joint's target walks
    # toward the policy's target at most this fast (deg/s), before the motor guard. 0: off, the guard then
    # acts on the policy's targets, as in the runs before 2026-12-14 (`env.joint_target_slew_deg_s=0`).
    joint_target_slew_deg_s: float = 100.0
    # the real hand's dead time (it waits ~80-100 ms, then follows): the joint drives get the targets (after the
    # walk and the guard) this many physics steps (1/60 s) late, drawn per env at every reset from [min, max].
    # 3-5 steps: 50-83 ms, so with the 20 ms of the drives' damping 80-112 ms in all, as the real index (65-80 ms) and
    # little (85-135 ms) in follow_test 2026-12-14_17-51-51. (0, 0): off, as in the runs before 2026-12-15.
    action_delay_steps: tuple[int, int] = (3, 5)
    actuated_joint_names = [
        "palm_abd_add",
        "index_mcp1",
        "index_mcp2",
        "index_pip",
        "index_dip",
        "middle_mcp1",
        "middle_mcp2",
        "middle_pip",
        "middle_dip",
        "ring_mcp1",
        "ring_mcp2",
        "ring_pip",
        "ring_dip",
        "little_mcp1",
        "little_mcp2",
        "little_pip",
        "little_dip",
        "thumb_mcp1",
        "thumb_mcp2",
        "thumb_pip",
        "thumb_dip",
    ]
    fingertip_body_names = [
        "index_dp",
        "middle_dp",
        "ring_dp",
        "little_dp",
        "thumb_dp",
    ]

    # in-hand object: the real cube, 5 cm and 48 g. DexCube is 6 cm, so it is scaled by 5/6
    # (collision and visual together); the mass replaces the asset's own 0.216 kg.
    object_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            scale=(0.05 / 0.06,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0025,
                max_depenetration_velocity=1000.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.048),
            semantic_tags=[("class", "cube")],
        ),
        # over the fingers, measured from the STag marker (the env frame's origin, see HAND_V2_LEFT_CONFIG)
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0011, 0.19462, 0.00386), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    # goal object (same size as the in-hand object)
    goal_object_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/goal_marker",
        markers={
            "goal": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(0.05 / 0.06,) * 3,
            )
        },
    )
    # scene
    # clone_in_fabric off (IsaacLab's default; Shadow uses on): with this hand's USD, the
    # Fabric copies of env_0 get no mesh points, so every env but env_0 is invisible in the
    # viewer (physics is unaffected). Scene creation at 8192 envs took 17 s vs 18 s with it on.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8192, env_spacing=0.75, replicate_physics=True, clone_in_fabric=False
    )

    # Cameras
    enable_cameras: bool = False

    # reset
    reset_position_noise = (0.03, 0.015, 0.01)  # range of position at reset (x, y, z)
    reset_dof_pos_noise = 0.2  # range of dof pos at reset
    reset_dof_vel_noise = 0.0  # range of dof vel at reset
    # joints reset exactly to the default pose (no noise): they move fingers sideways, and
    # neighbouring fingers are only 2.1 mm apart, so noise there starts fingers interlocked
    reset_noise_free_joint_names = ["palm_abd_add", "thumb_mcp1", "index_mcp1", "middle_mcp1", "ring_mcp1", "little_mcp1"]

    # task / observation settings (Shadow Hand OpenAI values)
    vel_obs_scale = 0.2
    act_moving_average = 0.3
    fall_dist = 0.24
    success_tolerance = 0.4
    success_hold_time_s = 0.5  # object must stay within success_tolerance this long (s) to count as a success
    max_consecutive_success = 50
    av_factor = 0.1

    # domain randomization config
    events: EventCfg = EventCfg()
    # at every time-step add gaussian noise + bias. The bias is a gaussian sampled at reset
    action_noise_model: NoiseModelWithAdditiveBiasCfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.05, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.015, operation="abs"),
    )
    # at every time-step add gaussian noise + bias. The bias is a gaussian sampled at reset
    observation_noise_model: NoiseModelWithAdditiveBiasCfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.002, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.0001, operation="abs"),
    )
