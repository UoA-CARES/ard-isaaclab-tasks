import torch
import isaaclab.utils.math as math_utils

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

# Set this to opengl convention to match the camera orientation in Isaac Sim viewport. The default USD convention is Y-up, which is different from the OpenGL convention (Z-up).
COORD_SYS = "opengl"

# Isometric view camera 0
CAMERA_0 = CameraCfg(
    prim_path = "/World/envs/env_.*/camera_0",
    width=640,
    height=480,
    offset = CameraCfg.OffsetCfg(
        pos = (-0.5989, -0.33038, 0.38386),
        rot = (0.75123, 0.45663, -0.24949, -0.40607),
        convention = COORD_SYS
    ),
    data_types = ["rgb"],
    spawn = sim_utils.PinholeCameraCfg(
        focal_length = 18,
    )
)

# Isometric view camera 1
CAMERA_1 = CameraCfg(
    prim_path = "/World/envs/env_.*/camera_1",
    width=640,
    height=480,
    offset = CameraCfg.OffsetCfg(
        pos = (0.3011, -0.19538, 0.34386),
        rot = (0.85514, 0.45061, 0.11546, 0.22883),
        convention = COORD_SYS
    ),
    data_types = ["rgb"],
    spawn = sim_utils.PinholeCameraCfg(
        focal_length = 18,
    )
)

# Front view camera
CAMERA_2 = CameraCfg(
    prim_path = "/World/envs/env_.*/frontview_camera",
    width=640,
    height=480,
    offset = CameraCfg.OffsetCfg(
        pos = (0.1011, 0.80462, 0.09386),
        rot = (-0.00226, -0.00243, -0.68008, -0.73313),
        convention = COORD_SYS
    ),
    data_types = ["rgb"],
    spawn = sim_utils.PinholeCameraCfg(
        focal_length = 18,
    )
)

# Top view cameras
CAMERA_3 = CameraCfg(
    prim_path="/World/envs/env_.*/camera_3",
    width=640,
    height=480,
    offset = CameraCfg.OffsetCfg(
        pos = (0.0011, 0.15462, 0.94386),
        rot = (0, 0, 0, -1),
        convention = COORD_SYS
    ),
    data_types = ["rgb"],
    spawn = sim_utils.PinholeCameraCfg(
        focal_length = 20,
    )
)

