# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
MASA Hand cube-repose environment (reduced policy observations, full-state critic).

Started from IsaacLab's Shadow Hand OpenAI settings (``Isaac-Repose-Cube-Shadow-OpenAI-FF/LSTM-Direct-v0``),
then changed to match the real MASA hand. The robot definition is in ``masa_hand/hand_v2_left_config.py``, with its USD.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0",
    entry_point=f"{__name__}.masa_hand_env:MasaHandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.masa_hand_env_cfg:MasaHandEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_ff_cfg.yaml",
    },
)

gym.register(
    id="Isaac-ARD-Repose-Cube-Masa-LSTM-Direct-v0",
    entry_point=f"{__name__}.masa_hand_env:MasaHandEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.masa_hand_env_cfg:MasaHandEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_lstm_cfg.yaml",
    },
)
