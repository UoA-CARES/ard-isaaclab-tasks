"""What a training run's params/env.yaml says about the sim's lag (added 2026-12-15), for the scripts that play a
policy, so each policy gets the sim it was trained in:
  action_delay_steps    the dead time, physics steps (runs before 2026-12-15: none, (0, 0))
  damping               the joint drives' damping (before: 0.1)
  damping_range         its randomization at reset, a scale (before: 0.3 to 3)
"""

import re


def run_lag_settings(recorded: str) -> dict:
    """env.yaml text -> {"action_delay_steps": (lo, hi), "damping": float, "damping_range": (lo, hi)}."""
    delay = re.search(r"^action_delay_steps: !!python/tuple\n- (\d+)\n- (\d+)\n", recorded, re.M)
    damping = re.search(r"^  actuators:\n    fingers:\n(?:      .*\n)*?      damping: (\S+)\n", recorded, re.M)
    drange = re.search(r"^      damping_distribution_params: !!python/tuple\n      - (\S+)\n      - (\S+)\n", recorded, re.M)
    if damping is None or drange is None:
        raise ValueError("env.yaml has no joint damping or damping randomization")
    return {"action_delay_steps": (int(delay.group(1)), int(delay.group(2))) if delay else (0, 0),
            "damping": float(damping.group(1)),
            "damping_range": (float(drange.group(1)), float(drange.group(2)))}


def lag_hydra_args(settings: dict) -> dict:
    """The settings as hydra overrides (without the leading "env.")."""
    lo, hi = settings["action_delay_steps"]
    a, b = settings["damping_range"]
    return {"action_delay_steps": f"[{lo},{hi}]",
            "robot_cfg.actuators.fingers.damping": f"{settings['damping']}",
            "events.robot_joint_stiffness_and_damping.params.damping_distribution_params": f"[{a},{b}]"}
