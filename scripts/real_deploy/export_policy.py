"""Export trained policies to outputs/real_deploy/<name>.pt (read by policy_core.py).

Needs torch and rl_games, not Isaac Sim:

    /home/lee/anaconda3/envs/env_isaaclab/bin/python scripts/real_deploy/export_policy.py

Without arguments it exports the best checkpoint of every outputs/masa_oai_pads_* run, named by the
label in the folder name (masa_oai_pads_walk100_local_seed42_2026-12-14 -> walk100.pt). The settings
come from each run's own recorded config (.hydra/config.yaml), not from the current code.

Another RL algorithm or library needs one more loader like load_rl_games: it returns a torch module,
observation (1, obs_dim) -> action (1, 21) in [-1, 1], with the algorithm's own input scaling and
clipping inside. The rest (task settings, file, checks) is shared: task_settings and save_policy.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import time

import torch
import yaml

from policy_core import POLICY_DIR, REPO, trained_in_hand_root

MODEL_JSON = os.path.join(
    REPO, "source/ard_tasks/ard_tasks/tasks/direct/masa_hand/assets/hand_v2_left/model.json"
)
CHECKPOINT = "output/logs/rl_games/*/*/nn/masa_hand*_ff.pth"  # rl_games' best checkpoint (masa_hand_openai_ff in runs before the 2026-12-15 rename)

# The order PhysX gives the joints and the fingertip links: level by level from the palm, not finger
# by finger. The env sorts by these indices, so the order in its config file does not matter.
# Both lists were compared with the running sim (2026-11-25).
JOINT_NAMES = [
    "index_mcp1", "middle_mcp1", "palm_abd_add", "thumb_mcp1",
    "index_mcp2", "middle_mcp2", "little_mcp1", "ring_mcp1", "thumb_mcp2",
    "index_pip", "middle_pip", "little_mcp2", "ring_mcp2", "thumb_pip",
    "index_dip", "middle_dip", "little_pip", "ring_pip", "thumb_dip",
    "little_dip", "ring_dip",
]  # fmt: skip
FINGERTIP_NAMES = ["index_dp", "middle_dp", "thumb_dp", "little_dp", "ring_dp"]


def only(pattern):
    found = glob.glob(pattern)
    if len(found) != 1:
        raise FileNotFoundError(f"expected one file for {pattern}, found {found}")
    return found[0]


# ---------------------------------------------------------------- shared by every algorithm
def space_size(space):
    """43, or the recorded '{"type": "python", "space": "Box", "value": 43}'."""
    return space if isinstance(space, int) else json.loads(space)["value"]


def task_settings(env):
    """What the real hand needs to know about the task. Nothing about the algorithm."""
    if not env["limit_motor_speed"]:
        raise ValueError("trained without the speed cap, which policy_core.py always applies")
    with open(MODEL_JSON) as f:
        limits = {j["urdf_name"]: j["limits_rad"] for j in json.load(f)["joints"]}
    init = env["robot_cfg"]["init_state"]
    in_hand = list(env["object_cfg"]["init_state"]["pos"])
    in_hand[2] = 0.00386  # as in the env
    return {
        "obs_dim": space_size(env["observation_space"]),
        "joint_names": JOINT_NAMES,
        "fingertip_names": FINGERTIP_NAMES,
        "lower": [limits[n][0] for n in JOINT_NAMES],
        "upper": [limits[n][1] for n in JOINT_NAMES],
        "physics_dt": env["sim"]["dt"],
        "decimation": env["decimation"],
        "act_moving_average": env["act_moving_average"],
        "motor_max_velocity_deg_s": env["motor_max_velocity_deg_s"],
        # runs before 2026-12-14 have no target walk: their speed cap acts on the policy's targets
        "joint_target_slew_deg_s": env.get("joint_target_slew_deg_s", 0.0),
        "success_tolerance": env["success_tolerance"]/2,
        "root_pos": init["pos"],
        "root_quat": init["rot"],
        "in_hand_pos": in_hand,
    }


def save_policy(name, module, meta):
    """Trace the module, check it against the original, and write outputs/real_deploy/<name>.pt."""
    module.eval()
    obs_dim, act_dim = meta["obs_dim"], len(meta["joint_names"])
    with torch.inference_mode():
        traced = torch.jit.trace(module, torch.zeros(1, obs_dim))
        worst = 0.0
        for scale in (0.1, 1.0, 5.0, 50.0):  # inside and far outside the training range
            obs = scale * torch.randn(200, 1, obs_dim)
            a, b = torch.stack([module(o) for o in obs]), torch.stack([traced(o) for o in obs])
            if a.shape != (200, 1, act_dim) or not torch.isfinite(a).all() or a.abs().max() > 1.0:
                raise ValueError(f"{name}: the module does not give {act_dim} actions in [-1, 1]")
            worst = max(worst, (a - b).abs().max().item())
        if worst > 1e-5:
            raise ValueError(f"{name}: the traced network differs from the original by {worst:.1e}")
        times = []
        for o in 5.0 * torch.randn(300, 1, obs_dim):
            t = time.perf_counter()
            traced(o)
            times.append((time.perf_counter() - t) * 1e3)
    os.makedirs(POLICY_DIR, exist_ok=True)
    out = os.path.join(POLICY_DIR, name + ".pt")
    torch.jit.save(traced, out, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{os.path.relpath(out, REPO)}  <-  {meta['source']}, {meta['motor_max_velocity_deg_s']:g} deg/s,"
          f" traced = original within {worst:.0e}, {sorted(times[50:])[125]:.2f} ms per step")


# ---------------------------------------------------------------- rl_games (PPO)
class RlGamesActor(torch.nn.Module):
    """rl_games' own network, with its input scaling. The mean action, clipped as in its player."""

    def __init__(self, model, clip_obs, clip_actions):
        super().__init__()
        self.model, self.clip_obs, self.clip_actions = model, clip_obs, clip_actions

    def forward(self, obs):
        obs = self.model.norm_obs(torch.clamp(obs, -self.clip_obs, self.clip_obs))
        mean = self.model.a2c_network({"obs": obs, "is_train": False})[0]
        return torch.clamp(mean, -self.clip_actions, self.clip_actions)


def load_rl_games(run_dir, agent, obs_dim):
    """(module, source text). The network is built by rl_games from the run's recorded config."""
    from rl_games.algos_torch.model_builder import ModelBuilder

    path = only(os.path.join(run_dir, CHECKPOINT))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = agent["config"]
    model = ModelBuilder().load(copy.deepcopy(agent)).build({
        "actions_num": len(JOINT_NAMES), "input_shape": (obs_dim,), "num_seqs": 1, "value_size": 1,
        "normalize_value": cfg["normalize_value"], "normalize_input": cfg["normalize_input"],
    })
    if model.is_rnn():
        raise NotImplementedError("recurrent policies need a module with reset(); not written yet")
    model.load_state_dict(ckpt["model"])  # strict: stops if the config does not fit the checkpoint
    model.eval()
    return (RlGamesActor(model, agent["env"]["clip_observations"], agent["env"]["clip_actions"]),
            f"rl_games {agent['algo']['name']}, epoch {ckpt['epoch']}, {os.path.relpath(path, REPO)}")


def export(run_dir, name=None):
    with open(only(os.path.join(run_dir, "output/outputs/*/*/.hydra/config.yaml"))) as f:
        cfg = yaml.safe_load(f)
    meta = task_settings(cfg["env"])
    if not trained_in_hand_root(meta):
        print(f"skipped (trained in the old sim frame): {os.path.relpath(run_dir, REPO)}")
        return
    module, source = load_rl_games(run_dir, cfg["agent"]["params"], meta["obs_dim"])
    meta["source"] = source
    meta["run"] = os.path.basename(run_dir)
    save_policy(name or f"v{meta['motor_max_velocity_deg_s']:g}", module, meta)


def run_name(run_dir, labels):
    """masa_oai_pads_<label>_local_seed42_<date> -> <label>, or <label>_<date> if two runs share the label."""
    m = re.match(r"masa_oai_pads_(.+)_local_seed\d+_(.+)$", os.path.basename(run_dir))
    if not m:
        return None  # not this naming: v<speed> as before
    return m.group(1) if labels.count(m.group(1)) == 1 else f"{m.group(1)}_{m.group(2)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run folders (default: outputs/masa_oai_pads_*)")
    args = parser.parse_args()
    runs = [os.path.abspath(r) for r in args.runs or sorted(glob.glob(os.path.join(REPO, "outputs", "masa_oai_pads_*")))]
    labels = [m.group(1) for r in runs if (m := re.match(r"masa_oai_pads_(.+)_local_seed\d+_", os.path.basename(r)))]
    for run in runs:
        try:  # one bad folder (no run inside, no speed cap) must not stop the others
            export(run, run_name(run, labels))
        except (FileNotFoundError, ValueError) as e:
            print(f"skipped {os.path.relpath(run, REPO)}: {e}")
