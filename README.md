# ard-isaaclab-tasks

**Contents:** [Introduction](#introduction) · [Compatibility](#compatibility) · [Installation](#installation) · [How to use](#how-to-use) · [Repository layout](#repository-layout) · [License](#license)

## Introduction

### What is it?

`ard-isaaclab-tasks` is the IsaacLab task substrate for the **Autonomous RL Designer (ARD)**: a research framework that uses an LLM to generate reward functions, trains them with PPO in IsaacLab, and reflects on VLM evaluations of rollout videos to iterate. This repo only holds the RL training side, the IsaacLab tasks ARD trains against. The LLM/VLM loop itself lives elsewhere.

This is an **external IsaacLab project** (generated via `isaaclab.sh --new`): the source tree lives outside the core IsaacLab repository and is installed as an editable extension against an existing IsaacLab 2.3.2 install.

### Current task support

Tasks are copied from the official IsaacLab 2.3.2 source (except the MASA hand task) and registered as `Isaac-ARD-*`.

| Task ID | Description |
| --- | --- |
| `Isaac-ARD-Cartpole-v0` | Classic cartpole balancing, single-agent and low-DoF. The fast smoke-test task. |
| `Isaac-ARD-Humanoid-Direct-v0` | A humanoid robot (21 actuated joints) learns to run forward. Based on the official `Isaac-Humanoid-Direct-v0` task. |
| `Isaac-ARD-Repose-Cube-Shadow-Direct-v0` | Shadow Hand reposes a cube to a target orientation from **state** observations. Config, spaces and agent hyperparameters are a verbatim migration of the official `Isaac-Repose-Cube-Shadow-Direct-v0` benchmark. |
| `Isaac-ARD-Repose-Cube-Shadow-Vision-Direct-v0` | Shadow Hand reposes a cube to a target orientation from **vision** (TiledCamera + CNN feature extractor). Verbatim migration of the official `Isaac-Repose-Cube-Shadow-Vision-Direct-v0` benchmark. |
| `Isaac-ARD-Repose-Cube-Masa-FF-Direct-v0`<br>`Isaac-ARD-Repose-Cube-Masa-LSTM-Direct-v0` | Our **MASA hand** (21 actuated joints) reposes a cube to a target orientation. Based on IsaacLab's Shadow Hand OpenAI task, with settings changed to match the real hand. |
| `Isaac-ARD-Repose-Cube-Shadow-OpenAI-FixedWrist-FF-Direct-v0`<br>`Isaac-ARD-Repose-Cube-Shadow-OpenAI-FixedWrist-LSTM-Direct-v0` | IsaacLab's **Shadow Hand OpenAI** task with the wrist locked (18 actuated joints) and the MASA hand's motor speed cap. Used for a fair comparison with the MASA tasks. |

Run `python scripts/list_envs.py` to list all tasks.

## Compatibility

Tested on Ubuntu 24.04 with Isaac Sim 5.1 and Python 3.11.

## Installation

1. Install Isaac Lab 2.3.2 by following the [official installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/isaaclab_pip_installation.html). The conda or uv install is recommended because it puts `python` on PATH with Isaac Sim's bundled interpreter; substitute `<isaaclab>` below with the path to your IsaacLab clone (e.g. `~/IsaacLab`).

2. Clone this repo **outside** the IsaacLab directory.

3. Install this project as an editable extension using a Python interpreter that has Isaac Lab installed:

   ```bash
   conda activate env_isaaclab
   cd ard-isaaclab-tasks
   python -m pip install -e source/ard_tasks
   ```

## How to use

### Directly running

#### Local running

Once the conda/uv env is activated, `python` already points at Isaac Sim's interpreter.

**Sanity check.** Run a task with a zero-action policy first, to confirm that the environment starts and steps without rl_games:

```bash
python scripts/zero_agent.py --task Isaac-ARD-Cartpole-v0 --num_envs 4
```

**Train:**

```bash
python scripts/train.py --task Isaac-ARD-Repose-Cube-Shadow-Direct-v0 --headless
```

**Play** a trained policy. With `--video`, several cameras around the task record it, and the video is saved in the run's log folder:

```bash
python scripts/play.py --task Isaac-ARD-Repose-Cube-Shadow-Direct-v0 --headless --video --num_envs 1
```

**Parameters** of `train.py` (Train), `play.py` (Play), `docker_train.py` (Docker) and `hpc_train.py` (HPC):

| Parameter | Train | Play | Docker | HPC | Default | Description |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| `--task` | ✓ | ✓ | ✓ | ✓ | none | Task ID. Required. |
| `--num_envs` | ✓ | ✓ | ✓ | ✓ | task config | Number of parallel environments. For training, the batch size must stay divisible by `minibatch_size` in the agent config. |
| `--seed` | ✓ | ✓ | ✓ | ✓ | agent config | Random seed. `-1` picks a random one. |
| `--checkpoint` | ✓ | ✓ | ✓ | ✓ | none | Path to a model checkpoint. Train continues from it. Play uses the best checkpoint of the latest run if it is not set. |
| `--agent` | ✓ | ✓ | ✓ | ✓ | `rl_games_cfg_entry_point` | Name of the agent config entry point. |
| `--headless` | ✓ | ✓ | ✓ | ✓ | off | Run without a window. Always use it with Docker and on the HPC, where no window is possible. |
| `--enable_cameras` | ✓ | ✓ | ✓ | | off | Turn on camera sensors. Required for vision tasks, set automatically by `--video`. Not on the HPC: cameras in Isaac Sim 5.1 crash with its GPU driver, version 595 ([known problem](https://forums.developer.nvidia.com/t/enable-cameras-casues-unknown-failure-on-headless-server/366918)). They need driver 580, which only the HPC administrators can install. |
| `--device` | ✓ | ✓ | ✓ | ✓ | `cuda:0` | Simulation device: `cpu`, `cuda` or `cuda:N`. |
| `--video` | ✓ | ✓ | ✓ | | off | Record video. Play always uses one environment with this flag, and stops after one video. Not on the HPC, for the same reason as `--enable_cameras`. |
| `--video_length` | ✓ | ✓ | ✓ | | `200` | Video length in steps. |
| `--video_interval` | ✓ | | ✓ | | `2000` | Steps between the starts of two videos. |
| `--max_iterations` | ✓ | | ✓ | ✓ | agent config | Number of training epochs. |
| `--early-stop-patience` | ✓ | | ✓ | ✓ | `-1` (off) | Stop when `fitness_function` (see [Preparing a workspace for ARD](#preparing-a-workspace-for-ard)) has not improved for this many epochs. |
| `--sigma` | ✓ | | ✓ | ✓ | none | Initial standard deviation of the policy. |
| `--distributed` | ✓ | | | | off | Train on multiple GPUs or nodes. |
| `--track` | ✓ | | ✓ | | off | Log to Weights & Biases. Needs `--wandb-entity`. Not on the HPC, which has no private way to receive your W&B key. |
| `--wandb-entity` | ✓ | | ✓ | | none | W&B user or team. |
| `--wandb-project-name` | ✓ | | ✓ | | agent config name | W&B project. |
| `--wandb-name` | ✓ | | ✓ | | run folder name | W&B run name. |
| `--ray-proc-id` | ✓ | | ✓ | ✓ | none | Set automatically by Ray. |
| `--export_io_descriptors` | ✓ | | ✓ | ✓ | off | No effect here: only for manager-based tasks. |
| `--use_last_checkpoint` | | ✓ | | | off | Without `--checkpoint`, load the last saved model instead of the best one. |
| `--use_pretrained_checkpoint` | | ✓ | | | off | Load the checkpoint published by IsaacLab, if the task has one. |
| `--real-time` | | ✓ | | | off | Play at real-time speed, if possible. |
| `--disable_fabric` | | ✓ | | | off | No effect: `play.py` accepts it but does not use it. |
| `--max_runtime_hours` | | | | ✓ | `24` | The HPC stops the job after this many hours. |
| `--job_id` | | | | ✓ | none | Do not start a new job, but wait for this one and get its results. |

All four scripts also accept the other IsaacLab launcher options. Use `--help` with `train.py` or `play.py` to see them.

#### Docker running

`scripts/docker_train.py` trains in a Docker container. Its parameters are in the table above (column Docker). It saves the output in the same folders as `train.py`:

```bash
python scripts/docker_train.py --task Isaac-ARD-Repose-Cube-Shadow-Direct-v0 --headless
```

**Setup**, once per machine: install [Docker](https://docs.docker.com/engine/install/ubuntu/) (it must run without `sudo`) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then download the official Isaac Lab image (17 GB). Isaac Sim and Isaac Lab are not needed on the machine itself.

```bash
docker pull nvcr.io/nvidia/isaac-lab:2.3.2
```

#### HPC running

`scripts/hpc_train.py` trains on the [CARES HPC](https://uoa-cares.github.io/hpc-client/). Its parameters are in the table above (column HPC):

```bash
python scripts/hpc_train.py --task Isaac-ARD-Repose-Cube-Shadow-Direct-v0 --headless
```

The HPC can't show the training live, so the script prints the state of the job every minute. The printed text of the training is saved as `logs/hpc/<job_id>.log` at the end.

**Setup**, once per machine:

1. Ask the HPC administrators for an [account](https://uoa-cares.github.io/hpc-client/#step-1-request-an-account). You need the HPC password, the NAS password and the scheduler URL.

2. Do the Docker setup above, and let Docker [trust the HPC registry](https://uoa-cares.github.io/hpc-client/docker/#trusting-the-cares-docker-registry).

3. Install the HPC client and the tools for the NAS:

   ```bash
   conda activate env_isaaclab
   pip install git+https://github.com/UoA-CARES/hpc-client.git
   hpc-client configure --scheduler-url http://<scheduler-host>:8080
   sudo apt install cifs-utils rsync smbclient
   ```

4. Add your login to `~/.bashrc`, then open a new terminal. Keep the single quotes, they make special characters safe:

   ```bash
   export UPI='<your UPI>'
   export HPC_PASSWORD='<your HPC password>'
   export NAS_PASSWORD='<your NAS password>'
   ```

5. Check the NAS. This script mounts it on `~/hpc_outputs` if it is not mounted. Then `sudo` asks for the password of your computer, which the script never sees or saves:

   ```bash
   python scripts/hpc_mount.py
   ```

Repeat step 5 after a restart of your computer. While the NAS is mounted, `hpc_train.py` never asks for a password, so ARD can call it automatically. It also logs in to the HPC when needed.

**You can stop the script** or close the terminal. The job continues without it:

```bash
python scripts/hpc_train.py --job_id <job_id>  # wait for the job again and get its results
hpc-client jobs                                # list your jobs
hpc-client cancel <job_id>                     # stop a job
```

#### Training status

`train.py`, `docker_train.py` and `hpc_train.py` all end in the same way, so that ARD can read how a training ended. The last printed line is the status, and the exit code is the same number:

| Exit code | Last line | Meaning | What ARD does |
| :---: | --- | --- | --- |
| 0 | `[status] 0 complete` | The training reached its last epoch, or stopped early because of `--early-stop-patience`. | Uses the result. |
| 1 | `[status] 1 controlled break: <reason>` | The training code failed, mostly because of the reward function. For example an error in `compute_reward`, or invalid numbers (NaN). | Uses the result: the reason, and the full error text above it. |
| 2 | `[status] 2 tech break: <reason>` | Anything else. For example no free GPU memory, a missing package, a wrong argument, a failed `--video` (see its requirements in the table above), a problem with Docker, the HPC or the NAS, or a stop from outside. | Starts the training again. |

A `train.py` that crashes or is killed can't print this line, and then its exit code is another number. Read every number except 0 and 1 as 2.

### Preparing a workspace for ARD

**The `compute_reward` contract.** Every task's environment class splits its reward in two, so ARD's AST-level code generator can rewrite it unambiguously:

```python
def _get_rewards(self) -> torch.Tensor:
    """Framework hook. NOT an ARD edit target — `compute_reward` below is."""
    total_reward, reward_components = self.compute_reward()
    log_reward_components(self, total_reward, reward_components)
    return total_reward

def compute_reward(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """<<< ARD EDIT TARGET >>> — the reward workspace."""
    ...
    return total_reward, {"name": component_tensor, ...}
```

ARD edits only `compute_reward`. TensorBoard records every entry of the dict as `Episode/components_<name>`, the total reward as `Episode/components_total`, and the fixed evaluation metric as `Episode/fitness_function`.

**`ard_meta.yaml`.** Each task directory carries an `ard_meta.yaml`: the task id, the path to its env file, and a natural-language task description, meant to be handed to the external ARD framework directly as its `--taskconfig`:

```yaml
# source/ard_tasks/ard_tasks/tasks/direct/cartpole/ard_meta.yaml
task: "Isaac-ARD-Cartpole-v0"
env_file: "source/ard_tasks/ard_tasks/tasks/direct/cartpole/cartpole_env.py"
description: >
  Balance a pole upright on a cart by applying horizontal forces to the cart. ...
```

| Field | Used by | Description |
| --- | --- | --- |
| `task` | all tasks | Task ID. |
| `env_file` | all tasks | Path to the environment file with `compute_reward`, the only function ARD edits. |
| `supporting_files` | all tasks except `cartpole` | Optional. List of extra files that give the LLM more context, such as the task config (with the simulation settings) and the robot config. |
| `description` | all tasks | What the robot should do, in plain language. |
| `task_specific_instruction` | `humanoid`, `masa_hand`, `shadow_hand` | Optional. How to judge success and undesirable behavior in the video. |

**Starting from a clean slate.** ARD regenerates each task's reward from scratch rather than editing an existing one, so every `compute_reward` in this repo ships **blank** — it returns a zero reward and an empty component dict. No reference reward leaks into the LLM's prompt, and no branch juggling is needed to keep it that way.

The official IsaacLab reward for each task is archived in [`docs/REFERENCE_REWARDS.md`](docs/REFERENCE_REWARDS.md), already rewritten to the two-output `compute_reward` contract. Paste one back into a task env when you want a hand-written baseline to compare an ARD-designed reward against.

## Repository layout

The layout mirrors what `<isaaclab>/isaaclab.sh --new` produces for an external project:

```
ard-isaaclab-tasks/
├── source/ard_tasks/              # editable extension (`pip install -e`)
│   └── ard_tasks/
│       ├── tasks/direct/
│       │   ├── cartpole/           # Isaac-ARD-Cartpole-v0 + ard_meta.yaml
│       │   ├── humanoid/           # Isaac-ARD-Humanoid-Direct-v0 + ard_meta.yaml
│       │   ├── shadow_hand/        # Isaac-ARD-Repose-Cube-Shadow-Direct-v0 (state) + ard_meta.yaml
│       │   ├── masa_hand/          # Isaac-ARD-Repose-Cube-Masa-FF/LSTM-Direct-v0 + ard_meta.yaml + robot USD
│       │   ├── shadow_hand_fixed_wrist/  # Isaac-ARD-Repose-Cube-Shadow-OpenAI-FixedWrist-FF/LSTM-Direct-v0
│       │   └── shadow_hand_vision/ # Isaac-ARD-Repose-Cube-Shadow-Vision-Direct-v0 (+ -Play-v0) + ard_meta.yaml
│       └── utils/
│           ├── events.py           # faster versions of IsaacLab's randomization terms
│           ├── reward_logging.py   # publishes compute_reward's components to TensorBoard
│           └── rl_games_observers.py  # fitness-plateau early stopping
├── scripts/
│   ├── train.py                    # train a policy with rl_games
│   ├── docker_train.py             # the same in a Docker container
│   ├── hpc_train.py                # the same on the CARES HPC
│   ├── hpc_mount.py                # check that the HPC results folder is mounted, or mount it
│   ├── training_status.py          # the status at the end of train.py, docker_train.py and hpc_train.py
│   ├── play.py                     # run a trained policy, optionally record video
│   ├── zero_agent.py               # run a task with zero actions (sanity check)
│   ├── list_envs.py                # list all tasks
│   ├── multi_video_wrapper.py      # multi-camera video recording, used by play.py
│   ├── real_hand_pose.py           # move the real MASA hand to a chosen pose over ROS 2
│   └── real_deploy/                # run a trained MASA policy on the real hand
│       ├── export_policy.py        # export a trained policy for deployment
│       ├── policy_core.py          # run the policy outside Isaac Sim
│       └── deploy_window.py        # deployment window, shows the real and target cube
├── docs/
│   └── REFERENCE_REWARDS.md         # archived official rewards (compute_reward form)
├── Dockerfile                       # image for docker_train.py and hpc_train.py
└── source/ard_tasks/{setup.py,pyproject.toml,config/extension.toml,...}
```

## License

MIT, see [`LICENSE`](LICENSE).
