# Thumb precision test

Measures how precisely classical control puts the MASA hand's thumb tip on keypoints of the other fingers, in simulation and on the real hand, and the gap between the two. Inverse kinematics (IK: finding the joint angles that put a point at a target) gives one hand pose per keypoint, and joint position control holds it. No learning.

| File | What it does | Python |
| --- | --- | --- |
| `thumb_core.py` | Keypoints, IK, collision check, error measures. Running it makes the plan. | Isaac conda env |
| `run_sim.py` | Runs the plan in Isaac Lab, all trials at once. | Isaac conda env |
| `run_real.py` | Runs the plan on the real hand over ROS 2, one trial after another. | System Python, after `jazzy` |
| `compare.py` | Puts a sim result and a real result side by side: the sim-to-real gap. | Either |

All results go to `outputs/thumb_precision/`. Every script has `--help`.

## How to run

From the repo root:

1. **Make the plan** (once, about 2.5 min). It writes `plan.json`: one pose and one pre-pose per keypoint, and the trial order (14 keypoints, 3 repeats each).

   ```bash
   python scripts/thumb_precision/thumb_core.py
   ```

2. **Simulation** (about 15 s). Writes `sim_<time>.json` and `.npz`. With `--video` (about 30 s), also `sim_<time>.mp4`: a close-up of each target's first trial, with the live distance from the thumb tip to the aim point.

   ```bash
   python scripts/thumb_precision/run_sim.py --headless
   python scripts/thumb_precision/run_sim.py --headless --video
   ```

3. **Real hand.** On the robot computer: the control stack running, torque on, a control law that follows targets (not `compliant`), and the frame adapter:

   ```bash
   ros2 run robot_hand urdf_target_adapter --ros-args -p config_file_path:=<robot.yaml>
   ```

   Then on this computer (`jazzy` sources ROS 2 and joins the robot computer's network). Writes `real_<time>.json` and `.npz`.

   ```bash
   jazzy
   python3 scripts/thumb_precision/run_real.py                                          # dry run: checks only
   python3 scripts/thumb_precision/run_real.py --send --targets index_tip --repeats 1   # short first try
   python3 scripts/thumb_precision/run_real.py --send                                   # all 42 trials, about 6 min
   python3 scripts/thumb_precision/run_real.py --send --video                           # the same, filmed
   ```

   `--video` records the camera as `real_<time>.mp4`. Each image shows the trial, its phase and the live distance from the thumb tip to the aim point. It needs the camera running (`ros2 launch cube_perception camera.launch.py`) and ffmpeg. Before the run, it saves the camera's view to `camera_view.png`, so you can check that the hand is in the picture.

4. **Compare** the newest real result with the sim result of the same plan. Writes `compare_<time>.json` and `.png`.

   ```bash
   python scripts/thumb_precision/compare.py
   ```

## What one trial does

The same in sim and on the real hand: start at the open hand (all joints 0) and move to the planned pose in a straight line in joint space at 30 deg/s. On the way, stop 1 s at the pre-pose, where the thumb is still at least 5 mm from every link: the real thumb lags while it moves, and the stop lets it catch up before the short final approach. At the pose, wait 2 s, then average the measured joint angles over 0.5 s. Forward kinematics (joint angles to positions, the control stack's own code) turns them into the thumb tip and keypoint positions. On the real hand, the hand goes back to the open hand after each trial, the same way.

| Measure (mm) | Meaning |
| --- | --- |
| thumb error | measured thumb tip to where it was sent |
| finger error | measured keypoint to where it should be |
| relative error | measured thumb tip to measured keypoint: decides whether they touch |
| gap (`compare.py`) | distance between where a point ended in sim and on the real hand, for the same command |

`compare.py` also gives the error of each joint (measured - commanded) in sim and on the real hand, and how much the thumb tip moves between repeats.

## Safety on the real hand

- Without `--send`, `run_real.py` sends nothing: it has no way to send targets at all.
- With `--send`, it first checks that the torque is on, the controller is running, the law is not `compliant`, the adapter is listening, and no other program sends targets. Then it asks y/N.
- It stops at once if the joint angles stop arriving, the torque goes off, or the controller stops or changes its law. Ctrl+C also stops it. The hand then holds its last target, and the finished trials are saved.

## Notes

- Results are tied to their plan. After a new plan, run the sim and the real hand again: `compare.py` refuses results from different plans.
- To try `compare.py` without the robot, compare a sim result with itself. Every gap should be 0.00:
  `python scripts/thumb_precision/compare.py --real outputs/thumb_precision/sim_<time>.json`
- The measurement comes from the joint encoders and the URDF, so it cannot see errors in link lengths or in the encoders' zero points. Cameras would be needed for those.
- `index_pp_pad` and `middle_pp_pad` are not tested: the plan found no pose (or no path to it) without a collision.
- Targets marked `*` (hard) are tested, but their result says more about collisions than precision: the thumb passes close to a finger for half its way or more (cramped), or the move to the pre-pose hits something if the thumb is off by 10 deg, as the real thumb is while it moves (`thumb_core.py --thumb-error-deg`). Now: `index_dp_pad`, `index_ip_pad`, `middle_ip_pad`, `ring_pp_pad`.
- Plans made before the pre-poses (before 2026-12-09 16:50) went straight to the pose. The last one is kept as `plan_2026-12-09_14-39-59.json`, to compare its results: `compare.py --plan outputs/thumb_precision/plan_2026-12-09_14-39-59.json`.
- Keep `--headless`. In `env_isaaclab` the Isaac Sim window crashes at startup: the env has numpy 2.4.6, but Isaac Sim is built for numpy 1.26. Isaac Sim's cameras have the same problem, so `--video` loads the numpy 1.26 that Isaac Sim ships, for its own run only. The results are the same as without `--video`.
