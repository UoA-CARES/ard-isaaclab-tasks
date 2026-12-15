#!/usr/bin/env python3
"""Sim-to-real gap of the thumb-tip placement test: a run_sim.py result next to a run_real.py result.

    python scripts/thumb_precision/compare.py                     # newest real result + a sim result of its plan
    python scripts/thumb_precision/compare.py --sim <sim.json> --real <real.json>
    python scripts/thumb_precision/compare.py --show ring_tip     # the target plotted over time

-> outputs/thumb_precision/compare_<time of the real run>.json and .png. Runs in any Python with numpy, yaml and
matplotlib (the Isaac conda env, or the system Python after `jazzy`). It needs no ROS and no sim.

Both results must come from the same plan: each stores the time the plan was made. Only the targets measured in
both are compared, and each target's repeats are averaged first.

Per target (mm)
  thumb / finger / relative error   as in the run summaries (thumb_core.py), in sim and on the real hand
  gap: thumb tip    distance between where the thumb tip ended in sim and where it ended on the real hand
  gap: keypoint     the same for the aim point on the other finger
  gap: relative     the same for the line from the aim point to the thumb tip: how differently the two meet
Per joint (deg)
  measured - commanded, mean over the targets, in sim and on the real hand, and the difference (real - sim)
Repeats
  spread: RMS distance of each repeat's thumb tip from the mean of its target's repeats

The figure shows the per-target errors and the joint errors (sim and real as two dots per row), and the joint
angles over time in one trial: of --show, or else of the target with the largest relative gap.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thumb_core as core  # noqa: E402

SIDES = ("sim", "real")
GAPS = {"gap_thumb_tip_mm": "thumb tip", "gap_keypoint_mm": "keypoint", "gap_relative_mm": "relative"}
SETTINGS = ("speed_deg_s", "settle_s", "measure_s")  # the command stream: the same in both for a fair comparison
# chart colors: slots 1 and 2 of the dataviz reference palette (checked for color-blind readers) and a gray for
# the command; surface, text, grid and axis grays of the same palette
COLORS = {"sim": "#2a78d6", "real": "#eb6834", "command": "#898781"}
SURFACE, INK, INK_2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def load(path):
    with open(path) as f:
        return json.load(f)


def newest(pattern, plan_created=None):
    """The newest result file in OUT_DIR that matches the pattern (and was made with that plan), or None."""
    for path in sorted(glob.glob(os.path.join(core.OUT_DIR, pattern)), key=os.path.getmtime, reverse=True):
        if plan_created is None or load(path)["meta"]["plan_created"] == plan_created:
            return path
    return None


def short(path):
    """The path from the repo, if it is inside it."""
    path = os.path.abspath(path)
    return os.path.relpath(path, core.REPO) if path.startswith(core.REPO + os.sep) else path


def per_target(hand, plan, result):
    """Per target index: its repeats averaged. Positions in the palm frame (m), joint error in rad."""
    groups = {}
    for i, trial in enumerate(result["trials"]):
        groups.setdefault(trial["target"], []).append(i)
    out = {}
    for k, rows in groups.items():
        trials = [result["trials"][i] for i in rows]
        target = plan["targets"][k]
        q = np.array([t["q_meas"] for t in trials])
        points = [core.tip_and_aim(hand, qi, target) for qi in q]
        tips, aims = np.array([p[0] for p in points]), np.array([p[1] for p in points])
        errors = [core.trial_errors(hand, plan, t) for t in trials]
        out[k] = {
            "repeats": len(trials),
            "errors": {m: float(np.mean([e[m] for e in errors])) for m in core.ERRORS},
            "tip": tips.mean(axis=0),
            "aim": aims.mean(axis=0),
            "spread_mm": float(np.sqrt(((tips - tips.mean(axis=0)) ** 2).sum(axis=1).mean()) * 1e3),
            "joint_error": q.mean(axis=0) - np.array(target["q"]),
            "first": rows[int(np.argmin([t["repeat"] for t in trials]))],  # its first repeat, for the time plot
        }
    return out


def curve(result_path, trial):
    """(t, q_cmd, q_meas) of one trial of a result, from the .npz saved next to it, or None if there is none."""
    path = os.path.splitext(result_path)[0] + ".npz"
    if not os.path.exists(path):
        return None
    series = np.load(path)
    if "trial" in series.files:  # run_real.py: the rows of every trial, each with its trial's index
        rows = series["trial"] == trial
        return series["t"][rows], series["q_cmd"][rows], series["q_meas"][rows]
    return series["t"], series["q_cmd"][:, trial], series["q_meas"][:, trial]  # run_sim.py: every trial, every step


# ---------------------------------------------------------------- figure
def style(ax, grid_axis):
    """Quiet chart frame: hairline grid on one axis, only the baseline drawn, text in the gray inks."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def dumbbell(ax, labels, sim, real):
    """One row per label: a sim dot and a real dot, joined by a thin line."""
    y = np.arange(len(labels))
    ax.hlines(y, np.minimum(sim, real), np.maximum(sim, real), color=AXIS, linewidth=1.5, zorder=1)
    for side, values in (("sim", sim), ("real", real)):
        ax.plot(values, y, "o", color=COLORS[side], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=side, zorder=2)  # fmt: skip
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)  # the first label on top
    style(ax, "x")


def plot(path, plan, common, errors, joint_err, curves, show, window):
    """Top: the three errors per target and the joint errors, sim next to real. Bottom: the four joints that move
    most in one trial, over time (command, sim, real), with the window the joints were averaged over."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    joints = plan["meta"]["joint_names"]
    timed = any(c is not None for c in curves.values())
    fig = plt.figure(figsize=(16, 10 if timed else 6.5), dpi=120, facecolor=SURFACE, layout="constrained")
    grid = fig.add_gridspec(2 if timed else 1, 4, height_ratios=[3, 2] if timed else [1])
    fig.suptitle(f"Thumb tip placement, sim and real hand: {len(common)} targets, each the mean of its repeats",
                 color=INK, fontsize=13)  # fmt: skip

    names = [plan["targets"][k]["name"] for k in common]
    xmax = 1.08 * max(errors["sim"].max(), errors["real"].max(), 1e-3)
    for i, label in enumerate(core.ERRORS.values()):
        ax = fig.add_subplot(grid[0, i])
        dumbbell(ax, names, errors["sim"][:, i], errors["real"][:, i])
        ax.set_xlim(0.0, xmax)
        ax.set_title(label, color=INK, fontsize=11)
        ax.set_xlabel("mm")
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.legend(loc="best", frameon=False, labelcolor=INK_2, fontsize=9)
    ax = fig.add_subplot(grid[0, 3])
    ax.axvline(0.0, color=AXIS, linewidth=1.0)
    dumbbell(ax, joints, joint_err["sim"].mean(axis=0), joint_err["real"].mean(axis=0))
    ax.set_title("joint error (measured - commanded)", color=INK, fontsize=11)
    ax.set_xlabel("deg, mean over the targets")

    if timed:
        target = plan["targets"][show]
        moving = sorted(np.argsort(-np.abs(np.array(target["q"]) - np.array(plan["meta"]["home"])))[:4])
        for i, j in enumerate(moving):
            ax = fig.add_subplot(grid[1, i])
            ax.axvspan(*window, color=COLORS["command"], alpha=0.12, linewidth=0)
            command = False
            for side in SIDES:
                if curves[side] is None:
                    continue
                t, q_cmd, q_meas = curves[side]
                keep = t <= window[1] + 0.5
                if not command:  # the same command in both: drawn once
                    ax.plot(t[keep], np.rad2deg(q_cmd[keep, j]), color=COLORS["command"], linewidth=2, label="command")
                    command = True
                ax.plot(t[keep], np.rad2deg(q_meas[keep, j]), color=COLORS[side], linewidth=2, label=side)
            ax.set_title(f"{target['name']}, first repeat: {joints[j]}", color=INK, fontsize=10)
            ax.set_xlabel("s since the trial began")
            style(ax, "y")
            if i == 0:
                ax.set_ylabel("joint angle (deg)")
                handles, labels = ax.get_legend_handles_labels()
                handles.append(Patch(facecolor=COLORS["command"], alpha=0.12))
                labels.append("averaged here")
                ax.legend(handles, labels, loc="best", frameon=False, labelcolor=INK_2, fontsize=9)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- command line
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", default=None, help="a run_real.py result (default: the newest real_*.json)")
    parser.add_argument("--sim", default=None, help="a run_sim.py result (default: the newest one of the same plan)")
    parser.add_argument("--plan", default=core.PLAN_PATH, help="the plan both results were made with")
    parser.add_argument("--show", default=None, metavar="TARGET",
                        help="the target plotted over time (default: the one with the largest relative gap)")
    parser.add_argument("--out", default=None, help="output path without extension (default: compare_<real time>)")
    args = parser.parse_args()

    plan = core.load_plan(args.plan)
    made = plan["meta"]["created"]
    real_path = args.real or newest("real_*.json")
    if real_path is None:
        sys.exit(f"No real result in {core.OUT_DIR}: run run_real.py first, or pass --real.")
    real = load(real_path)
    sim_path = args.sim or newest("sim_*.json", real["meta"]["plan_created"])
    if sim_path is None:
        sys.exit("No sim result made with the real result's plan: run run_sim.py with that plan, or pass --sim.")
    sim = load(sim_path)
    for side, result in (("sim", sim), ("real", real)):
        if result["meta"]["plan_created"] != made:
            sys.exit(f"The {side} result was made with the plan of {result['meta']['plan_created']}, but {args.plan}"
                     f" is the plan of {made}. Pass the right plan with --plan, or run again with this one.")
        if result["joint_names"] != plan["meta"]["joint_names"]:
            sys.exit(f"The {side} result has other joints than the plan.")
    differ = {k: [sim["meta"].get(k), real["meta"].get(k)] for k in SETTINGS}
    differ = {k: v for k, v in differ.items() if v[0] != v[1]}

    hand = core.Hand()
    by_side = {"sim": per_target(hand, plan, sim), "real": per_target(hand, plan, real)}
    common = [k for k in range(len(plan["targets"])) if k in by_side["sim"] and k in by_side["real"]]
    if not common:
        sys.exit("No target was measured in both results.")
    gaps = {}
    for k in common:
        s, r = by_side["sim"][k], by_side["real"][k]
        gaps[k] = {
            "gap_thumb_tip_mm": float(np.linalg.norm(r["tip"] - s["tip"]) * 1e3),
            "gap_keypoint_mm": float(np.linalg.norm(r["aim"] - s["aim"]) * 1e3),
            "gap_relative_mm": float(np.linalg.norm((r["tip"] - r["aim"]) - (s["tip"] - s["aim"])) * 1e3),
        }
    names = {plan["targets"][k]["name"]: k for k in common}
    if args.show and args.show not in names:
        sys.exit(f"--show {args.show}: not measured in both results. Measured in both: {', '.join(names)}")
    show = names[args.show] if args.show else max(common, key=lambda k: gaps[k]["gap_relative_mm"])

    print(f"Sim:  {short(sim_path)} ({len(sim['trials'])} trials)")
    print(f"Real: {short(real_path)} ({len(real['trials'])} trials, control law '{real['meta'].get('control_law')}')")
    print(f"Plan: {short(args.plan)}, made {made}. {len(common)} targets measured in both.")
    if differ:
        print(f"Note: the runs used different settings [sim, real]: {differ}. The gap includes that difference.")

    errors = {side: np.array([[by_side[side][k]["errors"][m] for m in core.ERRORS] for k in common]) for side in SIDES}
    gap = np.array([[gaps[k][g] for g in GAPS] for k in common])
    print("\nPer target, the mean of its repeats (mm)")
    print(f"{'':16s}" + "".join(f"{label:^16s}  " for label in core.ERRORS.values()) + f"{'sim-to-real gap':^30s}")
    print(f"{'target':16s}" + f"{'sim':>8s}{'real':>8s}  " * 3 + "".join(f"{label:>10s}" for label in GAPS.values()))

    def row(label, s, r, g):
        print(f"{label:16s}" + "".join(f"{a:8.2f}{b:8.2f}  " for a, b in zip(s, r)) + "".join(f"{v:10.2f}" for v in g))

    for i, k in enumerate(common):
        row(plan["targets"][k]["name"] + (" *" if plan["targets"][k].get("hard") else ""), errors["sim"][i],
            errors["real"][i], gap[i])
    print("-" * 100)
    for label, f in (("mean", np.mean), ("max", np.max)):
        row(label, f(errors["sim"], axis=0), f(errors["real"], axis=0), f(gap, axis=0))
    print("error: measured point to where it should be, as in the run summaries.")
    print("gap: distance between where the point ended in sim and where it ended on the real hand.")
    if any(plan["targets"][k].get("hard") for k in common):
        print("* hard: cramped, or the move to its pre-pose is not clear with the real thumb's error (see the plan)")

    joints = plan["meta"]["joint_names"]
    joint_err = {side: np.rad2deg([by_side[side][k]["joint_error"] for k in common]) for side in SIDES}
    diff = joint_err["real"] - joint_err["sim"]  # (targets, joints), deg
    print("\nPer joint, measured - commanded (deg), mean over the targets; the largest difference first")
    print(f"{'joint':16s}{'sim':>8s}{'real':>8s}{'real - sim':>12s}{'largest |real - sim|':>22s}")
    for j in np.argsort(-np.abs(diff).max(axis=0), kind="stable"):
        print(f"{joints[j]:16s}{joint_err['sim'][:, j].mean():+8.2f}{joint_err['real'][:, j].mean():+8.2f}"
              f"{diff[:, j].mean():+12.2f}{np.abs(diff[:, j]).max():22.2f}")  # fmt: skip

    spread = {side: [by_side[side][k]["spread_mm"] for k in common if by_side[side][k]["repeats"] > 1]
              for side in SIDES}  # fmt: skip
    print("\nSpread of the thumb tip over repeats (RMS, mm): "
          + ", ".join(f"{side} {np.mean(v):.2f}" if v else f"{side} - (one repeat)" for side, v in spread.items()))

    out = os.path.join(core.OUT_DIR, f"compare_{real['meta']['created']}")
    out = os.path.splitext(args.out)[0] if args.out else out
    summary = {
        "meta": {
            "created": time.strftime("%Y-%m-%d_%H-%M-%S"), "sim": os.path.abspath(sim_path),
            "real": os.path.abspath(real_path), "plan": os.path.abspath(args.plan), "plan_created": made,
            "control_law": real["meta"].get("control_law"), "settings_differ": differ,
        },
        "targets": [{
            "name": plan["targets"][k]["name"],
            **{f"{side}_repeats": by_side[side][k]["repeats"] for side in SIDES},
            **{f"{side}_{m}": by_side[side][k]["errors"][m] for side in SIDES for m in core.ERRORS},
            **{f"{side}_spread_mm": by_side[side][k]["spread_mm"] for side in SIDES},
            **gaps[k],
        } for k in common],
        "joints": [{
            "name": name, "sim_error_deg": float(joint_err["sim"][:, j].mean()),
            "real_error_deg": float(joint_err["real"][:, j].mean()), "gap_deg": float(diff[:, j].mean()),
            "gap_max_deg": float(np.abs(diff[:, j]).max()),
        } for j, name in enumerate(joints)],
    }  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".json", "w") as f:
        json.dump(summary, f, indent=1)

    # the window the joints were averaged over, in the plotted trial (the sim run's settings)
    points, wait = core.trial_path(plan, plan["targets"][show])
    begin = core.path_times(points, np.deg2rad(sim["meta"]["speed_deg_s"]), wait)[-1][1] + sim["meta"]["settle_s"]
    curves = {side: curve(p, by_side[side][show]["first"]) for side, p in (("sim", sim_path), ("real", real_path))}
    plot(out + ".png", plan, common, errors, joint_err, curves, show, (begin, begin + sim["meta"]["measure_s"]))
    print(f"\nSaved {short(out)}.json\n  and {short(out)}.png (over time: {plan['targets'][show]['name']})")


if __name__ == "__main__":
    main()
