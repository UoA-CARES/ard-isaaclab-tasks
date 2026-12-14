#!/usr/bin/env python3
"""Follow test on the real MASA hand: how late is the real joint behind its target, and why?

The speed_l2 run showed a lag of about 130 ms at v80 that grows to about 320 ms at unlimited, while the
network adds only about 3.5 ms. This test moves joints with simple, known targets to split that lag into
  a fixed delay   the same at every speed (the control chain, the motors starting to move)
  a speed limit   the real joint cannot go faster than some deg/s, so it falls behind fast targets
  a hand limit    the driver slows the whole hand when any motor is too fast, so a joint is later when
                  the other fingers move at the same time

Each test moves its joints back and forth between two angles (a triangle wave) at each of --speeds, --cycles
times per speed, with a 1 s hold between speeds; then --steps steps (jump, hold 1 s, jump back, hold 1 s).
Every joint that is not tested holds the open hand (all joints 0, kept --margin inside the limits).
  single tests   one joint at a time (--joints)
  all_fingers    the mcp2, pip and dip joints of index, middle, ring and little together (12 joints); the
                 thumb stays open. Compare a joint's lag here with its single test: if it is larger here, the
                 hand limit is a cause.
Each joint moves --amp deg from the open hand, in the direction with more room (less if its limits do not allow).
The palm goes at most to 28 deg (--palm-max minus --margin), as the policies sent it, not to its 45 deg limit:
the real palm stopped at about 18 deg in the speed_l2 run.

Per joint and speed, the result (results.csv, and printed):
  lag        the shift of the real curve that fits the target best (0 to 600 ms)
  onset      from the target moving 1 deg to the real joint moving 1 deg (at the start of the speed block)
  peak       the real joint's top speed in the block (98th percentile, deg/s)
  reach      how much of the target's range the real joint covered (%)
  err        RMS of real minus target, then with the lag removed (deg)
  steps also: rise (10 to 90% of the step, ms) and end error (target minus real at the end of the hold, deg)
How to read it: a lag that is the same at 30 and 240 deg/s is a fixed delay. A peak that stops rising while the
target speed rises is a speed limit. A larger lag in all_fingers than in the single test is the hand limit.

Where the fixed delay is: the run also records two stages inside the control chain (recording only):
  ctrl    /robot_hand/controller_state position: the target the controller follows (network + software)
  cmd     controller_state position + velocity: the command the controller sends to the driver (+ the law)
  motor   /robot_hand/actuator_state: the motor position read from the Dynamixel (+ driver and motor);
          single tests only, the motor that follows the joint best
  joint   /robot_hand/joint_states_urdf: the joint encoder (+ tendons and encoder board)
Each stage is in its own frame and units, so it is mapped onto the target's degrees with the best straight-line
fit over the whole test. Per stage and block: onset (ms after the target moved 1 deg) and lag. All times are
arrival times on this computer, so every stage carries the same ~3.5 ms of network back. <test>_stages.png zooms
on the start of each block. Tests saved before these stages existed are analysed as before.

Run it like thumb_precision/run_real.py (system Python, not the Isaac conda env), with the hand's control stack,
torque on, a law that follows targets, and urdf_target_adapter running:

    jazzy
    python3 scripts/sim_stream/follow_test.py                  # dry run: checks only, sends nothing
    python3 scripts/sim_stream/follow_test.py --send           # every test (about 6 min with the prompts)
    python3 scripts/sim_stream/follow_test.py --send --joints index_pip --no-all     # one short test
    python3 scripts/sim_stream/follow_test.py --send --out outputs/sim_stream/follow_test_<time>   # go on
    python3 scripts/sim_stream/follow_test.py --analyse outputs/sim_stream/follow_test_<time>     # no ROS

Before the first test, and after a test you reject, it asks whether to zero the hand. After each test it prints
the result and asks whether to accept it (n: do it again). Accepted tests: <out>/<test>.npz; rejected ones
<test>_rejected<j>.npz. At the end: results.csv, summary.png and one <test>.png per test.
The run stops at once if the joint states stop, the torque goes off, or the controller stops or changes its law.
"""

import argparse
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "thumb_precision"))
import thumb_core as core  # noqa: E402  (the robot config's joints and limits)

DEFAULT_JOINTS = ["palm_abd_add", "index_mcp2", "index_pip", "middle_pip", "little_mcp2", "thumb_mcp1", "thumb_pip"]
ALL_FINGERS = [f"{f}_{j}" for f in ("index", "middle", "ring", "little") for j in ("mcp2", "pip", "dip")]
HOLD_S = 1.0  # hold before the first block and after each speed block
STEP_HOLD_S = 1.0  # each side of a step
TAIL_S = 0.6  # keep recording this long after the last target
MAX_LAG_S = 0.6
MOVE_DEG = 1.0  # onset: the first move larger than this
GRID_S = 0.001  # the real joints are interpolated on this grid for the analysis
ACTUATOR_TOPIC = "/robot_hand/actuator_state"  # motor positions (deg), speeds and currents (mA, as effort)
SHIFTS = np.arange(-0.2, MAX_LAG_S + 1e-9, 0.005)  # a stage may lead the target (the law's correction)
STAGES = ["ctrl", "cmd", "motor"]  # recorded inside the chain; "joint" is the real joint


# ------------------------------------------------------------------ the targets


def make_profile(hand, active, args):
    """Targets (n, joints) at args.rate for one test, its blocks [(name, speed deg/s or None, i0, i1)],
    the two poses and the amplitude (rad)."""
    dt, m = 1.0 / args.rate, np.deg2rad(args.margin)
    home = np.clip(np.zeros(len(hand.joints)), hand.lower + m, hand.upper - m)
    idx = [hand.joints.index(j) for j in active]
    upper = hand.upper.copy()
    upper[hand.joints.index("palm_abd_add")] = min(upper[hand.joints.index("palm_abd_add")], np.deg2rad(args.palm_max))
    up, down = upper[idx] - m - home[idx], home[idx] - (hand.lower[idx] + m)
    amp = min(np.deg2rad(args.amp), float(np.maximum(up, down).min()))
    lo, hi = home.copy(), home.copy()
    hi[idx] += np.where(up >= down, 1.0, -1.0) * amp
    rows, blocks = [], []

    def hold(q, s):
        rows.extend([q] * int(round(s / dt)))

    hold(lo, HOLD_S)
    for v in args.speeds:
        leg = np.linspace(0.0, 1.0, max(1, int(round(amp / np.deg2rad(v) / dt))) + 1)[1:]
        i0 = len(rows)
        for _ in range(args.cycles):
            rows.extend(lo + (hi - lo) * a for a in leg)
            rows.extend(hi + (lo - hi) * a for a in leg)
        blocks.append((f"{v:g} deg/s", float(v), i0, len(rows)))
        hold(lo, HOLD_S)
    for _ in range(args.steps):
        i0 = len(rows)
        hold(hi, STEP_HOLD_S)
        hold(lo, STEP_HOLD_S)
        blocks.append(("step", None, i0, len(rows)))
    return np.array(rows), blocks, lo, hi, amp


def tests_of(args):
    tests = [(j, [j]) for j in args.joints]
    return tests + ([] if args.no_all else [("all_fingers", ALL_FINGERS)])


# ------------------------------------------------------------------ the analysis (no ROS)


def fit_map(ts, tg, t, y):
    """The shift s (s) and the straight line a * y + b that bring a stage (its own frame and units) onto the target:
    a * y(ts + s) + b ~ tg. Returns (s, a, b, rms deg), or None if the stage does not move."""
    best = None
    for s in SHIFTS:
        v = np.interp(ts + s, t, y, left=np.nan, right=np.nan)
        ok = np.isfinite(v)
        if ok.sum() < 10 or np.ptp(v[ok]) < MOVE_DEG:
            continue
        a_mat = np.c_[v[ok], np.ones(ok.sum())]
        ab = np.linalg.lstsq(a_mat, tg[ok], rcond=None)[0]
        rms = float(np.sqrt(np.mean((a_mat @ ab - tg[ok]) ** 2)))
        if best is None or rms < best[3]:
            best = (float(s), float(ab[0]), float(ab[1]), rms)
    return best


def stage_streams(d, meta, name):
    """The recorded stages of joint `name`, each mapped onto the target's degrees: {stage: (arrival times, deg)},
    plus the motor's name. Empty for files saved before the stages were recorded."""
    if len(d.get("ctrl_t", [])) < 10:
        return {}, None
    ts, tg = d["t_send"], np.degrees(d["target"][:, meta["joints"].index(name)])
    out, motor = {}, None
    if name in meta.get("ctrl_names", []):
        k = meta["ctrl_names"].index(name)
        for st, y in (("ctrl", d["ctrl_target"][:, k]), ("cmd", d["ctrl_target"][:, k] + d["ctrl_corr"][:, k])):
            f = fit_map(ts, tg, d["ctrl_t"], y)
            if f:
                out[st] = (d["ctrl_t"], f[1] * y + f[2])
    if len(meta["active"]) == 1 and len(d.get("motor_t", [])) >= 10:  # several joints share motors in all_fingers
        fits = [(fit_map(ts, tg, d["motor_t"], d["motor_pos"][:, k]), k) for k in range(d["motor_pos"].shape[1])]
        fits = [(f, k) for f, k in fits if f and np.ptp(d["motor_pos"][:, k]) > 3.0]
        if fits:
            f, k = min(fits, key=lambda fk: fk[0][3])
            out["motor"], motor = (d["motor_t"], f[1] * d["motor_pos"][:, k] + f[2]), meta["motor_names"][k]
    return out, motor


def first_move(grid, x):
    """Index on `grid` where x first differs from its start by more than MOVE_DEG, or None."""
    b = np.abs(x - x[0]) > MOVE_DEG
    return int(np.argmax(b)) if b.any() else None


def analyse(d):
    """One test file -> rows of results, one per (active joint, block)."""
    meta = json.loads(str(d["meta"]))
    joints, t_send, target = meta["joints"], d["t_send"], np.degrees(d["target"])
    real_t, real_q = d["real_t"], np.degrees(d["real_q"])
    if len(real_t) < 10:
        return []
    n_step = int(round(STEP_HOLD_S * meta["rate"]))
    out = []
    for name in meta["active"]:
        j = joints.index(name)
        real = lambda t: np.interp(t, real_t, real_q[:, j], left=np.nan, right=np.nan)  # noqa: E731
        streams, motor = stage_streams(d, meta, name)
        for bname, speed, i0, i1 in meta["blocks"]:
            if i1 > len(t_send):
                continue  # the run stopped before this block ended
            ts, tg = t_send[i0:i1], target[i0:i1, j]
            row = {"test": meta["test"], "joint": name, "block": bname, "speed_deg_s": speed}
            # onset at each edge: from the target moving MOVE_DEG to the real joint moving MOVE_DEG
            edges = [i0] if speed is not None else [i0, i0 + n_step]
            onsets = []
            for e in edges:
                grid = np.arange(t_send[e - 1], t_send[e - 1] + 1.0, GRID_S)
                tgt = np.interp(grid, t_send[e - 1:], target[e - 1:, j])
                r = real(grid)
                a, b = np.abs(tgt - tgt[0]) > MOVE_DEG, np.abs(r - r[0]) > MOVE_DEG
                if a.any() and b.any():
                    onsets.append((np.argmax(b) - np.argmax(a)) * GRID_S)
            row["onset_ms"] = np.mean(onsets) * 1e3 if onsets else np.nan
            # real speed over the block and up to 0.5 s after it
            grid = np.arange(ts[0], ts[-1] + 0.5, 0.005)
            r = real(grid)
            v = np.abs(r[4:] - r[:-4]) / 0.02
            row["peak_real_deg_s"] = np.nanpercentile(v, 98) if np.isfinite(v).any() else np.nan
            # lag and errors: the real curve shifted by s against the target
            errs = []
            for s in np.arange(0.0, MAX_LAG_S + 1e-9, 0.005):
                e = real(ts + s) - tg
                errs.append(np.sqrt(np.nanmean(e**2)) if np.isfinite(e).sum() > 10 else np.nan)
            errs = np.array(errs)
            row["err_deg"] = errs[0]
            if np.isfinite(errs).any():
                k = int(np.nanargmin(errs))
                row["lag_ms"], row["err_after_lag_deg"] = k * 5.0, errs[k]
                rr = real(ts + k * 0.005)
                row["reach_pct"] = 100 * np.nanmax(np.abs(rr - tg[0])) / max(np.ptp(tg), 1e-6)
            else:
                row["lag_ms"] = row["err_after_lag_deg"] = row["reach_pct"] = np.nan
            if speed is None:  # step: rise time 10 -> 90 % of the up step, error at the end of the up hold
                grid = np.arange(t_send[i0 - 1], t_send[i0 + n_step - 1], GRID_S)
                r, a0, a1 = real(grid), target[i0 - 1, j], target[i0, j]
                frac = (r - a0) / (a1 - a0)
                t10, t90 = np.argmax(frac >= 0.1), np.argmax(frac >= 0.9)
                row["rise_ms"] = (t90 - t10) * GRID_S * 1e3 if (frac >= 0.9).any() else np.nan
                end = real(np.arange(t_send[i0 + n_step - 1] - 0.2, t_send[i0 + n_step - 1], 0.01))
                row["end_err_deg"] = a1 - np.nanmean(end)
            for st, (st_t, st_y) in streams.items():  # the stages inside the chain: onset and lag as the joint's
                ons = []
                for e in edges:
                    grid = np.arange(t_send[e - 1], t_send[e - 1] + 1.0, GRID_S)
                    a = first_move(grid, np.interp(grid, t_send[e - 1:], target[e - 1:, j]))
                    b = first_move(grid, np.interp(grid, st_t, st_y))
                    if a is not None and b is not None:
                        ons.append((b - a) * GRID_S)
                row[f"{st}_onset_ms"] = np.mean(ons) * 1e3 if ons else np.nan
                errs = []
                for s in SHIFTS:
                    e = np.interp(ts + s, st_t, st_y, left=np.nan, right=np.nan) - tg
                    errs.append(np.sqrt(np.nanmean(e**2)) if np.isfinite(e).sum() > 10 else np.nan)
                row[f"{st}_lag_ms"] = SHIFTS[int(np.nanargmin(errs))] * 1e3 if np.isfinite(errs).any() else np.nan
            if motor:
                row["motor"] = motor
            out.append(row)
    return out


COLS = ["test", "joint", "block", "lag_ms", "onset_ms", "peak_real_deg_s", "reach_pct", "err_deg",
        "err_after_lag_deg", "rise_ms", "end_err_deg"] + [f"{st}_{k}" for st in STAGES for k in ("onset_ms", "lag_ms")] + [
        "motor"]


def fmt(v):
    return "" if v is None else f"{v:.1f}" if isinstance(v, float) else str(v)


def print_rows(rows):
    print(f"  {'joint':<13}{'block':<12}{'lag ms':>7}{'onset':>7}{'peak':>7}{'reach%':>8}{'err':>6}{'->':>3}"
          f"{'':>4}{'rise':>6}{'end err':>8}")
    for r in rows:
        g = lambda k, f="{:.0f}": "" if not np.isfinite(r.get(k, np.nan)) else f.format(r[k])  # noqa: E731
        print(f"  {r['joint']:<13}{r['block']:<12}{g('lag_ms'):>7}{g('onset_ms'):>7}{g('peak_real_deg_s'):>7}"
              f"{g('reach_pct'):>8}{g('err_deg', '{:.1f}'):>6}{'->':>3}{g('err_after_lag_deg', '{:.1f}'):>4}"
              f"{g('rise_ms'):>6}{g('end_err_deg', '{:.1f}'):>8}")
    staged = [r for r in rows if any(f"{st}_onset_ms" in r for st in STAGES)]
    if staged:
        print(f"\n  {'Stages':<25}{'onset (ms after the target)':^28}   {'lag (ms)':^28}")
        print(f"  {'joint':<13}{'block':<12}" + "".join(f"{st:>7}" for st in STAGES + ["joint"]) + "   "
              + "".join(f"{st:>7}" for st in STAGES + ["joint"]) + "   motor")
        for r in staged:
            g = lambda k: "" if not np.isfinite(r.get(k, np.nan)) else f"{r[k]:.0f}"  # noqa: E731
            print(f"  {r['joint']:<13}{r['block']:<12}"
                  + "".join(f"{g(st + '_onset_ms'):>7}" for st in STAGES) + f"{g('onset_ms'):>7}   "
                  + "".join(f"{g(st + '_lag_ms'):>7}" for st in STAGES) + f"{g('lag_ms'):>7}   {r.get('motor', '')}")


def plot_test(d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads(str(d["meta"]))
    t0 = d["t_send"][0]
    n = len(meta["active"])
    cols = 1 if n == 1 else 3
    fig, axes = plt.subplots(-(-n // cols), cols, figsize=(16 if n == 1 else 18, 4 if n == 1 else 3 * -(-n // cols)),
                             squeeze=False, sharex=True)
    for ax, name in zip(axes.ravel(), meta["active"]):
        j = meta["joints"].index(name)
        ax.plot(d["t_send"] - t0, np.degrees(d["target"][:, j]), "--", color="0.3", lw=1.2, label="target")
        ax.plot(d["real_t"] - t0, np.degrees(d["real_q"][:, j]), color="#e8731a", lw=1.4, label="real")
        for bname, _, i0, i1 in meta["blocks"]:
            if i0 < len(d["t_send"]):
                ax.axvline(d["t_send"][i0] - t0, color="0.75", lw=0.8)
                ax.text(d["t_send"][i0] - t0, 1.0, " " + bname, transform=ax.get_xaxis_transform(), fontsize=7,
                        va="top")
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("deg")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(f"{meta['test']}   law {meta.get('law')}   amp {np.degrees(meta['amp']):.0f} deg"
                 f"{'' if meta.get('accepted', True) else '   (REJECTED)'}"
                 f"{'   STOPPED: ' + meta['stop_reason'] if meta.get('stop_reason') else ''}")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def plot_stages(d, path):
    """Single tests with recorded stages: one panel per block start, every stage mapped onto the target's degrees,
    time from the moment the target moved MOVE_DEG. Returns False if there is nothing to plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads(str(d["meta"]))
    if len(meta["active"]) != 1:
        return False
    name = meta["active"][0]
    streams, motor = stage_streams(d, meta, name)
    if not streams:
        return False
    j, t_send, target = meta["joints"].index(name), d["t_send"], np.degrees(d["target"])
    n_step = int(round(STEP_HOLD_S * meta["rate"]))
    edges = []
    for bname, speed, i0, i1 in meta["blocks"]:
        if i1 <= len(t_send):
            edges += [(bname, i0)] if speed is not None else [(bname + " up", i0), (bname + " down", i0 + n_step)]
    edges = edges[: len(edges) - 2] if sum(b.startswith("step") for b, _ in edges) > 2 else edges  # the first step
    curves = [("target", t_send, target[:, j], dict(ls="--", color="0.3", lw=1.2))]
    curves += [(st + (f" ({motor})" if st == "motor" else ""), *streams[st], dict(color=c, lw=1.3))
               for st, c in zip(STAGES, ("#2a7ab9", "#7fb8e6", "#3b9e4f")) if st in streams]
    curves.append(("joint", d["real_t"], np.degrees(d["real_q"][:, j]), dict(color="#e8731a", lw=1.6)))
    cols = 4
    fig, axes = plt.subplots(-(-len(edges) // cols), cols, figsize=(18, 3.6 * -(-len(edges) // cols)), squeeze=False)
    for ax, (bname, e) in zip(axes.ravel(), edges):
        grid = np.arange(t_send[e - 1] - 0.1, t_send[e - 1] + 0.8, GRID_S)
        k = first_move(grid[100:], np.interp(grid[100:], t_send, target[:, j]))
        t0 = grid[100 + (k or 0)]
        for label, t, y, kw in curves:
            ax.plot((grid - t0) * 1e3, np.interp(grid, t, y, left=np.nan, right=np.nan), label=label, **kw)
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_title(bname, fontsize=10)
        ax.set_xlabel("ms after the target moved")
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(edges):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("deg (each stage mapped onto the target)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{meta['test']}: the stages of the control chain at the start of each block")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return True


def plot_summary(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ramps = [r for r in rows if r["speed_deg_s"] is not None]
    names = sorted({r["joint"] for r in ramps}, key=lambda n: (n not in DEFAULT_JOINTS, n))
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(names), 2)))
    for name, c in zip(names, colors):
        for single, ls in [(True, "-o"), (False, "--s")]:
            rs = sorted([r for r in ramps if r["joint"] == name and (r["test"] != "all_fingers") == single],
                        key=lambda r: r["speed_deg_s"])
            if not rs:
                continue
            v = [r["speed_deg_s"] for r in rs]
            lab = name + ("" if single else " (all_fingers)")
            for ax, k in zip(axes, ("lag_ms", "onset_ms", "peak_real_deg_s")):
                ax.plot(v, [r[k] for r in rs], ls, color=c, ms=4, lw=1.2, label=lab)
    top = max([r["speed_deg_s"] for r in ramps], default=1)
    axes[2].plot([0, top], [0, top], ":", color="k", lw=1, label="real = target speed")
    for ax, t in zip(axes, ("lag (ms)", "onset delay (ms)", "real top speed (deg/s)")):
        ax.set_xlabel("target speed (deg/s)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("follow test: solid = joint alone, dashed = all fingers together")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def analyse_dir(out_dir):
    files = sorted(f for f in glob.glob(os.path.join(out_dir, "*.npz")) if "_rejected" not in f)
    rows = []
    for f in files:
        d = dict(np.load(f))
        rows += analyse(d)
        plot_test(d, os.path.splitext(f)[0] + ".png")
        plot_stages(d, os.path.splitext(f)[0] + "_stages.png")
    if not rows:
        print("No results.")
        return
    with open(os.path.join(out_dir, "results.csv"), "w") as fh:
        fh.write(",".join(COLS) + "\n")
        for r in rows:
            fh.write(",".join(fmt(r.get(k)) for k in COLS) + "\n")
    plot_summary(rows, os.path.join(out_dir, "summary.png"))
    singles = {(r["joint"], r["block"]): r for r in rows if r["test"] != "all_fingers"}
    both = [(singles[(r["joint"], r["block"])], r) for r in rows
            if r["test"] == "all_fingers" and (r["joint"], r["block"]) in singles]
    print("\nAll tests:")
    print_rows(rows)
    if both:
        print("\nAlone vs all fingers together (lag ms / real top speed deg/s):")
        for s, a in both:
            print(f"  {s['joint']:<13}{s['block']:<12}alone {s['lag_ms']:4.0f} / {s['peak_real_deg_s']:4.0f}"
                  f"    together {a['lag_ms']:4.0f} / {a['peak_real_deg_s']:4.0f}")
    print(f"\nSaved results.csv, summary.png and one figure per test in {out_dir}")


# ------------------------------------------------------------------ the real hand


def ask(question):
    while True:
        a = input(f"{question} [y/n] ").strip().lower()
        if a in ("y", "n"):
            return a == "y"


def wait_ready(node, rr):
    """Waits until the hand can be moved; returns its control law."""
    while True:
        node.spin_until(time.monotonic() + 0.3)
        problems = node.problems()
        if not problems:
            return node.law
        print("Not ready:\n  " + "\n  ".join(problems))
        if input("Fix it and press Enter to check again (q: quit) ").strip().lower() == "q":
            raise KeyboardInterrupt


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def stage_node(rr, joints, send):
    """rr.HandNode that, while node.record is a list, also records the controller's state (the target it follows
    and its correction) and the motors (position, current), and the header stamps of the joint states. Only
    records: what it sends and its checks are rr.HandNode's."""

    class StageNode(rr.HandNode):
        def __init__(self):
            super().__init__(joints, send)
            self.ctrl_names = self.motor_names = None
            self.ctrl_rec, self.motor_rec, self.joint_stamps = [], [], []
            self.create_subscription(rr.JointState, ACTUATOR_TOPIC, self._on_motors, 10)

        def _on_joints(self, msg):
            n = None if self.record is None else len(self.record)
            super()._on_joints(msg)
            if n is not None and self.record is not None and len(self.record) > n:
                self.joint_stamps.append(stamp_s(msg))

        def _on_controller(self, msg):
            super()._on_controller(msg)
            k = len(msg.name)
            if self.record is None or len(msg.position) != k or len(msg.velocity) != k:
                return
            self.ctrl_names = self.ctrl_names or list(msg.name)
            if list(msg.name) == self.ctrl_names:
                self.ctrl_rec.append((time.monotonic(), stamp_s(msg), list(msg.position), list(msg.velocity)))

        def _on_motors(self, msg):
            k = len(msg.name)
            if self.record is None or len(msg.position) != k:
                return
            self.motor_names = self.motor_names or list(msg.name)
            if list(msg.name) == self.motor_names:
                cur = list(msg.effort) if len(msg.effort) == k else [np.nan] * k
                self.motor_rec.append((time.monotonic(), stamp_s(msg), list(msg.position), cur))

    return StageNode()


def stage_arrays(node):
    """The stages recorded by stage_node, as arrays for the npz."""

    def col(rec, i):
        return np.array([r[i] for r in rec], dtype=float) if rec else np.zeros((0,) if i < 2 else (0, 0))

    ctrl, motors = node.ctrl_rec, node.motor_rec
    return {"real_stamp": np.array(node.joint_stamps), "ctrl_t": col(ctrl, 0), "ctrl_stamp": col(ctrl, 1),
            "ctrl_target": col(ctrl, 2), "ctrl_corr": col(ctrl, 3), "motor_t": col(motors, 0),
            "motor_stamp": col(motors, 1), "motor_pos": col(motors, 2), "motor_cur": col(motors, 3)}


def play(node, rows, rate, law, rr):
    """Sends the targets, one every 1/rate s; records when each was sent and every real joint state (and the
    stages, see stage_node). Returns (t_send, real_t, real_q, stop reason or '')."""
    node.ctrl_rec, node.motor_rec, node.joint_stamps = [], [], []
    node.record, t_send, reason = [], [], ""
    t0 = time.monotonic()
    try:
        for i, q in enumerate(rows):
            node.spin_until(t0 + i / rate)
            reason = node.stop_reason(law) or ""
            if reason:
                break
            node.publish(q)
            t_send.append(time.monotonic())
        if not reason:
            node.spin_until(time.monotonic() + TAIL_S)
    except KeyboardInterrupt:
        reason = "stopped by you (Ctrl+C)"
    finally:
        record, node.record = node.record, None
    real_t = np.array([t for t, _ in record])
    real_q = np.array([q for _, q in record]) if record else np.zeros((0, len(rows[0])))
    return np.array(t_send), real_t, real_q, reason


def run(args):
    import run_real as rr  # the thumb test's ROS node: needs ROS 2 (jazzy), so only imported here

    hand = core.Hand()
    tests = tests_of(args)
    bad = {j for _, act in tests for j in act} - set(hand.joints)
    if bad:
        sys.exit(f"joints the robot config does not have: {sorted(bad)}")
    out_dir = args.out or os.path.join(core.REPO, "outputs", "sim_stream", time.strftime("follow_test_%Y-%m-%d_%H-%M-%S"))
    todo = [(n, a) for n, a in tests if not os.path.exists(os.path.join(out_dir, f"{n}.npz"))]
    total = sum(len(make_profile(hand, a, args)[0]) / args.rate + 2 * HOLD_S + 3 for _, a in todo)
    print(f"{len(todo)} of {len(tests)} tests to do, about {total / 60:.1f} min of motion. Output: {out_dir}")
    for n, a in todo:
        _, _, lo, hi, amp = make_profile(hand, a, args)
        moving = [j for j in a]
        print(f"  {n:<14} {len(moving)} joint(s), {np.degrees(amp):.0f} deg: "
              + ", ".join(f"{j} {np.degrees(lo[hand.joints.index(j)]):.0f}->{np.degrees(hi[hand.joints.index(j)]):.0f}"
                          for j in moving[:4]) + (" ..." if len(moving) > 4 else ""))

    rr.rclpy.init()
    node = stage_node(rr, hand.joints, args.send)
    try:
        start = time.monotonic()
        node.spin_until(start + rr.LISTEN_S)
        while (problems := node.problems()) and time.monotonic() < start + rr.WAIT_S:
            node.spin_until(time.monotonic() + 0.1)
        if node.q is not None:
            print(f"Joint states come at {node.state_rate():.0f} Hz.")
        if problems:
            print("Not ready" + (", nothing sent" if args.send else "") + ":\n  " + "\n  ".join(problems))
            return 1
        print(f"Ready: control law '{node.law}', torque on, urdf_target_adapter listening.")
        if not args.send:
            print("Dry run, nothing sent. Add --send to move the real hand.")
            return 0
        if not todo or not ask("Start?"):
            return 0
        os.makedirs(out_dir, exist_ok=True)
        zero = True
        for k, (name, active) in enumerate(todo):
            redo = 0
            while True:
                if zero and ask("Zero the hand now?"):
                    input("Zero it, then press Enter when it is done ")
                law = wait_ready(node, rr)
                rows, blocks, lo, hi, amp = make_profile(hand, active, args)
                print(f"\n[{k + 1}/{len(todo)}] {name}: to the start pose ...")
                home = SimpleNamespace(speed=args.home_speed, rate=args.rate)
                try:
                    rr.drive(node, [np.clip(node.q, hand.lower, hand.upper), rows[0]], 0.0, home, law, HOLD_S)
                except rr.Stop as e:
                    print(f"STOPPED on the way to the start pose: {e}")
                    zero = True
                    continue
                print(f"[{k + 1}/{len(todo)}] {name}: testing ({len(rows) / args.rate:.0f} s) ...")
                t_send, real_t, real_q, reason = play(node, rows, args.rate, law, rr)
                meta = {"test": name, "active": active, "joints": hand.joints, "blocks": blocks, "lo": lo.tolist(),
                        "hi": hi.tolist(), "amp": amp, "rate": args.rate, "law": law, "send": True,
                        "joint_state_hz": node.state_rate(), "stop_reason": reason, "args": vars(args),
                        "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "ctrl_names": node.ctrl_names or [], "motor_names": node.motor_names or []}
                d = {"meta": json.dumps(meta), "t_send": t_send, "target": rows[:len(t_send)],
                     "real_t": real_t, "real_q": real_q, **stage_arrays(node)}
                if reason:
                    print(f"STOPPED: {reason}. The hand holds the last target sent.")
                else:
                    print_rows(analyse({k2: np.asarray(v) for k2, v in d.items()}))
                accepted = not reason and ask("Accept this test? (n: do it again)")
                meta["accepted"] = accepted
                d["meta"] = json.dumps(meta)
                path = os.path.join(out_dir, f"{name}.npz" if accepted else f"{name}_rejected{redo}.npz")
                np.savez_compressed(path, **d)
                print(f"Saved {path}")
                if accepted:
                    zero = False
                    break
                redo, zero = redo + 1, True
                if reason == "stopped by you (Ctrl+C)" and not ask("Do this test again?"):
                    raise KeyboardInterrupt
        print("\nAll tests done. The hand holds the open hand.")
    except (KeyboardInterrupt, EOFError, rr.ExternalShutdownException):
        print("\nStopped. The accepted tests are saved.")
    finally:
        node.destroy_node()
        rr.rclpy.try_shutdown()
    if os.path.isdir(out_dir):
        analyse_dir(out_dir)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--send", action="store_true", help="move the real hand (default: dry run, nothing is sent)")
    p.add_argument("--joints", nargs="*", default=DEFAULT_JOINTS, help="joints tested one at a time")
    p.add_argument("--no-all", action="store_true", help="leave out the all_fingers test")
    p.add_argument("--speeds", type=float, nargs="+", default=[30, 60, 120, 240, 360], help="deg/s")
    p.add_argument("--cycles", type=int, default=3, help="back-and-forth moves per speed")
    p.add_argument("--steps", type=int, default=2, help="steps after the speed blocks")
    p.add_argument("--amp", type=float, default=40.0, help="deg each joint moves from the open hand")
    p.add_argument("--margin", type=float, default=3.0, help="deg kept inside the joint limits")
    p.add_argument("--palm-max", type=float, default=31.0,
                   help="deg: the palm goes at most this minus --margin (28 deg, as the policies sent)")
    p.add_argument("--rate", type=float, default=60.0, help="targets per second (as the sim stream)")
    p.add_argument("--home-speed", type=float, default=30.0, help="deg/s to the start pose")
    p.add_argument("--out", help="output folder; an existing one goes on with the tests it does not have yet")
    p.add_argument("--analyse", metavar="DIR", help="only analyse a finished output folder (no ROS)")
    args = p.parse_args()
    if args.analyse:
        analyse_dir(args.analyse)
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
