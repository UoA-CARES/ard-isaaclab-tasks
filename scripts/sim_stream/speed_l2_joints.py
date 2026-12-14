#!/usr/bin/env python3
"""Joint angles over time for each speed_l2.py trial: does the real hand follow the sim?

One figure per trial, one small plot per joint (21), in degrees:
  blue          sim joint (in the policy phase)
  grey dashed   target sent to the hand (the sim, capped per step and clipped to the real joint limits);
                outside the policy phase (move to start, holds) only the target exists
  orange        real joint (the newest reading when the target was sent)

Per joint, over the policy rows, the title gives
  lag   the time shift of the real curve that fits the sent target best (0 to 500 ms)
  err   RMS of real minus target with no shift, and (after the arrow) with the lag removed
A joint that hardly moves in the trial (target range < 5 deg) gets no lag.

Also writes joints_summary.csv: per cap and joint, the median lag and the mean errors over the trials.

    python scripts/sim_stream/speed_l2_joints.py outputs/sim_stream/speed_l2_<time>
    python scripts/sim_stream/speed_l2_joints.py <session> --only v80_trial02

Figures go to <session>/joints/<trial>.png.
"""

import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

FINGERS = ["thumb", "index", "middle", "ring", "little"]
MAX_LAG_S = 0.5
MIN_RANGE_DEG = 5.0
SIM_COLOR, REAL_COLOR = "#1f6fd1", "#e8731a"


def lag_fit(target, real, dt):
    """Best shift (s) of real behind target, the RMS error with no shift and at that shift (deg)."""
    ok = np.isfinite(target) & np.isfinite(real)
    if ok.sum() < 10:
        return np.nan, np.nan, np.nan
    rms0 = float(np.sqrt(np.mean((real[ok] - target[ok]) ** 2)))
    if np.ptp(target[ok]) < MIN_RANGE_DEG:
        return np.nan, rms0, np.nan
    best = (np.inf, 0)
    for s in range(int(round(MAX_LAG_S / dt)) + 1):
        a, b = target[:len(target) - s], real[s:]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            break
        e = np.sqrt(np.mean((b[m] - a[m]) ** 2))
        if e < best[0]:
            best = (e, s)
    return best[1] * dt, rms0, float(best[0])


def analyse(path):
    d = dict(np.load(path))
    meta = json.loads(str(d["meta"]))
    pol = d["kind"] == 0
    tgt, real = np.degrees(d["target"]), np.degrees(d["real_q"])
    stats = [lag_fit(tgt[pol, j], real[pol, j], meta["dt"]) if pol.any() else (np.nan,) * 3
             for j in range(len(meta["joints"]))]
    return d, meta, np.array(stats)


def render(job):
    path, out_path = job
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, meta, stats = analyse(path)
    name = os.path.splitext(os.path.basename(path))[0]
    joints, kind = meta["joints"], d["kind"].copy()
    if (kind == 4).any():  # holds after the tail are not "sim late"
        end = np.argmax(kind == 4)
        kind[end:][kind[end:] == 2] = 4
    pol = kind == 0
    t = d["t_send"] - (d["t_send"][pol][0] if pol.any() else d["t_send"][0])
    sim, tgt, real = (np.degrees(d[k]) for k in ("sim_q", "target", "real_q"))

    rows = [["palm_abd_add"]] + [[j for j in joints if j.startswith(f + "_")] for f in FINGERS]
    fig, axes = plt.subplots(len(rows), 4, figsize=(18, 15), sharex=True, squeeze=False)
    for r, names in enumerate(rows):
        for c in range(4):
            ax = axes[r, c]
            if c >= len(names):
                ax.axis("off")
                continue
            j = joints.index(names[c])
            for k, col in [(1, "0.85"), (3, "0.92"), (2, "#f4c7c3"), (4, "0.92")]:
                if (kind == k).any():
                    ax.fill_between(t, 0, 1, where=kind == k, color=col, transform=ax.get_xaxis_transform(),
                                    step="mid", lw=0)
            ax.plot(t, tgt[:, j], "--", color="0.35", lw=1.1, label="sent target")
            ax.plot(t, sim[:, j], color=SIM_COLOR, lw=1.6, label="sim")
            ax.plot(t, real[:, j], color=REAL_COLOR, lw=1.6, label="real")
            lag, rms0, rms_l = stats[j]
            lag_txt = f"lag {lag * 1e3:.0f} ms, err {rms0:.1f}->{rms_l:.1f} deg" if np.isfinite(lag) else \
                f"err {rms0:.1f} deg (moves < {MIN_RANGE_DEG:g} deg)" if np.isfinite(rms0) else "no policy rows"
            ax.set_title(f"{names[c]}\n{lag_txt}", fontsize=9.5)
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=8)
            if c == 0:
                ax.set_ylabel("deg")
    axes[0, 0].legend(loc="best", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time from policy start (s)")
    fig.suptitle(f"{name}   cap {meta['policy']}   seed {meta['seed']}   outcome: {meta['outcome']}"
                 f"{'' if meta.get('accepted', True) else '   (REJECTED)'}\n"
                 "grey: move to start / holds (only the target exists there), red: sim late", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=80)
    plt.close(fig)
    return name


def summary(files, out_csv):
    """Per cap and joint: the median lag (ms) and mean errors (deg) over its accepted trials."""
    by_cap = {}
    for f in files:
        if "rejected" in os.path.basename(f):
            continue
        _, meta, stats = analyse(f)
        by_cap.setdefault(meta["policy"], []).append(stats)
        joints = meta["joints"]
    with open(out_csv, "w") as fh:
        fh.write("cap,joint,trials_with_lag,median_lag_ms,mean_err_deg,mean_err_after_lag_deg\n")
        for cap, s in by_cap.items():
            s = np.array(s)  # (trials, joints, 3)
            for j, name in enumerate(joints):
                lag, rms0, rms_l = s[:, j, 0], s[:, j, 1], s[:, j, 2]
                n = int(np.isfinite(lag).sum())
                fh.write(f"{cap},{name},{n},{np.nanmedian(lag) * 1e3 if n else np.nan:.0f},"
                         f"{np.nanmean(rms0):.2f},{np.nanmean(rms_l) if n else np.nan:.2f}\n")
            lags = np.nanmedian(s[:, :, 0], axis=0)
            print(f"{cap:>9}: median lag {np.nanmedian(lags) * 1e3:4.0f} ms, "
                  f"mean err {np.nanmean(s[:, :, 1]):4.1f} deg -> {np.nanmean(s[:, :, 2]):4.1f} deg after the lag")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="the speed_l2.py output folder")
    p.add_argument("--only", nargs="*", help="trial names (file names without .npz); default: every trial")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", help="figure folder (default: <session>/joints)")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.session, "*_trial*.npz")))
    if args.only:
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in args.only]
    if not files:
        sys.exit("no trial files found")
    out_dir = args.out or os.path.join(args.session, "joints")
    jobs = [(f, os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + ".png")) for f in files]
    with Pool(min(args.jobs, len(jobs))) as pool:
        for name in pool.imap_unordered(render, jobs):
            print(name, flush=True)
    summary(files, os.path.join(out_dir, "joints_summary.csv"))
    print(f"figures in {out_dir}")


if __name__ == "__main__":
    main()
