#!/usr/bin/env python3
"""One video per speed_l2.py trial: the sim hand and the real hand drawn on top of each other.

Each video frame is one row of the trial file (one 60 Hz tick): the sim joints sent at that tick and the
newest real joints at that moment, the same pair the L2 result compares. Both hands are drawn with the same
forward kinematics (the stack's URDF), in the sim frame (hand_root), as a skeleton of link origins.

Outside the policy phase (move to start, holds) the sim does not run, so the blue hand is the sent target.

  left    front view (x right, y to the fingertips)
  middle  side view (z right, y to the fingertips)
  bottom  fingertip L2 (sim to real) over time, with a line at the current frame

No sim, no ROS: plain numpy, matplotlib and ffmpeg.

    python scripts/sim_stream/speed_l2_video.py outputs/sim_stream/speed_l2_<time>          # every trial
    python scripts/sim_stream/speed_l2_video.py <session> --only v80_trial02 v320_trial08   # some trials
    python scripts/sim_stream/speed_l2_video.py <session> --speed 0.25                      # slow motion

Videos go to <session>/videos/<trial>.mp4.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "thumb_precision"))

FINGERS = ["thumb", "index", "middle", "ring", "little"]
PHASES = {0: "policy", 1: "move to start", 2: "hold (sim late)", 3: "hold before start", 4: "hold after end"}
SIM_COLOR, REAL_COLOR = "#1f6fd1", "#e8731a"
TIP_COLORS = ["#d62728", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
TRAIL_S = 0.3
SKIP_LINKS = {"root", "arm_bottom", "arm_top"}


class Skeleton:
    """Link origins in the sim frame for joint angles, and the bones (parent, child) that join them."""

    def __init__(self, meta):
        import thumb_core

        hand = thumb_core.Hand()
        from robot_hand.kinematics.forward import ForwardKinematics, LinkPoint  # on sys.path since Hand()

        model = hand.model
        self.names = meta["joints"]
        self.R, self.t = np.array(meta["fk_to_sim_R"]), np.array(meta["fk_to_sim_t"])
        points = [LinkPoint.at(f, *hand.tips[f"{f}_tip"]) for f in FINGERS]
        self.fk = ForwardKinematics(model, points)
        links = list(model.links)
        index = {n: i for i, n in enumerate(links)}
        self.bones = [(index[model.parent_joint[c].parent], index[c]) for c in links
                      if c in model.parent_joint and c not in SKIP_LINKS and model.parent_joint[c].parent not in SKIP_LINKS]
        # each fingertip point (index after the links) hangs on its distal link
        self.bones += [(index[f"{f}_dp"], len(links) + i) for i, f in enumerate(FINGERS)]
        self.n = len(links) + len(FINGERS)

    def __call__(self, rows):
        """(n, 21) joints -> (n, links + 5, 3) positions in the sim frame (m); NaN where the joints are NaN."""
        out = np.full((len(rows), self.n, 3), np.nan)
        for i, q in enumerate(rows):
            if np.all(np.isfinite(q)):
                s = self.fk.evaluate(dict(zip(self.names, q)))
                out[i] = np.concatenate([s.links.position, s.points.position]) @ self.R.T + self.t
        return out


def segments(pos, bones, a, b):
    """Bone lines of one hand in the view (a, b): x and y lists with None between bones."""
    xs, ys = [], []
    for p, c in bones:
        xs += [pos[p, a], pos[c, a], None]
        ys += [pos[p, b], pos[c, b], None]
    return xs, ys


def render(job):
    path, out_path, speed = job
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = dict(np.load(path))
    meta = json.loads(str(d["meta"]))
    name = os.path.splitext(os.path.basename(path))[0]
    sk = Skeleton(meta)
    # outside the policy phase there are no sim joints: draw the sent target there (the held sim pose, or the ramp)
    sim_q = np.where(np.isfinite(d["sim_q"]).all(1, keepdims=True), d["sim_q"], d["target"])
    sim, real = sk(sim_q), sk(d["real_q"])
    kind, l2 = d["kind"].copy(), d["l2"] * 1e3
    if (kind == 4).any():  # the sender holds a few ticks after the tail too: those are not "sim late"
        end = np.argmax(kind == 4)
        kind[end:][kind[end:] == 2] = 4
    dt = meta["dt"]
    t = d["t_send"] - (d["t_send"][kind == 0][0] if (kind == 0).any() else d["t_send"][0])
    age_ms = (d["t_send"] - d["real_t"]) * 1e3
    n_trail = max(1, int(round(TRAIL_S / dt)))
    tip0 = sk.n - len(FINGERS)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1], width_ratios=[1, 1, 0.75], hspace=0.28, wspace=0.25,
                          left=0.06, right=0.98, top=0.9, bottom=0.08)
    views = [(fig.add_subplot(gs[0, 0]), 0, 1, "front view: x (m)", "y (m)"),
             (fig.add_subplot(gs[0, 1]), 2, 1, "side view: z (m)", "y (m)")]
    both = np.concatenate([sim.reshape(-1, 3), real.reshape(-1, 3)])
    both = both[np.isfinite(both).all(1)]
    lo, hi = both.min(0), both.max(0)
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2 + 0.01
    artists = []
    for ax, a, b, xl, yl in views:
        ax.set_xlim(centre[a] - half, centre[a] + half)
        ax.set_ylim(centre[b] - half, centre[b] + half)
        ax.set_aspect("equal")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        sim_line, = ax.plot([], [], "-o", color=SIM_COLOR, lw=2.5, ms=3, label="sim")
        real_line, = ax.plot([], [], "-o", color=REAL_COLOR, lw=2.5, ms=3, alpha=0.85, label="real")
        trails = [(ax.plot([], [], "-", color=SIM_COLOR, lw=1, alpha=0.5)[0],
                   ax.plot([], [], "-", color=REAL_COLOR, lw=1, alpha=0.5)[0]) for _ in FINGERS]
        tips = ax.scatter(np.zeros(10), np.zeros(10), s=40, zorder=5,
                          c=TIP_COLORS * 2, edgecolors=[SIM_COLOR] * 5 + [REAL_COLOR] * 5, linewidths=2)
        artists.append((a, b, sim_line, real_line, trails, tips))
    views[0][0].legend(loc="lower left", fontsize=9)

    info = fig.add_subplot(gs[0, 2])
    info.axis("off")
    info_text = info.text(0, 1, "", va="top", ha="left", family="monospace", fontsize=10.5)

    ax_l2 = fig.add_subplot(gs[1, :])
    for i, f in enumerate(FINGERS):
        ax_l2.plot(t, l2[:, i], color=TIP_COLORS[i], lw=1.3, label=f)
    for k, c in [(1, "0.85"), (3, "0.92"), (2, "#f4c7c3"), (4, "0.92")]:
        on = kind == k
        if on.any():
            ax_l2.fill_between(t, 0, 1, where=on, color=c, transform=ax_l2.get_xaxis_transform(), step="mid", lw=0)
    ax_l2.set_xlim(t[0], t[-1])
    top = np.nanmax(l2) if np.isfinite(l2).any() else 1.0
    ax_l2.set_ylim(0, top * 1.1 + 1)
    ax_l2.set_xlabel("time from policy start (s)   (grey: move to start / holds, red: sim late)")
    ax_l2.set_ylabel("tip L2 (mm)")
    ax_l2.legend(loc="upper left", ncol=5, fontsize=9)
    ax_l2.grid(alpha=0.3)
    cursor = ax_l2.axvline(t[0], color="k", lw=1)

    stream = (kind == 0) & np.isfinite(l2).all(1) & (age_ms <= 50)
    mean_txt = "  ".join(f"{f[:2]} {v:4.1f}" for f, v in zip(FINGERS, l2[stream].mean(0))) if stream.any() else "no policy rows"
    fig.suptitle(f"{name}   cap {meta['policy']}   seed {meta['seed']}   outcome: {meta['outcome']}"
                 f"{'' if meta.get('accepted', True) else '   (REJECTED)'}\ntrial mean L2 (mm): {mean_txt}",
                 fontsize=12)

    w, h = fig.canvas.get_width_height()
    fps = speed / dt
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "20", out_path], stdin=subprocess.PIPE)
    for i in range(len(t)):
        j0 = max(0, i - n_trail + 1)
        for a, b, sim_line, real_line, trails, tips in artists:
            sim_line.set_data(*segments(sim[i], sk.bones, a, b))
            real_line.set_data(*segments(real[i], sk.bones, a, b))
            for k, (ts, tr) in enumerate(trails):
                ts.set_data(sim[j0:i + 1, tip0 + k, a], sim[j0:i + 1, tip0 + k, b])
                tr.set_data(real[j0:i + 1, tip0 + k, a], real[j0:i + 1, tip0 + k, b])
            tips.set_offsets(np.concatenate([sim[i, tip0:, [a, b]].T, real[i, tip0:, [a, b]].T]))
        cursor.set_xdata([t[i], t[i]])
        lines = [f"t      {t[i]:6.2f} s", f"phase  {PHASES.get(int(kind[i]), '?')}",
                 f"real   {age_ms[i]:5.1f} ms old" if np.isfinite(age_ms[i]) else "real   no data", "",
                 "tip L2 now (mm)"]
        lines += [f"  {f:<7}{l2[i, k]:6.1f}" if np.isfinite(l2[i, k]) else f"  {f:<7}   -" for k, f in enumerate(FINGERS)]
        lines += ["", f"speed  x{speed:g}", "blue   sim" if kind[i] == 0 else "blue   sent target", "orange real"]
        info_text.set_text("\n".join(lines))
        fig.canvas.draw()
        ff.stdin.write(fig.canvas.buffer_rgba().tobytes())
    ff.stdin.close()
    ff.wait()
    plt.close(fig)
    return name, len(t), ff.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="the speed_l2.py output folder")
    p.add_argument("--only", nargs="*", help="trial names (file names without .npz); default: every trial")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed: 1 = real time, 0.25 = 4x slower")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", help="video folder (default: <session>/videos)")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.session, "*_trial*.npz")))
    if args.only:
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in args.only]
    if not files:
        sys.exit("no trial files found")
    out_dir = args.out or os.path.join(args.session, "videos")
    suffix = "" if args.speed == 1 else f"_x{args.speed:g}"
    jobs = [(f, os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + suffix + ".mp4"), args.speed)
            for f in files]
    with Pool(min(args.jobs, len(jobs))) as pool:
        for name, frames, rc in pool.imap_unordered(render, jobs):
            print(f"{name}: {frames} frames{'' if rc == 0 else f', ffmpeg failed ({rc})'}", flush=True)
    print(f"videos in {out_dir}")


if __name__ == "__main__":
    main()
