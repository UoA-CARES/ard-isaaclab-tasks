"""Train in a Docker container, with the same arguments as train.py:

    python scripts/docker_train.py --task Isaac-ARD-Cartpole-v0 --headless

Every run builds its own image with a copy of the current code (see the Dockerfile). So editing the
code does not change a run that has started, and runs with different code can train at the same time.
The images share the Isaac Lab part (17 GB); only the code (2 MB) is new for each run.

The current folder is mounted in the container at the same path, so logs/ and outputs/ are saved where
train.py saves them. This needs Docker with the NVIDIA Container Toolkit, but no Isaac Sim.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
from datetime import datetime

import training_status

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # Ctrl+C, `kill`, closing the terminal


def run_options(checkpoint: str | None) -> list[str]:
    """The `docker run` options that make the container behave like a normal run in this folder."""
    cwd, uid, netrc = os.getcwd(), os.getuid(), os.path.expanduser("~/.netrc")
    options = ["--gpus", "all", "--hostname", socket.gethostname()]
    options += ["-v", f"{cwd}:{cwd}", "-w", cwd]
    options += ["--user", f"{uid}:{os.getgid()}", "-e", "HOME=/tmp"]  # output files belong to you, not root
    options += ["-v", "/etc/localtime:/etc/localtime:ro"]  # run folders are named by local time, not UTC
    options += ["-v", f"ard-shader-cache-{uid}:/isaac-sim/kit/cache"]  # camera tasks start in 35 s, not 3 min
    if checkpoint and os.path.isfile(checkpoint):  # it can be outside the current folder
        options += ["-v", f"{os.path.abspath(checkpoint)}:{os.path.abspath(checkpoint)}:ro"]
    if os.path.isfile(netrc):  # `wandb login` saves the API key there
        options += ["-v", f"{netrc}:/tmp/.netrc:ro"]
    for variable in os.environ:
        if variable == "CUDA_VISIBLE_DEVICES" or variable.startswith("WANDB_"):
            options += ["-e", variable]  # without the value, so an API key is not in the process list
    return options


def stop_once(*_) -> None:
    """End with the clean-up. Ignore later signals: a closed terminal sends two, and the second could skip it."""
    for stop in STOP_SIGNALS:
        signal.signal(stop, signal.SIG_IGN)
    raise KeyboardInterrupt


def main() -> str:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="as in train.py; all its other arguments work too (see the README)")
    checkpoint = parser.parse_known_args()[0].checkpoint

    for stop in STOP_SIGNALS:
        if signal.getsignal(stop) != signal.SIG_IGN:  # nohup ignores a closed terminal
            signal.signal(stop, stop_once)

    name = f"ard-train-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"  # of the image and the container
    try:
        subprocess.run(["docker", "build", "-t", name, REPO], check=True)
        print(f"[docker_train] container: {name}", flush=True)
        command = ["docker", "run", "--rm", "--init", "--name", name, *run_options(checkpoint), name, *sys.argv[1:]]
        # in its own session, so that Ctrl+C reaches only this script, which then removes the container
        container = subprocess.Popen(
            command, start_new_session=True, stdout=subprocess.PIPE, text=True, errors="replace"
        )
        status = training_status.find(container.stdout, show=True)
        return status or f"2 tech break: the container stopped with exit code {container.wait()}"
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)  # a second Ctrl+C must not stop the clean-up
        # in their own session, because docker itself still listens to Ctrl+C
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, start_new_session=True)
        subprocess.run(["docker", "rmi", name], capture_output=True, start_new_session=True)  # the Isaac Lab part stays


if __name__ == "__main__":
    training_status.run(main)
