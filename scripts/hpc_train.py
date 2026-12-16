"""Train on the CARES HPC, with the same arguments as train.py:

    python scripts/hpc_train.py --task Isaac-ARD-Cartpole-v0 --headless

Every run builds its own image with a copy of the current code (see the Dockerfile) and submits it as one
HPC job. The script waits until the job has ended. Then it moves the results from the NAS (the network disk
of the HPC) to logs/ and outputs/ in the current folder, where train.py saves them.

The job does not need this script: you can stop the script, and get the results later with --job_id.
The setup is in the README. HPC documentation: https://uoa-cares.github.io/hpc-client/
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime

import training_status
from hpc_mount import MOUNT, NAS, mount_nas

try:
    import httpx
    from hpc_client import HPCClient
    from hpc_client.errors import HPCAuthenticationError, HPCClientError
except ImportError:
    training_status.end("2 tech break: hpc-client is not installed in this Python environment, see the README")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = f"{NAS}:5500"
CHECKPOINT = "/opt/checkpoint.pth"  # the --checkpoint file in the image
CHECK_EVERY = 60  # seconds between two questions to the HPC: many users share it, so ask rarely


def connect() -> HPCClient:
    """Use the saved HPC login, or log in again if it has expired or belongs to another user."""
    client = HPCClient.from_config()
    try:
        if client.me()["username"] == os.environ["UPI"]:
            return client
    except HPCAuthenticationError:
        pass
    print("[hpc_train] logging in to the HPC", flush=True)
    client = HPCClient(client.scheduler_url)  # login() crashes on a client that still has the old session
    try:
        client.login(os.environ["UPI"], os.environ["HPC_PASSWORD"])
    except HPCClientError as error:  # stop here, because many failed logins could lock the account
        sys.exit(f"the HPC login failed, check UPI and HPC_PASSWORD: {error}")
    return client


def push_image(image: str, checkpoint: str | None) -> None:
    """Build the image of docker_train.py, add the --checkpoint file, and push it to the HPC registry."""
    with open(os.path.join(REPO, "Dockerfile")) as file:
        dockerfile = file.read() + "\nFROM train\nENTRYPOINT []\n"  # the HPC job has the full command
    command = ["docker", "build", "-t", image, "-f", "-"]
    if checkpoint:
        folder, name = os.path.split(os.path.abspath(checkpoint))
        dockerfile += f'COPY --chmod=644 --from=checkpoint ["{name}", "{CHECKPOINT}"]\n'
        command += ["--build-context", f"checkpoint={folder}"]
    try:
        subprocess.run([*command, REPO], input=dockerfile, text=True, check=True)
        subprocess.run(["docker", "push", image], check=True)
    finally:
        subprocess.run(["docker", "rmi", image], capture_output=True)  # the registry has it now


def submit(client: HPCClient, args: argparse.Namespace, train_args: list[str]) -> str:
    """Submit the current code as one HPC job and return the job id."""
    # The HPC can start two jobs in the same second, so the process id makes the name of the run unique.
    date, clock = f"{datetime.now():%Y-%m-%d %H-%M-%S}_{os.getpid()}".split()
    image = f"{REGISTRY}/{os.environ['UPI']}_ard-isaaclab:{date}_{clock}"
    push_image(image, args.checkpoint)

    command = ["env", "-C", "/workspace/output", "HOME=/tmp"]  # the HPC keeps only the files in this folder
    command += ["/isaac-sim/python.sh", "/opt/ard-isaaclab-tasks/scripts/train.py"]
    command += [f"hydra.run.dir=outputs/{date}/{clock}", f"++agent.params.config.full_experiment_name={date}_{clock}"]
    command += ["--task", args.task, *train_args]
    name = args.task.removeprefix("Isaac-").removesuffix("-v0")
    if args.seed:
        command += ["--seed", args.seed]
        name += f"_seed_{args.seed}"
    if args.checkpoint:
        command += ["--checkpoint", CHECKPOINT]
    job = {
        "job_name": re.sub(r"\W+", "_", name).lower(),
        "image": image,
        "command": shlex.join(command),
        "max_runtime_hours": args.max_runtime_hours,
    }
    return client.submit(job)["job_id"]


def wait(client: HPCClient, job_id: str) -> str:
    """Wait until the job has ended, show every minute that it is alive, and return the last message of the HPC."""
    while True:
        try:
            client = client or connect()
            job = client.job(job_id)["job"]
            print(f"[hpc_train] {datetime.now():%H:%M} {job['status']} {job['assigned_worker_id'] or ''}", flush=True)
            if job["result"]:  # it is empty until the job has ended
                print(f"[hpc_train] {job['result']['message']}", flush=True)
                return job["result"]["message"]
        except HPCAuthenticationError:
            client = None  # the login has expired, so log in again in the next round
        except (HPCClientError, httpx.HTTPError) as error:  # for example a short network problem
            print(f"[hpc_train] the HPC does not answer, trying again: {error}", flush=True)
        time.sleep(CHECK_EVERY)


def delete_on_nas(job_id: str) -> None:
    """Delete the results of a job on the NAS. This does not use the mount, because the mount can belong to root."""
    upi = os.environ["UPI"]
    command = ["smbclient", f"//{NAS}/outputs", "-U", upi, "-D", upi, "-c", f"deltree {job_id}"]
    env = {**os.environ, "PASSWD": os.environ["NAS_PASSWORD"]}
    for seconds in (5, 30, 60):  # the mount can keep the copied files open for up to 1 minute
        time.sleep(seconds)
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode == 0:
            return
        if "session setup failed" in result.stdout:  # do not repeat it, many failed logins could lock the account
            break
    print(f"[hpc_train] please delete {job_id} on the NAS yourself, it did not work: {result.stdout}", flush=True)


def move_results(job_id: str) -> None:
    """Move the results of an ended job from the NAS to the current folder."""
    mount_nas()
    results = os.path.join(MOUNT, job_id)
    time.sleep(10)  # the HPC writes status.json last, about 1 second after the job has ended
    if not os.path.isfile(f"{results}/status.json"):
        raise OSError(f"there are no results in {results}")

    print(f"[hpc_train] moving the results to {os.getcwd()}", flush=True)
    os.makedirs("logs/hpc", exist_ok=True)
    # rsync checks every file that it copies, and fails if it could not copy everything
    subprocess.run(["rsync", f"{results}/logs/container.log", f"logs/hpc/{job_id}.log"], check=True)  # the printed text
    if os.path.isdir(f"{results}/output"):
        subprocess.run(["rsync", "-r", f"{results}/output/", "."], check=True)
    delete_on_nas(job_id)  # the copy is complete


def main() -> str:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--task", help="as in train.py; all its other arguments work too (see the README)")
    parser.add_argument("--seed", help="as in train.py")
    parser.add_argument("--checkpoint", help="as in train.py")
    parser.add_argument("--track", nargs="?", const=True, help="does not work on the HPC")
    parser.add_argument("--video", action="store_true", help="does not work on the HPC")
    parser.add_argument("--enable_cameras", action="store_true", help="does not work on the HPC")
    parser.add_argument("--max_runtime_hours", type=float, default=24, help="the HPC stops longer jobs (default: 24)")
    parser.add_argument("--job_id", help="do not start a new job, but wait for this one and get its results")
    args, train_args = parser.parse_known_args()
    if not args.task and not args.job_id:
        parser.error("--task is required")
    if args.track:
        parser.error("--track does not work: W&B needs your API key, and the HPC has no private way to receive it")
    if args.video or args.enable_cameras:  # tested on 2026-12-16; remove this check when the HPC has driver 580
        return "2 tech break: cameras do not work on the HPC, its GPU driver 595 is too new (see the README)"
    if args.checkpoint and not os.path.isfile(args.checkpoint):
        parser.error(f"--checkpoint: there is no file {args.checkpoint}")
    missing = [name for name in ("UPI", "HPC_PASSWORD", "NAS_PASSWORD") if not os.environ.get(name)]
    if missing:
        sys.exit(f"add {', '.join(missing)} to ~/.bashrc and open a new terminal (see the README)")
    missing = [tool for tool in ("rsync", "smbclient") if not shutil.which(tool)]
    if missing:
        sys.exit(f"install {', '.join(missing)} (see the README)")

    try:
        client = connect()
        mount_nas()
        job_id = client.job(args.job_id)["job"]["job_id"] if args.job_id else submit(client, args, train_args)
    except (KeyboardInterrupt, RuntimeError, httpx.HTTPError, subprocess.CalledProcessError) as error:
        sys.exit(f"no job was started: {error!r}")
    print(f"[hpc_train] job {job_id}, it continues if you stop this script (then use --job_id)", flush=True)

    try:
        message = wait(client, job_id)
        move_results(job_id)
    except (KeyboardInterrupt, OSError, subprocess.CalledProcessError) as error:
        print(f"\n[hpc_train] get the results later: python scripts/hpc_train.py --job_id {job_id}")
        print(f"[hpc_train] stop the job:          hpc-client cancel {job_id}")
        sys.exit(f"the results are not here yet: {error!r}")
    print(f"[hpc_train] the results are in logs/ and outputs/, and the printed text is in logs/hpc/{job_id}.log")
    with open(f"logs/hpc/{job_id}.log", errors="replace") as log:
        return training_status.find(log) or f"2 tech break: {message}"


if __name__ == "__main__":
    training_status.run(main)
