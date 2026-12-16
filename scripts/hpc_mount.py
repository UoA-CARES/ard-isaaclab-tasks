"""Check that your results folder on the NAS (the network disk of the HPC) is mounted, and mount it if it is not:

    python scripts/hpc_mount.py

Run it before hpc_train.py, which uses the same check. Only a new mount needs the password of this computer.
sudo asks for it directly, so this script never sees it and never saves it.
"""

import os
import subprocess
import sys

NAS = "130.216.238.2"
MOUNT = os.path.expanduser("~/hpc_outputs")  # your results folder on the NAS, with one folder for each job


def mount_nas() -> None:
    """Mount your NAS results folder on ~/hpc_outputs, if it is not mounted or if you cannot delete files in it."""
    share = f"//{NAS}/outputs/{os.environ['UPI']}"
    with open("/proc/mounts") as mounts:
        mounted = [line.split()[0] for line in mounts if line.split()[1] == MOUNT]
    if mounted == [share] and os.access(MOUNT, os.W_OK):
        return
    reason = "you cannot delete files in it" if mounted else "it is not mounted"
    print(f"[hpc_mount] mounting {MOUNT}, because {reason}", flush=True)
    print("[hpc_mount] sudo can ask for the password of this computer", flush=True)
    if mounted:
        subprocess.run(["sudo", "umount", MOUNT], check=True)
    os.makedirs(MOUNT, exist_ok=True)
    options = f"username={os.environ['UPI']},uid={os.getuid()},gid={os.getgid()},file_mode=0644"
    subprocess.run(
        ["sudo", "PASSWD_FILE=/dev/stdin", "mount", "-t", "cifs", share, MOUNT, "-o", options],
        input=os.environ["NAS_PASSWORD"],  # not in the command, because sudo writes commands to the system log
        text=True,
        check=True,
    )


if __name__ == "__main__":
    missing = [name for name in ("UPI", "NAS_PASSWORD") if not os.environ.get(name)]
    if missing:
        sys.exit(f"[hpc_mount] add {', '.join(missing)} to ~/.bashrc and open a new terminal (see the README)")
    try:
        mount_nas()
    except (KeyboardInterrupt, subprocess.CalledProcessError):  # sudo or mount has printed the reason
        sys.exit("[hpc_mount] FAILED, see the reason above. If it is mount error(13), UPI or NAS_PASSWORD is wrong")
    print(f"[hpc_mount] OK: the NAS is mounted on {MOUNT}")
