"""How a training ended. It is the same for train.py, docker_train.py and hpc_train.py, so that ARD can read it.

The last printed line is the status, and the exit code is the same number:

    [status] 0 complete
    [status] 1 controlled break: <reason>   the training code failed, mostly because of the reward function
    [status] 2 tech break: <reason>         anything else: the machine, the setup, Docker, the HPC or the NAS
"""

from __future__ import annotations

import atexit
import faulthandler
import os
import re
import signal
import sys
import traceback
from collections.abc import Callable, Iterable
from typing import NoReturn


def handle_errors() -> None:
    """From here on, every error in train.py ends it with a status line.

    Isaac Sim replaces all of this when it starts, and its own functions can hang, or exit with code 0 after an
    error. So call this function again after the start.
    """
    sys.excepthook = lambda kind, error, trace: fail(error)
    for stop in (signal.SIGINT, signal.SIGTERM):  # Ctrl+C and kill
        signal.signal(stop, signal.default_int_handler)  # raises KeyboardInterrupt
    for crash in (signal.SIGSEGV, signal.SIGABRT):  # these end the program at once, without a status line
        signal.signal(crash, signal.SIG_DFL)
    faulthandler.enable()  # print where it crashed
    atexit._clear()
    os.environ["HYDRA_FULL_ERROR"] = "1"  # without this, Hydra catches the errors


def run(main: Callable[[], str | None]) -> NoReturn:
    """Run a training script, and end with its status. main() can return the status of a training that it started."""
    try:
        status = main() or "0 complete"
    except BaseException as error:
        if isinstance(error, SystemExit) and not error.code:  # --help
            raise
        fail(error)
    end(status)


def fail(error: BaseException) -> NoReturn:
    """End after an error. It is a controlled break if the reward function is the probable reason."""
    if isinstance(error, KeyboardInterrupt):
        end("2 tech break: stopped from outside (Ctrl+C or kill)")
    if isinstance(error, SystemExit):  # sys.exit("reason"), or wrong arguments
        end(f"2 tech break: {error.code if isinstance(error.code, str) else 'wrong arguments, see above'}")

    sys.stdout.flush()  # so that the error text comes after the output of the training
    traceback.print_exception(error)
    frames = traceback.extract_tb(error.__traceback__)
    functions = {frame.name for frame in frames}
    tech = (
        isinstance(error, (OSError, MemoryError))
        or "CUDA" in str(error)  # GPU memory or driver
        or "safe_filesystem_op" in functions  # rl_games can't save a checkpoint
        or any("gymnasium" in frame.filename for frame in frames)  # a simulation step: physics, cameras or --video
    )
    controlled = (
        "_get_rewards" in functions  # the reward function
        or isinstance(error, SyntaxError)  # the reward function can't be read
        or "device-side assert triggered" in str(error)  # a wrong index on the GPU, it can appear at a later place
        or ("train" in functions and not tech)  # learning from the reward, for example NaN
    )
    reason = traceback.format_exception_only(error)[-1]  # for example "NameError: name 'x' is not defined"
    end(f"{'1 controlled break' if controlled else '2 tech break'}: {reason}")


def end(status: str) -> NoReturn:
    """Print the status line and exit with its number."""
    atexit._run_exitfuncs()  # this saves the open files, for example of TensorBoard
    print(f"[status] {' '.join(status.split())}", flush=True)  # on one line, also for a long error text
    os._exit(int(status[0]))  # exit at once, because closing Isaac Sim can hang or crash


def find(lines: Iterable[str], show: bool = False) -> str | None:
    """Return the status from the printed text of a training, or None without a status line. show: print the text."""
    status = None
    for line in lines:
        if match := re.match(r"\[status\] ([012] .*)", line):
            status = match[1]
        elif show:
            print(line, end="", flush=True)
    return status
