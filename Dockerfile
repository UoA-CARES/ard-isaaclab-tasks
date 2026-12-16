# The official Isaac Lab image plus a copy of this repo's code. docker_train.py and hpc_train.py build it
# for every run: Docker reuses the Isaac Lab part, so only the two COPY lines run again (about 1 second).
FROM nvcr.io/nvidia/isaac-lab:2.3.2 AS train

# The official image runs as root, and then all output files belong to root. docker_train.py runs it as
# your user instead, so that user must be able to open Isaac Sim and let it save its own files.
RUN chmod o+rwx /isaac-sim /isaac-sim/kit /isaac-sim/kit/cache

# This numpy can also load a --checkpoint that was saved with numpy 2, the one in the image cannot.
RUN /isaac-sim/python.sh -m pip install --no-cache-dir --no-deps numpy==1.26.4

# Find ard_tasks without pip install, run without a window, and print the training output immediately.
ENV PYTHONPATH=/opt/ard-isaaclab-tasks/source/ard_tasks HEADLESS=1 PYTHONUNBUFFERED=1

COPY --chmod=755 source /opt/ard-isaaclab-tasks/source
COPY --chmod=755 scripts /opt/ard-isaaclab-tasks/scripts

ENTRYPOINT ["/isaac-sim/python.sh", "/opt/ard-isaaclab-tasks/scripts/train.py"]
