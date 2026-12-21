# SPDX-License-Identifier: Apache-2.0
"""Marking tests that need two GPUs (TP=2, PP=2).

Every such test carries the ``multi_gpu`` marker, so a runner can run them on
their own and split the rest into one-GPU shards
(``-m "not multi_gpu and not deep and not release"``). The marker and the skip
come together from here, so neither can be added without the other:

    pytestmark = [*MULTI_GPU, ...]      # a whole file

    @multi_gpu                          # one test
    def test_...

The GPU count is read without importing torch or initializing CUDA: the parent
pytest process must not hold a CUDA context (Exclusive_Process GPUs). It honours
``CUDA_VISIBLE_DEVICES``, so a one-GPU shard counts one.
"""

import os
import subprocess

import pytest


def visible_gpu_count():
    """Count visible NVIDIA GPUs without importing torch or initializing CUDA."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        visible = visible.strip()
        if not visible or visible == "-1":
            return 0
        return len([dev for dev in visible.split(",") if dev.strip()])

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0

    if result.returncode != 0:
        return 0
    return len([line for line in result.stdout.splitlines() if line.strip()])


MULTI_GPU = [
    pytest.mark.multi_gpu,
    pytest.mark.skipif(visible_gpu_count() < 2, reason="requires two GPUs"),
]


def multi_gpu(test):
    """Decorator form of ``MULTI_GPU``, for a single test."""
    for mark in reversed(MULTI_GPU):
        test = mark(test)
    return test
