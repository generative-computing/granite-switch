# SPDX-License-Identifier: Apache-2.0
"""Full-size Granite 4 family equivalence tests with random weights (vLLM).

TestGranite4FullSizeEquivalence runs the GPU tests in a subprocess via
_granite4_fullsize_tests.py. The full-size weight transfer is checked once, on
CPU, by tests/hf/test_granite4_fullsize.py: 4.0-350m on every PR, the larger
sizes in the release tier.

MoE models excluded — expert weights exceed GPU memory.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_VLLM_AVAILABLE = importlib.util.find_spec("vllm") is not None


# ── GPU test class wrappers (subprocess) ──────────────────────────

_INNER = Path(__file__).parent / "_granite4_fullsize_tests.py"
_TIMEOUT = 1200


def _run_inner_class(class_name):
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(_INNER),
        "-v",
        "-s",
        "--tb=short",
        "-k",
        class_name,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=_TIMEOUT)
    if result.stdout:
        print(result.stdout[-4000:])
    if result.stderr:
        print("STDERR:", result.stderr[-2000:])
    assert result.returncode == 0, f"Inner tests failed (exit {result.returncode})"


# Release tier: the same equivalence runs on every PR at small dimensions
# (test_granite4_mini.py); full size adds only scale, at ~12 min a run.
@pytest.mark.release
@pytest.mark.skipif(not _VLLM_AVAILABLE, reason="requires vLLM installed")
class TestGranite4FullSizeEquivalence:
    def test_suite(self):
        _run_inner_class("TestGranite4FullSizeEquivalence")
