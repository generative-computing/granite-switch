# SPDX-License-Identifier: Apache-2.0
"""Sparse-MoE support in the vLLM backend.
Subprocess wrapper — runs _moe_support_tests.py in a subprocess.

All GPU work happens in the subprocess so the parent pytest process
never creates a CUDA context (required for Exclusive_Process GPU mode).
"""

import importlib.util
from pathlib import Path

import pytest

from tests.shared.inner_suite import run_inner_file

_VLLM_AVAILABLE = importlib.util.find_spec("vllm") is not None

pytestmark = pytest.mark.skipif(
    not _VLLM_AVAILABLE,
    reason="requires vLLM installed (GPU checked by inner tests)",
)

_INNER = Path(__file__).parent / "_moe_support_tests.py"
_TIMEOUT = 1800


# The whole inner file runs in ONE subprocess, shared by every class below:
# each class used to start its own, paying Python + vLLM + CUDA start-up
# every time (tests/shared/inner_suite.py).
@pytest.fixture(scope="module")
def inner(tmp_path_factory):
    return run_inner_file(_INNER, tmp_path_factory, timeout=_TIMEOUT)


class TestLoRAMoEConstruction:
    def test_suite(self, inner):
        inner.assert_passed("TestLoRAMoEConstruction")


class TestSRMoEConstruction:
    def test_suite(self, inner):
        inner.assert_passed("TestSRMoEConstruction")


class TestLoRAMoEWeightLoad:
    def test_suite(self, inner):
        inner.assert_passed("TestLoRAMoEWeightLoad")


class TestSRMoEWeightLoad:
    def test_suite(self, inner):
        inner.assert_passed("TestSRMoEWeightLoad")


_CLAIMED = [
    "TestLoRAMoEConstruction",
    "TestSRMoEConstruction",
    "TestLoRAMoEWeightLoad",
    "TestSRMoEWeightLoad",
]


def test_every_inner_class_is_reported(inner):
    inner.assert_all_claimed(_CLAIMED)
