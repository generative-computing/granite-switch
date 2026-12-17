# SPDX-License-Identifier: Apache-2.0
"""TP-aware LoRA tests (subprocess wrapper).

Runs the actual tests from _tp_lora_tests.py in a subprocess so the parent
pytest process never creates a CUDA context.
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

_INNER = Path(__file__).parent / "_tp_lora_tests.py"
_TIMEOUT = 900


# The whole inner file runs in ONE subprocess, shared by every class below:
# each class used to start its own, paying Python + vLLM + CUDA start-up
# every time (tests/shared/inner_suite.py).
@pytest.fixture(scope="module")
def inner(tmp_path_factory):
    return run_inner_file(_INNER, tmp_path_factory, timeout=_TIMEOUT)


class TestTP1IsNoop:
    def test_suite(self, inner):
        inner.assert_passed("TestTP1IsNoop")


class TestColumnParallelSlicing:
    def test_suite(self, inner):
        inner.assert_passed("TestColumnParallelSlicing")


class TestRowParallelSlicing:
    def test_suite(self, inner):
        inner.assert_passed("TestRowParallelSlicing")


class TestPackedSlicing:
    def test_suite(self, inner):
        inner.assert_passed("TestPackedSlicing")


class TestWeightLoaderAttached:
    def test_suite(self, inner):
        inner.assert_passed("TestWeightLoaderAttached")


class TestWeightLoaderSlices:
    def test_suite(self, inner):
        inner.assert_passed("TestWeightLoaderSlices")


_CLAIMED = [
    "TestTP1IsNoop",
    "TestColumnParallelSlicing",
    "TestRowParallelSlicing",
    "TestPackedSlicing",
    "TestWeightLoaderAttached",
    "TestWeightLoaderSlices",
]


def test_every_inner_class_is_reported(inner):
    inner.assert_all_claimed(_CLAIMED)
