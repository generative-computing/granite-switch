# SPDX-License-Identifier: Apache-2.0
"""The decision strategy registers against the INSTALLED vLLM, not a fake of it.

tests/unit/test_structured_decisions.py runs the strategy over hand-written fakes of
each package, which cannot notice vLLM moving or reshaping the real modules: 0.33
moved them, and registration then only warns. This asserts the effect on the line
the leg installed. Wherever ``label_reads`` exists (it arrived with the API, in
0.32) the strategy must be in vLLM's own ``READ_STRATEGIES``, as a subclass of its
own ``NextTokenStrategy``; before 0.32 registration must be a no-op that does not
raise. Needs vLLM importable, no GPU.
"""

import importlib
import importlib.util

import pytest

_VLLM_AVAILABLE = importlib.util.find_spec("vllm") is not None

pytestmark = pytest.mark.skipif(not _VLLM_AVAILABLE, reason="requires vLLM installed")

if _VLLM_AVAILABLE:
    from granite_switch.config import VLLM_ARCHITECTURES
    from granite_switch.vllm import structured_decisions as sd


def _installed(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def test_registration_lands_in_the_installed_vllm(monkeypatch):
    if _installed(sd._LABEL_READS) is None:
        sd.register_structured_decisions()  # a no-op before the API existed
        return

    found = [
        (package, module)
        for package in sd.DECISION_PACKAGES
        if (module := _installed(f"{package}.strategies")) is not None
    ]
    assert found, (
        f"this vLLM has {sd._LABEL_READS} but none of {sd.DECISION_PACKAGES}: the "
        "structured-decisions modules moved again, so /v1/systemone would serve no "
        "decision adapters"
    )
    package, strategies = found[0]
    monkeypatch.setattr(strategies, "READ_STRATEGIES", dict(strategies.READ_STRATEGIES))

    sd.register_structured_decisions()

    for arch in VLLM_ARCHITECTURES:
        cls = strategies.READ_STRATEGIES.get(arch)
        assert cls is not None, f"{arch} not registered from {package}"
        assert issubclass(cls, strategies.NextTokenStrategy)
        assert cls.__name__ == "GraniteSwitchDecisionStrategy"
