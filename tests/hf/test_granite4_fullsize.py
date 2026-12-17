# SPDX-License-Identifier: Apache-2.0
"""Full-size Granite 4 family equivalence tests with random weights.

Instantiates models at their REAL HuggingFace dimensions with random weights.
This catches bugs tied to specific dimension values (e.g., head_dim=64 vs 32,
or interaction with real scaling multipliers at real hidden sizes).

Memory management: models are created and destroyed sequentially (upstream first,
then switch) to minimize peak memory.

MoE models excluded — expert weights exceed CPU memory. See
tests/shared/granite4_equivalence.py for the full config reference.
"""

import gc

import pytest
import torch
from transformers.models.granitemoehybrid.configuration_granitemoehybrid import (
    GraniteMoeHybridConfig,
)
from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
    GraniteMoeHybridForCausalLM,
)

from granite_switch.config import GraniteSwitchConfig
from granite_switch.hf import GraniteSwitchForCausalLM
from tests.shared.granite4_equivalence import (
    GRANITE4_FULLSIZE,
    assert_close,
    get_tolerances,
    transfer_weights_strict,
)


def _run_equivalence(cfg_dict, *, seq_len=8):
    """Run full equivalence test with sequential model creation.

    Returns (upstream_logits, switch_logits).
    """
    torch.manual_seed(42)
    input_ids = torch.randint(0, cfg_dict["vocab_size"], (1, seq_len))

    # Phase 1: upstream model
    torch.manual_seed(0)
    upstream = GraniteMoeHybridForCausalLM(GraniteMoeHybridConfig(**cfg_dict)).eval()

    with torch.no_grad():
        upstream_logits = upstream(input_ids=input_ids, use_cache=False).logits.clone()

    upstream_sd = upstream.state_dict()
    del upstream
    gc.collect()

    # Phase 2: switch model
    switch = GraniteSwitchForCausalLM(
        GraniteSwitchConfig(**cfg_dict, num_adapters=0)
    ).eval()

    transfer_weights_strict(upstream_sd, switch.state_dict())
    del upstream_sd
    gc.collect()

    with torch.no_grad():
        switch_logits = switch(input_ids=input_ids, use_cache=False).logits.clone()

    del switch
    gc.collect()

    return upstream_logits, switch_logits


_MODEL_NAMES = sorted(GRANITE4_FULLSIZE.keys())

# PR runs keep the smallest size, which still checks real dimensions and real
# multipliers; the release tier runs the rest, which add only scale (as on the vLLM
# side, tests/vllm/test_granite4_fullsize.py). Measured peak RAM: 4.0 GB for 350m,
# 15.1 GB for 1b, 29.7 GB for micro. The PR case has to fit a GitHub runner (16 GB),
# where the CPU CI job runs this file.
_PR_MODEL = "4.0-350m"
_MODEL_PARAMS = [
    pytest.param(name, marks=() if name == _PR_MODEL else pytest.mark.release)
    for name in _MODEL_NAMES
]


class TestGranite4FullSize:
    """Full-size equivalence: GraniteSwitch sans LoRA == upstream GraniteMoeHybrid."""

    @pytest.mark.parametrize("model_name", _MODEL_PARAMS)
    def test_logits_match(self, model_name):
        """Logits match on short sequence at full model dimensions.

        The weight transfer is strict (``transfer_weights_strict``), so this also
        fails if any switch parameter is left unpopulated. It used to be a separate
        test that built both full-size models a second time, for the same check.
        """
        cfg = GRANITE4_FULLSIZE[model_name]
        layer_types = cfg.get("layer_types", [])

        upstream_logits, switch_logits = _run_equivalence(cfg, seq_len=8)

        tol = get_tolerances(layer_types)
        if tol is None:
            torch.testing.assert_close(
                switch_logits,
                upstream_logits,
                atol=0.0,
                rtol=0.0,
                msg=f"{model_name}: mamba-only logits should be bit-exact",
            )
        else:
            assert_close(
                switch_logits,
                upstream_logits,
                atol=tol[0],
                rtol=tol[1],
                msg=f"{model_name}: full-size logits diverge",
            )
