# SPDX-License-Identifier: Apache-2.0
"""Shadow streams: pluggable heads for Granite Switch.

A *shadow stream* is what a control token turns on: an adapter, or a head. The shadow stream's
type decides what happens at that shadow stream's tokens:

* ``lora`` -- a LoRA / aLoRA / Shadow Residual adapter. Built into the decoder
  layers; its weights are the stacked LoRA banks. The LM head makes the logits.
* a *head type* (``probe``, or any registered type) -- a small module that reads
  the hidden state at one layer, at the shadow stream's marker token, and returns scores
  that the model writes into that row's logits (see :mod:`.outputs`).

A head type plugs in with three things and no change to the model files:

1. its config entry -- ``config.shadow_streams[i]`` (see :mod:`.spec`);
2. its forward code -- a :class:`~.registry.HeadType` with an HF and a vLLM
   module (see :mod:`.registry`);
3. its weights -- a safetensors file in its folder, loaded by compose.

This is part 1 of the shadow stream API: single-token shadow streams, whose output is one
logits row at the marker. Block shadow streams (several tokens at once) come later.
"""

from .outputs import OUTPUT_MODES
from .registry import HeadType, get_head_type, head_type_names, register_head_type
from .spec import ShadowStreamSpec, shadow_stream_specs

__all__ = [
    "OUTPUT_MODES",
    "HeadType",
    "ShadowStreamSpec",
    "get_head_type",
    "head_type_names",
    "register_head_type",
    "shadow_stream_specs",
]
