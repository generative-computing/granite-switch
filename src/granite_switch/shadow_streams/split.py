# SPDX-License-Identifier: Apache-2.0
"""The split of the switch's per-token index into adapter and head indices.

A shadow stream is either an adapter shadow stream or a head shadow stream (any type other than ``lora``),
selected by the same control token and adapter index. These helpers, shared by
both backends' switches, split the switch's single per-token index so that head
positions leave the adapters' path and feed the heads.

Both switch engines use the shared shadow stream routing table.
"""

import torch

from .routing import head_shadow_stream_mask
from .spec import shadow_stream_specs


def build_head_shadow_stream_lut(config) -> torch.Tensor | None:
    """Bool LUT over adapter indices marking which shadow streams are head shadow streams.

    ``[num_adapters + 1]``, indexed by ADAPTER INDEX: entry ``i`` is True when
    adapter index ``i`` is a head shadow stream -- any shadow stream type other than ``lora``
    (a probe, or a registered head type; see :mod:`granite_switch.shadow_streams`).
    Index 0, base, is always False. ``None`` when no shadow stream is a head, which lets
    the switch skip the split entirely.
    """
    if config is None or getattr(config, "adapter_kinds", None) is None:
        return None
    if not any(s.is_head for s in shadow_stream_specs(config)):
        return None
    return head_shadow_stream_mask(config)


def split_head_indices(
    kind_lut: torch.Tensor | None, adapter_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split per-token adapter indices into LoRA and head indices.

    Shapes are preserved (``[batch, seq_len]`` on HF, ``[total_tokens]`` on
    vLLM), so this serves both backends:

      - ``lora_indices``: head positions zeroed, so the LoRA path no-ops
        there.
      - ``head_indices``: the adapter index at head positions, else 0.

    With ``kind_lut`` None (no head shadow streams) the adapter indices pass through
    and the head indices are all zeros.
    """
    if kind_lut is None:
        return adapter_indices, torch.zeros_like(adapter_indices)
    is_head = kind_lut[adapter_indices]
    zeros = torch.zeros_like(adapter_indices)
    return (
        torch.where(is_head, zeros, adapter_indices),
        torch.where(is_head, adapter_indices, zeros),
    )
