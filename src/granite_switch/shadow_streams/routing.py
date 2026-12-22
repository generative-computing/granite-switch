# SPDX-License-Identifier: Apache-2.0
"""Routing tables a model builds from its shadow stream entries, shared by both backends.

From ``config.shadow_streams`` (via :func:`~.spec.shadow_stream_specs`) each backend builds
routing tables at load time, or on first use in HF's device cache:

* the head shadow streams' control-token ids (to find marker positions);
* ``row_lut`` -- per shadow stream index, ``1 + head_row`` in that shadow stream's type bank, or 0
  (a LoRA shadow stream, or base); the head modules take these "row + 1" indices, with
  0 meaning "not this type's marker";
* ``outputs`` -- per shadow stream, its output mode, token ids and merge weight, as
  tables a row gathers from;
* the read groups -- per read layer, the head types that read it, and which
  shadow streams of each.

Nothing here depends on a particular head type.
"""

import torch
from torch import nn

from .outputs import output_tables
from .registry import get_head_type
from .spec import shadow_stream_specs


def head_specs(config):
    """``{type name: [ShadowStreamSpec, ...]}`` for the config's head shadow streams."""
    by_type: dict[str, list] = {}
    for s in shadow_stream_specs(config):
        if s.is_head:
            by_type.setdefault(s.type, []).append(s)
    return by_type


def build_head_modules(config, backend: str) -> dict:
    """``{type name: nn.Module}`` -- one module per head type, for ``backend``."""
    modules = {}
    for name, specs in head_specs(config).items():
        head_type = get_head_type(name)
        for s in specs:
            head_type.check(s, config)
        modules[name] = (
            head_type.vllm_module(specs, config)
            if backend == "vllm"
            else head_type.hf_module(specs, config)
        )
        if not isinstance(modules[name], nn.Module):
            raise TypeError(
                f"Head type {name!r} must build an nn.Module for {backend}."
            )
    return modules


def attach_head_modules(model: nn.Module, modules: dict[str, nn.Module]) -> None:
    """Attach heads after the model's own attributes exist; never replace one."""
    for name, module in modules.items():
        attr = module_attr(name)
        if hasattr(model, attr):
            raise ValueError(
                f"Head type {name!r} uses module_name {attr!r}, which is already "
                "a model attribute. Choose another module_name."
            )
        setattr(model, attr, module)


def module_attr(name: str) -> str:
    """The model attribute holding head type ``name``'s module.

    A type may pin its checkpoint names with ``module_name`` (the probe keeps
    ``probe_head``); others live at ``head_<name>``.
    """
    return get_head_type(name).module_name or f"head_{name}"


def head_param_prefixes(config) -> tuple[str, ...]:
    """State-dict prefixes of the config's head modules: ``model.<attr>.`` each.

    A head's weights come from its own folder, never from the base model, so the
    composer's base-weight checks skip these by prefix, whatever the type is
    called.
    """
    return tuple(f"model.{module_attr(name)}." for name in head_specs(config))


def head_control_token_ids(config) -> list[int]:
    """Control-token ids of the head shadow streams (a base-reset token is not one)."""
    offset = len(config.adapter_token_ids or []) - config.num_adapters
    return [
        config.adapter_token_ids[s.shadow_stream - 1 + offset]
        for s in shadow_stream_specs(config)
        if s.is_head
    ]


def row_lut(config, type_name: str) -> torch.Tensor:
    """``[num_adapters + 1]``: shadow stream -> 1 + head_row for ``type_name``, else 0."""
    lut = torch.zeros(config.num_adapters + 1, dtype=torch.long)
    for s in shadow_stream_specs(config):
        if s.type == type_name:
            lut[s.shadow_stream] = s.head_row + 1
    return lut


def lora_rows(config) -> list[int]:
    """The adapter shadow streams that own a LoRA row, in row order (1-based shadow streams).

    A legacy checkpoint gave every shadow stream a row in every LoRA tensor (head
    shadow streams' rows stay zero), so its rows are all shadow streams. A checkpoint with shadow stream
    entries keeps rows for adapter shadow streams only.
    """
    specs = shadow_stream_specs(config)
    if config.shadow_streams is None:
        return [s.shadow_stream for s in specs]
    return [s.shadow_stream for s in specs if not s.is_head]


def lora_row_lut(config) -> torch.Tensor:
    """``[num_adapters + 1]``: shadow stream -> 1 + its LoRA row (0 = no LoRA)."""
    lut = torch.zeros(config.num_adapters + 1, dtype=torch.long)
    for row, shadow_stream in enumerate(lora_rows(config)):
        lut[shadow_stream] = row + 1
    return lut


def updatable_lora_rows(config) -> list[int]:
    """The LoRA rows (0-based, ascending) of the adapters named in ``updatable_adapters``.

    Those adapters keep a fixed place in every fused LoRA module, so a live vLLM
    server can overwrite their weights in place (docs/IN_PLACE_ADAPTER_UPDATES.md).
    vLLM's ``--hf-overrides`` sets the field on an already-built config, so it is
    resolved and checked here, where finalize reads it, and not only at construction.
    """
    names = getattr(config, "updatable_adapters", None)
    if not names:
        return []
    if isinstance(names, str):
        raise ValueError(
            f"updatable_adapters must be a list of adapter names, got the string {names!r}."
        )
    adapter_names = list(config.adapter_names or [])
    specs = shadow_stream_specs(config)
    row_of = {s: row for row, s in enumerate(lora_rows(config))}
    rows = set()
    for name in names:
        if name not in adapter_names:
            raise ValueError(
                f"updatable_adapters names {name!r}, which is not an adapter of this "
                f"checkpoint; its adapters are {adapter_names}."
            )
        shadow_stream = adapter_names.index(name) + 1
        if specs[shadow_stream - 1].is_head or shadow_stream not in row_of:
            raise ValueError(
                f"updatable_adapters names {name!r}, a head shadow stream; only "
                "LoRA adapters have weights that can be updated in place."
            )
        row = row_of[shadow_stream]
        if not config.lora_row_ranks or config.lora_row_ranks[row] <= 0:
            raise ValueError(
                f"updatable_adapters names {name!r}, whose LoRA rank is 0; an "
                "updatable adapter needs a rank to hold its weights."
            )
        rows.add(row)
    return sorted(rows)


def head_shadow_stream_mask(config) -> torch.Tensor:
    """``[num_adapters + 1]`` bool: which shadow stream indices are head shadow streams."""
    mask = torch.zeros(config.num_adapters + 1, dtype=torch.bool)
    for s in shadow_stream_specs(config):
        if s.is_head:
            mask[s.shadow_stream] = True
    return mask


def head_outputs(config) -> dict:
    """The head shadow streams' output tables (:func:`~.outputs.output_tables`)."""
    return output_tables(shadow_stream_specs(config), config.num_adapters)


def max_head_outputs(config) -> int:
    """Width of a head score row: the widest head's output count (0 if none)."""
    return max(
        (s.num_outputs for s in shadow_stream_specs(config) if s.is_head), default=0
    )


def read_groups(config) -> dict:
    """``{read_layer: {type name: [shadow stream, ...]}}`` (``None`` = after the final norm)."""
    groups: dict = {}
    for s in shadow_stream_specs(config):
        if s.is_head:
            groups.setdefault(s.read_layer, {}).setdefault(s.type, []).append(
                s.shadow_stream
            )
    return groups


def read_shadow_streams(config, read_layer, type_name: str) -> list[int]:
    """The shadow streams of head type ``type_name`` that read ``read_layer``."""
    return read_groups(config).get(read_layer, {}).get(type_name, [])
