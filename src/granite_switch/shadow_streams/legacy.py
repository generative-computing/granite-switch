# SPDX-License-Identifier: Apache-2.0
"""Checkpoints composed before shadow stream entries: the fields that described their shadow streams.

Before ``config.shadow_streams``, the probe was the only head type, and a checkpoint
described its shadow streams with three fields:

* ``adapter_kinds``: per shadow stream, ``"lora"`` or ``"probe"``;
* ``probe_label_token_ids``: per shadow stream, a probe's label token ids (None on
  every other shadow stream);
* ``probe_read_layers``: per shadow stream, the decoder layer a probe reads (None for
  the final norm, and on every other shadow stream).

This module owns that format, so the config names no head type. For such a
checkpoint it checks the fields and rebuilds the shadow stream entries. For a checkpoint
with shadow stream entries it writes the two probe fields from the probe entries, for
tools that read them; nothing here reads them back. A new head type adds
nothing here: its shadow stream entry carries its read layer, its outputs and its
settings (docs/SHADOW_STREAM_API.md).
"""

from ..config import SWITCH_CACHE_LAYERS

#: The shadow stream kinds the legacy fields know.
LEGACY_KINDS = ("lora", "probe")
LORA, PROBE = LEGACY_KINDS


def resolve_legacy_fields(config) -> None:
    """Check, or write, the legacy probe fields of ``config``.

    Called by the config's ``__init__`` once ``adapter_kinds`` holds each
    shadow stream's type. A checkpoint that has the probe fields passes them as plain
    config keys, which the config keeps as attributes.
    """
    labels = getattr(config, "probe_label_token_ids", None)
    layers = getattr(config, "probe_read_layers", None)
    if config.shadow_streams is not None:
        # The entries are what the model reads; these copies are for tools.
        labels = [
            list((e.get("output") or {}).get("token_ids") or [])
            if e.get("type") == PROBE
            else None
            for e in config.shadow_streams
        ]
        layers = [
            e.get("read_layer") if e.get("type") == PROBE else None
            for e in config.shadow_streams
        ]
    else:
        _check_kinds(config.adapter_kinds, config.num_adapters)
        _check_labels(config.adapter_kinds, labels, config.num_adapters)
        _check_read_layers(config.adapter_kinds, layers, config)
    config.probe_label_token_ids = labels
    config.probe_read_layers = layers


def legacy_entries(config) -> list[dict]:
    """Shadow stream entries for a checkpoint composed before ``shadow_streams`` existed."""
    kinds = config.adapter_kinds
    labels = config.probe_label_token_ids or [None] * len(kinds)
    layers = config.probe_read_layers or [None] * len(kinds)
    entries = []
    for shadow_stream, kind in enumerate(kinds):
        if kind == LORA:
            entries.append({"type": LORA})
        else:
            entries.append(
                {
                    "type": kind,
                    "read_layer": layers[shadow_stream],
                    # The legacy probe bank had one row per shadow stream.
                    "head_row": shadow_stream,
                    "output": {
                        "mode": "select",
                        "token_ids": list(labels[shadow_stream]),
                    },
                }
            )
    return entries


def _check_kinds(kinds, num_adapters) -> None:
    if len(kinds) != num_adapters:
        raise ValueError(
            f"adapter_kinds length ({len(kinds)}) must equal "
            f"num_adapters ({num_adapters})."
        )
    invalid = [k for k in kinds if not isinstance(k, str) or k not in LEGACY_KINDS]
    if invalid:
        raise ValueError(
            f"adapter_kinds values must be one of {LEGACY_KINDS}; "
            f"got invalid entries {invalid}"
        )


def _check_labels(kinds, labels, num_adapters) -> None:
    if labels is None:
        if PROBE in kinds:
            raise ValueError(
                "adapter_kinds declares a probe shadow stream but "
                "probe_label_token_ids is unset. The probe exit emits its "
                "verdict as a label word, so the per-label token ids are required. "
                "Re-compose so config.json carries probe_label_token_ids."
            )
        return
    if len(labels) != num_adapters:
        raise ValueError(
            f"probe_label_token_ids length "
            f"({len(labels)}) must equal num_adapters "
            f"({num_adapters}); it is indexed by adapter_index - 1, with "
            f"None on non-probe shadow streams."
        )
    for i, (kind, ids) in enumerate(zip(kinds, labels)):
        if kind == PROBE:
            if not ids:
                raise ValueError(
                    f"probe shadow stream {i} must declare its label token ids; got {ids!r}."
                )
            if any(tid < 0 for tid in ids):
                raise ValueError(
                    f"probe_label_token_ids[{i}] must all be >= 0 "
                    f"(real token ids); got {ids}"
                )
        elif ids:
            raise ValueError(
                f"non-probe shadow stream {i} must have no label token ids; got {ids!r}."
            )


def _check_read_layers(kinds, layers, config) -> None:
    """Zero-based decoder layers (switch cache layers excluded); None = final."""
    if layers is None:
        return
    if len(layers) != config.num_adapters:
        raise ValueError(
            f"probe_read_layers length ({len(layers)}) "
            f"must equal num_adapters ({config.num_adapters})."
        )
    num_decoder_layers = config.num_hidden_layers - SWITCH_CACHE_LAYERS
    for i, (kind, layer) in enumerate(zip(kinds, layers)):
        if layer is None:
            continue
        if kind != PROBE:
            raise ValueError(
                f"non-probe shadow stream {i} must have no read layer; got {layer!r}."
            )
        # bool is an int subclass.
        if (
            not isinstance(layer, int)
            or isinstance(layer, bool)
            or not 0 <= layer < num_decoder_layers
        ):
            raise ValueError(
                f"probe_read_layers[{i}] = {layer!r} must be an int in "
                f"0..{num_decoder_layers - 1}; omit it for the final layer."
            )
