# SPDX-License-Identifier: Apache-2.0
"""Granite Switch model composer — thin orchestrator.

Delegates to :mod:`arch`, :mod:`adapter_loader`, :mod:`weight_transfer`, and
:mod:`validator` for the heavy lifting.
"""

import torch

from ..config import SWITCH_CACHE_LAYERS
from .adapter_loader import (
    _extract_modules_from_weights,
    detect_lora_config,
    detect_present_modules,
    is_shadow_residual_adapter,
    resolve_cross_stream_rank_alpha,
)
from .arch import resolve_arch
from .validator import validate_all_parameters, validate_cross_stream_population
from .weight_transfer import (
    transfer_adapter_weights,
    transfer_base_weights,
    transfer_head_weights,
)


class GraniteSwitchComposer:
    """Composer for creating Granite Switch models from base + adapters."""

    @classmethod
    def from_base_and_adapters(
        cls,
        base_model_name_or_path: str,
        adapter_paths: list[str] | None = None,
        adapter_token_ids: list[int] | None = None,
        adapter_substitute_token_ids: list[int] | None = None,
        adapter_names: list[str] | None = None,
        built_in_adapter_names: list[str] | None = None,
        built_in_lora_rank: int = 8,
        built_in_lora_alpha: float = 8.0,
        **kwargs,
    ):
        """Create a GraniteSwitch model from base model and LoRA adapters.

        This method:
        1. Auto-detects the base model architecture
        2. Detects LoRA rank/alpha from adapter configs
        3. Detects which module groups are present
        4. Builds the Switch config from architecture descriptor fields
        5. Transfers base weights (with arch-driven fusion)
        6. Transfers adapter weights (stacking)
        7. Validates all parameters

        Args:
            base_model_name_or_path: Path or HF model ID for base model.
            adapter_paths: Paths to LoRA adapter checkpoints.  ``None`` or
                empty for zero-adapter skinning (base model only).
            adapter_token_ids: Token IDs for adapter control.  Required when
                ``adapter_paths`` is non-empty.
            adapter_substitute_token_ids: Token IDs whose embeddings replace
                control-token embeddings at the switch. Required when
                ``adapter_paths`` is non-empty; one per adapter.
            adapter_names: Display names for each adapter (external + built-in).
                When ``None``, derived from the directory structure.
            built_in_adapter_names: Names for built-in (empty LoRA) adapters.
            built_in_lora_rank: LoRA rank for built-in adapters.
            built_in_lora_alpha: LoRA alpha for built-in adapters.
            **kwargs: Additional arguments passed to ``GraniteSwitchConfig``.

        Returns:
            ``GraniteSwitchForCausalLM`` with adapters loaded and switch configured.
        """
        from granite_switch.config import GraniteSwitchConfig
        from granite_switch.hf.modeling_granite_switch import GraniteSwitchForCausalLM

        from .arch import load_base_config

        if adapter_paths is None:
            adapter_paths = []
        if built_in_adapter_names is None:
            built_in_adapter_names = []

        num_external = len(adapter_paths)
        num_built_in = len(built_in_adapter_names)
        num_total = num_external + num_built_in

        # Partition external shadow streams by shadow stream type: "lora" for adapters, any
        # other (registered) type for head shadow streams. With ``shadow_streams`` given, a
        # shadow stream's kind is its shadow stream's type.
        shadow_streams = kwargs.get("shadow_streams")
        if shadow_streams is not None:
            from granite_switch.shadow_streams.spec import parse_entries

            specs = parse_entries(shadow_streams, num_total)
            if any(s.is_head for s in specs[num_external:]):
                raise ValueError(
                    "Built-in shadow streams are empty LoRA adapters, not head shadow streams."
                )
        ext_kinds = (
            [s.type for s in specs]
            if shadow_streams is not None
            else kwargs.get("adapter_kinds")
        )
        if ext_kinds is None:
            ext_kinds = ["lora"] * num_external
        else:
            ext_kinds = list(ext_kinds)[:num_external]
        lora_shadow_streams = [i for i in range(num_external) if ext_kinds[i] == "lora"]
        head_shadow_streams = [i for i in range(num_external) if ext_kinds[i] != "lora"]

        # A legacy compose (no ``shadow_streams``) gives every shadow stream a row in
        # every LoRA tensor, the row equal to its position; LoRA weights are
        # transferred in path order, so its LoRA shadow streams must lead. A compose with
        # ``shadow_streams`` numbers each bank's rows itself, so order is free.
        if (
            shadow_streams is None
            and head_shadow_streams
            and head_shadow_streams
            != list(
                range(
                    lora_shadow_streams[-1] + 1 if lora_shadow_streams else 0,
                    num_external,
                )
            )
        ):
            raise ValueError(
                "Head shadow streams must form a contiguous suffix (all LoRA shadow streams "
                f"first, then heads); got kinds {ext_kinds}. Order the "
                "adapters LoRAs-first (compose does this automatically)."
            )
        lora_adapter_paths = [adapter_paths[i] for i in lora_shadow_streams]
        head_adapter_paths = [adapter_paths[i] for i in head_shadow_streams]
        lora_adapter_names = (
            [adapter_names[i] for i in lora_shadow_streams]
            if adapter_names is not None
            else None
        )

        # --- Step 1: Resolve architecture ---
        # Pre-scan for cross_stream (SR dual-stream) to select the right arch.
        print(f"Loading config from {base_model_name_or_path}...")
        base_config = load_base_config(base_model_name_or_path)

        # Classify the adapters as single-stream (LoRA/aLoRA) or dual-stream
        # (Shadow Residual). Probe heads can read either decoder mode.
        sr_adapters = []
        non_sr_adapters = []
        for ap in lora_adapter_paths:
            if is_shadow_residual_adapter(ap):
                sr_adapters.append(ap)
            else:
                non_sr_adapters.append(ap)

        if sr_adapters and non_sr_adapters:
            raise ValueError(
                "Cannot mix Shadow Residual (dual-stream) and standard LoRA/aLoRA "
                "adapters in the same checkpoint. All adapters must be the same "
                "kind.\n"
                f"  SR adapters: {sr_adapters}\n"
                f"  Non-SR adapters: {non_sr_adapters}"
            )
        dual_stream = bool(sr_adapters)

        cross_stream_rank = None

        arch = resolve_arch(
            base_model_name_or_path, base_config=base_config, dual_stream=dual_stream
        )

        # --- Step 2–3: Detect LoRA config and present modules ---
        if dual_stream:
            # Each SR adapter may have a different cross_stream rank — the
            # stacked tensor is sized to the max and the narrower ones are padded.
            cross_stream_rank = max(
                resolve_cross_stream_rank_alpha(ap)[0] for ap in sr_adapters
            )

            # Shadow Residual always reads K/V from the base stream, so an SR
            # adapter's k_proj/v_proj LoRA could never be applied.  Reject it
            # rather than silently dropping trained weights.
            for ap in sr_adapters:
                modules = _extract_modules_from_weights(ap)
                offending = sorted({"k_proj", "v_proj"} & modules)
                if offending:
                    raise ValueError(
                        f"Shadow Residual adapter at {ap} has LoRA weights for "
                        f"{offending}, but SR takes K/V from the base stream, so "
                        f"they can never be applied. Separate-KV SR is not "
                        f"supported — retrain without k_proj/v_proj in "
                        f"target_modules."
                    )

            print(
                f"  Shadow Residual detected in all {len(sr_adapters)} adapters "
                f"(cross_stream_rank={cross_stream_rank})"
            )

        # adapter_ranks/adapter_alphas stay full external width (one entry per
        # shadow stream, heads included) so config.adapter_ranks is length
        # num_adapters. A head shadow stream itself has no LoRA weights.
        if lora_adapter_paths:
            lora_rank, _lora_alpha, lora_ranks, lora_alphas = detect_lora_config(
                lora_adapter_paths
            )
            lora_target_modules, source_analysis = detect_present_modules(
                lora_adapter_paths,
                arch,
                adapter_names=lora_adapter_names,
            )

            # Scatter the detected values back to shadow stream positions; a head shadow stream
            # gets the detected max rank as a placeholder (it has no LoRA row in
            # a compose with shadow stream entries), keeping max(adapter_ranks) == max_lora_rank.
            adapter_ranks = [lora_rank] * num_external
            for shadow_stream, rank in zip(lora_shadow_streams, lora_ranks):
                adapter_ranks[shadow_stream] = rank
            adapter_alphas = list(lora_alphas)

            # Extend adapter_ranks with built-in entries
            if num_built_in > 0:
                if built_in_lora_rank != lora_rank:
                    raise ValueError(
                        f"Built-in LoRA rank ({built_in_lora_rank}) must match "
                        f"external adapter rank ({lora_rank}). "
                        f"All adapters must have the same rank."
                    )
                adapter_ranks = (
                    list(adapter_ranks) + [built_in_lora_rank] * num_built_in
                )
                lora_rank = max(lora_rank, built_in_lora_rank)
        elif head_adapter_paths or num_built_in > 0:
            # No LoRA shadow streams but the model still has shadow streams (heads and/or
            # built-in). Give every shadow stream a placeholder LoRA rank so the
            # (unused) LoRA bank is well-formed and config validation passes.
            lora_rank = built_in_lora_rank
            adapter_ranks = [built_in_lora_rank] * num_total
            adapter_alphas = {}
            lora_target_modules = None
            source_analysis = {}
        else:
            # Zero-adapter skinning (base model only).
            lora_rank = 0
            adapter_ranks = None
            adapter_alphas = {}
            lora_target_modules = []
            source_analysis = {}

        # --- Step 4: Build switch config from arch descriptor ---
        # Copy config fields driven by architecture descriptor
        config_kwargs: dict = {}

        for field_name in arch.required_config_fields:
            config_kwargs[field_name] = getattr(base_config, field_name)

        for field_name, default in arch.optional_config_fields.items():
            config_kwargs[field_name] = getattr(base_config, field_name, default)

        # For a dense Granite base whose arch descriptor doesn't include
        # shared_intermediate_size, supply it explicitly from intermediate_size:
        # a dense Granite layer always has a shared MLP of that width. This makes
        # the composer the source of truth and does not rely on any parent-class
        # default (GraniteMoeHybrid defaults it to a fixed 1024, the wrong width
        # for dense bases — GraniteSwitchConfig resolves it from intermediate_size
        # instead when left unset).
        if "shared_intermediate_size" not in config_kwargs:
            config_kwargs["shared_intermediate_size"] = config_kwargs[
                "intermediate_size"
            ]

        # When adapters are present, reserve the switch's cache slots at the
        # front: MultiSwitch (coded) owns SWITCH_CACHE_LAYERS == 2 (counting +
        # memory heads). The model subtracts the same count in
        # modeling_granite_switch.py to recover the physical decoder layers.
        # No base ``layer_types`` is carried into config_kwargs (the arch
        # descriptors do not propagate it); GraniteSwitchConfig synthesizes an
        # all-``full_attention`` layout sized to this inflated ``num_hidden_layers``.
        if num_total > 0:
            config_kwargs["num_hidden_layers"] = (
                config_kwargs["num_hidden_layers"] + SWITCH_CACHE_LAYERS
            )

        # Switch-specific parameters
        config_kwargs.update(
            {
                "num_adapters": num_total,
                "adapter_token_ids": adapter_token_ids,
                "adapter_substitute_token_ids": adapter_substitute_token_ids,
                "adapter_names": adapter_names,
                "max_lora_rank": lora_rank,
                "adapter_ranks": adapter_ranks,
                "lora_target_modules": lora_target_modules,
            }
        )

        # Shadow Residual parameters.  Left unset when no SR adapter is present,
        # so no cross_stream site is allocated and the parameter count is
        # identical to a pre-SR build.
        if dual_stream:
            config_kwargs["dual_stream"] = True
            config_kwargs["cross_stream_rank"] = cross_stream_rank

        # Merge caller-provided overrides (switch_head_dim, etc.)
        config_kwargs.update(kwargs)

        switch_config = GraniteSwitchConfig(**config_kwargs)

        # --- Step 5: Create model ---
        print(
            f"Creating GraniteSwitch model with {num_total} adapters "
            f"({num_external} external, {num_built_in} built-in)..."
        )
        model = GraniteSwitchForCausalLM(switch_config)

        if switch_config.torch_dtype is not None:
            print(f"Converting model to {switch_config.torch_dtype}...")
            model = model.to(dtype=switch_config.torch_dtype)

        # Set adapter_token_ids Parameter
        if num_total > 0:
            print(f"Setting adapter_token_ids Parameter: {adapter_token_ids}")
            with torch.no_grad():
                model.model.adapter_token_ids.copy_(
                    torch.tensor(adapter_token_ids, dtype=torch.long)
                )

        # --- Step 6: Transfer base weights ---
        base_mapping = transfer_base_weights(
            base_model_name_or_path, model, switch_config, arch
        )

        if lora_adapter_paths:
            # --- Step 7: Transfer LoRA adapter weights ---
            # LoRA path i fills LoRA row i: the rows follow the adapter shadow streams'
            # order (a legacy compose's LoRA shadow streams lead, checked above),
            # and adapter_alphas holds one alpha per LoRA path, in path order.
            adapter_mapping = transfer_adapter_weights(
                lora_adapter_paths,
                model,
                list(adapter_alphas),
                arch,
            )

            # --- Step 8: Validate ---
            # Reuse target_module_sets from source_analysis to avoid re-reading configs
            target_module_sets = source_analysis.get("adapter_targets")
            validate_all_parameters(
                model,
                arch,
                adapter_paths=lora_adapter_paths,
                adapter_names=lora_adapter_names,
                target_module_sets=target_module_sets,
            )
            if dual_stream:
                validate_cross_stream_population(model)
        else:
            adapter_mapping = {}

        if head_adapter_paths:
            # --- Step 7b: Transfer trained head weights ---
            # Each shadow stream's type reads its own weights file and copies it into
            # the shadow stream's row of that type's bank (granite_switch.shadow_streams).
            transfer_head_weights(
                head_adapter_paths, [i + 1 for i in head_shadow_streams], model
            )

        print("\nModel created successfully!")
        print(f"  Base model: {base_model_name_or_path}")
        print(
            f"  Total adapters: {num_total} ({num_external} external, {num_built_in} built-in)"
        )
        print(f"  Adapter token IDs: {adapter_token_ids}")
        print("\nMultiSwitch uses coded memory for adapter selection.")
        print("All parameters are frozen. Use the special tokens to trigger adapters.")

        # Store mappings for report generation
        model._build_mappings = {
            "base": base_mapping,
            "adapter": adapter_mapping,
            "source_analysis": source_analysis,
            # Per-external-adapter alpha, parallel to adapter_paths. When no
            # external adapters are provided, detect_lora_config isn't called
            # and adapter_alphas is a {} dict — surface an empty list in that
            # case so consumers don't need to special-case the shape.
            "adapter_alphas": list(adapter_alphas)
            if isinstance(adapter_alphas, (list, tuple))
            else [],
        }

        return model
