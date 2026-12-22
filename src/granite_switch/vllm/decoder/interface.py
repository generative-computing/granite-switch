# SPDX-License-Identifier: Apache-2.0
"""Decoder interfaces for the shared Granite Switch vLLM model.

Granite Switch is a *host* (base model + embedded adapters + a switch that fires
them). LoRA and Shadow-Residual (SR) are two *adaptations* hosted on it, each
exposed to the shared model through a ``DecoderInterface``. The single shared
classes ``GraniteSwitchModel`` / ``GraniteSwitchForCausalLM`` hold one of these
interface objects as ``self.decoder_interface`` and call its hooks instead of
inlining adaptation-specific logic, so the shared ``forward`` / ``__init__``
never branch on which adaptation is in use.

The split between LoRA and SR is confined to the **decoder tier**: the decoder
layer type, its kernel-metadata layout, its ctx-wire types, its weight-fuse
rules, and — for SR — the stream doubling (``[M,H] -> [2M,H]``) and terminal
per-token merge.
Everything above the decoder (vocab sizing, PP handoff, ``compute_logits``,
``sample``, the four host interfaces) is shared, adaptation-agnostic host code.

Selection is keyed on ``config.cross_stream_rank`` (``None`` for LoRA, an int for
SR); see :func:`select_decoder_interface`.

NOTE: this module must NOT use ``from __future__ import annotations`` — the
shared model file re-applies ``@support_torch_compile``, whose dynamic-dim
inference breaks on stringized annotations, and mirroring that constraint here
keeps the strategy types plain.
"""

import abc
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import is_pp_missing_parameter

from granite_switch.shadow_streams.checkpoint import HeadWeightLoader
from granite_switch.shadow_streams.routing import lora_rows, updatable_lora_rows

from ..core import (
    FusedLoRAKernelMeta,
    LoRAContext,
    SwitchedLoRALinear,
)
from ..core.lora_update import RowUpdateError
from .lora import (
    GraniteLoRAEmbeddedAttention,
    GraniteSwitchDecoderLayer,
    rms_norm_select,
)
from .shadow_residual.decoder import ShadowResidualDecoderLayer
from .shadow_residual.kernel_meta import SRFusedLoRAKernelMeta, SRLoRAContext
from .shadow_residual.wcross_shunt import WCrossShunt

logger = init_logger(__name__)


# --------------------------------------------------------------------------- #
# SR load-time skips.
#
# The composer PRE-FUSES q/k/v -> qkv_proj and gate/up -> shared_mlp.input_linear
# (docs/SR_ARCHITECTURE.md; GraniteSwitchConfig rejects unfused_qkv=True), so a
# composed SR checkpoint's parameter names now match the vLLM SR model 1:1 and
# load directly by name — no fuse-at-load shard mapping is needed anymore (the
# old _SR_BASE_STACKED / _SR_LORA_SLICED / _SR_DIRECT_RENAME tables keyed off the
# obsolete unfused q_proj/k_proj/gate_proj/down_proj names and were removed).
#
# These names are still skipped on load:
#   * .cross_stream.base_layer. — HF writes a zeros base for the cross_stream
#     SwitchedLoRALinear, but the vLLM WCrossShunt is W-less (no base_layer).
#   * control_to_substitute_lut / adapter_token_ids — regenerated from config.
# --------------------------------------------------------------------------- #
_SR_SKIP_SUBSTRINGS = (
    "adapter_token_ids",
    "control_to_substitute_lut",
    ".cross_stream.base_layer.",
)

# The K/V slices of SR's fused qkv LoRA. SR does not adapt K/V, so they carry no
# delta: the loader marks them loaded whether or not a checkpoint ships them.
_SR_KV_LORA_SLICES = (
    ".self_attn.qkv_proj.lora_A_slices.1",
    ".self_attn.qkv_proj.lora_A_slices.2",
    ".self_attn.qkv_proj.lora_B_slices.1",
    ".self_attn.qkv_proj.lora_B_slices.2",
)
# Their lora_B is what keeps the delta at zero, so an update must leave it zero.
# Their lora_A is written like any other: composed checkpoints carry non-zero K/V
# lora_A, and over a zero lora_B it changes no output.
_SR_KV_LORA_B_SLICES = tuple(s for s in _SR_KV_LORA_SLICES if ".lora_B_" in s)


# --------------------------------------------------------------------------- #
# In-place adapter updates
#
# After the first load_weights() has finalized the model, a later call updates
# adapter weights in place instead (see docs/IN_PLACE_ADAPTER_UPDATES.md). Each
# composed LoRA tensor name maps to the module that owns its rows; the module
# copies the rows of the adapters in updatable_adapters into its fused buffers'
# existing memory, and checks that every other row is zero or unchanged. The
# tensors themselves are not looked up through the module: vLLM's layerwise
# reload swaps a layer's parameters and buffers out between start and finish.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _UpdateTable:
    """What an in-place update needs, built at finalize.

    ``targets``: composed LoRA tensor name -> ``(module, "a" | "b", slice index)``.
    ``row_names``: each LoRA row's adapter name, for error messages.
    """

    targets: dict
    row_names: tuple


def _lora_row_names(config) -> tuple:
    """Each LoRA row's adapter name, in row order."""
    names = list(getattr(config, "adapter_names", None) or [])
    return tuple(
        names[s - 1] if 0 < s <= len(names) else f"LoRA row {row}"
        for row, s in enumerate(lora_rows(config))
    )


def _update_table(model, module_types, row_names) -> _UpdateTable:
    """The update table for every module of ``module_types`` in ``model``."""
    targets = {}
    for prefix, m in model.named_modules():
        if not isinstance(m, module_types):
            continue
        slices = getattr(m, "num_slices", 1)
        for kind, base in (("a", "lora_A"), ("b", "lora_B")):
            if slices == 1:
                targets[f"{prefix}.{base}"] = (m, kind, 0)
            else:
                for s in range(slices):
                    targets[f"{prefix}.{base}_slices.{s}"] = (m, kind, s)
    return _UpdateTable(targets=targets, row_names=tuple(row_names))


def _update_adapter_tensors(model, weights, *, zero_only=()) -> set:
    """Write the updatable adapters' rows of each composed LoRA tensor, in place.

    Any subset of the adapter tensors may be given. Only the rows of adapters in
    ``updatable_adapters`` are written; every other row must be zero or its current
    values (``lora_update.write_rows``). A name containing one of ``zero_only``
    must be all zero and is skipped. Raises on anything else that is not an
    adapter tensor (a base weight, a head, an unknown name). Returns the names of
    the tensors written.
    """
    table = model._adapter_update
    written: set = set()
    with torch.inference_mode():
        for name, tensor in weights:
            target = table.targets.get(name)
            if target is not None:
                if any(s in name for s in zero_only):
                    if bool(tensor.ne(0).any()):
                        raise ValueError(
                            f"{name}: Shadow Residual does not adapt K/V, so this "
                            "slice must stay zero."
                        )
                    continue
                module, kind, slice_idx = target
                try:
                    rows = module.write_lora_tensor(kind, slice_idx, tensor)
                except RowUpdateError as e:
                    adapter = (
                        table.row_names[e.row]
                        if e.row < len(table.row_names)
                        else f"LoRA row {e.row}"
                    )
                    raise ValueError(
                        f"{name}: adapter {adapter!r} {e.problem}."
                    ) from None
                except ValueError as e:
                    raise ValueError(f"{name}: {e}") from None
                if rows:
                    written.add(name)
            elif any(s in name for s in _SR_SKIP_SUBSTRINGS):
                continue  # regenerated from config, or the W-less shunt's zero base
            elif is_pp_missing_parameter(name, model):
                continue  # a layer on another pipeline stage
            else:
                raise ValueError(
                    f"{name} is not an adapter tensor of this model. After the first "
                    "load, load_weights() only updates adapter LoRA tensors "
                    "(*.lora_A, *.lora_B, *.lora_A_slices.N, *.lora_B_slices.N, "
                    "*.cross_stream.lora_A/B) in place; base weights and heads "
                    "cannot change."
                )
    if written and torch.cuda.is_available():
        # Return only once the copies have landed, whatever stream the next
        # forward runs on.
        torch.cuda.synchronize()
    return written


# --------------------------------------------------------------------------- #
# Post-load audit
#
# LoRA delta parameters are constructed ZEROED (core/lora.py, wcross_shunt.py),
# so a checkpoint that omits one is *correct*: an adapter that does not target
# that fused slice simply contributes no delta there. Those may go unloaded.
#
# Nothing else may. A base weight, a FusedMoE expert bank, a norm or a switch
# parameter that is never loaded is uninitialized memory, and serving it yields
# plausible-looking garbage rather than an error. That is not hypothetical here:
# _try_load_stacked_moe below is all that stands between a composed MoE
# checkpoint and 56 banks of uninitialized experts, and a name mismatch in it
# fails silently.
# --------------------------------------------------------------------------- #
_ZERO_INIT_PARAM_MARKERS = (".lora_A", ".lora_B")


def _audit_loaded(params_dict, loaded_params, model, *, label: str) -> None:
    """Raise if a non-zero-init parameter went unloaded; warn about the rest."""
    unloaded = [
        n
        for n in params_dict
        if n not in loaded_params and not is_pp_missing_parameter(n, model)
    ]
    if not unloaded:
        return

    uninitialized = [
        n for n in unloaded if not any(m in n for m in _ZERO_INIT_PARAM_MARKERS)
    ]
    if uninitialized:
        shown = "\n".join(f"  - {n}" for n in uninitialized[:20])
        more = (
            f"\n  ... and {len(uninitialized) - 20} more"
            if len(uninitialized) > 20
            else ""
        )
        raise ValueError(
            f"{label}: {len(uninitialized)} parameter(s) absent from the "
            f"checkpoint would be served UNINITIALIZED:\n{shown}{more}"
        )

    logger.warning(
        "%s: %d LoRA delta parameter(s) absent from the checkpoint; they stay "
        "zero (no delta), as expected when an adapter does not target that "
        "slice:\n%s",
        label,
        len(unloaded),
        "\n".join(f"  - {n}" for n in unloaded[:10]),
    )


# --------------------------------------------------------------------------- #
# HF stacked MoE -> vLLM FusedMoE
#
# HF keeps the expert bank in three stacked tensors; vLLM's FusedMoE wants
# packed per-expert shards addressed by (shard_id, expert_id):
#
#   block_sparse_moe.experts.gate_up_proj [E, 2I, H] -> experts.routed_experts.w13_weight (w1|w3)
#   block_sparse_moe.experts.down_proj    [E, H, I]  -> experts.routed_experts.w2_weight  (w2)
#   block_sparse_moe.router.weight        [E, H]     -> block_sparse_moe.gate.weight
#
# transformers 5.16 renamed the SOURCE (HF checkpoint) tensors from the older
# input_linear/output_linear/router.layer layout; the stacked shapes are
# unchanged. The TARGET (vLLM FusedMoE) params carry a ``routed_experts.``
# segment because vLLM (>=0.26) builds the bank via FusedMoEFactory
# (``experts.routed_experts.w13_weight``) — verified against both the 0.26 and
# 0.27 lines. Shared by BOTH adaptations: a composed SR checkpoint is written by
# the HF SR model, whose layer holds the same GraniteMoeHybridMoE, so the tensor
# names and stacked shapes are identical to the LoRA case.
# --------------------------------------------------------------------------- #
_MOE_INPUT_SUFFIX = ".block_sparse_moe.experts.gate_up_proj"
_MOE_OUTPUT_SUFFIX = ".block_sparse_moe.experts.down_proj"
_MOE_ROUTER_SUFFIX = ".block_sparse_moe.router.weight"


def _try_load_stacked_moe(name, loaded_weight, params_dict, loaded_params, model):
    """Remap one HF stacked-MoE tensor onto vLLM's FusedMoE.

    Returns True if ``name`` was an MoE tensor and the caller should move on;
    False if the caller should fall through to its own direct-by-name load.
    """

    def _load_expert(param_name, shard, weight_name, shard_id, expert_id):
        if is_pp_missing_parameter(param_name, model):
            return
        if param_name not in params_dict:
            return
        param = params_dict[param_name]
        param.weight_loader(
            param,
            shard,
            weight_name,
            shard_id=shard_id,
            expert_id=expert_id,
        )
        loaded_params.add(param_name)

    if name.endswith(_MOE_INPUT_SUFFIX):
        # gate|up are concatenated on dim 0 of each expert: w1 = gate, w3 = up.
        w13_param = name.replace(
            ".experts.gate_up_proj", ".experts.routed_experts.w13_weight"
        )
        for e in range(loaded_weight.size(0)):
            w1, w3 = loaded_weight[e].chunk(2, dim=0)
            for shard, shard_id in ((w1, "w1"), (w3, "w3")):
                _load_expert(
                    w13_param,
                    shard,
                    name.replace(
                        _MOE_INPUT_SUFFIX,
                        f".block_sparse_moe.experts.{e}.{shard_id}.weight",
                    ),
                    shard_id=shard_id,
                    expert_id=e,
                )
        return True

    if name.endswith(_MOE_OUTPUT_SUFFIX):
        w2_param = name.replace(
            ".experts.down_proj", ".experts.routed_experts.w2_weight"
        )
        for e in range(loaded_weight.size(0)):
            _load_expert(
                w2_param,
                loaded_weight[e],
                name.replace(
                    _MOE_OUTPUT_SUFFIX,
                    f".block_sparse_moe.experts.{e}.w2.weight",
                ),
                shard_id="w2",
                expert_id=e,
            )
        return True

    if name.endswith(_MOE_ROUTER_SUFFIX):
        gate_name = name.replace(_MOE_ROUTER_SUFFIX, ".block_sparse_moe.gate.weight")
        if not is_pp_missing_parameter(gate_name, model) and gate_name in params_dict:
            param = params_dict[gate_name]
            getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_params.add(gate_name)
        return True

    return False


# --------------------------------------------------------------------------- #
# Per-adaptation stack state carried through the decoder loop
# --------------------------------------------------------------------------- #
@dataclass
class LoRAStackState:
    """Threaded through the LoRA decoder loop: the fused/separate residual pair."""

    hidden_states: torch.Tensor
    residual: torch.Tensor | None


@dataclass
class SRStackState:
    """Threaded through the SR decoder loop: the stacked ``[2M, H]`` stream."""

    hs: torch.Tensor


# --------------------------------------------------------------------------- #
# Decoder interface
# --------------------------------------------------------------------------- #
class DecoderInterface(abc.ABC):
    """Hooks that let the shared model build + run either adaptation.

    Build-time hooks are called from ``GraniteSwitchModel.__init__`` /
    ``GraniteSwitchForCausalLM``; forward-time hooks from
    ``GraniteSwitchModel.forward``. All are pure factories or pure tensor
    transforms — none mutate the model.
    """

    # ---- build-time ----
    @abc.abstractmethod
    def make_kernel_meta(self, device) -> tuple[FusedLoRAKernelMeta, LoRAContext]:
        """Build the (kernel-meta, ctx) pair for this adaptation."""

    @abc.abstractmethod
    def make_decoder_layer(self, vllm_config: VllmConfig, prefix: str) -> nn.Module:
        """Build one decoder layer for this adaptation."""

    @abc.abstractmethod
    def ctx_wire_types(self) -> tuple[type, ...]:
        """Module types onto which the shared LoRA ctx is wired."""

    @abc.abstractmethod
    def prepare_kernel_meta(self, lora_meta, adapter_indices, lora_ctx) -> None:
        """Populate the ctx kernel metadata from per-token ``adapter_indices``."""

    @abc.abstractmethod
    def load_weights(self, model, weights: Iterable[tuple[str, torch.Tensor]]) -> set:
        """Apply checkpoint weights into ``model`` and finalize fused state.

        Owns the whole per-adaptation weight-application decision (not just a
        1->1 name rename): LoRA fans HF stacked-MoE tensors into per-expert
        FusedMoE loads; SR fans one checkpoint tensor into sharded fused loads
        and marks the intentionally-absent shared-KV LoRA slices loaded. Both
        end by calling :meth:`finalize_modules`. ``model`` is the ``*ForCausalLM``
        (so ``named_parameters`` / ``is_pp_missing_parameter`` are reachable).
        Returns the set of loaded parameter names (vLLM ignores the return).
        """

    @abc.abstractmethod
    def finalize_modules(self, model, config) -> None:
        """Post-load: finalize fused kernel state + register remap tables.

        ``model`` is the ``*ForCausalLM`` (so both ``.modules()`` and
        ``.model.lora_meta`` are reachable)."""

    def update_weights(self, model, weights: Iterable[tuple[str, torch.Tensor]]) -> set:
        """After the first load: write the updatable adapters' LoRA rows in place.

        Any subset of the LoRA tensors may be given; nothing is audited or
        re-finalized. Returns the names written.
        """
        return _update_adapter_tensors(model, weights)

    # ---- forward-time ----
    @abc.abstractmethod
    def enter_decoder_stack(self, hidden_states, residual):
        """Turn the embedded/handed-off tensors into this adaptation's state."""

    @abc.abstractmethod
    def run_layer(self, layer, positions, state):
        """Run one decoder layer, threading and returning the state."""

    @abc.abstractmethod
    def to_intermediate(self, state) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Collapse state into two token-leading tensors for the PP wire.

        Returns ``(hidden_states, residual)`` — both token-leading ``[M, H]`` (or
        ``residual=None``) so vLLM's per-token IntermediateTensors slice is safe.
        """

    @abc.abstractmethod
    def layer_output(self, state, adapter_indices) -> torch.Tensor:
        """Read this layer's per-token residual stream before the final norm."""

    @abc.abstractmethod
    def exit_decoder_stack(self, state, adapter_indices, norm, config) -> torch.Tensor:
        """Last-rank finalize: produce the final ``[M, H]`` hidden states."""


# --------------------------------------------------------------------------- #
# LoRA (the host default)
# --------------------------------------------------------------------------- #
class LoRADecoderInterface(DecoderInterface):
    """Single-stream LoRA/aLoRA. Base defaults == today's LoRA forward."""

    def make_kernel_meta(self, device):
        return FusedLoRAKernelMeta(device=device), LoRAContext()

    def make_decoder_layer(self, vllm_config, prefix):
        return GraniteSwitchDecoderLayer(vllm_config=vllm_config, prefix=prefix)

    def ctx_wire_types(self):
        return (
            SwitchedLoRALinear,
            GraniteLoRAEmbeddedAttention,
            GraniteSwitchDecoderLayer,
        )

    def prepare_kernel_meta(self, lora_meta, adapter_indices, lora_ctx) -> None:
        lora_meta.prepare_and_store(adapter_indices, lora_ctx)

    def load_weights(self, model, weights):
        """Load model weights from checkpoint.

        Handles two checkpoint formats:

        1. **Composed checkpoints** (from compose_granite_switch.py): parameter
           names match the vLLM model exactly — loaded directly.
        2. **HuggingFace checkpoints** (from save_pretrained): MoE expert weights
           use a stacked format that must be split into per-expert tensors for
           vLLM's FusedMoE layer.

           HF format → vLLM format (source names are the transformers-5.16
           layout; target params carry vLLM's FusedMoE ``routed_experts.``):
           - block_sparse_moe.experts.gate_up_proj [E, 2*I, H]
             → experts.routed_experts.w13_weight via weight_loader(shard_id="w1"/"w3", expert_id=e)
           - block_sparse_moe.experts.down_proj [E, H, I]
             → experts.routed_experts.w2_weight via weight_loader(shard_id="w2", expert_id=e)
           - block_sparse_moe.router.weight [E, H]
             → block_sparse_moe.gate.weight (direct rename)
        """
        params_dict = dict(model.named_parameters())
        loaded_params: set = set()
        heads = HeadWeightLoader(model.model)

        def _load_direct(name, loaded_weight):
            """Load a weight directly by name."""
            if name.endswith(".bias") and name not in params_dict:
                return
            if is_pp_missing_parameter(name, model):
                return
            if name in params_dict:
                param = params_dict[name]
                weight_loader = getattr(
                    param,
                    "weight_loader",
                    default_weight_loader,
                )
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        for name, loaded_weight in weights:
            if heads.load(name, loaded_weight):
                continue
            # ── HF stacked MoE → vLLM FusedMoE (shared with the SR loader) ──
            if _try_load_stacked_moe(
                name, loaded_weight, params_dict, loaded_params, model
            ):
                continue

            # ── Direct load (built checkpoints + all non-MoE weights) ──
            _load_direct(name, loaded_weight)

        loaded_params.update(heads.finish())
        _audit_loaded(params_dict, loaded_params, model, label="LoRA weight load")

        # Finalize fused LoRA weights (build w_ext from loaded lora_A + base weights)
        self.finalize_modules(model, model.config)
        return loaded_params

    def finalize_modules(self, model, config) -> None:
        # One rank per LoRA row (the LoRA tensors' first dim), not per shadow stream.
        adapter_ranks = getattr(config, "lora_row_ranks", None)
        if adapter_ranks is None:
            return
        updatable = updatable_lora_rows(config)
        for module in model.modules():
            if isinstance(module, SwitchedLoRALinear):
                module.finalize_weights(adapter_ranks, updatable_rows=updatable)
        model._adapter_update = _update_table(
            model, (SwitchedLoRALinear,), _lora_row_names(config)
        )

        # Assign sequential indices to all SwitchedLoRALinear modules and register
        # their remap tables so lora_meta can compute exact per-module bitmasks at
        # forward time.
        if model.model.lora_meta is not None:
            lora_modules = [
                m for m in model.modules() if isinstance(m, SwitchedLoRALinear)
            ]
            for idx, m in enumerate(lora_modules):
                m._module_idx = idx
            all_remap_tables = torch.stack([m.remap_table for m in lora_modules], dim=0)
            module_cfg_keys = [m._block_cfg_key for m in lora_modules]
            model.model.lora_meta.register_remap_tables(
                all_remap_tables, module_cfg_keys
            )

    def enter_decoder_stack(self, hidden_states, residual):
        return LoRAStackState(hidden_states=hidden_states, residual=residual)

    def run_layer(self, layer, positions, state):
        hidden_states, residual = layer(
            positions=positions,
            hidden_states=state.hidden_states,
            residual=state.residual,
        )
        return LoRAStackState(hidden_states=hidden_states, residual=residual)

    def to_intermediate(self, state):
        return state.hidden_states, state.residual

    def layer_output(self, state, adapter_indices):
        if state.residual is None:
            return state.hidden_states
        return state.residual + state.hidden_states

    def exit_decoder_stack(self, state, adapter_indices, norm, config):
        # Fold in the last residual via rms_norm_select so the same fused/separate
        # convention is used throughout (bit-exact with the original vLLM class).
        hidden_states, _ = rms_norm_select(
            norm,
            state.hidden_states,
            state.residual,
            config.fused_add_norm,
        )
        return hidden_states


# --------------------------------------------------------------------------- #
# Shadow-Residual
# --------------------------------------------------------------------------- #
class SRDecoderInterface(DecoderInterface):
    """Dual-stream SR: base ++ adapter stacked ``[2M, H]``, merged per token.

    The doubling is per *stream*, not per adapter: the adapter half carries each
    token's own real adapter id, and K/V always comes from the base half, so
    tokens on different adapters never reach each other through attention.

    The ``[2M, H]`` stack lives strictly intra-rank. At a PP boundary only two
    token-leading ``[M, H]`` halves cross (via :meth:`to_intermediate`); each
    rank re-stacks them at :meth:`enter_decoder_stack`. Nothing ``2M`` is ever
    sent, so vLLM's per-token IntermediateTensors slice stays correct.
    """

    def make_kernel_meta(self, device):
        return SRFusedLoRAKernelMeta(device=device), SRLoRAContext()

    def make_decoder_layer(self, vllm_config, prefix):
        return ShadowResidualDecoderLayer(vllm_config=vllm_config, prefix=prefix)

    def ctx_wire_types(self):
        # SwitchedLoRALinear projections read the 2M metadata; WCrossShunt reads
        # the M-length real-id metadata. Both index the same tables by _module_idx.
        return (SwitchedLoRALinear, WCrossShunt)

    def prepare_kernel_meta(self, lora_meta, adapter_indices, lora_ctx) -> None:
        # Prepares BOTH layouts (2M for projections, M-real for the shunt) from
        # the token-leading [M] real ids — so every PP rank reconstructs the
        # kernel metadata locally.
        lora_meta.prepare_and_store_sr(adapter_indices, lora_ctx)

    def load_weights(self, model, weights):
        """Direct-by-name load of a PRE-FUSED composed SR checkpoint.

        The composer pre-fuses q/k/v -> ``qkv_proj`` and gate/up ->
        ``shared_mlp.input_linear`` (see docs/SR_ARCHITECTURE.md; the config
        rejects ``unfused_qkv=True``), so a composed SR checkpoint's parameter
        names match the vLLM SR model 1:1. Every tensor loads directly by name
        through its own vLLM ``weight_loader`` — the fused base tensor's shape
        already matches ``*.base_layer.weight``, exactly like
        :meth:`LoRADecoderInterface.load_weights` loads a composed LoRA
        checkpoint. No fuse-at-load shard logic.

        SR-specific handling layered on the plain direct load:
          * skip ``_SR_SKIP_SUBSTRINGS`` (the WCrossShunt has no ``base_layer``;
            config-regenerated buffers);
          * mark the fused-qkv K/V LoRA slices loaded — they carry no delta
            (``lora_B`` is zero), so vLLM's strict init check must accept them
            whether or not the checkpoint ships them;
          * remap the HF stacked expert bank onto vLLM's ``FusedMoE`` via
            :func:`_try_load_stacked_moe`. The experts are frozen and never LoRA
            targets, so a composed SR checkpoint carries them in exactly the
            stacked layout the LoRA loader sees — the remap is shared, not
            duplicated.
        """
        params = dict(model.named_parameters())
        loaded: set = set()
        heads = HeadWeightLoader(model.model)

        def _load(pname: str, w) -> bool:
            if pname not in params:
                return False
            if is_pp_missing_parameter(pname, model):
                loaded.add(pname)
                return True
            param = params[pname]
            wl = getattr(param, "weight_loader", default_weight_loader)
            wl(param, w)
            loaded.add(pname)
            return True

        for name, w in weights:
            if heads.load(name, w):
                continue
            if any(s in name for s in _SR_SKIP_SUBSTRINGS):
                continue
            if name.endswith(".bias") and name not in params:
                continue
            if _try_load_stacked_moe(name, w, params, loaded, model):
                continue
            _load(name, w)

        # Shared-KV: the K/V slices of the fused qkv LoRA carry no delta
        # (lora_B is zero), so mark them loaded — vLLM's strict init check must
        # accept them whether or not a checkpoint ships them.
        for pname in params:
            if any(s in pname for s in _SR_KV_LORA_SLICES):
                loaded.add(pname)

        loaded.update(heads.finish())
        _audit_loaded(params, loaded, model, label="SR weight load")

        self.finalize_modules(model, model.config)
        return loaded

    def finalize_modules(self, model, config) -> None:
        # One rank per LoRA row (the LoRA tensors' first dim), not per shadow stream.
        adapter_ranks = getattr(config, "lora_row_ranks", None)
        if adapter_ranks is None:
            return
        cross_rank = int(getattr(config, "cross_stream_rank", 0) or 0)
        cross_ranks = [cross_rank] * config.num_lora_rows

        updatable = updatable_lora_rows(config)
        sll = [m for m in model.modules() if isinstance(m, SwitchedLoRALinear)]
        for m in sll:
            m.finalize_weights(adapter_ranks, updatable_rows=updatable)
        shunts = [m for m in model.modules() if isinstance(m, WCrossShunt)]
        for m in shunts:
            m.finalize_weights(cross_ranks, updatable_rows=updatable)
        model._adapter_update = _update_table(
            model, (SwitchedLoRALinear, WCrossShunt), _lora_row_names(config)
        )

        # Shared _module_idx across BOTH the projections and the shunts, so the SR
        # kernel meta can index them by _module_idx in both the 2M and M-real layouts.
        if model.model.lora_meta is not None:
            all_modules = sll + shunts
            for idx, m in enumerate(all_modules):
                m._module_idx = idx
            all_remap_tables = torch.stack([m.remap_table for m in all_modules], dim=0)
            module_cfg_keys = [m._block_cfg_key for m in all_modules]
            model.model.lora_meta.register_remap_tables(
                all_remap_tables, module_cfg_keys
            )

    def update_weights(self, model, weights):
        # SR's base stream is frozen and its K/V lora_B slices stay zero.
        return _update_adapter_tensors(model, weights, zero_only=_SR_KV_LORA_B_SLICES)

    def enter_decoder_stack(self, hidden_states, residual):
        # First rank: a single embedding stream -> double it (base ++ adapter,
        # equal pre-invocation). Later ranks: hidden_states=base half,
        # residual=adapter half (see to_intermediate) -> re-stack.
        if residual is None:
            hs = torch.cat([hidden_states, hidden_states], dim=0)  # [2M, H]
        else:
            # Both PP halves have M rows. Stack preserves that relation in the
            # symbolic shape (2*M), avoiding a late slice-bound dependency when
            # vLLM partitions post-attention LoRA metadata reads.
            hs = torch.stack([hidden_states, residual], dim=0).flatten(0, 1)
        return SRStackState(hs=hs)

    def run_layer(self, layer, positions, state):
        return SRStackState(hs=layer(positions, state.hs))

    def to_intermediate(self, state):
        # Split the [2M, H] stack into two token-leading [M, H] halves. The base
        # and adapter halves diverge after layer 0 (adapter accumulates deltas +
        # shunt), so BOTH must cross; residual carries the adapter half.
        m = state.hs.shape[0] // 2
        return state.hs[:m].contiguous(), state.hs[m:].contiguous()

    def layer_output(self, state, adapter_indices):
        hs = state.hs
        m = adapter_indices.shape[0]
        # Read after the layer's cross-stream shunt: adapter-active tokens use
        # the adapted stream, the rest (including head markers, whose LoRA
        # stream is zeroed) use the base stream.
        select = (adapter_indices > 0).unsqueeze(1)  # [M, 1]
        return torch.where(select, hs[m:], hs[:m])

    def exit_decoder_stack(self, state, adapter_indices, norm, config):
        # SR materializes residuals inside each layer, so use a plain norm.
        return norm(self.layer_output(state, adapter_indices))


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def is_shadow_residual(config) -> bool:
    """SR checkpoints set ``cross_stream_rank`` (an int); LoRA leaves it ``None``."""
    return getattr(config, "cross_stream_rank", None) is not None


def select_decoder_interface(config) -> DecoderInterface:
    """Pick the decoder interface for ``config``.

    Keyed on ``config.cross_stream_rank`` rather than ``config.architectures``:
    the SR interface needs the ``cross_stream_rank`` value to build ``WCrossShunt``
    anyway, so the discriminant and the data are the same field.
    """
    return (
        SRDecoderInterface() if is_shadow_residual(config) else LoRADecoderInterface()
    )


__all__ = [
    "DecoderInterface",
    "LoRADecoderInterface",
    "SRDecoderInterface",
    "is_shadow_residual",
    "select_decoder_interface",
]
