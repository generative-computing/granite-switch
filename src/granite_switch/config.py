# SPDX-License-Identifier: Apache-2.0
"""Configuration for Granite model with adapter switching."""

from transformers import GraniteMoeHybridConfig

# Accepted asr_dtype values. Keep in sync with vllm.audio.asr._ASR_DTYPE_NAMES.
ASR_DTYPES = ("auto", "float16", "bfloat16", "float32")

# Speech-to-text model the composer writes into an audio checkpoint when
# --asr-model is not given: Granite Speech 5.0 TurboCTC, a 470M English conformer
# CTC encoder. Serving has no fallback of its own; the config always names the
# model, so a checkpoint on the Hub shows which ASR it runs.
DEFAULT_ASR_MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"

# Hub commit DEFAULT_ASR_MODEL_ID is pinned to: its English-only release
# (lowercase, unpunctuated). The repo's main branch moved to a multilingual
# release on 2026-10-21 that capitalizes and punctuates, which silently changed
# every transcript of an unpinned checkpoint.
DEFAULT_ASR_MODEL_REVISION = "947f59af40db9791170a0628cf0f3f4812d720f1"

# What the ASR outputs for silence or non-speech, removed from transcripts
# unless a checkpoint sets asr_no_speech_markers. The default model's
# multilingual release outputs "<|nospeech|>" (#165); a marker a model never
# outputs removes nothing, so the default is safe for other models too.
DEFAULT_ASR_NO_SPEECH_MARKERS = ("<|nospeech|>",)


def normalize_asr_no_speech_markers(markers: object) -> tuple[str, ...]:
    """The one rule for no-speech markers, shared by the config and the ASR layer.

    ``None`` means :data:`DEFAULT_ASR_NO_SPEECH_MARKERS`; ``[]`` removes nothing.
    Anything else must be a list or tuple of non-empty strings: a bare string
    would be split into characters, a dict would keep only its keys, and an
    empty marker matches between every two characters.
    """
    if markers is None:
        return DEFAULT_ASR_NO_SPEECH_MARKERS
    if not isinstance(markers, (list, tuple)) or not all(
        isinstance(m, str) and m for m in markers
    ):
        raise ValueError(
            "asr_no_speech_markers must be a list of non-empty strings, "
            f"got {markers!r}"
        )
    return tuple(markers)


# Subdirectory of the checkpoint that holds bundled ASR weights (compose
# --bundle-asr), for airgapped serving with no Hub access.
ASR_BUNDLE_DIR = "asr"

# Decoder-layer cache slots the switch reserves at the front of the model when
# adapters are present. MultiSwitch (the only engine) owns two: a counting slot
# and a memory slot. Single source of truth, mirrored by
# ``MultiSwitch.num_cache_layers`` in both backends; the composer inflates
# ``num_hidden_layers`` by this count and the models subtract it to recover the
# physical decoder-layer count.
SWITCH_CACHE_LAYERS = 2

# The architecture strings vLLM resolves to the one GraniteSwitchForCausalLM class
# (LoRA/aLoRA, the SR name the composer writes, and an explicit SR alias).
VLLM_ARCHITECTURES = (
    "GraniteSwitchForCausalLM",
    "SRSwitchForCausalLM",
    "ShadowResidualForCausalLM",
)


class GraniteSwitchConfig(GraniteMoeHybridConfig):
    """Configuration class for GraniteSwitch model.

    Extends the Granite base config with parameters for adapter switching.
    The switch engine is the Kerdock/DG coded-memory MultiSwitch (the only
    engine). Control tokens are handled exclusively via token exchange: the
    switch reads ``input_ids``, decides the active adapter, and rewrites each
    control token to its substitute id (from ``adapter_substitute_token_ids``)
    before the decoder embeds the sequence. The decoder is unaware of the
    substitution.

    Args:
        num_adapters (int): Number of shadow streams: adapters and head shadow streams.
            Default: 0. Index 0 always means "base / no adapter".
        adapter_token_ids (List[int]): Token IDs for adapter control.
            Length: num_adapters (or num_adapters + 1 with a leading base-reset
            token). Must be unique. adapter_token_ids[i] activates shadow stream i+1
            (1-indexed output), an adapter or a head.
            Output 0 = base.
        adapter_substitute_token_ids (List[int]): Token IDs whose embeddings
            replace the control-token embeddings before the decoder runs.
            Length: num_adapters (or num_adapters + 1 with a leading base-reset
            token). Required when num_adapters > 0.
        shadow_streams (List[dict]): One entry per shadow stream, saying what it runs:
            ``{"type": "lora"}`` for an adapter, or a head type's entry (read
            layer, bank row, output, settings). See
            ``granite_switch.shadow_streams`` and docs/SHADOW_STREAM_API.md. A head type has no
            config field of its own: its entry carries everything. None for a
            checkpoint composed before shadow stream entries: its entries are rebuilt
            from ``adapter_kinds`` and its legacy probe fields
            (``granite_switch.shadow_streams.legacy``), which a checkpoint with shadow stream
            entries also keeps, derived from its entries, for metadata
            consumers. This does not make compact banks or custom head types
            readable by older runtimes.
        adapter_kinds (List[str]): Each shadow stream's type, ``"lora"`` or a head
            type's name. Derived from ``shadow_streams`` when they are given.

        Switch attention parameters:
            control_token_gain (float): Attention gain for control/non-control separation. Default: 15.0.
            switch_head_dim (int): Dimension of Q/K/V vectors in switch attention. Default: 32.

        adapter_names (List[str]): Ordered adapter names for name-to-index mapping.
        decision_adapter (str): Default adapter vLLM's /v1/systemone reads. Default: None.
        decision_specs (Dict[str, dict]): Per decision adapter, the prompt layout
            resolved from its io.yaml ``decision:`` block (``granite_switch.decision_spec``).
        max_lora_rank (int): Maximum rank across all LoRA adapters (for allocation). Default: 8.
        adapter_ranks (List[int]): Per-adapter ranks. Must have length equal to num_adapters.
        lora_target_modules (List[str]): List of module GROUP names to apply LoRA to.
            Module groups: "qkv_proj", "o_proj", "shared_input_linear", "shared_output_linear".
            Default: all four groups

        Audio (ASR) preprocessing parameters (see docs/AUDIO.md):
            asr_enabled (bool): Register the audio preprocessor that transcribes
                audio and splices the transcript into the prompt. Default: False.
            asr_model_id (Optional[str]): HF id of the speech-to-text model. The
                composer always sets it (DEFAULT_ASR_MODEL_ID unless --asr-model
                is given); serving refuses an audio checkpoint without it. With
                asr_bundled_path set it records where the bundled copy came from
                (a local source by its directory name only).
            asr_model_revision (Optional[str]): Hub revision (commit, tag or
                branch) asr_model_id loads at. The composer pins the default model
                to DEFAULT_ASR_MODEL_REVISION. None loads the repo's current main.
                A "revision" in asr_pipeline_kwargs overrides it. Default: None.
            asr_bundled_path (Optional[str]): Path of bundled ASR weights,
                relative to the checkpoint directory (ASR_BUNDLE_DIR when composed
                with --bundle-asr). When set, the ASR loads from there with no
                network access and asr_model_id/asr_model_revision are not used
                for loading. Default: None.
            asr_device (str): Device the ASR model runs on. Default "cuda" — the
                default encoder is small and GPU-bound work is what makes it fast.
                Set "cpu" to keep vLLM's GPU memory budget entirely for KV cache.
            asr_dtype (Optional[str]): Precision the ASR weights load in, one of
                ASR_DTYPES. None/"auto" derives it from asr_device (bfloat16 on
                CUDA, float32 otherwise). bfloat16 because it is the default
                checkpoint's own dtype and keeps float32's exponent range, which
                suits an encoder with BatchNorm layers; float16 still works on the
                default model and can be set explicitly. Default: None.
            asr_pipeline_kwargs (Optional[dict]): Extra kwargs merged into the
                ``transformers.pipeline(...)`` construction, e.g.
                ``{"chunk_length_s": 15}``. Baked into the transcriber cache key.
                Default: None.
            asr_generate_kwargs (Optional[dict]): Default decode-time kwargs, e.g.
                ``{"language": "de"}``. Applied per call, so one pipeline is
                reused; per-request ``mm_processor_kwargs`` override them. Ignored
                by non-generative backends. Default: None.
            asr_max_audio_clips (int): Max audio clips per request. Bounds the
                synchronous transcriptions one request can trigger and the startup
                profiling pass; ``--limit-mm-per-prompt`` may lower it, not raise
                it. Default: 32.
            asr_chunk_length_s (float): Chunker window length in seconds, and so
                also the longest clip that reaches the backend in one piece (a
                shorter clip is a single segment). Only used when asr_self_chunks
                is False. Default: 120.0 — what the default CTC encoder handles in
                one pass before activation memory dominates.
            asr_chunk_overlap_s (float): Overlap in seconds between chunker
                windows, de-duplicated by the transcript merge. Only used when
                asr_self_chunks is False. Default: 5.0.
            asr_self_chunks (bool): True when the backend chunks long audio
                itself (Whisper's timestamp stitching beats our text-level merge),
                bypassing our chunker. False routes audio through the
                split/transcribe/merge chunker instead. Default: False — the
                default CTC backend does not self-chunk, and the HF pipeline's own
                CTC chunking mis-trims seams for it (it needs the model to publish
                inputs_to_logits_ratio, which this checkpoint does not).
            asr_no_speech_markers (Optional[list[str]]): Exact strings the ASR
                model emits for silence or non-speech (e.g. ``"<|nospeech|>"``).
                Every occurrence is removed from each transcribed window before
                it reaches the prompt; any other tag is kept. ``[]`` removes
                nothing. Default: None, which means
                ``DEFAULT_ASR_NO_SPEECH_MARKERS`` (``["<|nospeech|>"]``).

        Shadow Residual (SR) parameters:
            dual_stream (bool): Whole-checkpoint decoder mode. ``False`` (default) =
                ordinary LoRA/aLoRA, one stream. ``True`` = Shadow Residual, every
                adapter runs a base stream plus an adapter stream and takes K/V from
                the base stream. A checkpoint holds either SR adapters or
                LoRA/aLoRA adapters, never both, so this is a single flag rather
                than a per-adapter list.
            cross_stream_rank (int): LoRA rank of the layer-level ``cross_stream``
                injection site. Required when ``dual_stream`` is True; must be
                ``None`` otherwise, since the site is not allocated at all.

        In-place adapter updates (vLLM backend only):
            updatable_adapters (List[str]): Names of LoRA adapters whose weights a
                running vLLM server may overwrite in place, e.g. every step of RL
                training; no other adapter's weights can change. Each one keeps its
                full rank in every fused LoRA module, even where its weights start
                at zero, so an update never changes the layout. Usually set at
                serve time with ``--hf-overrides '{"updatable_adapters": ["name"]}'``.
                Default ``None``: no adapter is updatable and the layout is as
                before. See docs/IN_PLACE_ADAPTER_UPDATES.md.

        **kwargs: Additional arguments passed to GraniteConfig.
    """

    model_type = "granite_switch"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        """Reject SingleSwitch checkpoints; MultiSwitch is the only engine.

        SingleSwitch has been removed. A checkpoint built for it cannot run as
        MultiSwitch: MultiSwitch owns ``num_cache_layers == 2`` where SingleSwitch
        owned 1, so a single-sized checkpoint has one decoder layer too few and its
        weights cannot map. There is no auto-migration -- it must be re-composed.

        This is the one seam that still sees the raw on-disk config, so the reject
        lives here. Two shapes identify a SingleSwitch checkpoint (adapters > 0):

        * an explicit ``switch_type`` that is not ``"multi"`` -- a single checkpoint
          composed while the field still existed; or
        * no ``switch_type`` key AND no ``ms_code_m`` key -- a legacy preview
          (ibm-granite/granite-switch-4.1-3b-preview, barha/granite-switch-4.0-350m-demo)
          composed before the coded engine existed. ``ms_code_m`` is serialized by
          every MultiSwitch checkpoint (it is always set as an instance attribute),
          so its absence is the reliable marker that this predates MultiSwitch.

        A stale ``switch_type`` key on a real MultiSwitch checkpoint is stripped
        before ``super().from_dict`` so the removed ``__init__`` parameter never
        sees it. Pinned by ``tests/unit/test_single_switch_rejected.py``.
        """
        if config_dict.get("num_adapters", 0) > 0:
            st = config_dict.get("switch_type")
            legacy_single = st is None and "ms_code_m" not in config_dict
            if (st is not None and st != "multi") or legacy_single:
                raise ValueError(
                    "This checkpoint was built for SingleSwitch, which has been "
                    "removed. MultiSwitch is now the only engine and a SingleSwitch "
                    "checkpoint cannot be loaded as MultiSwitch (it was sized for a "
                    "different decoder-layer count). Re-compose it from its PEFT "
                    "adapters with the current composer:\n"
                    "  python -m granite_switch.composer.compose_granite_switch "
                    "--adapters <adapter> [<adapter> ...]"
                )
        if "switch_type" in config_dict:
            config_dict = {k: v for k, v in config_dict.items() if k != "switch_type"}
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        num_adapters: int = 0,
        adapter_token_ids: list[int] | None = None,
        adapter_substitute_token_ids: list[int] | None = None,
        # Switch attention parameters
        control_token_gain: float = 15.0,
        switch_head_dim: int = 32,
        # MultiSwitch (coded engine) parameters
        ms_code_m: int = 6,
        ms_code_type: str = "kerdock",
        ms_memory_gain: float = 28.0,
        ms_counting_head_dim: int = 32,
        # Adapter parameters
        adapter_names: list[str] | None = None,
        max_lora_rank: int = 8,
        adapter_ranks: list[int] | None = None,
        lora_target_modules: list[str] | None = None,
        # Audio (ASR) preprocessing parameters
        asr_enabled: bool = False,
        asr_model_id: str | None = None,
        asr_model_revision: str | None = None,
        asr_bundled_path: str | None = None,
        asr_device: str = "cuda",
        asr_dtype: str | None = None,
        asr_pipeline_kwargs: dict | None = None,
        asr_generate_kwargs: dict | None = None,
        asr_max_audio_clips: int = 32,
        asr_chunk_length_s: float = 120.0,
        asr_chunk_overlap_s: float = 5.0,
        asr_self_chunks: bool = False,
        asr_no_speech_markers: list[str] | None = None,
        # Shadow Residual (SR) parameters
        cross_stream_rank: int | None = None,
        dual_stream: bool = False,
        # In-place adapter updates (vLLM): adapters whose weights a live server may replace
        updatable_adapters: list[str] | None = None,
        # Shadow streams: what each shadow stream runs (see granite_switch.shadow_streams), and each
        # shadow stream's type
        shadow_streams: list[dict] | None = None,
        adapter_kinds: list[str] | None = None,
        # Decision adapters (resolved from io.yaml by the composer)
        decision_adapter: str | None = None,
        decision_specs: dict[str, dict] | None = None,
        # vLLM residual-norm convention (for bit-exact skinning equivalence)
        fused_add_norm: bool = False,
        # Parent class defaults (Granite 4 dense configuration)
        num_local_experts: int = 0,
        position_embedding_type: str = "rope",
        layer_types: list[str] | None = None,
        **kwargs,
    ):
        # The switch model is attention-only with RoPE, but its parent
        # ``GraniteMoeHybridConfig`` is a mamba/attention hybrid whose
        # ``__post_init__`` fills an *unset* ``layer_types`` with
        # ``["linear_attention"] * num_hidden_layers`` — i.e. all mamba, which
        # would make ``DynamicCache`` allocate the wrong per-layer cache. So the
        # switch config must pin ``layer_types`` to all-attention itself. The
        # length must equal ``num_hidden_layers`` (already inflated by the
        # composer's cache slots, which are attention too) or the parent's
        # ``validate_layer_type`` length check rejects the config. ``"attention"``
        # is remapped to the canonical ``"full_attention"`` by transformers 5.16.
        if layer_types is None:
            num_hidden_layers = kwargs.get("num_hidden_layers", 32)
            layer_types = ["full_attention"] * num_hidden_layers

        super().__init__(
            num_local_experts=num_local_experts,
            position_embedding_type=position_embedding_type,
            layer_types=layer_types,
            **kwargs,
        )

        # Resolve shared_intermediate_size independently of the parent default.
        # The GraniteMoeHybrid parent defaults it to a fixed 1024, which is the
        # wrong width for dense bases and does not encode the "no shared MLP"
        # sentinel (0) that pure sparse-MoE bases (granitemoe) rely on.  So the
        # switch config must decide it itself rather than inherit a magic default:
        # an explicitly-supplied value (including 0) is honored verbatim; only when
        # it is left unset do we resolve it — dense (no experts) gets a shared MLP
        # sized to intermediate_size, pure MoE keeps the 0 sentinel.  This is a
        # compose-time decision that is then frozen into config.json.
        if kwargs.get("shared_intermediate_size") is None:
            self.shared_intermediate_size = (
                0 if num_local_experts > 0 else self.intermediate_size
            )

        # Validate num_adapters
        if num_adapters < 0:
            raise ValueError(f"num_adapters must be >= 0, got {num_adapters}")
        self.num_adapters = num_adapters

        # MultiSwitch (Kerdock/DG coded-memory) params.
        self.ms_code_m = ms_code_m
        self.ms_code_type = ms_code_type
        self.ms_memory_gain = ms_memory_gain
        self.ms_counting_head_dim = ms_counting_head_dim

        # Allowed control-token-list lengths. MultiSwitch accepts num_adapters
        # (no base slot) OR num_adapters+1 (leading base-reset token that writes
        # expert_id 0, enabling return-to-base mid-request).
        _allowed_lens = (num_adapters, num_adapters + 1)

        # Validate adapter_token_ids if provided
        if num_adapters > 0 and adapter_token_ids is not None:
            if len(adapter_token_ids) not in _allowed_lens:
                raise ValueError(
                    f"adapter_token_ids length ({len(adapter_token_ids)}) must be "
                    f"one of {_allowed_lens} (num_adapters={num_adapters})."
                )
            # Token-exchange builds the control→substitute LUT keyed by adapter token id;
            # duplicates would silently collapse to a single shadow stream.
            if len(set(adapter_token_ids)) != len(adapter_token_ids):
                raise ValueError(
                    f"adapter_token_ids must be unique; got {adapter_token_ids}"
                )
        self.adapter_token_ids = adapter_token_ids

        # Validate adapter_substitute_token_ids — required when num_adapters > 0.
        if num_adapters > 0:
            if adapter_substitute_token_ids is None:
                raise ValueError(
                    "adapter_substitute_token_ids is required when num_adapters > 0. "
                    "Every adapter needs a substitute token id whose embedding replaces "
                    "the control-token embedding before the decoder runs."
                )
            if len(adapter_substitute_token_ids) not in _allowed_lens:
                raise ValueError(
                    f"adapter_substitute_token_ids length "
                    f"({len(adapter_substitute_token_ids)}) must be one of "
                    f"{_allowed_lens} (num_adapters={num_adapters})."
                )
            if adapter_token_ids is not None and len(
                adapter_substitute_token_ids
            ) != len(adapter_token_ids):
                raise ValueError(
                    "adapter_token_ids and adapter_substitute_token_ids must have "
                    f"the same length; got {len(adapter_token_ids)} and "
                    f"{len(adapter_substitute_token_ids)}."
                )
            if any(sid < 0 for sid in adapter_substitute_token_ids):
                raise ValueError(
                    f"adapter_substitute_token_ids must all be >= 0 (real token ids); "
                    f"got {adapter_substitute_token_ids}"
                )
            if adapter_token_ids is None:
                raise ValueError(
                    "adapter_token_ids is required when adapter_substitute_token_ids "
                    "is provided (token-exchange maps control ids to substitute ids)."
                )
        self.adapter_substitute_token_ids = adapter_substitute_token_ids

        # Switch attention parameters
        self.control_token_gain = control_token_gain
        self.switch_head_dim = switch_head_dim
        self.fused_add_norm = fused_add_norm

        # Audio (ASR) preprocessing. The decoder is oblivious to audio; these
        # fields make the checkpoint self-describing about its ASR front-end.
        self.asr_enabled = asr_enabled
        self.asr_model_id = asr_model_id
        self.asr_model_revision = asr_model_revision
        self.asr_bundled_path = asr_bundled_path
        self.asr_device = asr_device
        # Validated here so a typo fails at compose time, not in a vLLM worker.
        if asr_dtype is not None and asr_dtype not in ASR_DTYPES:
            raise ValueError(
                f"asr_dtype must be one of {ASR_DTYPES} or None, got {asr_dtype!r}"
            )
        self.asr_dtype = asr_dtype
        self.asr_pipeline_kwargs = asr_pipeline_kwargs
        self.asr_generate_kwargs = asr_generate_kwargs
        if asr_max_audio_clips < 1:
            raise ValueError(
                f"asr_max_audio_clips must be >= 1, got {asr_max_audio_clips}"
            )
        if asr_chunk_overlap_s >= asr_chunk_length_s:
            raise ValueError(
                f"asr_chunk_overlap_s ({asr_chunk_overlap_s}) must be < "
                f"asr_chunk_length_s ({asr_chunk_length_s})"
            )
        self.asr_max_audio_clips = asr_max_audio_clips
        self.asr_chunk_length_s = asr_chunk_length_s
        self.asr_chunk_overlap_s = asr_chunk_overlap_s
        self.asr_self_chunks = asr_self_chunks
        self.asr_no_speech_markers = list(
            normalize_asr_no_speech_markers(asr_no_speech_markers)
        )

        # Shadow Residual (SR).
        # Pre-fusion SR checkpoints carried unfused_qkv; their weight layout is
        # incompatible with the fused one. transformers silently keeps unknown
        # config keys, so without this an old checkpoint would load into a fused
        # model and quietly mismatch keys.
        if kwargs.get("unfused_qkv"):
            raise ValueError(
                "This checkpoint sets unfused_qkv=True, so it was composed with the "
                "old unfused Shadow Residual layout. Re-compose it from its PEFT "
                "adapters with the current composer."
            )
        self.dual_stream = bool(dual_stream)
        self.cross_stream_rank = cross_stream_rank
        if self.dual_stream and cross_stream_rank is None:
            raise ValueError(
                "cross_stream_rank is required when dual_stream is True "
                "(the cross_stream site must be allocated)."
            )
        if not self.dual_stream and cross_stream_rank is not None:
            raise ValueError(
                f"cross_stream_rank must be None when dual_stream is False; got "
                f"{cross_stream_rank}. The cross_stream site only exists in a "
                "Shadow Residual checkpoint."
            )

        # Adapter names
        self.adapter_names = adapter_names

        # Projection head dimension.
        # The QKV projection outputs vectors of size projection_head_dim
        # (= hidden_size / num_attention_heads). The KV cache stores native-
        # head_dim tensors — no expansion under token exchange.
        # We do NOT set head_dim here because HF's RoPE also reads it.
        # Use explicit head_dim from kwargs when available (some models have
        # head_dim != hidden_size // num_attention_heads).
        explicit_head_dim = kwargs.get("head_dim")
        self.projection_head_dim = (
            explicit_head_dim
            if explicit_head_dim is not None
            else self.hidden_size // self.num_attention_heads
        )

        # Validate and store adapter configuration
        if num_adapters > 0:
            if adapter_ranks is None:
                raise ValueError("adapter_ranks must be provided when num_adapters > 0")

            if len(adapter_ranks) != num_adapters:
                raise ValueError(
                    f"adapter_ranks length ({len(adapter_ranks)}) must equal num_adapters ({num_adapters})"
                )

            if max(adapter_ranks) != max_lora_rank:
                raise ValueError(
                    f"max(adapter_ranks)={max(adapter_ranks)} must equal max_lora_rank={max_lora_rank}"
                )

        self.max_lora_rank = max_lora_rank
        self.adapter_ranks = adapter_ranks

        # Each shadow stream's type: "lora" for a LoRA / aLoRA / Shadow Residual
        # adapter, or a registered head type such as "probe". With ``shadow_streams``
        # given, it is the shadow stream entry's type. A checkpoint composed before shadow stream
        # entries carries adapter_kinds and legacy probe fields instead;
        # granite_switch.shadow_streams.legacy checks those (and writes them for a
        # checkpoint with shadow stream entries), so no head type is named here.
        self.shadow_streams = shadow_streams
        if shadow_streams is not None:
            from .shadow_streams.spec import parse_entries

            kinds_from_shadow_streams = [
                s.type for s in parse_entries(shadow_streams, num_adapters)
            ]
            if (
                adapter_kinds is not None
                and list(adapter_kinds) != kinds_from_shadow_streams
            ):
                raise ValueError(
                    f"adapter_kinds {adapter_kinds} disagree with the shadow stream entries' "
                    f"types {kinds_from_shadow_streams}."
                )
            adapter_kinds = kinds_from_shadow_streams
        elif adapter_kinds is None:
            adapter_kinds = ["lora"] * num_adapters
        self.adapter_kinds = adapter_kinds

        from .shadow_streams.legacy import resolve_legacy_fields

        resolve_legacy_fields(self)

        # Derived: LoRA rows. A checkpoint with shadow stream entries keeps one row per adapter
        # shadow stream (heads take none); every older one has a row per shadow stream, and the
        # rank of a head shadow stream's row is the placeholder compose wrote for it.
        if shadow_streams is not None:
            lora_shadow_streams = [
                i for i, k in enumerate(adapter_kinds) if k == "lora"
            ]
        else:
            lora_shadow_streams = list(range(num_adapters))
        self.num_lora_rows = len(lora_shadow_streams)
        self.lora_row_ranks = (
            [adapter_ranks[i] for i in lora_shadow_streams]
            if adapter_ranks is not None
            else None
        )

        # Adapters a live vLLM server may update in place. Checked here and again
        # where finalize resolves them, since --hf-overrides sets the field later.
        self.updatable_adapters = updatable_adapters or None
        if self.updatable_adapters:
            from .shadow_streams.routing import updatable_lora_rows

            updatable_lora_rows(self)

        # Decision adapters: the adapters /v1/systemone may read, each with the
        # prompt layout its io.yaml declares; decision_adapter is the default.
        from granite_switch.decision_spec import validate_decision_fields

        decision_adapter, decision_specs = validate_decision_fields(
            adapter_names, decision_adapter, decision_specs, adapter_kinds
        )
        self.decision_adapter = decision_adapter
        self.decision_specs = decision_specs or None

        # Default LoRA target module groups.
        # Dynamically determined based on model architecture.
        # Empty when num_adapters == 0 (no LoRA to apply).
        if lora_target_modules is None:
            lora_target_modules = []

            # A checkpoint with shadow stream entries and heads only has no LoRA rows, so it gets
            # no LoRA wrappers either: its layers are the base's plain linears.
            if self.num_adapters > 0 and self.num_lora_rows > 0:
                # Attention modules: the switch model is attention-only, so
                # every layer has them.
                lora_target_modules.extend(
                    [
                        "qkv_proj",  # Q/K/V fused
                        "o_proj",  # O projection
                    ]
                )

                # MLP modules: only where a shared_mlp exists to hold them.
                # Pure sparse MoE bases have none, and asking for the groups
                # anyway would build zero-width LoRA projections.
                if self.shared_intermediate_size > 0:
                    lora_target_modules.extend(
                        [
                            "shared_input_linear",  # shared_mlp input_linear (fused gate+up)
                            "shared_output_linear",  # shared_mlp output_linear
                        ]
                    )

        self.lora_target_modules = lora_target_modules
