# SPDX-License-Identifier: Apache-2.0
"""Config validation tests for GraniteSwitchConfig.

Covers the validators in __init__, default values, and the config
fields that survived the legacy-hiding removal.
"""

import json

import pytest

from granite_switch.config import GraniteSwitchConfig

# ── Helper ────────────────────────────────────────────────────────────


def _valid_kwargs(num_adapters=2, **overrides):
    """Return kwargs for a valid token-exchange config."""
    adapter_names = [f"adapter_{i}" for i in range(num_adapters)]
    base = dict(
        vocab_size=300,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_adapters=num_adapters,
        adapter_token_ids=list(range(500, 500 + num_adapters)),
        adapter_substitute_token_ids=[1] * num_adapters,
        adapter_names=adapter_names,
        max_lora_rank=8,
        adapter_ranks=[8] * num_adapters,
    )
    base.update(overrides)
    return base


# ════════════════════════════════════════════════════════════════════
# 1. Config validation — every ValueError path
# ════════════════════════════════════════════════════════════════════


class TestConfigValidation:
    def test_negative_num_adapters_raises(self):
        with pytest.raises(ValueError, match="num_adapters must be >= 0"):
            GraniteSwitchConfig(**_valid_kwargs(num_adapters=-1, adapter_ranks=None))

    def test_adapter_token_ids_wrong_length_raises(self):
        with pytest.raises(ValueError, match="adapter_token_ids length"):
            GraniteSwitchConfig(**_valid_kwargs(adapter_token_ids=[500]))

    def test_substitute_ids_required_when_adapters_present(self):
        with pytest.raises(
            ValueError, match="adapter_substitute_token_ids is required"
        ):
            GraniteSwitchConfig(**_valid_kwargs(adapter_substitute_token_ids=None))

    def test_substitute_ids_wrong_length_raises(self):
        with pytest.raises(ValueError, match="adapter_substitute_token_ids length"):
            GraniteSwitchConfig(**_valid_kwargs(adapter_substitute_token_ids=[1]))

    def test_substitute_ids_negative_raises(self):
        with pytest.raises(ValueError, match=">= 0"):
            GraniteSwitchConfig(**_valid_kwargs(adapter_substitute_token_ids=[-1, 1]))

    def test_duplicate_adapter_token_ids_raises(self):
        with pytest.raises(ValueError, match="adapter_token_ids must be unique"):
            GraniteSwitchConfig(**_valid_kwargs(adapter_token_ids=[500, 500]))

    def test_adapter_ranks_required(self):
        with pytest.raises(ValueError, match="adapter_ranks must be provided"):
            GraniteSwitchConfig(**_valid_kwargs(adapter_ranks=None))

    def test_adapter_ranks_wrong_length(self):
        with pytest.raises(ValueError, match="adapter_ranks length"):
            GraniteSwitchConfig(**_valid_kwargs(adapter_ranks=[8]))

    def test_max_lora_rank_must_match(self):
        with pytest.raises(ValueError, match="max_lora_rank"):
            GraniteSwitchConfig(**_valid_kwargs(max_lora_rank=4))


# ════════════════════════════════════════════════════════════════════
# 2. Defaults
# ════════════════════════════════════════════════════════════════════


class TestConfigDefaults:
    def test_zero_adapter_default(self):
        cfg = GraniteSwitchConfig(num_adapters=0)
        assert cfg.num_adapters == 0
        assert cfg.adapter_token_ids is None
        assert cfg.adapter_substitute_token_ids is None

    def test_projection_head_dim_inferred_from_hidden_size(self):
        cfg = GraniteSwitchConfig(**_valid_kwargs())
        assert cfg.projection_head_dim == 64 // 4


# ════════════════════════════════════════════════════════════════════
# 3. Audio (ASR) preprocessing fields
# ════════════════════════════════════════════════════════════════════


@pytest.mark.audio
class TestAudioConfig:
    def test_asr_defaults_off(self):
        cfg = GraniteSwitchConfig(num_adapters=0)
        assert cfg.asr_enabled is False
        assert cfg.asr_model_id is None
        assert cfg.asr_model_revision is None
        assert cfg.asr_bundled_path is None
        assert cfg.asr_device == "cuda"
        assert cfg.asr_dtype is None
        assert cfg.asr_pipeline_kwargs is None
        assert cfg.asr_generate_kwargs is None
        assert cfg.asr_no_speech_markers == ["<|nospeech|>"]

    def test_no_speech_markers_round_trip(self, tmp_path):
        cfg = GraniteSwitchConfig(
            num_adapters=0,
            asr_enabled=True,
            asr_no_speech_markers=["<|nospeech|>", "<|nocaptions|>"],
        )
        cfg.save_pretrained(tmp_path)
        loaded = GraniteSwitchConfig.from_pretrained(tmp_path)
        assert loaded.asr_no_speech_markers == ["<|nospeech|>", "<|nocaptions|>"]

    def test_no_speech_markers_absent_key_gets_default(self, tmp_path):
        # A 0.1.2 checkpoint has no such key; it must get the #165 fix too.
        GraniteSwitchConfig(num_adapters=0, asr_enabled=True).save_pretrained(tmp_path)
        path = tmp_path / "config.json"
        raw = json.loads(path.read_text())
        del raw["asr_no_speech_markers"]
        path.write_text(json.dumps(raw))
        loaded = GraniteSwitchConfig.from_pretrained(tmp_path)
        assert loaded.asr_no_speech_markers == ["<|nospeech|>"]

    def test_empty_no_speech_markers_round_trip(self, tmp_path):
        # [] is the opt-out and must not turn back into the default.
        GraniteSwitchConfig(num_adapters=0, asr_no_speech_markers=[]).save_pretrained(
            tmp_path
        )
        assert GraniteSwitchConfig.from_pretrained(tmp_path).asr_no_speech_markers == []

    @pytest.mark.parametrize(
        "bad", ["<|nospeech|>", [""], ["ok", 3], {"<|nospeech|>": 1}, 5]
    )
    def test_invalid_no_speech_markers_raise(self, bad):
        # A bare string would be iterated per character, a dict would keep only
        # its keys, a non-iterable would raise TypeError; an empty marker would
        # match between every character.
        with pytest.raises(ValueError, match="asr_no_speech_markers"):
            GraniteSwitchConfig(num_adapters=0, asr_no_speech_markers=bad)

    def test_asr_dtype_round_trip(self, tmp_path):
        cfg = GraniteSwitchConfig(
            num_adapters=0, asr_enabled=True, asr_device="cuda:0", asr_dtype="float32"
        )
        cfg.save_pretrained(tmp_path)
        assert GraniteSwitchConfig.from_pretrained(tmp_path).asr_dtype == "float32"

    def test_asr_source_round_trip(self, tmp_path):
        cfg = GraniteSwitchConfig(
            num_adapters=0,
            asr_enabled=True,
            asr_model_id="org/asr",
            asr_model_revision="abc123",
            asr_bundled_path="asr",
        )
        cfg.save_pretrained(tmp_path)
        loaded = GraniteSwitchConfig.from_pretrained(tmp_path)
        assert loaded.asr_model_id == "org/asr"
        assert loaded.asr_model_revision == "abc123"
        assert loaded.asr_bundled_path == "asr"

    def test_invalid_asr_dtype_raises(self):
        with pytest.raises(ValueError, match="asr_dtype"):
            GraniteSwitchConfig(num_adapters=0, asr_dtype="fp8")

    def test_longaudio_defaults(self):
        cfg = GraniteSwitchConfig(num_adapters=0)
        assert cfg.asr_max_audio_clips == 32
        assert cfg.asr_chunk_length_s == 120.0
        assert cfg.asr_chunk_overlap_s == 5.0
        # The default backend is CTC: it does not self-chunk, so long clips go
        # through our chunker at a 120s window.
        assert cfg.asr_self_chunks is False

    def test_longaudio_round_trip(self, tmp_path):
        cfg = GraniteSwitchConfig(
            num_adapters=0,
            asr_enabled=True,
            asr_max_audio_clips=4,
            asr_chunk_length_s=20.0,
            asr_chunk_overlap_s=3.0,
            asr_self_chunks=False,
        )
        cfg.save_pretrained(tmp_path)
        loaded = GraniteSwitchConfig.from_pretrained(tmp_path)
        assert loaded.asr_max_audio_clips == 4
        assert loaded.asr_chunk_length_s == 20.0
        assert loaded.asr_chunk_overlap_s == 3.0
        assert loaded.asr_self_chunks is False

    def test_invalid_max_audio_clips_raises(self):
        with pytest.raises(ValueError, match="asr_max_audio_clips"):
            GraniteSwitchConfig(num_adapters=0, asr_max_audio_clips=0)

    def test_overlap_ge_window_raises(self):
        with pytest.raises(ValueError, match="asr_chunk_overlap_s"):
            GraniteSwitchConfig(
                num_adapters=0, asr_chunk_length_s=10.0, asr_chunk_overlap_s=10.0
            )

    def test_asr_kwargs_round_trip(self, tmp_path):
        # Pipeline/generate kwargs must survive save_pretrained → from_pretrained
        # so the checkpoint stays self-describing about its ASR front-end.
        cfg = GraniteSwitchConfig(
            num_adapters=0,
            asr_enabled=True,
            asr_model_id="openai/whisper-large-v3",
            asr_pipeline_kwargs={"chunk_length_s": 15, "batch_size": 4},
            asr_generate_kwargs={"language": "de", "task": "transcribe"},
        )
        cfg.save_pretrained(tmp_path)
        loaded = GraniteSwitchConfig.from_pretrained(tmp_path)
        assert loaded.asr_enabled is True
        assert loaded.asr_model_id == "openai/whisper-large-v3"
        assert loaded.asr_pipeline_kwargs == {"chunk_length_s": 15, "batch_size": 4}
        assert loaded.asr_generate_kwargs == {"language": "de", "task": "transcribe"}

    def test_adapters_and_audio_coexist_round_trip(self, tmp_path):
        """Adapters and the audio cascade coexist and survive save→load."""
        cfg = GraniteSwitchConfig(
            **_valid_kwargs(num_adapters=3),
            asr_enabled=True,
            asr_model_id="distil-whisper/distil-small.en",
            asr_max_audio_clips=4,
        )
        assert cfg.num_adapters == 3
        assert cfg.adapter_token_ids == [500, 501, 502]
        assert cfg.asr_enabled is True

        cfg.save_pretrained(tmp_path)
        loaded = GraniteSwitchConfig.from_pretrained(tmp_path)
        assert loaded.num_adapters == 3
        assert loaded.adapter_token_ids == [500, 501, 502]
        assert loaded.adapter_names == ["adapter_0", "adapter_1", "adapter_2"]
        assert loaded.adapter_ranks == [8, 8, 8]
        assert loaded.adapter_substitute_token_ids == [1, 1, 1]
        assert loaded.asr_enabled is True
        assert loaded.asr_model_id == "distil-whisper/distil-small.en"
        assert loaded.asr_max_audio_clips == 4

    def test_adapter_token_ids_do_not_collide_with_reserved_audio_row(self, tmp_path):
        """Enabling audio does not perturb adapter token ids."""
        before = GraniteSwitchConfig(**_valid_kwargs(num_adapters=2))
        after = GraniteSwitchConfig(**_valid_kwargs(num_adapters=2), asr_enabled=True)
        assert before.adapter_token_ids == after.adapter_token_ids
        assert before.adapter_substitute_token_ids == after.adapter_substitute_token_ids


# ════════════════════════════════════════════════════════════════════
# 4. Switch-engine selection: MultiSwitch is the only engine. ``switch_type`` is
# no longer a constructor parameter; rejection of SingleSwitch/legacy checkpoints
# happens in ``GraniteSwitchConfig.from_dict`` and is pinned by
# ``tests/unit/test_single_switch_rejected.py``.
# ════════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════════
# 5. No shared MLP (pure sparse MoE bases, model_type granitemoe)
# ════════════════════════════════════════════════════════════════════


class TestNoSharedMLP:
    """``shared_intermediate_size == 0`` is upstream's "no shared MLP" encoding.

    The distinction from ``None`` is load-bearing: ``None`` means "unspecified,
    default it from ``intermediate_size``", while ``0`` is an explicit statement
    that the module does not exist.
    """

    def test_zero_survives_construction(self):
        """The default-from-intermediate_size test must stay ``is None``.

        A falsy test (``if not self.shared_intermediate_size``) would silently
        resurrect a phantom shared MLP at ``intermediate_size`` width.
        """
        cfg = GraniteSwitchConfig(**_valid_kwargs(shared_intermediate_size=0))
        assert cfg.shared_intermediate_size == 0

    def test_unspecified_keeps_a_shared_mlp(self):
        """Omitting the key must never land on 0 — that would drop the module.

        On transformers 5.x the parent's own default is a positive width (1024),
        so the ``is None`` fallback in ``__init__`` never fires; it is kept as a
        guard, and passing ``None`` explicitly is rejected by the parent's strict
        ``int`` field. Either way, unspecified means "a shared MLP exists".
        """
        cfg = GraniteSwitchConfig(**_valid_kwargs())
        assert cfg.shared_intermediate_size > 0

    def test_lora_targets_omit_shared_mlp_groups(self):
        cfg = GraniteSwitchConfig(**_valid_kwargs(shared_intermediate_size=0))
        assert set(cfg.lora_target_modules) == {"qkv_proj", "o_proj"}

    def test_lora_targets_include_shared_mlp_groups_when_present(self):
        cfg = GraniteSwitchConfig(**_valid_kwargs())
        assert set(cfg.lora_target_modules) == {
            "qkv_proj",
            "o_proj",
            "shared_input_linear",
            "shared_output_linear",
        }


# ════════════════════════════════════════════════════════════════════
# N. Legacy probe fields (a checkpoint without shadow stream entries)
# ════════════════════════════════════════════════════════════════════


def _probe_kwargs(num_adapters=2, num_decoder_layers=4, **overrides):
    """A LoRA slot(s) then one probe slot, over ``num_decoder_layers``."""
    from granite_switch.config import SWITCH_CACHE_LAYERS

    base = _valid_kwargs(
        num_adapters=num_adapters,
        num_hidden_layers=num_decoder_layers + SWITCH_CACHE_LAYERS,
        adapter_kinds=["lora"] * (num_adapters - 1) + ["probe"],
        probe_label_token_ids=[None] * (num_adapters - 1) + [[100, 200]],
    )
    base.update(overrides)
    return base


class TestProbeReadLayers:
    def test_omitted_reads_the_final_layer(self):
        assert GraniteSwitchConfig(**_probe_kwargs()).probe_read_layers is None

    @pytest.mark.parametrize("layers", [[None, None], [None, 0], [None, 3]])
    def test_valid_layers_are_accepted(self, layers):
        cfg = GraniteSwitchConfig(**_probe_kwargs(probe_read_layers=layers))
        assert cfg.probe_read_layers == layers

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError, match="probe_read_layers length"):
            GraniteSwitchConfig(**_probe_kwargs(probe_read_layers=[None, 2, 3]))

    def test_non_probe_slot_with_a_layer_raises(self):
        with pytest.raises(ValueError, match="non-probe shadow stream 0"):
            GraniteSwitchConfig(**_probe_kwargs(probe_read_layers=[1, 2]))

    @pytest.mark.parametrize("layer", [-1, 4, 99, True, 1.0])
    def test_out_of_range_or_non_int_layer_raises(self, layer):
        # 4 == num_decoder_layers: the final state is requested by omitting it.
        with pytest.raises(ValueError, match=r"in 0\.\.3"):
            GraniteSwitchConfig(**_probe_kwargs(probe_read_layers=[None, layer]))

    def test_dual_stream_with_intermediate_layer(self):
        cfg = GraniteSwitchConfig(
            **_probe_kwargs(
                probe_read_layers=[None, 2],
                dual_stream=True,
                cross_stream_rank=8,
            )
        )
        assert cfg.probe_read_layers == [None, 2]
        restored = GraniteSwitchConfig.from_dict(cfg.to_dict())
        assert restored.dual_stream
        assert restored.probe_read_layers == cfg.probe_read_layers

    def test_probe_slot_id_has_no_config_cap(self):
        GraniteSwitchConfig(**_probe_kwargs(num_adapters=257))

    def test_dual_stream_with_final_layer_is_accepted(self):
        GraniteSwitchConfig(**_probe_kwargs(dual_stream=True, cross_stream_rank=8))


class TestLegacyKindsAndLabels:
    """A checkpoint without shadow stream entries: its kinds and probe labels are checked."""

    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"adapter_kinds": ["lora"]}, r"adapter_kinds length \(1\)"),
            ({"adapter_kinds": ["lora", "nope"]}, "invalid entries"),
            ({"probe_label_token_ids": None}, "probe_label_token_ids is unset"),
            ({"probe_label_token_ids": [[100, 200]]}, "probe_label_token_ids length"),
            (
                {"probe_label_token_ids": [None, []]},
                "probe shadow stream 1 must declare",
            ),
            ({"probe_label_token_ids": [None, [100, -1]]}, r"must all be >= 0"),
            ({"probe_label_token_ids": [[7], [100, 200]]}, "non-probe shadow stream 0"),
        ],
    )
    def test_bad_fields_raise(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            GraniteSwitchConfig(**_probe_kwargs(**overrides))
