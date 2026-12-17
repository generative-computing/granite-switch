# SPDX-License-Identifier: Apache-2.0
"""vLLM-tier tests for the audio ASR multimodal processor.

Needs vLLM importable (the base classes come from it) but no GPU and no real ASR
model — the transcriber is faked, so what is under test is the plumbing: modality
gating on ``asr_enabled``, the config accessors, and decode kwargs reaching the
transcriber. The merge logic itself is unit-tested in tests/unit/test_asr.py.
"""

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

_VLLM_AVAILABLE = importlib.util.find_spec("vllm") is not None

pytestmark = [
    pytest.mark.audio,
    pytest.mark.skipif(not _VLLM_AVAILABLE, reason="requires vLLM installed"),
]

if _VLLM_AVAILABLE:
    from granite_switch.vllm.audio import asr as asr_mod
    from granite_switch.vllm.audio import processor as proc_mod
    from granite_switch.vllm.audio.processor import (
        GraniteSwitchASRMultiModalProcessor,
        GraniteSwitchASRProcessingInfo,
    )


def _make_info(*, max_model_len=131072, **cfg_attrs):
    """A ProcessingInfo whose get_hf_config() returns a stub config.

    Bypasses __init__, which needs a full vLLM InputProcessingContext. An ASR
    model id is filled in unless given (the composer always writes one); pass
    ``asr_model_id=None`` to model a checkpoint without it.
    """
    info = object.__new__(GraniteSwitchASRProcessingInfo)
    cfg_attrs.setdefault("asr_model_id", "w")
    cfg = SimpleNamespace(**cfg_attrs)
    info.get_hf_config = lambda: cfg
    info.ctx = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len)
    )
    return info


def _call_hook(proc, *, prompt, audios, mm_kwargs=None):
    """Invoke ``_call_hf_processor`` the way the ACTIVE vLLM line calls it.

    The hook has three upstream shapes and only two of them call it at all, so a
    test that hardcodes one line's keywords passes on that line and raises on the
    others. The eras, and what each one hands the hook:

    * A (0.26-0.28) ``(prompt, mm_data, mm_kwargs, tok_kwargs)`` -- raw mm data,
      still under vLLM's plural ``audios`` key, and the hook owns tokenization.
    * B (0.29-0.30) the hook does not exist; ``_apply_hf_processor_main`` is the
      only seam. Tests that need the hook specifically are skipped, because there
      is nothing to call -- ``_apply_uncached`` covers the behaviour instead.
    * C (0.31+) ``(hf_data, hf_kwargs)`` -- already-extracted mm data, with
      ``_get_hf_mm_inputs`` having renamed ``audios`` -> ``audio`` on the way in
      (``vllm/multimodal/processing/processor.py``, "HF processors accept
      (images, text, videos, audio)"). Passing the plural key here would exercise
      a path production never takes.

    Dispatch is on the base class's shape via the module's own
    ``_base_hook_era``, deliberately reusing the discriminator under test rather
    than reimplementing it: a second copy could drift from the first and then
    these tests would agree with themselves while disagreeing with production.
    """
    era = proc_mod._base_hook_era(super(GraniteSwitchASRMultiModalProcessor, proc))
    if era == proc_mod._ERA_MAIN_ONLY:
        pytest.skip(
            "vLLM 0.29-0.30 deleted _call_hf_processor; there is no hook to call "
            "on this line. _apply_uncached covers the same behaviour end to end."
        )
    if era == proc_mod._ERA_CALL_HF_MM:  # 0.31+
        return proc._call_hf_processor(
            hf_data={"audio": audios} if audios else {},
            hf_kwargs=mm_kwargs or {},
        )
    return proc._call_hf_processor(  # 0.26-0.28
        prompt=prompt,
        mm_data={"audios": audios} if audios else {},
        mm_kwargs=mm_kwargs or {},
        tok_kwargs={},
    )


class TestProcessingInfoGating:
    def test_disabled_reports_no_modalities(self):
        info = _make_info(asr_enabled=False)
        assert info.get_supported_mm_limits() == {}
        assert info.get_mm_max_tokens_per_item(128, {"audio": 1}) == {}

    def test_missing_flag_defaults_disabled(self):
        # A pre-audio checkpoint has no asr_enabled key at all.
        info = _make_info()
        assert info.get_supported_mm_limits() == {}

    def test_enabled_reports_configurable_clip_limit(self):
        # Default ceiling is 32 clips; no longer hard-capped at 1.
        info = _make_info(asr_enabled=True)
        assert info.get_supported_mm_limits() == {"audio": 32}
        info3 = _make_info(asr_enabled=True, asr_max_audio_clips=3)
        assert info3.get_supported_mm_limits() == {"audio": 3}

    def test_max_tokens_per_item_is_context_derived(self):
        # Profiling/encoder-cache hint = per-clip share of the context (seq_len //
        # clip_count), the worst case one clip can occupy. Not a request bound —
        # an oversized transcript is rejected by vLLM's prompt-length check.
        info = _make_info(asr_enabled=True)
        assert info.get_mm_max_tokens_per_item(20000, {"audio": 1}) == {"audio": 20000}
        assert info.get_mm_max_tokens_per_item(20000, {"audio": 4}) == {
            "audio": 20000 // 4
        }


class TestProcessingInfoAsrAccessors:
    def test_missing_model_id_fails_at_startup(self):
        # No built-in fallback: get_supported_mm_limits runs at engine startup,
        # so a pre-0.1.2 checkpoint is refused before it serves.
        info = _make_info(asr_enabled=True, asr_model_id=None)
        with pytest.raises(ValueError, match="asr_model_id"):
            info.get_supported_mm_limits()

    def test_missing_model_id_is_fine_when_audio_disabled(self):
        info = _make_info(asr_enabled=False, asr_model_id=None)
        assert info.get_supported_mm_limits() == {}

    def test_source_is_model_id_and_revision(self):
        info = _make_info(
            asr_enabled=True,
            asr_model_id="openai/whisper-small",
            asr_model_revision="abc",
        )
        assert info._asr_source() == ("openai/whisper-small", "abc")

    def test_source_is_bundle_under_checkpoint(self, tmp_path):
        (tmp_path / "asr").mkdir()
        (tmp_path / "asr" / "config.json").write_text("{}")
        info = _make_info(
            asr_enabled=True,
            asr_model_id="org/m",
            asr_model_revision="abc",
            asr_bundled_path="asr",
        )
        info.ctx.model_config.model = str(tmp_path)
        info.ctx.model_config.revision = None
        assert info._asr_source() == (str(tmp_path / "asr"), None)

    def test_device_default_cuda(self, monkeypatch):
        # The config default is "cuda". _asr_device() downgrades it to "cpu" when
        # the GPU is in Exclusive_Process mode (the ASR transcriber runs in the
        # driver process and can't take a second context on the engine's device);
        # that host-dependent downgrade is covered separately below. Here we pin
        # the pure config default, so force the non-exclusive branch. The name is
        # resolved inside resolve_driver_device (asr module), so patch it there.
        monkeypatch.setattr(asr_mod, "gpu_is_exclusive_process", lambda: False)
        assert _make_info(asr_enabled=True)._asr_device() == "cuda"

    def test_device_default_cuda_downgrades_under_exclusive_process(self, monkeypatch):
        # On an Exclusive_Process host a "cuda" default is downgraded to "cpu" in
        # the driver process to avoid cudaErrorDevicesUnavailable.
        monkeypatch.setattr(asr_mod, "gpu_is_exclusive_process", lambda: True)
        assert _make_info(asr_enabled=True)._asr_device() == "cpu"

    def test_pipeline_and_generate_kwargs_default_empty(self):
        info = _make_info(asr_enabled=True)
        assert info._asr_pipeline_kwargs() == {}
        assert info._asr_generate_kwargs() == {}

    def test_pipeline_and_generate_kwargs_from_config(self):
        info = _make_info(
            asr_enabled=True,
            asr_pipeline_kwargs={"chunk_length_s": 15},
            asr_generate_kwargs={"language": "de"},
        )
        assert info._asr_pipeline_kwargs() == {"chunk_length_s": 15}
        assert info._asr_generate_kwargs() == {"language": "de"}

    def test_no_speech_markers_default(self):
        # A config without the field (stub here) still strips the #165 marker.
        assert _make_info(asr_enabled=True)._asr_no_speech_markers() == ["<|nospeech|>"]

    def test_no_speech_markers_empty_list_removes_nothing(self):
        info = _make_info(asr_enabled=True, asr_no_speech_markers=[])
        assert info._asr_no_speech_markers() == []

    def test_no_speech_markers_from_config(self):
        info = _make_info(asr_enabled=True, asr_no_speech_markers=["<|nospeech|>"])
        assert info._asr_no_speech_markers() == ["<|nospeech|>"]

    def test_longaudio_accessor_defaults(self):
        info = _make_info(asr_enabled=True)
        assert info._asr_max_audio_clips() == 32
        # The default backend is CTC: it does not self-chunk, so a clip longer
        # than the 120s window goes through our chunker.
        assert info._asr_self_chunks() is False
        assert info._asr_chunk_length_s() == 120.0
        assert info._asr_chunk_overlap_s() == 5.0

    def test_longaudio_accessors_from_config(self):
        info = _make_info(
            asr_enabled=True,
            asr_max_audio_clips=2,
            asr_self_chunks=False,
            asr_chunk_length_s=20.0,
            asr_chunk_overlap_s=3.0,
        )
        assert info._asr_max_audio_clips() == 2
        assert info._asr_self_chunks() is False
        assert info._asr_chunk_length_s() == 20.0
        assert info._asr_chunk_overlap_s() == 3.0

    def test_max_model_len_from_ctx(self):
        assert (
            _make_info(asr_enabled=True, max_model_len=16000)._max_model_len() == 16000
        )

    def test_max_model_len_falls_back_to_position_embeddings(self):
        info = _make_info(asr_enabled=True, max_position_embeddings=4096)
        info.ctx = SimpleNamespace(model_config=SimpleNamespace(max_model_len=None))
        assert info._max_model_len() == 4096


def _make_processor(info, monkeypatch, capture):
    """A processor whose transcriber is faked; records what it was called with."""
    info.get_tokenizer = lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [1, 2, 3],
        # No marker registered in this stub, so the reserved-token guard in
        # _transcribe finds nothing to reject.
        convert_tokens_to_ids=lambda token: None,
    )
    proc = object.__new__(GraniteSwitchASRMultiModalProcessor)
    proc.info = info

    class FakeTranscriber:
        def transcribe(
            self,
            audio,
            sampling_rate=None,
            generate_kwargs=None,
            self_chunks=False,
            chunk_length_s=120.0,
            chunk_overlap_s=5.0,
        ):
            capture["sampling_rate"] = sampling_rate
            capture["generate_kwargs"] = generate_kwargs
            capture["self_chunks"] = self_chunks
            capture["chunk_length_s"] = chunk_length_s
            capture["chunk_overlap_s"] = chunk_overlap_s
            return "hello world"

    def fake_get_transcriber(
        model_id=None,
        device="cpu",
        pipeline_kwargs=None,
        dtype=None,
        revision=None,
        no_speech_markers=None,
    ):
        capture["model_id"] = model_id
        capture["revision"] = revision
        capture["device"] = device
        capture["pipeline_kwargs"] = pipeline_kwargs
        capture["dtype"] = dtype
        capture["no_speech_markers"] = no_speech_markers
        return FakeTranscriber()

    monkeypatch.setattr(proc_mod, "get_transcriber", fake_get_transcriber)
    return proc


class TestTranscribeWiring:
    def test_transcribe_forwards_pipeline_and_generate_kwargs(self, monkeypatch):
        capture = {}
        info = _make_info(
            asr_enabled=True,
            asr_model_id="whisper-x",
            asr_model_revision="rev-x",
            asr_device="cpu",
            asr_pipeline_kwargs={"chunk_length_s": 15},
            asr_generate_kwargs={},
        )
        proc = _make_processor(info, monkeypatch, capture)

        ids = proc._transcribe(np.zeros(1600, dtype=np.float32), {"language": "fr"})
        assert ids == [1, 2, 3]
        assert capture["model_id"] == "whisper-x"
        assert capture["revision"] == "rev-x"
        assert capture["pipeline_kwargs"] == {"chunk_length_s": 15}
        assert capture["generate_kwargs"] == {"language": "fr"}
        assert capture["sampling_rate"] == proc_mod._TARGET_SR

    def test_dtype_forwarded_from_config(self, monkeypatch):
        capture = {}
        info = _make_info(asr_enabled=True, asr_device="cuda:0", asr_dtype="float32")
        proc = _make_processor(info, monkeypatch, capture)
        proc._transcribe(np.zeros(1600, dtype=np.float32), {})
        assert capture["dtype"] == "float32"

    def test_dtype_defaults_to_none(self, monkeypatch):
        capture = {}
        proc = _make_processor(_make_info(asr_enabled=True), monkeypatch, capture)
        proc._transcribe(np.zeros(1600, dtype=np.float32), {})
        assert capture["dtype"] is None

    def test_empty_generate_kwargs_becomes_none(self, monkeypatch):
        capture = {}
        info = _make_info(asr_enabled=True, asr_model_id="w", asr_device="cpu")
        proc = _make_processor(info, monkeypatch, capture)
        proc._transcribe(np.zeros(1600, dtype=np.float32), {})
        assert capture["generate_kwargs"] is None


class TestCallHfProcessorMerge:
    """The Level-2 seam end to end (short of a real model): config defaults +
    allowlisted per-request override reach the transcriber."""

    def test_request_language_overrides_config_default(self, monkeypatch):
        capture = {}
        info = _make_info(
            asr_enabled=True,
            asr_model_id="w",
            asr_device="cpu",
            asr_pipeline_kwargs=None,
            asr_generate_kwargs={"task": "transcribe", "language": "de"},
        )
        proc = _make_processor(info, monkeypatch, capture)

        bf = _call_hook(
            proc,
            prompt="<|audio|>",
            audios=[np.zeros(1600, dtype=np.float32)],
            mm_kwargs={"language": "fr"},  # per-request override
        )
        # config 'task' retained, request 'language' wins over config 'de'.
        assert capture["generate_kwargs"] == {"task": "transcribe", "language": "fr"}
        assert "audio_token_ids" in bf

    def test_disallowed_request_key_dropped(self, monkeypatch):
        capture = {}
        info = _make_info(
            asr_enabled=True,
            asr_model_id="w",
            asr_device="cpu",
            asr_pipeline_kwargs=None,
            asr_generate_kwargs={"language": "de"},
        )
        proc = _make_processor(info, monkeypatch, capture)

        _call_hook(
            proc,
            prompt="<|audio|>",
            audios=[np.zeros(1600, dtype=np.float32)],
            mm_kwargs={"asr_generate_kwargs": {"num_beams": 99, "task": "translate"}},
        )
        gk = capture["generate_kwargs"]
        assert gk == {"language": "de", "task": "translate"}
        assert "num_beams" not in gk

    def test_text_only_request_does_not_transcribe(self, monkeypatch):
        capture = {}
        info = _make_info(asr_enabled=True, asr_model_id="w", asr_device="cpu")
        proc = _make_processor(info, monkeypatch, capture)

        bf = _call_hook(proc, prompt="just text", audios=[])
        # No audio → transcriber never touched, no audio fields emitted.
        assert capture == {}
        assert "audio_token_ids" not in bf


class TestMultiClipAndBudget:
    """Multiple clips, each transcribed in full and spliced at its marker."""

    def test_two_clips_produce_two_transcripts(self, monkeypatch):
        capture = {}
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor(info, monkeypatch, capture)

        bf = _call_hook(
            proc,
            prompt="<|audio|> and <|audio|>",
            audios=[
                np.zeros(1600, dtype=np.float32),
                np.zeros(1600, dtype=np.float32),
            ],
        )
        # Each faked transcript is [1,2,3]; two clips -> per-item sizes [3,3],
        # flat length 6 (spliced at the two markers by _get_prompt_updates).
        assert bf["audio_num_tokens"].tolist() == [3, 3]
        assert len(bf["audio_token_ids"]) == 6

    def test_transcribe_returns_full_transcript(self, monkeypatch):
        # The transcript is never truncated here — it is spliced in full and an
        # oversized prompt is rejected downstream by vLLM's length check.
        capture = {}
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor(info, monkeypatch, capture)
        info.get_tokenizer = lambda: SimpleNamespace(
            encode=lambda text, add_special_tokens=False: [1, 2, 3, 4, 5],
            convert_tokens_to_ids=lambda token: None,
        )
        assert proc._transcribe(np.zeros(1600, dtype=np.float32), {}) == [1, 2, 3, 4, 5]

    def test_self_chunks_and_chunk_params_forwarded(self, monkeypatch):
        capture = {}
        info = _make_info(
            asr_enabled=True,
            asr_model_id="w",
            asr_self_chunks=False,
            asr_chunk_length_s=20.0,
            asr_chunk_overlap_s=3.0,
        )
        proc = _make_processor(info, monkeypatch, capture)
        proc._transcribe(np.zeros(1600, dtype=np.float32), {})
        assert capture["self_chunks"] is False
        assert capture["chunk_length_s"] == 20.0
        assert capture["chunk_overlap_s"] == 3.0

    def test_no_speech_markers_forwarded_to_transcriber(self, monkeypatch):
        capture = {}
        info = _make_info(
            asr_enabled=True,
            asr_model_id="w",
            asr_no_speech_markers=["<|nospeech|>", "<|nocaptions|>"],
        )
        proc = _make_processor(info, monkeypatch, capture)
        proc._transcribe(np.zeros(1600, dtype=np.float32), {})
        assert capture["no_speech_markers"] == ["<|nospeech|>", "<|nocaptions|>"]


def _make_processor_transcribing(info, monkeypatch, text, *, ids_for):
    """Processor whose transcriber returns a fixed ``text``; ``ids_for`` maps it to ids."""
    info.get_tokenizer = lambda: SimpleNamespace(
        encode=lambda t, add_special_tokens=False: ids_for(t),
        convert_tokens_to_ids=lambda token: None,
    )
    proc = object.__new__(GraniteSwitchASRMultiModalProcessor)
    proc.info = info

    class FakeTranscriber:
        def transcribe(
            self,
            audio,
            sampling_rate=None,
            generate_kwargs=None,
            self_chunks=True,
            chunk_length_s=30.0,
            chunk_overlap_s=5.0,
        ):
            return text

    monkeypatch.setattr(
        proc_mod,
        "get_transcriber",
        lambda **_kwargs: FakeTranscriber(),
    )
    return proc


_BLANK_ID = 5


class TestEmptyAndSilentClip:
    """Silence transcribes to "" -> stands in as _EMPTY_TRANSCRIPT_TEXT.

    A zero-length replacement is not a legal placeholder: vLLM skips zero-length
    content when locating placeholders and then rejects the request with
    ``found 0 prompt placeholders``. So every clip must yield >=1 token, however
    little was said in it.
    """

    def _ids_for(self, text):
        if text == "":
            return []
        if text == proc_mod._EMPTY_TRANSCRIPT_TEXT:
            return [_BLANK_ID]
        return [1, 2, 3]

    def test_empty_transcript_yields_blank_token(self, monkeypatch):
        import torch

        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info, monkeypatch, "", ids_for=self._ids_for
        )

        bf = _call_hook(
            proc, prompt="<|audio|>", audios=[np.zeros(1600, dtype=np.float32)]
        )
        # One token, not zero — the item is still a findable placeholder.
        assert bf["audio_num_tokens"].tolist() == [1]
        assert bf["audio_token_ids"].tolist() == [_BLANK_ID]
        assert bf["audio_token_ids"].dtype == torch.long

    def test_whitespace_only_transcript_also_falls_back(self, monkeypatch):
        # transcribe() strips, so "" is the norm; a backend that does not strip
        # must not slip a whitespace-only transcript past the check.
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info, monkeypatch, "   \n", ids_for=self._ids_for
        )
        assert proc._transcribe(np.zeros(1600, dtype=np.float32), {}) == [_BLANK_ID]

    def test_untokenizable_fallback_raises_clearly(self, monkeypatch):
        # If even the fallback encodes to nothing, fail with our message rather
        # than vLLM's opaque placeholder-count error.
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info, monkeypatch, "", ids_for=lambda text: []
        )
        with pytest.raises(ValueError, match="no tokens"):
            proc._transcribe(np.zeros(1600, dtype=np.float32), {})

    def test_nonempty_transcript_untouched(self, monkeypatch):
        # The fallback must not perturb a clip that did contain speech.
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info, monkeypatch, "words", ids_for=self._ids_for
        )
        assert proc._transcribe(np.zeros(1600, dtype=np.float32), {}) == [1, 2, 3]

    def test_blank_clip_replacement_is_not_empty(self, monkeypatch):
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info, monkeypatch, "", ids_for=self._ids_for
        )

        class _Kwargs:
            def __init__(self, data):
                self._data = data

            def get_data(self):
                return self._data

        import torch

        out = _Kwargs(
            {
                "audio_num_tokens": torch.tensor([1], dtype=torch.long),
                "audio_token_ids": torch.tensor([_BLANK_ID], dtype=torch.long),
            }
        )
        updates = proc._get_prompt_updates(None, {}, out)
        assert len(updates) == 1
        assert updates[0].replacement(0) == [_BLANK_ID]

    def test_mixed_blank_and_nonempty_clips(self, monkeypatch):
        info = _make_info(asr_enabled=True, asr_max_audio_clips=4, asr_model_id="w")
        texts = iter(["", "words"])
        info.get_tokenizer = lambda: SimpleNamespace(
            encode=lambda t, add_special_tokens=False: self._ids_for(t),
            convert_tokens_to_ids=lambda token: None,
        )
        proc = object.__new__(GraniteSwitchASRMultiModalProcessor)
        proc.info = info

        class FakeTranscriber:
            def transcribe(self, audio, **kw):
                return next(texts)

        monkeypatch.setattr(
            proc_mod,
            "get_transcriber",
            lambda **_kwargs: FakeTranscriber(),
        )

        bf = _call_hook(
            proc,
            prompt="<|audio|> <|audio|>",
            audios=[
                np.zeros(1600, dtype=np.float32),
                np.zeros(1600, dtype=np.float32),
            ],
        )
        # The silent clip contributes 1 token instead of 0, so both items keep a
        # distinct, non-empty span and neither gets dropped.
        assert bf["audio_num_tokens"].tolist() == [1, 3]
        assert bf["audio_token_ids"].tolist() == [_BLANK_ID, 1, 2, 3]


_MARKER_ID = 99
_TRANSCRIPT_IDS = [7, 8]


class _MarkerTokenizer:
    """Marker is one special id, the transcript two; anything else is per-char.

    A class, not a SimpleNamespace: vLLM's ``_seq2tokens`` goes through an
    ``lru_cache`` keyed on the tokenizer, so it has to be hashable.
    """

    def encode(self, text, add_special_tokens=False):
        if text == "hello world":
            return list(_TRANSCRIPT_IDS)
        # Split on the marker the way a fast tokenizer splits on a registered
        # special token; everything else is one id per character.
        ids = []
        for i, part in enumerate(text.split(proc_mod.AUDIO_MARKER)):
            if i:
                ids.append(_MARKER_ID)
            ids.extend(ord(c) for c in part)
        return ids

    def decode(self, ids):
        return "".join(
            proc_mod.AUDIO_MARKER if i == _MARKER_ID else chr(i) for i in ids
        )

    def convert_tokens_to_ids(self, token):
        # A real tokenizer answers with the unk id for an unknown token, not
        # None; there is no unk here, so anything else is simply not a token.
        return _MARKER_ID if token == proc_mod.AUDIO_MARKER else None

    def convert_ids_to_tokens(self, token_id):
        return proc_mod.AUDIO_MARKER if token_id == _MARKER_ID else chr(token_id)


class TestPromptUpdatesAreApplied:
    """The marker must actually become transcript ids on the *uncached* path.

    ``_hf_processor_applies_updates`` is vLLM's "did you expand the placeholder
    yourself?" hook. We do not — we leave ``<|audio|>`` in the prompt and return
    the transcript out of band — so it must report False or vLLM skips our
    ``PromptReplacement`` and then fails to find the transcript it was promised.

    Only the uncached path (``--mm-processor-cache-gb 0``) consults the hook, so
    the default cache setting hid this. These tests drive vLLM's real
    ``_apply_hf_processor_text_mm`` / ``_maybe_apply_prompt_updates`` rather than
    asserting on the override in isolation.

    On vLLM 0.29+ that hook is gone: ``_maybe_apply_prompt_updates`` lost the
    ``is_update_applied`` branch and ``_apply_prompt_updates`` always runs, which is
    exactly the False behaviour the override was asking for. So
    ``test_hook_reports_updates_not_applied`` still passes there — it calls our own
    override — but is VACUOUS, because nothing in vLLM consults it any more. The
    splicing tests below are the live coverage on every line; see
    ``_apply_uncached``.
    """

    def _audio_items(self, count=1):
        from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems

        clips = [np.zeros(1600, dtype=np.float32) for _ in range(count)]
        return MultiModalDataItems({"audio": AudioProcessorItems(clips)})

    def _proc(self, monkeypatch, count=1, text="hello world"):
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info, monkeypatch, text, ids_for=lambda t: [7, 8]
        )
        # ids_for is unused: the marker tokenizer does the encoding, so the
        # transcript text maps to ids the same way the real path would.
        tokenizer = _MarkerTokenizer()
        info.get_tokenizer = lambda: tokenizer
        return proc, self._audio_items(count)

    def test_hook_reports_updates_not_applied(self, monkeypatch):
        proc, items = self._proc(monkeypatch)
        assert (
            proc._hf_processor_applies_updates(
                prompt_text=proc_mod.AUDIO_MARKER,
                mm_items=items,
                hf_processor_mm_kwargs={},
                tokenization_kwargs={},
            )
            is False
        )

    def test_uncached_path_reports_updates_not_applied(self, monkeypatch):
        # Real vLLM code: this is the call site that decides whether the
        # replacement runs (processing/processor.py, _apply_hf_processor_text_mm).
        proc, items = self._proc(monkeypatch)
        if not hasattr(proc, "_apply_hf_processor_text_mm"):
            pytest.skip(
                "vLLM 0.29+ deleted _apply_hf_processor_text_mm and the "
                "(prompt_ids, processed, is_update_applied) tri-tuple it returned; "
                "prompt updates are now always applied, so there is no flag left "
                "to assert on. The splicing tests cover the behaviour instead."
            )
        prompt_ids, _, is_update_applied = proc._apply_hf_processor_text_mm(
            prompt_text=proc_mod.AUDIO_MARKER,
            mm_items=items,
            hf_processor_mm_kwargs={},
            tokenization_kwargs={},
        )
        # Marker still un-expanded, hence False.
        assert prompt_ids == [_MARKER_ID]
        assert is_update_applied is False

    def _apply_uncached(self, proc, items, prompt_text):
        """vLLM's ``apply()`` with cache=None, minus the hashing/cache plumbing.

        Three shapes, because upstream reshaped this chain twice:

        * era A (0.26 - 0.28): one ``_apply_hf_processor_text_mm`` call returns the
          prompt ids, the MM tensors AND the ``is_update_applied`` flag together.
        * era B (0.29 - 0.30): ``apply()`` tokenizes the prompt itself (upstream of
          the processor, then ``_postprocess_prompt``),
          ``_apply_hf_processor_main(mm_items, hf_processor_mm_kwargs)`` returns the
          MM tensors only, and ``_maybe_apply_prompt_updates`` drops the flag.
        * era C (0.31+): the ``hf_processor_mm_kwargs`` kwarg became ``hf_kwargs``,
          and ``_maybe_apply_prompt_updates`` collapsed its four loose arguments
          into a single ``MultiModalProcessingResult`` NamedTuple
          ``(prompt_ids, kwargs, hashes, prompt_updates)``. Calling it era-B style
          raises ``TypeError: ... unexpected keyword argument
          'hf_processor_mm_kwargs'`` — loud, unlike the hook-era bug, but it still
          has to be handled for the suite to run on this line at all.

        ``_get_mm_fields_config`` → ``_get_mm_prompt_updates`` are unchanged on
        every line, which is why only the ends of the chain differ here.
        """
        from vllm.multimodal.inputs import MultiModalKwargsItems

        era = proc_mod._base_hook_era(super(GraniteSwitchASRMultiModalProcessor, proc))

        flag_kwargs = {}
        if era == proc_mod._ERA_CALL_HF:  # 0.26 - 0.28
            prompt_ids, processed, is_update_applied = proc._apply_hf_processor_text_mm(
                prompt_text=prompt_text,
                mm_items=items,
                hf_processor_mm_kwargs={},
                tokenization_kwargs={},
            )
            flag_kwargs["is_update_applied"] = is_update_applied
        else:  # 0.29+
            # vLLM hands apply() an already-tokenized prompt; the marker survives
            # because it is a registered special token.
            prompt_ids = proc._postprocess_prompt(
                proc.info.get_tokenizer().encode(prompt_text, add_special_tokens=False)
            )
            mm_kwarg_name = (
                "hf_kwargs"
                if era == proc_mod._ERA_CALL_HF_MM
                else "hf_processor_mm_kwargs"
            )
            processed = proc._apply_hf_processor_main(
                mm_items=items,
                **{mm_kwarg_name: {}},
            )

        mm_kwargs = MultiModalKwargsItems.from_hf_inputs(
            processed, proc._get_mm_fields_config(processed, {})
        )
        updates = proc._get_mm_prompt_updates(items, {}, mm_kwargs)

        if era == proc_mod._ERA_CALL_HF_MM:  # 0.31+: one result object
            from vllm.multimodal.processing.processor import MultiModalProcessingResult

            return proc._maybe_apply_prompt_updates(
                mm_items=items,
                mm_res=MultiModalProcessingResult(
                    prompt_ids=prompt_ids,
                    kwargs=mm_kwargs,
                    # Unused by _maybe_apply_prompt_updates (it validates kwargs
                    # and updates, then splices); apply() is what populates them.
                    hashes={},
                    prompt_updates=updates,
                ),
            )
        return proc._maybe_apply_prompt_updates(
            mm_items=items,
            prompt_ids=prompt_ids,
            mm_kwargs=mm_kwargs,
            mm_prompt_updates=updates,
            **flag_kwargs,
        )

    def test_marker_becomes_transcript_ids(self, monkeypatch):
        proc, items = self._proc(monkeypatch)
        new_ids, placeholders = self._apply_uncached(proc, items, proc_mod.AUDIO_MARKER)
        # Marker replaced, not merely searched for.
        assert new_ids == _TRANSCRIPT_IDS
        assert _MARKER_ID not in new_ids
        # And the placeholder range points at the transcript.
        (ph,) = placeholders["audio"]
        assert (ph.start_idx, ph.length) == (0, len(_TRANSCRIPT_IDS))

    def test_transcript_spliced_between_surrounding_text(self, monkeypatch):
        proc, items = self._proc(monkeypatch)
        prompt = proc_mod.AUDIO_MARKER + "Q"
        new_ids, placeholders = self._apply_uncached(proc, items, prompt)
        assert new_ids == [*_TRANSCRIPT_IDS, ord("Q")]
        (ph,) = placeholders["audio"]
        assert (ph.start_idx, ph.length) == (0, len(_TRANSCRIPT_IDS))

    def test_silent_clip_still_yields_a_placeholder(self, monkeypatch):
        # The other half of the same invariant: a clip with no speech in it used
        # to produce a zero-length replacement, which vLLM discards and then
        # rejects the request over. The fallback text keeps the span findable.
        proc, items = self._proc(monkeypatch, text="")
        new_ids, placeholders = self._apply_uncached(proc, items, proc_mod.AUDIO_MARKER)
        assert new_ids == [ord(proc_mod._EMPTY_TRANSCRIPT_TEXT)]
        (ph,) = placeholders["audio"]
        assert (ph.start_idx, ph.length) == (0, 1)

    def test_silent_clip_among_speech_clips(self, monkeypatch):
        proc, items = self._proc(monkeypatch, count=2, text="")
        new_ids, placeholders = self._apply_uncached(
            proc, items, proc_mod.AUDIO_MARKER * 2
        )
        assert new_ids == [ord(proc_mod._EMPTY_TRANSCRIPT_TEXT)] * 2
        # Both items keep their own placeholder; neither collapses into the other.
        assert len(placeholders["audio"]) == 2
        assert [p.length for p in placeholders["audio"]] == [1, 1]

    def test_two_clips_each_get_their_own_placeholder(self, monkeypatch):
        proc, items = self._proc(monkeypatch, count=2)
        new_ids, placeholders = self._apply_uncached(
            proc, items, proc_mod.AUDIO_MARKER * 2
        )
        assert new_ids == _TRANSCRIPT_IDS * 2
        # One placeholder per audio item, or _validate_mm_placeholders raises.
        assert len(placeholders["audio"]) == 2


class TestClipCeiling:
    """get_supported_mm_limits publishes asr_max_audio_clips as the clip ceiling."""

    def test_ceiling_equals_configured_max(self):
        assert _make_info(asr_enabled=True).get_supported_mm_limits() == {"audio": 32}
        assert _make_info(
            asr_enabled=True, asr_max_audio_clips=1
        ).get_supported_mm_limits() == {"audio": 1}
        assert _make_info(
            asr_enabled=True, asr_max_audio_clips=8
        ).get_supported_mm_limits() == {"audio": 8}

    def test_per_item_bound_never_exceeds_context(self):
        info = _make_info(asr_enabled=True, asr_max_audio_clips=32)
        seq_len = 4096
        for count in (1, 2, 8, 32):
            bound = info.get_mm_max_tokens_per_item(seq_len, {"audio": count})["audio"]
            assert bound == seq_len // count
            assert bound <= seq_len


_DELEGATED = object()


class TestMarkerSpoofingRejected:
    """The reserved marker must not be mintable from either untrusted side.

    ``<|audio|>`` is a registered special token, so it tokenizes to the real
    marker wherever it appears. vLLM pairs markers with audio items positionally
    and stops once every item is matched, leaving extras in the prompt verbatim,
    so a spoofed marker silently relocates the transcript while vLLM's own
    placeholder validation still sees matching counts and passes.
    """

    def _items(self, count):
        from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems

        clips = [np.zeros(1600, dtype=np.float32) for _ in range(count)]
        return MultiModalDataItems({"audio": AudioProcessorItems(clips)})

    def _proc(self, monkeypatch, *, control_ids=None):
        info = _make_info(
            asr_enabled=True,
            asr_model_id="w",
            adapter_token_ids=list(control_ids or []),
        )
        proc = object.__new__(GraniteSwitchASRMultiModalProcessor)
        proc.info = info
        info.get_tokenizer = lambda: _MarkerTokenizer()
        return proc

    def _apply(self, monkeypatch, proc, prompt, item_count):
        """Drive the real ``apply()`` override with the base call stubbed out.

        Stubbing the base lets the override's own behaviour be observed:
        ``_DELEGATED`` back means validation passed and it handed off.
        """
        from vllm.multimodal.processing import BaseMultiModalProcessor

        monkeypatch.setattr(
            BaseMultiModalProcessor,
            "apply",
            lambda self, *a, **k: _DELEGATED,
            raising=False,
        )
        inputs = SimpleNamespace(prompt=prompt, mm_data_items=self._items(item_count))
        return proc.apply(inputs)

    # ---- the marker injected via user text ----------------------------------

    def test_marker_injected_in_text_is_rejected(self, monkeypatch):
        """A user typing the marker adds a second one for a single clip."""
        proc = self._proc(monkeypatch)
        spoofed = f"{proc_mod.AUDIO_MARKER} hi {proc_mod.AUDIO_MARKER} what was said?"

        with pytest.raises(ValueError, match="marker") as exc:
            self._apply(monkeypatch, proc, spoofed, item_count=1)

        assert "2" in str(exc.value) and "1" in str(exc.value)

    def test_marker_with_no_audio_at_all_is_rejected(self, monkeypatch):
        """Text-only prompt spelling the marker — the shape behind CVE-2026-44222."""
        proc = self._proc(monkeypatch)

        with pytest.raises(ValueError, match="marker"):
            self._apply(monkeypatch, proc, proc_mod.AUDIO_MARKER, item_count=0)

    def test_token_id_prompt_is_counted_too(self, monkeypatch):
        """Callers may pass token ids; the count must not silently read zero."""
        proc = self._proc(monkeypatch)

        with pytest.raises(ValueError, match="marker"):
            self._apply(monkeypatch, proc, [_MARKER_ID, _MARKER_ID], item_count=1)

    def test_matching_counts_are_accepted(self, monkeypatch):
        """Negative control: the guard must not reject legitimate requests."""
        proc = self._proc(monkeypatch)

        assert (
            self._apply(
                monkeypatch,
                proc,
                f"{proc_mod.AUDIO_MARKER} what was said?",
                item_count=1,
            )
            is _DELEGATED
        )

    def test_two_clips_two_markers_accepted(self, monkeypatch):
        proc = self._proc(monkeypatch)
        prompt = proc_mod.AUDIO_MARKER * 2 + " compare them"

        assert self._apply(monkeypatch, proc, prompt, item_count=2) is _DELEGATED

    # ---- the marker injected via the transcript -----------------------------

    def test_marker_injected_via_transcript_is_rejected(self, monkeypatch):
        """ASR output containing the marker must not reach the prompt.

        ``encode(add_special_tokens=False)`` only suppresses *added* BOS/EOS, so a
        marker string inside the transcript still becomes the genuine marker id.
        """
        info = _make_info(asr_enabled=True, asr_model_id="w")
        proc = _make_processor_transcribing(
            info,
            monkeypatch,
            f"and then {proc_mod.AUDIO_MARKER} happened",
            ids_for=lambda t: [1],
        )
        info.get_tokenizer = lambda: _MarkerTokenizer()

        with pytest.raises(ValueError, match="reserved control token"):
            proc._transcribe(np.zeros(1600, dtype=np.float32))

    def test_adapter_control_token_via_transcript_is_rejected(self, monkeypatch):
        """The routing risk: the switch reads raw input_ids.

        A control token arriving from audio content would select an adapter, so
        transcripts carrying one are refused.
        """
        control_id = ord("Z")
        info = _make_info(
            asr_enabled=True, asr_model_id="w", adapter_token_ids=[control_id]
        )
        proc = _make_processor_transcribing(
            info, monkeypatch, "Z", ids_for=lambda t: [control_id]
        )
        info.get_tokenizer = lambda: _MarkerTokenizer()

        with pytest.raises(ValueError, match="reserved control token"):
            proc._transcribe(np.zeros(1600, dtype=np.float32))

    def test_clean_transcript_is_unaffected(self, monkeypatch):
        """Negative control: ordinary transcripts still pass through."""
        info = _make_info(
            asr_enabled=True, asr_model_id="w", adapter_token_ids=[_MARKER_ID + 1]
        )
        proc = _make_processor_transcribing(
            info, monkeypatch, "hello world", ids_for=lambda t: list(_TRANSCRIPT_IDS)
        )
        info.get_tokenizer = lambda: _MarkerTokenizer()

        assert proc._transcribe(np.zeros(1600, dtype=np.float32)) == _TRANSCRIPT_IDS
