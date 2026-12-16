# SPDX-License-Identifier: Apache-2.0
"""GPU checks for the default CTC ASR backend (Granite Speech 5.0 TurboCTC).

Exercises the real model through our own :class:`ASRTranscriber`, so it covers
the path a served checkpoint takes rather than transformers in isolation: the
default device, the dtype auto-resolution, the CTC classification that suppresses
pipeline chunking and decode kwargs, and the window that decides whether a clip
reaches the model whole or through our chunker. Loads the model at the revision
the composer pins (config.DEFAULT_ASR_MODEL_REVISION).

Transcript text is deliberately not asserted: that is model quality, which these
tests do not own (the Hub release of this model changed its casing and
punctuation once already). They check that each path runs without raising.

Release tier: the only test that downloads and runs the real default ASR
(~1GB); every other audio test uses tests/shared/tiny_asr.py. It guards what a
fake cannot: that the pinned model still loads and runs with our dependency
versions. Run with `pytest -m "release and not deep"` (`/gpu-test-release`).
"""

import importlib.util
import pathlib
import wave

import numpy as np
import pytest

from granite_switch.config import DEFAULT_ASR_MODEL_ID, DEFAULT_ASR_MODEL_REVISION

pytestmark = [
    pytest.mark.audio,
    pytest.mark.slow,
    pytest.mark.requires_model,
    pytest.mark.gpu,
    pytest.mark.release,
]

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires a CUDA GPU", allow_module_level=True)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# Load asr.py by path, as the CPU unit tests do: it has no vLLM dependency of its
# own, and the package __init__ above it imports vLLM.
_spec = importlib.util.spec_from_file_location(
    "gs_asr_ctc_gpu", _REPO_ROOT / "src/granite_switch/vllm/audio/asr.py"
)
asr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asr)


def _test_clip():
    """The committed test waveform as float32 mono, plus its sample rate."""
    with wave.open(str(_REPO_ROOT / "tests/audio/test1.wav")) as handle:
        sample_rate, frames = (
            handle.getframerate(),
            handle.readframes(handle.getnframes()),
        )
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate


@pytest.fixture(scope="module")
def transcriber():
    """The default model on CUDA with the default (auto -> bfloat16) dtype."""
    instance = asr.ASRTranscriber(
        model_id=DEFAULT_ASR_MODEL_ID,
        revision=DEFAULT_ASR_MODEL_REVISION,
        device="cuda",
    )
    instance.load()
    return instance


def test_auto_dtype_on_cuda_is_bfloat16():
    assert asr._resolve_torch_dtype(None, "cuda") is torch.bfloat16


def test_backend_is_detected_as_ctc(transcriber):
    # Drives everything else: a CTC pipeline takes neither a chunk window nor
    # decode kwargs, and misclassifying it would surface as a TypeError per call.
    assert transcriber._is_ctc is True


def test_decode_kwargs_are_dropped_not_forwarded(transcriber):
    samples, sample_rate = _test_clip()
    # `language` is what a client may send via mm_processor_kwargs. A CTC backend
    # has no generate() to take it, so it must be dropped rather than forwarded,
    # which would raise a TypeError.
    text = transcriber.transcribe(
        samples, sampling_rate=sample_rate, generate_kwargs={"language": "fr"}
    )
    assert isinstance(text, str)


def test_float16_override_runs():
    """float16 is an available override, not a failure mode.

    The default resolves to bfloat16 on CUDA because that is the checkpoint's own
    dtype and it keeps float32's exponent range next to this encoder's BatchNorm
    layers. An earlier version of this test asserted float16 *raised*; measured on
    an A100 (torch 2.10 / transformers 5.16) it does not, so what is worth
    guarding is that the override keeps loading and running.
    """
    samples, sample_rate = _test_clip()
    half = asr.ASRTranscriber(
        model_id=DEFAULT_ASR_MODEL_ID,
        revision=DEFAULT_ASR_MODEL_REVISION,
        device="cuda",
        dtype="float16",
    )
    assert isinstance(half.transcribe(samples, sampling_rate=sample_rate), str)


def _tile_to_seconds(samples, sample_rate, seconds):
    reps = int(np.ceil(seconds * sample_rate / len(samples)))
    return np.tile(samples, reps)[: int(seconds * sample_rate)]


@pytest.mark.parametrize(
    "seconds,expected_calls",
    [
        # At/under the window the clip must reach the model in one piece; past it
        # our chunker splits, since the pipeline's own CTC chunking mis-trims
        # seams for a model that publishes no inputs_to_logits_ratio.
        (int(asr.DEFAULT_CHUNK_LENGTH_S) - 20, 1),
        (int(asr.DEFAULT_CHUNK_LENGTH_S) * 2, None),
    ],
)
def test_window_decides_single_pass_vs_chunked(transcriber, seconds, expected_calls):
    samples, sample_rate = _test_clip()
    audio = _tile_to_seconds(samples, sample_rate, seconds)

    calls: list[float] = []
    inner = transcriber._run_pipeline

    def counting(segment, generate_kwargs=None):
        calls.append(len(segment) / asr._TARGET_SAMPLE_RATE)
        return inner(segment, generate_kwargs)

    transcriber._run_pipeline = counting
    try:
        transcriber.transcribe(audio, sampling_rate=sample_rate)
    finally:
        transcriber._run_pipeline = inner

    print(f"{seconds}s -> {len(calls)} call(s) {[round(c) for c in calls]}")
    if expected_calls is None:
        assert len(calls) > 1
        assert max(calls) <= asr.DEFAULT_CHUNK_LENGTH_S + 1
    else:
        assert len(calls) == expected_calls
