# SPDX-License-Identifier: Apache-2.0
"""Speech-to-text backend for the audio cascade.

Wraps a HuggingFace ASR pipeline. Free of any vLLM import so it unit-tests on
CPU. The model loads lazily and is cached per (model_id, revision, device,
dtype, pipeline_kwargs, no_speech_markers), so a process loads each ASR model
at most once.

There is no default model here: the checkpoint config names it (the composer
writes config.DEFAULT_ASR_MODEL_ID and its pinned revision), and ``model_id``
may be a Hub id or a local directory (bundled weights).

Device defaults to CUDA (the default CTC encoder is small and GPU-bound work is
what makes it fast); dtype follows the device unless a checkpoint sets
``asr_dtype``. See docs/AUDIO.md.
"""

from __future__ import annotations

import functools
import os
import posixpath
import re
import subprocess
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Union

import numpy as np

from granite_switch.config import (
    DEFAULT_ASR_MODEL_ID,
    DEFAULT_ASR_MODEL_REVISION,
    normalize_asr_no_speech_markers,
)

# Call-time chunk window handed to a *generative* (seq2seq) pipeline, which has a
# fixed input window and stitches its own chunks from timestamps. Never handed to
# a CTC pipeline: chunked CTC rescales stride by config.inputs_to_logits_ratio,
# which the CTC default does not publish, so the pipeline would fall back to 1
# and trim every seam at the wrong offset. Long audio on a CTC backend goes
# through our own chunker instead (asr_self_chunks=False).
SEQ2SEQ_CHUNK_LENGTH_S = 30.0

# Longest clip the default CTC backend takes in one pass. Its block attention
# makes cost grow linearly with duration rather than quadratically, so a clip up
# to this length needs no splitting at all; past it, activation memory is the
# binding constraint and the caller's chunker takes over. Measured on CPU:
# ~1.4GB peak at 60s, ~2.3GB at 300s, ~3.5GB at 600s.
DEFAULT_CHUNK_LENGTH_S = 120.0

# Pipeline types that decode autoregressively, i.e. the ones the window above
# applies to. transformers sets pipeline.type at construction.
_CTC_PIPELINE_TYPES = frozenset({"ctc", "ctc_with_lm"})

ASR_DTYPE_AUTO = "auto"

# Keep in sync with config.ASR_DTYPES.
_ASR_DTYPE_NAMES = frozenset({"float16", "bfloat16", "float32"})
_ASR_DTYPE_ALIASES = {
    "fp16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "float": "float32",
}


def gpu_is_exclusive_process() -> bool:
    """True if any visible GPU is in the ``Exclusive_Process`` compute mode.

    Queried through ``nvidia-smi`` on purpose: it must NOT create a CUDA context
    in the calling process. That is the whole point of the caller
    (:func:`resolve_driver_device`) -- under ``Exclusive_Process`` only one
    process may hold a device's primary context, and in vLLM serving the audio
    multimodal preprocessing runs in the *driver* process while the ``EngineCore``
    subprocess already owns the device. A ``torch.cuda`` probe here would create
    exactly the parent context we are trying to avoid.

    Honours ``CUDA_VISIBLE_DEVICES`` so a partitioned host is read correctly, and
    is conservative: any error (no ``nvidia-smi``, no GPU, parse failure) returns
    False, leaving the requested device unchanged.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,compute_mode", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except Exception:
        return False

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = (
        {v.strip() for v in visible.split(",") if v.strip() != ""}
        if visible is not None
        else None
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        index, mode = parts
        if allowed is not None and index not in allowed:
            continue
        if mode == "Exclusive_Process":
            return True
    return False


def resolve_driver_device(device: str) -> str:
    """Device for an ASR transcriber that runs in the vLLM *driver* process.

    ``"cuda"`` is downgraded to ``"cpu"`` when a visible GPU is in
    ``Exclusive_Process`` mode: there the driver cannot acquire a second context
    on the device the ``EngineCore`` subprocess already holds, so loading the ASR
    model onto CUDA in the driver dies with ``cudaErrorDevicesUnavailable`` (and
    leaks a partial parent context). The ASR encoder is small and runs on short
    clips, so CPU in the driver is the correct, working fallback. Any explicit
    non-``"cuda"`` device, and the normal ``Default`` compute mode, pass through
    unchanged.
    """
    if device == "cuda" and gpu_is_exclusive_process():
        return "cpu"
    return device


def _resolve_torch_dtype(dtype: str | None, device: str) -> Any:
    """Resolve an ``asr_dtype`` name to a ``torch.dtype``.

    None/"auto" derives it from the device: bfloat16 on CUDA, float32 elsewhere
    (CPU half precision is slow and partly unimplemented). bfloat16 because it is
    the default checkpoint's own dtype, so no conversion is implied, and because
    it keeps float32's exponent range — the safer default for an encoder carrying
    BatchNorm in every conv block. float16 is not rejected here: measured on an
    A100 (torch 2.10 / transformers 5.16) it loads and transcribes correctly, so
    it remains available as an explicit override. Name a dtype to override.
    """
    import torch

    name = str(dtype or ASR_DTYPE_AUTO).lower()
    name = _ASR_DTYPE_ALIASES.get(name, name)
    if name == ASR_DTYPE_AUTO:
        on_cuda = isinstance(device, str) and device.startswith("cuda")
        return torch.bfloat16 if on_cuda else torch.float32
    if name not in _ASR_DTYPE_NAMES:
        raise ValueError(
            f"Unsupported asr_dtype {dtype!r}. Expected {ASR_DTYPE_AUTO!r} (or "
            f"None) to derive it from the device, or one of: "
            f"{', '.join(sorted(_ASR_DTYPE_NAMES))}."
        )
    return getattr(torch, name)


def _unsupported_architecture_error(model_id: str, exc: Exception) -> Exception:
    """Turn transformers' generic "unrecognized architecture" into a fix.

    The default CTC model's architecture landed in transformers 5.16 (which the
    ``audio`` extra requires), so an install below that reports only that it does
    not know ``granite_speech5_ctc`` — with a suggestion (trust_remote_code) that
    does not apply, since the checkpoint carries no auto_map. Anything else is
    re-raised untouched.
    """
    if "does not recognize this architecture" not in str(exc):
        return exc
    import transformers

    return ImportError(
        f"transformers {transformers.__version__} cannot load the ASR model "
        f"{model_id!r}: its architecture requires transformers>=5.16, which the "
        f"'audio' extra pins. Install it (uv sync --extra vllm --extra audio, or "
        f"pip install 'transformers>=5.16'), or point the checkpoint at a model "
        f"your version supports via asr_model_id (see docs/AUDIO.md)."
    )


def _bundle_subdir(asr_bundled_path: str) -> str:
    """``asr_bundled_path`` as a normalized subdirectory of the checkpoint.

    One spelling serves both the Hub fetch pattern and the on-disk path, and
    the value comes from a config that may have been downloaded, so it must
    not reach outside the checkpoint: absolute paths and ``..`` are refused.
    """
    subdir = posixpath.normpath(asr_bundled_path.replace("\\", "/"))
    if posixpath.isabs(subdir) or subdir == "." or subdir.split("/")[0] == "..":
        raise ValueError(
            f"asr_bundled_path={asr_bundled_path!r} must be a subdirectory of "
            f"the checkpoint (compose with --bundle-asr writes 'asr')."
        )
    return subdir


@functools.cache
def resolve_asr_source(
    asr_model_id: str | None,
    asr_model_revision: str | None,
    asr_bundled_path: str | None,
    checkpoint: str | None,
    checkpoint_revision: str | None = None,
) -> tuple[str, str | None]:
    """Return ``(model, revision)`` for the ASR pipeline from checkpoint config.

    Bundled weights win: ``asr_bundled_path`` (relative to the checkpoint) loads
    from disk with no revision. ``checkpoint`` is the served model, a local
    directory or a Hub repo id; for a repo id only the bundle subfolder is
    fetched, which honours ``HF_HUB_OFFLINE`` and so resolves from the cache in
    an airgapped deployment. Otherwise ``asr_model_id`` loads at
    ``asr_model_revision``. There is no default: an audio checkpoint that names
    neither is rejected, so the config always shows which ASR it runs.

    Memoized (every transcription resolves it); a failure is not cached.
    """
    if asr_bundled_path:
        if not checkpoint:
            raise ValueError(
                f"asr_bundled_path={asr_bundled_path!r} is set but the checkpoint "
                f"location is unknown, so the bundled ASR cannot be found."
            )
        subdir = _bundle_subdir(asr_bundled_path)
        if os.path.isdir(checkpoint):
            root = checkpoint
        else:
            from huggingface_hub import snapshot_download

            root = snapshot_download(
                checkpoint,
                revision=checkpoint_revision,
                allow_patterns=[f"{subdir}/*"],
            )
        path = os.path.join(root, subdir)
        if not os.path.isfile(os.path.join(path, "config.json")):
            raise FileNotFoundError(
                f"Bundled ASR not found at {path!r} (asr_bundled_path="
                f"{asr_bundled_path!r}). Re-compose with --bundle-asr, or unset "
                f"asr_bundled_path to load asr_model_id from the Hub."
            )
        return path, None
    if not asr_model_id:
        raise ValueError(
            "This checkpoint has asr_enabled but no asr_model_id. Serving no "
            "longer falls back to a built-in ASR model; the config must name it. "
            "Re-compose with --enable-audio, or add to the checkpoint's "
            f'config.json: "asr_model_id": "{DEFAULT_ASR_MODEL_ID}", '
            f'"asr_model_revision": "{DEFAULT_ASR_MODEL_REVISION}". Checkpoints composed before granite-switch 0.1.2 '
            "need this. See docs/AUDIO.md."
        )
    return asr_model_id, asr_model_revision


_CHUNKING = None


def _load_chunking():
    """Load the pure chunking helpers, memoized.

    Uses the normal relative import in production (running inside the
    ``granite_switch.vllm.audio`` package). Falls back to a direct file-path load
    when this module is imported standalone (the CPU unit tests load ``asr.py`` by
    path to skip the vLLM-importing package ``__init__``).
    """
    global _CHUNKING
    if _CHUNKING is not None:
        return _CHUNKING
    try:
        from . import chunking as _chunking  # normal package import
    except ImportError:
        import importlib.util
        import pathlib

        path = pathlib.Path(__file__).with_name("chunking.py")
        spec = importlib.util.spec_from_file_location("gs_chunking", path)
        _chunking = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_chunking)
    _CHUNKING = _chunking
    return _CHUNKING


# Sample rate every supported ASR front-end expects.
_TARGET_SAMPLE_RATE = 16_000

# Audio item shapes vLLM may pass to a multimodal processor.
AudioInput = Union[
    np.ndarray,
    "list[float]",
    tuple[np.ndarray, int | float],
    "object",  # torch.Tensor — typed loosely to avoid importing torch here
]


class ASRTranscriber:
    """Lazily-loaded ASR model wrapper exposing :meth:`transcribe`.

    ``no_speech_markers`` follows the config's rule
    (:func:`~granite_switch.config.normalize_asr_no_speech_markers`): ``None``
    means the default ``("<|nospeech|>",)``, ``[]`` removes nothing, and
    anything but a list or tuple of non-empty strings raises ``ValueError``.
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        pipeline_kwargs: Mapping[str, Any] | None = None,
        dtype: str | None = None,
        revision: str | None = None,
        no_speech_markers: Sequence[str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.pipeline_kwargs: dict[str, Any] = dict(pipeline_kwargs or {})
        # Exact strings this ASR model emits for silence/non-speech. Removed per
        # window (see _strip_no_speech_markers); everything else is kept.
        self.no_speech_markers: tuple[str, ...] = normalize_asr_no_speech_markers(
            no_speech_markers
        )
        self._pipeline = None
        # Set by load(): whether the resolved backend decodes with CTC (no
        # generation, so no decode kwargs and no pipeline-level chunking).
        self._is_ctc = False
        self._load_lock = threading.Lock()

    def load(self) -> None:
        """Materialize the ASR pipeline if it has not been loaded yet."""
        if self._pipeline is not None:
            return
        with self._load_lock:
            if self._pipeline is not None:
                return
            # Lazy: keeps this module importable without transformers' audio stack.
            from transformers import pipeline

            kwargs: dict[str, Any] = {
                "task": "automatic-speech-recognition",
                "model": self.model_id,
                "device": self.device,
                "torch_dtype": _resolve_torch_dtype(self.dtype, self.device),
            }
            if self.revision is not None:
                kwargs["revision"] = self.revision
            # pipeline_kwargs last: a checkpoint may override any default above.
            kwargs.update(self.pipeline_kwargs)
            try:
                built = pipeline(**kwargs)
            except ValueError as exc:
                raise _unsupported_architecture_error(self.model_id, exc) from exc
            # transformers resolves .type from the model class; a CTC backend gets
            # no chunk window (see SEQ2SEQ_CHUNK_LENGTH_S) and no decode kwargs.
            self._is_ctc = getattr(built, "type", None) in _CTC_PIPELINE_TYPES
            self._pipeline = built

    def transcribe(
        self,
        audio: AudioInput,
        sampling_rate: int | None = None,
        generate_kwargs: Mapping[str, Any] | None = None,
        self_chunks: bool = False,
        chunk_length_s: float = DEFAULT_CHUNK_LENGTH_S,
        chunk_overlap_s: float = 5.0,
    ) -> str:
        """Transcribe one audio clip, stripped. Resampled to 16 kHz as needed.

        ``sampling_rate`` is required unless ``audio`` is an ``(array, rate)``
        tuple. ``generate_kwargs`` is passed only when non-empty and the backend
        generates, so CTC backends are unaffected.

        ``self_chunks=False`` (the default, matching the CTC default model) routes
        the waveform through :mod:`.chunking`: a clip at or under
        ``chunk_length_s`` is one segment and reaches the backend whole, and only
        a longer clip is split into overlapping windows and merged. Set
        ``self_chunks=True`` for a backend that stitches its own windows from
        timestamps (Whisper) or to feed an arbitrarily long clip to a CTC backend
        in a single pass.
        """
        samples, sr = _coerce_audio(audio, sampling_rate)
        samples = _to_mono_float32(samples)
        samples = _resample(samples, sr, _TARGET_SAMPLE_RATE)

        self.load()

        if self_chunks:
            return self._run_pipeline(samples, generate_kwargs)

        chunking = _load_chunking()
        segments = chunking.split_waveform(
            samples, _TARGET_SAMPLE_RATE, chunk_length_s, chunk_overlap_s
        )
        texts = [self._run_pipeline(seg, generate_kwargs) for seg in segments]
        return chunking.merge_transcripts(texts).strip()

    def _run_pipeline(
        self,
        samples: np.ndarray,
        generate_kwargs: Mapping[str, Any] | None = None,
    ) -> str:
        """Run the loaded pipeline over an already-resampled mono waveform.

        A generative backend gets ``chunk_length_s`` so it stitches its own
        windows from timestamps (a seq2seq encoder has a fixed input window and
        would otherwise silently truncate). A CTC backend gets neither that nor
        ``generate_kwargs``: it consumes the whole waveform in one pass, and the
        caller bounds the waveform's length instead (``asr_self_chunks=False``).
        A window supplied in ``pipeline_kwargs`` is already bound into the
        pipeline, so it is not repeated here.
        """
        call_kwargs: dict[str, Any] = {}
        if generate_kwargs and not self._is_ctc:
            call_kwargs["generate_kwargs"] = dict(generate_kwargs)
        if not self._is_ctc and "chunk_length_s" not in self.pipeline_kwargs:
            call_kwargs["chunk_length_s"] = SEQ2SEQ_CHUNK_LENGTH_S
        result = self._pipeline(
            {"raw": samples, "sampling_rate": _TARGET_SAMPLE_RATE},
            **call_kwargs,
        )
        text = result["text"] if isinstance(result, dict) else str(result)
        # Per window, so merge_transcripts never sees a marker (nor matches its
        # seam overlap on one).
        return _strip_no_speech_markers(text, self.no_speech_markers)


def _strip_no_speech_markers(text: str, markers: Sequence[str]) -> str:
    """Remove every occurrence of each no-speech marker.

    A marker can stand alone (silence), repeat, or sit next to real words, so a
    whole-transcript equality check is not enough. Only the configured exact
    strings are removed: other tags (timings, emotions, language) pass through.
    Each run of markers, with the spaces and tabs around it, becomes one space;
    all other spacing, newlines included, is kept. The result is stripped.

    One regex pass, longest marker first: where one marker contains another
    (``"speech"`` in ``"<|nospeech|>"``), the longer one is matched whole
    instead of being broken by the shorter one.
    """
    if not markers:
        return text.strip()
    alt = "|".join(map(re.escape, sorted(set(markers), key=len, reverse=True)))
    run = rf"[ \t]*(?:{alt})(?:[ \t]*(?:{alt}))*[ \t]*"
    return re.sub(run, " ", text).strip()


# ── Module-level cache + convenience function ────────────────────────────────

# Keyed on what changes the constructed pipeline. generate_kwargs are excluded:
# they apply per transcribe() call, so one cached pipeline serves every language.
_TRANSCRIBERS: dict[tuple, ASRTranscriber] = {}
_CACHE_LOCK = threading.Lock()


# Allowlisted so a client cannot inject arbitrary generation options; everything
# else is fixed by the checkpoint in config.asr_generate_kwargs.
DEFAULT_ALLOWED_REQUEST_GENERATE_KEYS = frozenset({"language", "task"})


def resolve_generate_kwargs(
    config_defaults: Mapping[str, Any] | None,
    request: Mapping[str, Any] | None = None,
    allowed_keys: frozenset[str] = DEFAULT_ALLOWED_REQUEST_GENERATE_KEYS,
) -> dict[str, Any]:
    """Merge config-default decode kwargs with allowlisted per-request overrides.

    ``request`` is vLLM's ``mm_processor_kwargs``: a top-level ``language`` or a
    nested ``asr_generate_kwargs`` may override the defaults, but only for keys
    in ``allowed_keys``. Request values win, so one model serves many languages.
    """
    merged: dict[str, Any] = dict(config_defaults or {})
    if isinstance(request, Mapping):
        nested = request.get("asr_generate_kwargs")
        if isinstance(nested, Mapping):
            merged.update({k: v for k, v in nested.items() if k in allowed_keys})
        language = request.get("language")
        if language is not None:
            merged["language"] = language
    return merged


def _freeze(value: Any) -> Any:
    """Recursively convert dicts/lists into a hashable, order-stable form."""
    if isinstance(value, Mapping):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def get_transcriber(
    model_id: str,
    device: str = "cuda",
    pipeline_kwargs: Mapping[str, Any] | None = None,
    dtype: str | None = None,
    revision: str | None = None,
    no_speech_markers: Sequence[str] | None = None,
) -> ASRTranscriber:
    """Return a process-wide cached :class:`ASRTranscriber`.

    Cached per ``(model_id, revision, device, dtype, pipeline_kwargs,
    no_speech_markers)``. ``no_speech_markers`` is normalized first, as in
    :class:`ASRTranscriber`, so ``None`` and the default share an entry.
    """
    if not model_id:
        raise ValueError("get_transcriber requires a model_id")
    no_speech_markers = normalize_asr_no_speech_markers(no_speech_markers)
    key = (
        model_id,
        revision,
        device,
        dtype,
        _freeze(pipeline_kwargs or {}),
        no_speech_markers,
    )
    transcriber = _TRANSCRIBERS.get(key)
    if transcriber is None:
        with _CACHE_LOCK:
            transcriber = _TRANSCRIBERS.get(key)
            if transcriber is None:
                transcriber = ASRTranscriber(
                    model_id=model_id,
                    device=device,
                    pipeline_kwargs=pipeline_kwargs,
                    dtype=dtype,
                    revision=revision,
                    no_speech_markers=no_speech_markers,
                )
                _TRANSCRIBERS[key] = transcriber
    return transcriber


def transcribe(
    audio: AudioInput,
    sampling_rate: int | None = None,
    *,
    model_id: str,
    revision: str | None = None,
    device: str = "cuda",
    pipeline_kwargs: Mapping[str, Any] | None = None,
    dtype: str | None = None,
    no_speech_markers: Sequence[str] | None = None,
    generate_kwargs: Mapping[str, Any] | None = None,
    self_chunks: bool = False,
    chunk_length_s: float = DEFAULT_CHUNK_LENGTH_S,
    chunk_overlap_s: float = 5.0,
) -> str:
    """Convenience wrapper: transcribe with the cached transcriber for the args.

    ``no_speech_markers``: ``None`` means the default ``("<|nospeech|>",)``,
    ``[]`` removes nothing (see :class:`ASRTranscriber`).
    """
    return get_transcriber(
        model_id=model_id,
        device=device,
        pipeline_kwargs=pipeline_kwargs,
        dtype=dtype,
        revision=revision,
        no_speech_markers=no_speech_markers,
    ).transcribe(
        audio,
        sampling_rate,
        generate_kwargs=generate_kwargs,
        self_chunks=self_chunks,
        chunk_length_s=chunk_length_s,
        chunk_overlap_s=chunk_overlap_s,
    )


# ── Audio coercion helpers ───────────────────────────────────────────────────


def _coerce_audio(
    audio: AudioInput,
    sampling_rate: int | None,
) -> tuple[np.ndarray, int]:
    """Normalize the various accepted audio shapes to ``(np.ndarray, sr)``."""
    # (array, sampling_rate) tuple — vLLM's AudioItem form.
    if isinstance(audio, tuple):
        if len(audio) != 2:
            raise ValueError(
                f"Tuple audio input must be (array, sampling_rate); got "
                f"length {len(audio)}."
            )
        array, sr = audio
        return _as_numpy(array), int(sr)

    if sampling_rate is None:
        raise ValueError(
            "sampling_rate is required when audio is not an "
            "(array, sampling_rate) tuple."
        )
    return _as_numpy(audio), int(sampling_rate)


def _as_numpy(array: object) -> np.ndarray:
    """Convert a numpy array, list, or torch tensor to a numpy array."""
    if isinstance(array, np.ndarray):
        return array
    # torch.Tensor without importing torch at module load.
    if hasattr(array, "detach") and hasattr(array, "cpu"):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    """Downmix to mono and cast to float32."""
    if samples.ndim > 1:
        # Average across channels. Assume the smaller axis is channels.
        channel_axis = int(np.argmin(samples.shape))
        samples = samples.mean(axis=channel_axis)
    return samples.astype(np.float32, copy=False)


def _resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample to ``target_sr`` Hz via vLLM's ``AudioResampler``. No-op at target."""
    if orig_sr == target_sr:
        return samples
    # Local import so the module's other helpers still load without vLLM.
    from vllm.multimodal.audio import AudioResampler

    return AudioResampler(target_sr=target_sr).resample(samples, orig_sr=orig_sr)
