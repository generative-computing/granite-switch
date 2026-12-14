# Changelog

## Unreleased

### New

- **vLLM 0.33, 0.34 and 0.35 support.** The `vllm` extra now accepts vLLM 0.26 through 0.35.
- **Decision adapters on `/v1/systemone` and `/v1/decisions` for vLLM 0.33-0.35.** vLLM 0.33
  moved the structured-decisions modules to `vllm.entrypoints.openai.decisions` and added the
  OpenAI Decisions API (`/v1/decisions`); the decision strategy now registers from either
  package, so decision adapters are served on every line from 0.32, and on both routes from
  0.33. `/v1/decisions` reports the engine's prefix-cache counters in its `usage`. See
  `docs/DECISION_ADAPTERS.md`.

## 0.1.2 (2026-12)

### New

- **vLLM 0.31 and 0.32 support.** The `vllm` extra now accepts vLLM 0.26 through 0.32.
- **`/v1/systemone` structured decisions (vLLM 0.32).** Any embedded adapter that answers
  a labelled question with a single token, such as the Granite Switch decision adapter, can
  be served on vLLM's `/v1/systemone` endpoint. Declare how it is asked in a `decision:`
  block in its `io.yaml`, then compose with `--decision-adapter NAME`, or enable it on an
  existing checkpoint with `python -m granite_switch.composer.decision_config`. See
  [DECISION_ADAPTERS.md](DECISION_ADAPTERS.md).
- **Activation probe slots.** An adapter library can declare `kind: probe` slots: a
  lightweight classifier head, fired by a control token, that answers with a label word.
  See [Activation Probe Slots](../tutorials/guides/activation_probe_slots.md).
- **Pinned and bundled ASR.** Composed checkpoints now record the ASR model and its
  revision. `--asr-revision` pins a specific revision, and `--bundle-asr` ships the ASR
  weights inside the checkpoint, for serving without Hub access.
- **`history_adapters` chat-template option** keeps Shadow Residual control tokens in
  earlier turns.

### Fixed

- granite-4.1-30b no longer crashes (CUDA illegal memory access) on prompts longer than
  about 32k tokens.
- Granite 4.2 under vLLM's OpenAI content format: message content and assistant text next
  to tool calls now render correctly.

### Breaking changes

- **Audio checkpoints must name their ASR model.** A checkpoint with audio enabled and no
  `asr_model_id` no longer falls back to a default ASR; the server refuses to start and
  says how to fix it. Checkpoints composed with earlier versions are affected. Re-compose,
  or add to the checkpoint's `config.json`:

  ```json
  "asr_model_id": "ibm-granite/granite-speech-5.0-470m-turboctc",
  "asr_model_revision": "<commit>"
  ```

  To keep the transcription you had, use the revision you served before.
- **ASR API:** `transcribe`, `get_transcriber` and `ASRTranscriber` now require
  `model_id`. `DEFAULT_ASR_MODEL_ID` moved to `granite_switch.config`.
- **Composer API:** `discover_adapters_from_yaml` returns a `(adapters, probe_meta)` tuple
  instead of a list.
- **Composer CLI:**
  - A local directory passed to `--asr-model` now requires `--bundle-asr`.
  - Composing on a Granite 4.2 base with a chat template the composer does not recognise is
    now an error, instead of producing a checkpoint without audio or content handling.

### Dependencies

- New: `jinja2>=3.1`.
- `vllm` extra: `>=0.26.0,<0.33.0`.

### Compatibility

- Checkpoints composed with 0.1.1 keep working with 0.1.2, except audio (see Breaking
  changes).
- Checkpoints composed with 0.1.2 need granite-switch 0.1.2 or later.
