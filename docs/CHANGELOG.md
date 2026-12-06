# Changelog

## 0.1.2 (2026-12)

### New

- **vLLM 0.31 and 0.32 support.** The `vllm` extra now accepts vLLM 0.26 through 0.32.
- **`/v1/systemone` decisions.** On vLLM 0.32, decision adapters are served on vLLM's
  structured-decisions endpoint, `/v1/systemone`. Compose with
  `--decision-adapter NAME`, or enable it on an existing checkpoint with
  `python -m granite_switch.composer.decision_config`. See
  [DECISION_ADAPTERS.md](DECISION_ADAPTERS.md).
- **Probe adapters.** Adapter libraries can declare `kind: probe` classifier slots.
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
