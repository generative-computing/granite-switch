# Changelog

All notable changes to the `granite-switch` package on PyPI. Releases before 0.1.2 have no
entries here; see the git history.

## 0.1.2 (2026-12)

### Highlights

- **vLLM 0.31 and 0.32.** The `vllm` extra now accepts any line from 0.26 to 0.32
  (`vllm>=0.26.0,<0.33.0`). CI tests the two ends of the range, 0.26 and 0.32. (#151)
- **Native `/v1/systemone` structured decisions.** vLLM 0.32's structured-decisions API
  serves Granite Switch decision adapters directly, through a new
  `register_structured_decisions` plugin entry point that installs with the package. This
  replaces the out-of-tree systemone endpoint plugin that decision serving needed before.
  An adapter declares how it is asked in a `decision:` block in its `io.yaml`. Compose with
  `--decision-adapter NAME`, or stamp an existing checkpoint with
  `python -m granite_switch.composer.decision_config`. vLLM 0.32 only: on earlier lines
  registration does nothing, and on 0.33 and later it logs a warning. See
  [DECISION_ADAPTERS.md](DECISION_ADAPTERS.md). (#162)
- **Classifier (probe) slots.** A new `kind: probe` adapter type, with config fields
  `adapter_kinds`, `probe_label_token_ids` and `probe_read_layers`. (#134)
- **Pinned and bundled ASR.** Compose now writes `asr_model_id` and `asr_model_revision`
  into the checkpoint, so the config always names the ASR it runs. New flags:
  `--asr-revision`, and `--bundle-asr` to ship the ASR weights inside the checkpoint for
  airgapped serving (it implies `--enable-audio`). (#164)
- **`history_adapters` chat-template option** keeps Shadow Residual control tokens in the
  conversation history. (#154)

### Fixes

- Granite 4.2 (ChatML) under vLLM's `openai` content format: content-part lists no longer
  render as a Python repr, and assistant text next to tool calls is no longer dropped. (#150)
- Audio: vLLM 0.31+ `_call_hf_processor` signature detection. (#151)
- SWITCH LoRA kernel: 64-bit index offsets. Fixes a CUDA illegal memory access on
  granite-4.1-30b for forwards longer than about 32.8k tokens. (#161)
- `granite_switch.vllm.__version__` now reports the installed version. It was hardcoded
  to `0.1.0`.

### Breaking changes

- **Audio checkpoints must name their ASR model.** Serving no longer falls back to a
  built-in ASR when `asr_enabled` is true and `asr_model_id` is null; it refuses to start
  and names the fix. This affects checkpoints composed before 0.1.2. To migrate, re-compose
  with `--enable-audio`, or add both fields to the checkpoint's `config.json`:

  ```json
  "asr_model_id": "ibm-granite/granite-speech-5.0-470m-turboctc",
  "asr_model_revision": "<commit>"
  ```

  Use the commit you served before. The package default (`DEFAULT_ASR_MODEL_REVISION` in
  `granite_switch.config`, `947f59a`) is TurboCTC's English-only release.
- **ASR Python API:** `ASRTranscriber`, `get_transcriber` and `transcribe` now require
  `model_id` (no default) and accept `revision`. `DEFAULT_ASR_MODEL_ID` moved to
  `granite_switch.config`.
- **Composer API:** `discover_adapters_from_yaml` returns a `(found, probe_meta)` tuple
  instead of a list. (#134)
- **Composer:** composing with a Granite 4.2 ChatML template it does not recognise now
  raises an error, where it used to skip the content flattening or audio injection
  silently. (#150)
- **Composer CLI:** a local-directory `--asr-model` now requires `--bundle-asr`.
- **Dependency groups (contributors only):** `vllm27`, `vllm30`, `dev-vllm27` and
  `dev-vllm30` are removed. Use `vllm26` / `vllm32`, or `dev` / `dev-latest`.

### Dependencies

- New: `jinja2>=3.1`.
- `vllm` extra: `>=0.26.0,<0.33.0` (was `<0.31.0`).
- Unchanged: Python 3.11–3.13, `transformers>=5.16,<=5.17.0`.

### Compatibility

- Checkpoints composed with 0.1.1 without audio load and behave the same under 0.1.2.
  `/v1/systemone` works on them only after the decision stamp; without it the endpoint
  returns an error that names the stamp command.
- Under 0.1.1, checkpoints composed with 0.1.2 that use probe slots load incorrectly
  without any error: the probes run as LoRA. 0.1.1 also ignores `asr_model_revision` and
  `asr_bundled_path`. Use 0.1.2 or later for checkpoints composed with 0.1.2.
