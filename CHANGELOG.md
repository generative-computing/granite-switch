# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project uses [semantic versioning](https://semver.org/).

---

## [Unreleased]

### Added

- **`asr_no_speech_markers` config field and `--asr-no-speech-marker` compose flag.**
  The exact strings the ASR model outputs for silence or non-speech are removed from
  the transcript before it reaches the prompt. The default is `["<|nospeech|>"]`;
  `[]` (or `--asr-no-speech-marker ""`) removes nothing. See docs/AUDIO.md,
  *No-speech markers*.
- **In-place adapter updates on a live vLLM server** (for RL weight sync). After the
  first load, a later `load_weights()` call (or `update_adapter_weights()`) copies
  new adapter weights into the memory the kernels already read, so CUDA graphs and
  torch.compile stay valid and outputs match a fresh load. Only the adapters named
  in the new `updatable_adapters` config field (settable with `--hf-overrides`) are
  written; they keep a place in every fused module, even where their weights start
  at zero. Rows of other adapters must arrive as zeros or their current values, and
  are skipped. vLLM's weight-transfer cycle isn't tested with this yet. See
  docs/IN_PLACE_ADAPTER_UPDATES.md.

### Fixed

- **An ASR no-speech marker no longer reaches the LLM prompt as user text** (#165). The
  multilingual release of the default ASR model outputs `<|nospeech|>` for silence or
  noise, and the LLM got that string as if the user had said it. Fixed by default,
  including for checkpoints composed with 0.1.2.

## [0.1.2] — 2026-12-15

### Breaking

- **Audio checkpoints must name their ASR model.** A checkpoint with audio enabled and no
  `asr_model_id` no longer falls back to a default ASR; the server refuses to start and
  says how to fix it. Checkpoints composed with earlier versions are affected. Re-compose,
  or add to the checkpoint's `config.json`:

  ```json
  "asr_model_id": "ibm-granite/granite-speech-5.0-470m-turboctc",
  "asr_model_revision": "<commit>"
  ```

  To keep the transcription you had, use the revision you served before. See
  docs/AUDIO.md, *Migrating a checkpoint composed before 0.1.2*.
- **Checkpoints composed with this release need this release to serve.** Older versions
  ignore the new ASR fields (and load the ASR unpinned from the Hub), and cannot load a
  checkpoint with a head.
- **ASR API:** `transcribe`, `get_transcriber` and `ASRTranscriber` now require
  `model_id`. `DEFAULT_ASR_MODEL_ID` moved from `granite_switch.vllm.audio` to
  `granite_switch.config`.
- **Composer API:** `discover_adapters_from_yaml` returns a `(adapters, head_meta)` tuple
  instead of a list.
- **Composer CLI:**
  - A local directory passed to `--asr-model` now requires `--bundle-asr`.
  - Composing on a Granite 4.2 base with a chat template the composer does not recognise
    is now an error, instead of producing a checkpoint without audio or content handling.
  - Composing an aLoRA whose invocation contains chat-template markup other than the user
    role header or the start of the assistant turn (for example the system header, part
    of a header, or a header followed by text) is now an error. Such an adapter used to
    compose and then activate at the generation prompt.

### Added

- **vLLM 0.31 and 0.32 support.** The `vllm` extra now accepts vLLM 0.26 through 0.32.
- **`/v1/systemone` structured decisions (vLLM 0.32).** Any embedded adapter that answers
  a labelled question with a single token, such as the Granite Switch decision adapter,
  can be served on vLLM's `/v1/systemone` endpoint. Declare how it is asked in a
  `decision:` block in its `io.yaml`, then compose with `--decision-adapter NAME`, or
  enable it on an existing checkpoint with
  `python -m granite_switch.composer.decision_config`. See
  [DECISION_ADAPTERS.md](docs/DECISION_ADAPTERS.md).
- **Shadow streams: heads next to adapters.** A checkpoint can now hold heads as well as
  LoRA adapters, each with its own control token. An adapter changes how the model
  writes. A head doesn't change the model: it reads the model's internal state at its
  control token and scores a few tokens you choose, such as `yes` and `no`. Its answer is
  a single token, the next one generated. Each adapter or head is a *shadow stream*,
  listed in `config.json` under `shadow_streams`.
  - **Built-in head, the activation probe:** a small trained classifier, for example "is
    this request harmful?". Add it to the compose manifest with `kind: probe`, its
    `labels` (the answer tokens; each label must be a single token) and, optionally, the
    decoder `layer` it reads. See the
    [activation probe guide](tutorials/guides/activation_probe_slots.md).
  - **Your own heads:** a new head type is a small Python class and its weights,
    registered through the `granite_switch.shadow_streams` entry point, with no change to
    Granite Switch. Its scores replace the model's next-token scores (`select`: the
    answer is one of its tokens) or are added to them (`merge`: they shift the model's
    own choice). See [the shadow stream API](docs/SHADOW_STREAM_API.md).
  - `Conversation` runs a head turn like any other turn and records the head's answer in
    the transcript as text.
- **Pinned and bundled ASR.** Composed checkpoints now record the ASR model and its
  revision (`asr_model_revision`). `--asr-revision` pins a specific revision, and
  `--bundle-asr` ships the ASR weights inside the checkpoint (`asr/`,
  `asr_bundled_path`), for serving without Hub access.
- **`history_adapters` chat-template option** keeps Shadow Residual control tokens in
  earlier turns.

### Fixed

- An aLoRA whose `alora_invocation_tokens` are the user role header
  (`<|start_of_role|>user<|end_of_role|>`) now activates at the last rendered user
  header, where PEFT and vLLM aLoRA activate it. It used to activate one turn late, at
  the generation prompt. Granite 4.1 (role-marker) templates only.
- granite-4.1-30b no longer crashes (CUDA illegal memory access) on prompts longer than
  about 32k tokens.
- Granite 4.2 under vLLM's OpenAI content format: message content and assistant text
  next to tool calls now render correctly.

### Dependencies

- New: `jinja2>=3.1`.
- `vllm` extra: `>=0.26.0,<0.33.0`.

### Compatibility

- Checkpoints composed with 0.1.1 keep working with 0.1.2, except audio (see Breaking).
- Checkpoints composed with 0.1.2 need granite-switch 0.1.2 or later.

### Known limitations

- A head answers only when its control token is the prompt's last token. The composed
  chat template and `Conversation` put it there. In a prompt built by hand with the
  token elsewhere, the head's answer is lost without an error; see
  [where a marker goes](docs/SHADOW_STREAM_API.md#where-a-marker-goes).
- `/v1/systemone` decisions work on vLLM 0.32 only, and a question can have at most 26
  options there.

## [0.1.1] — 2026-10-15

### Breaking

- **SingleSwitch is removed; MultiSwitch is the only switch engine.** The `--switch-type`
  compose flag is gone. Checkpoints composed for the single-switch engine need
  granite-switch 0.1.0 to serve.
- **Conversation API:** `chat_payload` is removed.

### Added

- **Multi-transition switching.** MultiSwitch picks the adapter per token from the
  control tokens seen so far (latest wins), so one request can switch adapters any
  number of times. See [MULTISWITCH_EXPLAINED.md](docs/MULTISWITCH_EXPLAINED.md).
- **Multi-turn conversations with a KV-history policy.** `Conversation` runs multi-turn
  chats with a per-turn adapter, and chooses how earlier turns' KV cache is handled
  (`KVHistoryPolicy.RE_PREFILL` or `KVHistoryPolicy.PRESERVE_MIXED_HISTORY`).
- **Granite 4.2 (ChatML) bases**, including untied input/output embeddings, next to the
  Granite 4.0 / 4.1 role-marker format. The format is detected automatically from the
  base tokenizer's chat template. See [SUPPORTED_MODELS.md](docs/SUPPORTED_MODELS.md).
- **Shadow Residual (SR) adapters**, composed and served on both HF and vLLM. A frozen
  base stream and an adapter stream run through the same layer, connected by a low-rank
  cross-stream injection. A checkpoint holds either SR adapters or standard LoRA/aLoRA
  adapters, not both. See [SR_ARCHITECTURE.md](docs/SR_ARCHITECTURE.md).
- **GraniteMoE (pure sparse MoE) bases**, which have no shared MLP.
- **Audio input (alpha).** Audio is transcribed by a small ASR model inside the same vLLM
  server, and the transcript goes into the prompt as text. The default ASR is
  `ibm-granite/granite-speech-5.0-470m-turboctc`. Compose with `--enable-audio`. See
  [AUDIO.md](docs/AUDIO.md).

### Changed

- A control token's output row is initialized from a reserved, never-emitted token row,
  so the model is as unlikely to generate a control token as a token it was trained
  never to emit.

### Fixed

- vLLM no longer holds the base weights twice after loading. A granite-4.1-30b switch
  with 13 adapters used to load at about twice the checkpoint size and leave no room
  for the KV cache on one H200.
- Serving bugs on vLLM 0.27 and later.

### Dependencies

- `vllm` extra: `>=0.26.0,<0.31.0` (was `>=0.19.1,<0.20.0`).
- `transformers>=5.16,<=5.17.0` (was `>=5.5.1,<5.10.0`).
- `torch>=2.11.0` (was `>=2.10.0`).

## [0.1.0] — 2026-07-07

Initial MVP release. API is not yet stable.
