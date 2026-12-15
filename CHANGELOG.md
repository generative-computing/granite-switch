# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project uses [semantic versioning](https://semver.org/).

---

## [Unreleased]

### Breaking

- Audio checkpoints must name their ASR model. Serving no longer falls back to a
  built-in default when `asr_model_id` is null; it fails at startup with the fix.
  Checkpoints composed before this release need `asr_model_id` and
  `asr_model_revision` added to `config.json`, or a re-compose (see
  docs/AUDIO.md, *Migrating a checkpoint composed before 0.1.2*).
- Checkpoints composed with this release need this release to serve: older
  versions ignore the new ASR fields and load the ASR unpinned from the Hub.
- `DEFAULT_ASR_MODEL_ID` moved from `granite_switch.vllm.audio` to
  `granite_switch.config`. `ASRTranscriber` and `get_transcriber` now require
  `model_id`.

### Added

- **Shadow streams: heads next to adapters.** A checkpoint can now hold heads
  as well as LoRA adapters, each with its own control token. An adapter changes
  how the model writes. A head doesn't change the model: it reads the model's
  internal state at its control token and scores a few tokens you choose, such
  as `yes` and `no`. Its answer is a single token, the next one generated. Each
  adapter or head is a *shadow stream*, listed in `config.json` under
  `shadow_streams`.
  - **Built-in head, the activation probe:** a small trained classifier, for
    example "is this request harmful?". Add it to the compose manifest with
    `kind: probe`, its `labels` (the answer tokens; each label must be a single
    token) and, optionally, the decoder `layer` it reads. See the
    [activation probe guide](tutorials/guides/activation_probe_slots.md).
  - **Your own heads:** a new head type is a small Python class and its weights,
    registered through the `granite_switch.shadow_streams` entry point, with no
    change to Granite Switch. Its scores replace the model's next-token scores
    (`select`: the answer is one of its tokens) or are added to them (`merge`:
    they shift the model's own choice). See
    [the shadow stream API](docs/SHADOW_STREAM_API.md).
  - `Conversation` runs a head turn like any other turn and records the head's
    answer in the transcript as text.
  - Checkpoints composed with earlier versions load unchanged. A checkpoint
    with a head needs this version or later.
- `--bundle-asr` composes the ASR model's weights into the checkpoint (`asr/`)
  for airgapped serving with no Hub access; `asr_bundled_path` in the config.
- `--asr-revision` and the `asr_model_revision` config field.

### Fixed

- The default ASR model is pinned to its English-only Hub revision (`947f59a`).
  It loaded unpinned, so the Hub repo's 2026-10-21 multilingual release silently
  changed every transcript (now capitalized and punctuated) and broke the GPU
  tests.
- GPU ASR tests no longer assert transcript text, which is model quality, not
  something these tests own.
- An aLoRA whose `alora_invocation_tokens` are the user role header
  (`<|start_of_role|>user<|end_of_role|>`) now activates at the last rendered
  user header, where PEFT and vLLM aLoRA activate it. The composer put its
  control token before the generation prompt, one turn late. granite_format
  templates only.
- Composing an aLoRA whose invocation contains other chat-template markup (e.g.
  the system header, part of a header, or a header followed by text) now fails
  with an error. Such an adapter composed without complaint and activated at the
  generation prompt, not where PEFT and vLLM aLoRA activate it.

### Known limitations

- A head answers only when its control token is the prompt's last token. The
  composed chat template and `Conversation` put it there. In a prompt built by
  hand with the token elsewhere, the head's answer is lost without an error;
  see [where a marker goes](docs/SHADOW_STREAM_API.md#where-a-marker-goes).

## [0.1.0] — MVP

Initial MVP release. API is not yet stable.
