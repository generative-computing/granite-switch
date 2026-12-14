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
- Probe internals moved with the shadow stream API: `granite_switch.probe_routing` is
  `granite_switch.shadow_streams.split` (`build_head_shadow_stream_lut`, `split_head_indices`);
  `SwitchedProbeHead` lives in `granite_switch.shadow_streams.types.probe.hf_head` and
  `.vllm_head`; the HF model's debug attribute `_last_probe_indices` is
  `_last_head_indices`. The derived config fields `probe_num_labels_per_shadow_stream`,
  `max_probe_labels` and `probe_control_token_ids` are gone; use
  `granite_switch.shadow_streams.routing` (`head_control_token_ids`, `max_head_outputs`).

### Added

- The shadow stream API (`granite_switch.shadow_streams`, docs/SHADOW_STREAM_API.md). `config.json`
  holds one entry per shadow stream (`shadow_streams`): an adapter, or a head such as the
  activation probe. A new head type plugs in with a `HeadType`, its
  weights and a config entry, registered through the `granite_switch.shadow_streams`
  entry-point group, with no change to Granite Switch. Heads write their scores
  into their marker's logits row (`select` or `merge`), read the base model,
  and take no LoRA rows.
  A shadow stream entry with a type, mode or field this version doesn't know is refused.
  Checkpoints without `shadow_streams` load as before.
- Compose manifest keys for head shadow streams: `kind`, `labels`, `layer`, `output`,
  `settings`.
- `--bundle-asr` composes the ASR model's weights into the checkpoint (`asr/`)
  for airgapped serving with no Hub access; `asr_bundled_path` in the config.
- `--asr-revision` and the `asr_model_revision` config field.

### Fixed

- Head plugins reject out-of-vocabulary output IDs, colliding module names,
  ambiguous manifest entries, and malformed score tensors before they can
  silently change results. The built-in probe rejects unsupported settings.
- Compose loads plugin weights under `torch.no_grad()`. Both backends load head
  parameters and persistent buffers strictly: a missing, unexpected or
  misshaped head tensor is refused. HF used to only warn and leave such a head
  newly initialized. vLLM loads them before decoder-specific mappings.
- `--built-in-adapters` composes next to head shadow streams: the built-ins take the
  shadow streams after every manifest shadow stream. Heads used to be sorted behind them, so the
  compose failed.
- `Conversation` handles head turns: a recorded head turn joins the transcript
  as text, so its marker no longer stays inside later prompts, and
  `completion_payload` asks for one token for a head turn. Its prompt is built
  like any other turn's, so under `PRESERVE_MIXED_HISTORY` a head reads the
  history as it was served, earlier adapters included.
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

- Neither backend checks where a head marker sits in a prompt built by hand:
  a marker that is not last loses the head's verdict without an error. The
  composed template and `Conversation` put it last. This affects every head
  type, not ordinary adapter-only requests; see
  [where a marker goes](docs/SHADOW_STREAM_API.md#where-a-marker-goes).

## [0.1.0] — MVP

Initial MVP release. API is not yet stable.
