# Decision Adapters

A decision adapter answers a labelled question with one token: the reply's first
token is read over the option labels and softmaxed. vLLM 0.32+ serves such reads on
its native `/v1/systemone` route, and 0.33+ on `/v1/decisions` too (the OpenAI
Decisions API). Granite Switch plugs its adapters into both through
`granite_switch.vllm.structured_decisions` (a `vllm.general_plugins` entry point,
installed with the package): vLLM builds one read strategy per server and both routes
use it, so a checkpoint that declares a decision adapter needs nothing extra.

Granite Switch keeps **no adapter-specific knowledge in code**. How an adapter is
asked — its marker, its turns, how options are written, its labels, which question
types it answers — is declared by the adapter in its `io.yaml`, resolved by the
composer, and stored in the checkpoint's `config.json`. Retraining an adapter with a
different marker or layout is an `io.yaml` change, not a Granite Switch change.

## 1. Declare the layout in `io.yaml`

Add a `decision:` block next to the adapter's existing io.yaml fields. This is the
block for the Granite Switch 4.1-8b decision adapter:

```yaml
decision:
  # Where the control token lands: marker (aLoRA invocation text in a user turn),
  # start (LoRA), generation (Shadow Residual, or an aLoRA whose invocation is the
  # assistant header). Optional at compose time: the composer derives it.
  activation: marker
  # marker activation: optional at compose time (taken from adapter_config.json's
  # alora_invocation_tokens, and checked against it if given). Required for a stamp.
  invocation_marker: "### DECISION"
  system_prompt: ~                 # optional system turn, used verbatim
  messages:                        # placeholders: {state} {instructions} {options} {marker}
    - role: user
      content: "State:\n{state}"
    - role: user
      content: "{marker}\nQuestion:\n{instructions}\n\nOptions:\n{options}\n\nReply with exactly one option label."
  option_line: "{label}: {text}"   # one line per option
  option_separator: "\n"
  empty_state: "(empty)"           # rendered when the request has no state
  labels: letters                  # A..Z; or an explicit list of single-token labels
  request_instructions: reject     # reject | system (escaped, after system_prompt)
  question_types:                  # the types the adapter answers; any other is a 400
    choice: {}
    noul:
      order: ["no", "yes"]         # render false first; answers map back to vLLM's order
      fallback_text: {"no": "No / false", "yes": "Yes / true"}
    score: {}
```

Quote `"yes"` and `"no"`: YAML reads them unquoted as booleans.

| Key | Meaning |
|---|---|
| `activation` | `marker`, `start` or `generation` (see the comment above). The composer derives it from the adapter and refuses a block that disagrees. |
| `messages` | The turns of one question, in order. Roles `user`/`assistant`; the last must be `user`. `{options}` exactly once; `{marker}` at most once, in a user turn (required for `marker` activation). Literal braces are `{{` / `}}`. |
| `option_line` | `{label}` and `{text}`, once each. `{text}` is the option's description, else its `fallback_text`, else its name. |
| `labels` | `letters` (A..Z), or a list of at least two single-token strings in the order the adapter was trained on. At most 26 of them are ever used (see section 5). |
| `question_types.<type>.order` | Optional, `noul` only: the order its `"yes"`/`"no"` options are rendered in. Default: vLLM's order (`yes` first). |
| `question_types.<type>.fallback_text` | Optional. Text for an option with no description, by option name. An option it does not name, or every option when it is omitted, falls back to its name (a `noul` question then shows `yes` / `no`). Omitting it is never an error, so set it when the adapter was trained on other text, as the 4.1-8b one was (`No / false`, `Yes / true`). |

Only `messages` and `question_types` are required. At compose time `activation` and
`invocation_marker` come from the adapter (a stamp needs them, see section 3); every
other key defaults to the value shown above. A `question_types` entry may be empty
(`choice: {}`).

All caller text (state, question instructions, option descriptions, request
instructions) is escaped before it is placed: every added token and every decision
marker gets a U+2060 word joiner after its first character, so caller text cannot
forge a turn, a control token, or a second activation. The block's own text is
trusted.

## 2. Compose

```bash
python -m granite_switch.composer.compose_granite_switch \
  --base-model ibm-granite/granite-4.1-8b \
  --adapters ./decision --decision-adapter decision \
  --output ./granite-switch-decision
```

`--decision-adapter` is repeatable; the first is the default. For each, the composer
validates the block, resolves the aLoRA marker from the adapter's
`adapter_config.json`, renders a probe question through the composed chat template,
and fails unless exactly one `<|name|>` control token lands inside the question turn.
The result is written to `config.json`:

```json
"decision_adapter": "decision",
"decision_specs": {"decision": {"invocation_marker": "### DECISION", "messages": [...], ...}}
```

## 3. Or stamp an existing checkpoint

A checkpoint composed before decision support (for example the public
`ibm-granite/granite-switch-4.1-8b`) needs no recompose. Add the block to its
`io_configs/<name>/io.yaml`, then stamp it. The adapter's technology comes from the
checkpoint's `adapter_index.json`. The source adapter is not there to supply an aLoRA
marker, so an aLoRA block names its `invocation_marker`, or declares
`activation: generation` when its invocation is the assistant header.

```bash
python -m granite_switch.composer.decision_config --model ./granite-switch-4.1-8b \
  --decision-adapter decision
```

The stamp runs the same probe on the checkpoint's own tokenizer and only then rewrites
`config.json`.

## 4. Serve and ask

```bash
vllm serve ./granite-switch-decision --logprobs-mode raw_logprobs
```

```bash
curl -s localhost:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "./granite-switch-decision",
  "state": "My payouts have failed three times.",
  "questions": {"queue": {"type": "choice",
    "instructions": "Which team should handle this ticket?",
    "criteria": {"payments": "Payout failures and refunds",
                 "account": "Login and account access", "other": null}}}}'
```

The strategy reads the default decision adapter. A request may pick another declared
one with `"chat_template_kwargs": {"adapter_name": "<name>"}`; the only other key it
accepts is `enable_thinking: false`. A server whose checkpoint declares no decision
adapter starts normally and answers `/v1/systemone` with an error naming the compose
and stamp commands. A declared adapter that does not activate stops the server at
startup.

`diagnostics.<question>.label_mass` is the probability the model put on the option
labels; near 1.0 means the adapter is active and the layout matches its training.

### `/v1/decisions` (vLLM 0.33+)

The same adapter answers the OpenAI Decisions API, with no extra setup:

```bash
curl -s localhost:8000/v1/decisions -H 'Content-Type: application/json' -d '{
  "model": "./granite-switch-decision",
  "input": "My payouts have failed three times.",
  "questions": [{"type": "choice", "name": "queue",
    "instructions": "Which team should handle this ticket?",
    "choices": [{"value": "payments", "description": "Payout failures and refunds"},
                {"value": "account", "description": "Login and account access"}]}]}'
```

Its answers are a list in question order, each with `type`, `name` and, per type,
`choice` plus `probabilities` (a list of `{value, probability}`), `probability` (a
`predicate`'s chance of yes) or `score` plus per-level `probabilities`; `confidence`
is the chosen option's probability times `label_mass`. `usage` carries
`input_tokens_details.cached_tokens`, the part of the prompt the prefix cache served.

A `choice` is read like a `choice` on every line. What a `predicate` and a `score`
become depends on the vLLM line:

| vLLM | `predicate` | `score` |
|---|---|---|
| 0.33, 0.34 | a `choice` between `false` and `true` (the answer is `true`'s probability) | a `choice` between its level labels |
| 0.35+ | the adapter's `noul` read, as on `/v1/systemone` | the adapter's `score` read, as on `/v1/systemone` |

So on 0.33 and 0.34 these questions use the adapter's `choice` layout, never its
`noul` layout (`order`, `fallback_text`: the `No / false`, `Yes / true` text it was
trained on), and an adapter whose `question_types` omit `choice` answers them with a
400. Use 0.35+ for yes/no and scored questions on `/v1/decisions`, or `/v1/systemone`
on any line. Where the two routes build the same read (a described choice on any
line, a predicate or score on 0.35+) the same state, instructions and option text
give the same probabilities. The differences:

- **Always the default decision adapter.** The route carries no `chat_template_kwargs`,
  and vLLM rejects a request that adds unknown fields, so there is no way to name
  another adapter or to set `enable_thinking`. A checkpoint with several decision
  adapters serves the others on `/v1/systemone` only.
- **No request-level instructions and text input only.** Put any context in `input`
  (a string, or user messages of text); an adapter whose spec sets
  `request_instructions: system` never receives any on this route.
- **Choice values are strings or booleans, shown as JSON.** An option with no
  `description` is rendered by its JSON value, so a string appears in quotes
  (`A: "payments"`) and a boolean as `true`/`false`. The adapter was trained on the
  layout in its `io.yaml`; give every choice a `description` to render the same text
  the other route renders from `criteria`.
- **The same caps.** A question has at most 26 options, whatever the schema allows
  (it accepts up to 255 choices), and a `score` at most 10 levels. A request over a cap
  is a 400, as on `/v1/systemone` (section 5).

## 5. Limits

vLLM checks every question before the strategy reads it. Its `build_question` caps a
question at `min(max_options, len(label_set))`, where `max_options` comes from the
strategy's `limits()` (read once at server start) and `label_set` is vLLM's own label
set for the question type, the same on every supported line (0.32 through 0.35):

| Type | vLLM `label_set` | Most options a question can have |
|---|---|---|
| `choice` | A..Z | 26 |
| `score` | digits 0..9 | 10 levels |
| `noul` | `yes`, `no` | 2 |

A larger question is refused with a 400 ("at most N options for this model"), whatever
labels the adapter's spec declares. The strategy therefore reports
`max_options = min(widest label set, 26)`, so it never advertises options vLLM
cannot serve. A spec with fewer labels than that is enforced per question when it is
rendered ("only N labels").

Supporting more than 26 options takes three steps:

1. **Drop vLLM 0.32, and return `DecisionLimits(..., labeled=False)`** from
   `limits()`. 0.33 added the flag: the strategy labels options itself, and it makes
   vLLM cap a question at `max_options` alone instead of at its own `label_set`. 0.32
   has no such field, and the strategy runs on 0.32 too, so this waits until the
   `vllm` extra's floor passes 0.32 (or is gated on the field existing).
2. **Declare a wider label set the adapter was trained on.** Give the `decision:`
   block an explicit `labels` list (or a new label scheme) with more than 26
   single-token labels, in the adapter's trained order. Confirm with whoever trained
   the adapter that it saw those labels; untrained labels give unreliable reads.
3. **Read wide questions in chunks.** vLLM caps `logprob_token_ids` at 128 token ids
   per request, so a question with more than 128 options must be read as several
   requests over the same prompt (sharing the prefix cache) and its label logprobs
   merged before the softmax.

## 6. vLLM versions

The decision strategy supports **vLLM 0.32 through 0.35**, every line of the `vllm`
extra that has the structured-decisions API. `register_structured_decisions` runs in
every Granite Switch vLLM server and behaves per line:

| vLLM | Behaviour |
|---|---|
| < 0.32 | No structured-decisions API: registration is a silent no-op. |
| 0.32 | `/v1/systemone` only. The strategy registers from `vllm.entrypoints.generate.structured_decisions`. |
| 0.33 – 0.35 | `/v1/systemone` and `/v1/decisions`, both from the one strategy. It registers from `vllm.entrypoints.openai.decisions`, where 0.33 moved the modules and added the second route. |

The strategy finds the API by import, newest package first, never by version number.
0.33 moved `strategies.py` and `question_types.py` with the API the strategy uses
unchanged: `NextTokenStrategy`'s `_tokenizer`, `_read_request`, `_render`,
`_read_input`, `_sampling_params` and `read` keep their signatures, `ReadContext`
keeps its fields, and `vllm.entrypoints.generate.label_reads` stays where it was.
Through 0.35 the changes are additions only (an optional `slot` on `QuestionRead`, an
optional `slots` keyword on `next_token_label_reads`, `DecisionLimits.labeled`, a
new `SlotLMStrategy`). `/v1/decisions` also reads `cached_tokens` and
`cache_write_tokens` off each `QuestionRead`, which 0.33 added and 0.32 lacks; the
strategy fills them from the engine's counters where the line declares them, and
leaves them out where it does not.

If a later vLLM moves the modules again, registration logs a **warning** that the
strategy is NOT registered, and neither route serves decision adapters:
that is the case where `label_reads` (which arrived with the API in 0.32) is still
importable but neither package is. It warns and does not fail, on purpose. The
plugin loads in every Granite Switch server, and most declare no decision adapter,
so failing would break ordinary serving for an opt-in feature. At plugin load the
model config does not exist yet, so the plugin cannot tell whether this checkpoint
declares decision adapters.
