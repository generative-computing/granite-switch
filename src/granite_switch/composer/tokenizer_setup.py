# SPDX-License-Identifier: Apache-2.0
"""Tokenizer configuration for adapter control tokens and chat templates.

Extracted from ``compose_granite_switch.py`` to provide testable units for
token management and chat template modification.
"""

import os
import re
from dataclasses import dataclass

import jinja2
import jinja2.ext
import jinja2.nodes

from .adapter_loader import load_adapter_config

# Name of the optional return-to-base control token (``<|base_reset|>``). It is
# NOT an adapter: it occupies ``adapter_token_ids[0]`` and writes expert id 0, so
# a request can route back to the base model mid-sequence. See
# ``add_control_tokens(base_reset=True)``.
BASE_RESET_ADAPTER_NAME = "base_reset"

# ---------------------------------------------------------------------------
# Chat-template format abstraction
# ---------------------------------------------------------------------------
#
# Granite ships two chat-template families that both need adapter control-token
# injection but differ in their role markers and Jinja structure:
#
#   * "granite_format" (Granite 3.x / 4.0 / 4.1): role markers
#     ``<|start_of_role|>ROLE<|end_of_role|>`` ... ``<|end_of_text|>``. Per-message
#     content is built into a ``content = namespace(val=...)`` object. The
#     user/system dispatch branch is ``{%- if (message.role == 'user') or ...``.
#
#   * "chatml" (Granite 4.2): ChatML-style ``<|im_start|>ROLE\n`` ... ``<|im_end|>``
#     markers with a ``<think>`` reasoning block on the assistant/generation
#     turn. Per-message content is a plain string ``content``. The user/system
#     dispatch branch is ``{%- elif message.role == "user" or ...``. The main
#     loop iterates ``loop_messages`` (system message stripped) rather than
#     ``messages``, and the ``ns`` namespace is redefined after the system split
#     — the adapter vars must merge into that *last* redefinition.
#
# ``detect_template_format`` inspects the template string and returns the
# matching ``TemplateFormat``; ``configure_chat_template`` drives all injection
# from these parameters instead of hardcoding the granite_format shapes.


@dataclass(frozen=True)
class TemplateFormat:
    """Format-specific parameters that drive adapter control-token injection.

    Attributes:
        name: ``"granite_format"`` or ``"chatml"``.
        role_open_marker: The literal that opens a role turn.
        content_accessor: The Jinja variable Pass 2 reads/writes to inject the
            ALoRA control token into the target user message
            (``"content.val"`` for granite_format, ``"content"`` for ChatML).
        loop_var_source: The iterable the main message loop walks over
            (``"messages"`` for granite_format, ``"loop_messages"`` for ChatML). Used to
            anchor Pass 1 insertion just before the loop.
        skip_once_re_standalone: Regex matching a standalone role-open literal at
            the start of a ``{{- '<marker>' + expr + ... }}`` emission (Case A).
        skip_once_re_merged: Regex matching a merged role literal
            ``{{- '<marker>ROLE...' (+ expr)? }}`` (Case B).
        user_role_anchor_re: Regex matching the user/system dispatch branch,
            used to anchor Pass 2 insertion inside that branch.
        ns_merge_last: When True, merge adapter vars into the *last*
            ``{%- set ns = namespace(...) %}`` (ChatML redefines ns after the
            system split); when False, the first (granite_format).
        user_role_header: The rendered header that opens a user turn. An aLoRA
            whose decoded ``alora_invocation_tokens`` equal it is activated at
            the role header itself (see :data:`ALORA_SITE_ROLE_HEADER`).
        assistant_role_header: The rendered header that opens the assistant
            turn, i.e. the start of the generation prompt, where the ALoRA
            fallback places the control token.
        markup_markers: The template's control strings (role open / close,
            end of turn). An aLoRA invocation containing one is template markup
            rather than message content (see
            :func:`_alora_markup_invocation_is_placeable`).
    """

    name: str
    role_open_marker: str
    content_accessor: str
    loop_var_source: str
    skip_once_re_standalone: str
    skip_once_re_merged: str
    user_role_anchor_re: str
    ns_merge_last: bool
    user_role_header: str
    assistant_role_header: str
    markup_markers: tuple[str, ...]


_GRANITE_FORMAT = TemplateFormat(
    name="granite_format",
    role_open_marker="<|start_of_role|>",
    content_accessor="content.val",
    loop_var_source="messages",
    # Case A: {{- '<|start_of_role|>' + expr + ... }} (single-quoted only).
    skip_once_re_standalone=r"\{\{-\s*'<\|start_of_role\|>'\s*\+\s*",
    # Case B: {{- '<|start_of_role|>ROLE<|end_of_role|>' (+ expr)? }}.
    skip_once_re_merged=r"\{\{-\s*'<\|start_of_role\|>([^']*)'((?:\s*\+\s*[^}]+?)?)\s*\}\}",
    user_role_anchor_re=r"(\{%- if \(message\.role == 'user'\) or)",
    ns_merge_last=False,
    user_role_header="<|start_of_role|>user<|end_of_role|>",
    assistant_role_header="<|start_of_role|>assistant<|end_of_role|>",
    markup_markers=("<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"),
)

_CHATML_FORMAT = TemplateFormat(
    name="chatml",
    role_open_marker="<|im_start|>",
    content_accessor="content",
    loop_var_source="loop_messages",
    # Case A: standalone concat with the marker in single quotes:
    #   {{- '<|im_start|>' + message.role + '\n' }}
    skip_once_re_standalone=r"\{\{-\s*'<\|im_start\|>'\s*\+\s*",
    # Case B: merged literal in EITHER single or double quotes, with optional
    # trailing concatenation:
    #   "<|im_start|>system\n"   /   '<|im_start|>assistant\n'   /   '<|im_start|>user\n'
    # The quote char is captured (group 1) and required to match at the close.
    skip_once_re_merged=(
        r"\{\{-\s*(['\"])<\|im_start\|>((?:(?!\1).)*)\1((?:\s*~\s*[^}]+?|\s*\+\s*[^}]+?)?)\s*\}\}"
    ),
    user_role_anchor_re=r"(\{%- elif message\.role == \"user\" or)",
    ns_merge_last=True,
    user_role_header="<|im_start|>user\n",
    assistant_role_header="<|im_start|>assistant\n",
    markup_markers=("<|im_start|>", "<|im_end|>"),
)


def detect_template_format(chat_template: str | None) -> TemplateFormat | None:
    """Detect which Granite chat-template family *chat_template* belongs to.

    Detection is by role-marker presence:

    * ``<|im_start|>`` present  → ChatML (Granite 4.2).
    * ``<|start_of_role|>`` present → Granite role-marker format (3.x / 4.0 / 4.1).
    * neither → ``None`` (caller preserves the template verbatim and warns).

    ChatML is checked first: a template that somehow contained both markers is
    treated as ChatML (the newer format).

    Args:
        chat_template: The tokenizer's chat template string, or ``None``.

    Returns:
        The matching :class:`TemplateFormat`, or ``None`` when the template is
        missing or uses an unrecognized marker set.
    """
    if not chat_template:
        return None
    if "<|im_start|>" in chat_template:
        return _CHATML_FORMAT
    if "<|start_of_role|>" in chat_template:
        return _GRANITE_FORMAT
    return None


#: Placement mode where the control token is inserted immediately *before* an
#: invocation sequence (legacy ALoRA, ``alora_invocation_tokens``).
ANCHOR_MODE_ALORA = "alora"

#: Placement mode where the control token *replaces* a single anchor token at
#: the end of the generation prompt (Shadow Residual, ``last_context_token``).
ANCHOR_MODE_SR = "sr"

#: Placement mode where the control token is emitted as the very last token,
#: after the last turn's close (probe slot, manifest ``kind``).
ANCHOR_MODE_PROBE = "probe"

#: ALoRA invocation site for an adapter whose ``alora_invocation_tokens`` are the
#: user-turn role header itself (Granite 4.1: ``<|start_of_role|>user<|end_of_role|>``).
#: That header is template markup, never message content, so Pass 1 cannot find
#: it and the assistant-header fallback would activate the adapter one turn too
#: late. PEFT / vLLM aLoRA activate at the LAST occurrence of the invocation
#: sequence in the prompt, i.e. the last rendered user header -- which on the
#: 4.1 template is either the last user message or the header the template
#: writes for a group of tool results. The composed template therefore renders
#: the message loop, then replaces the role marker of that last header with the
#: control token (see :func:`_wrap_message_loop_for_role_header_alora`).
ALORA_SITE_ROLE_HEADER = "role_header"


def _alora_markup_invocation_is_placeable(
    invocation_text: str, fmt: TemplateFormat
) -> bool:
    """Whether the composed template can place an aLoRA with this invocation.

    PEFT and vLLM aLoRA activate at the last occurrence of the invocation
    sequence. The composed template puts the control token there for three
    kinds of invocation: text inside the last user message (Pass 1/2; contains
    no template markup), the user role header (:data:`ALORA_SITE_ROLE_HEADER`),
    and the start of the assistant generation prompt (the fallback, which
    replaces the generation prompt's role-open marker). Any other invocation
    containing template markup -- another role's header, part of a header, a
    header followed by text, or a sequence across a turn boundary -- is never
    found in message content, so it would silently take the fallback and
    activate at the generation prompt instead.
    """
    if not any(marker in invocation_text for marker in fmt.markup_markers):
        return True
    if invocation_text == fmt.user_role_header:
        return True
    generation_prompt = fmt.assistant_role_header
    return invocation_text.startswith(fmt.role_open_marker) and (
        generation_prompt.startswith(invocation_text)
        or invocation_text.startswith(generation_prompt)
    )


def _load_alora_invocation_token_ids(adapter_path: str) -> list[int]:
    """Load alora_invocation_tokens from adapter_config.json.

    Raises:
        FileNotFoundError: If adapter_config.json is not found at adapter_path.
        ValueError: If alora_invocation_tokens is missing or empty.
    """
    config_path = os.path.join(adapter_path, "adapter_config.json")
    adapter_config = load_adapter_config(adapter_path)

    token_ids = adapter_config.get("alora_invocation_tokens")
    if not token_ids:
        raise ValueError(
            f"alora_invocation_tokens is missing or empty in {config_path}"
        )
    return token_ids


def resolve_activation_anchor(adapter_path: str, tokenizer) -> tuple[str, str]:
    """Resolve where an adapter's control token goes, from its adapter_config.json.

    Two checkpoint generations are supported, distinguished by which keys the
    trainer wrote:

    * ``alora_invocation_tokens`` (a token-id *sequence*) — the control token is
      inserted immediately **before** that sequence.  Mode
      :data:`ANCHOR_MODE_ALORA`.
    * ``last_context_token`` + ``last_context_token_id`` (a **single** token) —
      written by shadow-residual ``feature/stock-peft-sr`` onward, where the
      adapter is always-active during training and this marker records the
      prompt/completion boundary.  The control token **replaces** that token at
      the end of the generation prompt.  Mode :data:`ANCHOR_MODE_SR`.

    The legacy key is probed first, so an adapter carrying both keys keeps its
    established placement.

    Args:
        adapter_path: Directory holding ``adapter_config.json``.
        tokenizer: Tokenizer used to decode / re-encode the anchor.

    Returns:
        ``(anchor_text, mode)``, where ``anchor_text`` is the literal the chat
        template renders at the activation point.

    Raises:
        FileNotFoundError: If ``adapter_config.json`` is not found.
        ValueError: If neither key set is present, if ``last_context_token`` is
            not a single token under *tokenizer*, or if it does not encode to
            the recorded ``last_context_token_id``.
    """
    try:
        invocation_text = _decode_alora_invocation_text(adapter_path, tokenizer)
    except ValueError:
        pass  # No alora_invocation_tokens — try the Shadow Residual keys below.
    else:
        return invocation_text, ANCHOR_MODE_ALORA

    config_path = os.path.join(adapter_path, "adapter_config.json")
    anchor_text = load_adapter_config(adapter_path).get("last_context_token")
    if not anchor_text:
        raise ValueError(
            f"{config_path} carries no activation anchor: expected either "
            f"'alora_invocation_tokens' (shadow-residual before "
            f"feature/stock-peft-sr, and the standard aLoRA adapter library) or "
            f"'last_context_token' + 'last_context_token_id' (shadow-residual "
            f"feature/stock-peft-sr onward)."
        )
    _resolve_sr_anchor_token_id(adapter_path, tokenizer, anchor_text)
    return anchor_text, ANCHOR_MODE_SR


def _resolve_sr_anchor_token_id(adapter_path: str, tokenizer, anchor_text: str) -> int:
    """Encode *anchor_text* and check it against the recorded id.

    The trainer already asserts a single id (``_resolve_single_token`` in
    ``shadow_residual/training/train.py``); it is re-checked here against *this*
    tokenizer because the substitute-token mechanism swaps exactly one
    embedding, and a train-vs-compose tokenizer mismatch would otherwise
    activate the adapter at the wrong position and silently lose accuracy.
    """
    config_path = os.path.join(adapter_path, "adapter_config.json")
    encoded = tokenizer.encode(anchor_text, add_special_tokens=False)
    if len(encoded) != 1:
        raise ValueError(
            f"last_context_token {anchor_text!r} from {config_path} encodes to "
            f"{len(encoded)} tokens ({encoded}) with this tokenizer, but the "
            f"control-token swap replaces exactly one embedding. The adapter was "
            f"trained against a different tokenizer than the base model being "
            f"composed."
        )
    recorded_id = load_adapter_config(adapter_path).get("last_context_token_id")
    if recorded_id is not None and recorded_id != encoded[0]:
        raise ValueError(
            f"last_context_token {anchor_text!r} encodes to id {encoded[0]} with "
            f"this tokenizer, but {config_path} records "
            f"last_context_token_id={recorded_id}. The adapter was trained "
            f"against a different tokenizer than the base model being composed; "
            f"composing anyway would activate the adapter at the wrong position "
            f"and silently degrade accuracy."
        )
    return encoded[0]


def load_activation_anchor(adapter_path: str, tokenizer) -> tuple[str, int, str]:
    """Like :func:`resolve_activation_anchor`, but also return the anchor's id.

    Returns:
        ``(anchor_text, anchor_token_id, mode)``.  ``anchor_token_id`` is the id
        whose embedding the runtime token-exchange must place at the control
        token's position so the post-swap sequence is indistinguishable from a
        no-adapter render.
    """
    anchor_text, mode = resolve_activation_anchor(adapter_path, tokenizer)
    if mode == ANCHOR_MODE_SR:
        return (
            anchor_text,
            _resolve_sr_anchor_token_id(adapter_path, tokenizer, anchor_text),
            mode,
        )
    return anchor_text, get_alora_first_invocation_token_id(adapter_path), mode


def _decode_alora_invocation_text(adapter_path: str, tokenizer) -> str:
    """Decode alora_invocation_tokens from adapter_config.json to a string.

    The activation control token must be inserted immediately before the first
    token of the invocation sequence. Decoding the full sequence gives the text
    span to search for in the rendered message content.
    """
    token_ids = _load_alora_invocation_token_ids(adapter_path)
    return tokenizer.decode(token_ids, skip_special_tokens=False)


def get_alora_first_invocation_token_id(adapter_path: str) -> int:
    """Return the first token ID of an ALoRA adapter's invocation sequence.

    Used by token-exchange mode to substitute this embedding for the adapter's
    control token before the decoder runs.
    """
    return _load_alora_invocation_token_ids(adapter_path)[0]


def _alora_invocation_drop_chars(first_token_id: int, tokenizer) -> int:
    """Number of leading characters of the invocation text that its first
    token spans, under *tokenizer*.

    Pass 2 of the chat template writes the control token followed by the
    invocation text with its first *token* removed (the runtime swaps the
    control-token embedding for the first-invocation-token embedding, so
    re-emitting that token would duplicate it at the swap site). The template
    can only slice the invocation *string*, so it needs the character length of
    the first token — not a hardcoded 1. For most Granite invocations the first
    token is a lone ``<`` (1 char), but some (e.g. ``<context>`` ->
    ``<context``) tokenize with a multi-character first token under newer
    tokenizers, and dropping a single character there would leave a partial
    token in the tail.

    Computed by decoding the first invocation token id, so it stays consistent
    with the sequence the runtime swaps and needs only ``tokenizer.decode``.
    """
    return len(tokenizer.decode([first_token_id], skip_special_tokens=False))


#: A ``{{- ... }}`` emission in a Jinja template.
_EMISSION_RE = re.compile(r"\{\{-?\s*(.*?)\s*-?\}\}", re.DOTALL)

#: An emission expression that is a single quoted string literal and nothing
#: else. Group 1 is the quote character, group 2 the literal body.
_SINGLE_LITERAL_RE = re.compile(r"^(['\"])((?:(?!\1).)*)\1$", re.DOTALL)


def _split_at_generation_prompt(template: str) -> tuple[str, str]:
    """Split *template* into everything before, and everything from, the
    ``{%- if add_generation_prompt %}`` block.

    Raises:
        ValueError: If the template has no such block.
    """
    match = re.search(r"\{%-\s*if add_generation_prompt\s*%\}", template)
    if match is None:
        raise ValueError(
            "Chat template has no 'add_generation_prompt' block, so a Shadow "
            "Residual control token cannot be placed at the end of the "
            "generation prompt."
        )
    return template[: match.start()], template[match.start() :]


#: Escape sequences recognized inside a Jinja string literal.
_JINJA_ESCAPES = {
    "\\": "\\",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "'": "'",
    '"': '"',
}


def _unescape_literal(body: str) -> str:
    """Resolve a Jinja string-literal *body* to the text it renders.

    Token-level reasoning has to happen on the rendered value: in the template
    source Granite 4.2's generation prompt is
    ``<|im_start|>assistant\\n<think>`` with a two-character ``\\n``, and asking
    a tokenizer about that is meaningless.
    """
    out, i = [], 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body) and body[i + 1] in _JINJA_ESCAPES:
            out.append(_JINJA_ESCAPES[body[i + 1]])
            i += 2
        else:
            out.append(body[i])
            i += 1
    return "".join(out)


def _generation_prompt_literals(region: str) -> list[str]:
    """Bodies of every lone-string-literal emission in the generation prompt.

    One entry per emission, so a template that renders different generation
    prompts under different flags (Granite 4.2's ``enable_thinking``) yields one
    entry per branch.  This is what makes branch coverage checkable: a control
    token placed in only one branch leaves the others inert.
    """
    bodies = []
    for emission in _EMISSION_RE.finditer(region):
        literal = _SINGLE_LITERAL_RE.match(emission.group(1))
        if literal is not None:
            bodies.append(literal.group(2))
    return bodies


def _resolve_sr_substitution_site(region: str, anchor: str, tokenizer) -> str:
    """Pick the token the Shadow Residual control token will replace.

    The adapter declares its ``last_context_token`` (*anchor*), and when every
    generation-prompt branch emits it that is the site — Granite 4.1, where the
    single branch ends ``'<|start_of_role|>assistant<|end_of_role|>'``.

    Granite 4.2 has two branches that do **not** share the anchor::

        enable_thinking      '<|im_start|>assistant\\n<think>\\n'
        not enable_thinking  '<|im_start|>assistant\\n<think></think>'

    The declared anchor ``</think>`` exists only in the second, so substituting
    it leaves the *default* render with no control token at all and ships an
    adapter that never activates.  A single control token cannot carry two
    substitute embeddings either — the runtime swap keys on the control token's
    id — so the site must be one token common to every branch.  Here that is
    ``<think>``, the last token of the branches' common prefix.

    Moving the site earlier is sound: SR trains always-active (its
    ``last_context_token`` is a label-boundary marker, not a gate), and both
    sites sit inside the generation prompt with nothing generated in between.

    Returns:
        The literal to substitute, guaranteed to occur in every branch and to
        encode to exactly one token id.

    Raises:
        ValueError: If the generation prompt emits no string literal at all, if
            its single branch does not emit *anchor*, or if its branches share
            no single-token site.
    """
    literals = _generation_prompt_literals(region)
    if not literals:
        raise ValueError(
            "The generation prompt emits no string literal, so the Shadow "
            "Residual control token has nowhere to go."
        )
    if all(anchor in body for body in literals):
        return anchor
    if len(literals) == 1:
        raise ValueError(
            f"The generation prompt never emits {anchor!r}, so the Shadow "
            f"Residual control token has nowhere to go. The adapter's "
            f"last_context_token does not match this base model's chat template."
        )

    prefix = os.path.commonprefix([_unescape_literal(body) for body in literals])
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    for cut in range(len(prefix)):
        candidate = prefix[cut:]
        # The site is located and re-emitted in the *escaped* Jinja source, so a
        # candidate containing anything the source escapes would not survive the
        # rewrite. This also keeps the site off the wrong side of a ``\n``.
        if any(char in _JINJA_ESCAPES.values() for char in candidate):
            continue
        candidate_ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(candidate_ids) != 1:
            continue
        lead = prefix[: len(prefix) - len(candidate)]
        lead_ids = tokenizer.encode(lead, add_special_tokens=False) if lead else []
        # The control token replaces one *token*, so the site has to start on a
        # token boundary. Without this a bare '>' would qualify — it encodes to
        # one id on its own while being the tail of a longer token in context.
        if prefix_ids == lead_ids + candidate_ids:
            return candidate

    raise ValueError(
        f"The generation prompt has {len(literals)} render paths that do not "
        f"all emit the adapter's last_context_token {anchor!r} ({literals!r}), "
        f"and their common prefix {prefix!r} ends in no single token that could "
        f"stand in for it. A Shadow Residual control token must replace one "
        f"token present in every path, otherwise the paths it misses render an "
        f"adapter that never activates."
    )


def _replace_anchor_in_generation_prompt(
    template: str, anchor: str, tokenizer
) -> tuple[str, str, int, str, list[str]]:
    """Make every generation-prompt branch emit the control token in place of
    one token.

    The control token must take that token's *place*, not sit next to it: the
    runtime embedding swap puts the replaced token's embedding back at the
    control token's position, so the post-swap id sequence is identical to a
    no-adapter render and only the switch sees a difference.

    The rewrite is confined to the ``{%- if add_generation_prompt %}`` block so
    that the same literal appearing in earlier turns (every role header on 4.1;
    the history-truncation ``split('</think>')`` calls on 4.2) is untouched.

    Args:
        template: The chat template being patched.
        anchor: The adapter's declared ``last_context_token``.
        tokenizer: Used to check candidate sites are a single token.

    Returns:
        ``(patched_template, site, num_replacements, header, literals)`` where
        *site* is the literal actually replaced — the anchor itself unless the
        branches forced an earlier common token (see
        :func:`_resolve_sr_substitution_site`) — and *header* / *literals* are
        what the ``history_adapters`` wrap matches (see
        :func:`_sr_history_header`), taken from the same branches.

    Raises:
        ValueError: If there is no ``add_generation_prompt`` block, if the site
            appears in an emission that is not a lone string literal, if any
            branch does not contain the site exactly once, or if the number of
            substitutions does not equal the number of branches.
    """
    head, region = _split_at_generation_prompt(template)
    site = _resolve_sr_substitution_site(region, anchor, tokenizer)

    literals = _generation_prompt_literals(region)
    for body in literals:
        # One substitution per branch, no more: two control tokens in one render
        # would activate twice and break the id-for-id equality with a
        # no-adapter render.
        if body.count(site) != 1:
            raise ValueError(
                f"The generation prompt branch {body!r} contains the Shadow "
                f"Residual substitution site {site!r} {body.count(site)} times, "
                f"but the control token must replace exactly one token."
            )

    count = 0

    def _rewrite(emission: "re.Match") -> str:
        nonlocal count
        expr = emission.group(1)
        if site not in expr:
            return emission.group(0)
        literal = _SINGLE_LITERAL_RE.match(expr)
        if literal is None:
            raise ValueError(
                f"The generation prompt emits {site!r} from an expression that "
                f"is not a lone string literal ({expr!r}). The Shadow Residual "
                f"control token cannot be substituted for it safely."
            )
        quote, body = literal.group(1), literal.group(2)
        # Emit the control token where the site was, falling back to the site
        # itself for every other adapter type (and for no-adapter renders).
        substitution = (
            "{%- if ns.adapter_token and ns.adapter_type == '"
            + ANCHOR_MODE_SR
            + "' %}{{- ns.adapter_token }}"
            "{%- else %}{{- " + quote + site + quote + " }}{%- endif %}"
        )
        parts = body.split(site)
        out = []
        for i, part in enumerate(parts):
            if part:
                out.append("{{- " + quote + part + quote + " }}")
            if i < len(parts) - 1:
                out.append(substitution)
                count += 1
        return "".join(out)

    region = _EMISSION_RE.sub(_rewrite, region)
    if count != len(literals):
        # Reached when a branch emits the site from something other than a lone
        # literal, or when the region holds a literal the site is absent from.
        # Either way some render path would ship an inert adapter, so fail here
        # rather than at eval time.
        raise ValueError(
            f"Substituted the Shadow Residual control token for {site!r} in "
            f"{count} of the generation prompt's {len(literals)} literal "
            f"emission(s) ({literals!r}). Every render path must place the "
            f"control token, otherwise the ones that miss it render an adapter "
            f"that never activates."
        )
    header, history_literals = _sr_history_header(
        [_unescape_literal(body) for body in literals], site
    )
    return head + region, site, count, header, history_literals


#: A ``for`` / ``endfor`` statement tag, for depth-matching the message loop.
#: Accepts every whitespace-control spelling: ``{%``, ``{%-`` and ``{%+``.
_FOR_TAG_RE = re.compile(r"\{%[-+]?\s*(for|endfor)\b")


class _GenerationTag(jinja2.ext.Extension):
    """Parses HF's ``{% generation %}`` block (assistant-token masking) so that
    templates using it parse here too; the block is marked so the
    ``history_adapters`` wrap can refuse one inside the message loop."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        # Jinja forbids custom node types, so the block is an ordinary scope
        # carrying an extension attribute that marks it.
        return jinja2.nodes.Scope(
            [jinja2.nodes.ExtensionAttribute(self.identifier, "generation"), *body],
            lineno=lineno,
        )


def _is_generation_block(node: "jinja2.nodes.Node") -> bool:
    return (
        isinstance(node, jinja2.nodes.Scope)
        and bool(node.body)
        and isinstance(node.body[0], jinja2.nodes.ExtensionAttribute)
        and node.body[0].identifier == _GenerationTag.identifier
    )


#: Parses chat templates the way HF's renderer accepts them.
_TEMPLATE_PARSE_ENV = jinja2.Environment(
    extensions=["jinja2.ext.loopcontrols", _GenerationTag]
)


def _message_loop_node(tree: "jinja2.nodes.Template", loop_var_source: str):
    """The first ``for message in <loop_var_source>`` loop in *tree*, or None."""
    for node in tree.find_all(jinja2.nodes.For):
        if (
            isinstance(node.target, jinja2.nodes.Name)
            and node.target.name == "message"
            and isinstance(node.iter, jinja2.nodes.Name)
            and node.iter.name == loop_var_source
        ):
            return node
    return None


def _has_own_loop_control(nodes_: list) -> bool:
    """Whether *nodes_* hold a ``continue``/``break`` that belongs to their own
    loop, i.e. one not inside a nested ``for``."""
    for node in nodes_:
        if isinstance(node, (jinja2.nodes.Continue, jinja2.nodes.Break)):
            return True
        if isinstance(node, jinja2.nodes.For):
            # Its body's controls are the inner loop's; only its else-block
            # runs in the outer loop's iteration.
            if _has_own_loop_control(node.else_):
                return True
            continue
        if _has_own_loop_control(list(node.iter_child_nodes())):
            return True
    return False


def _jinja_string_literal(text: str) -> str:
    """*text* as a single-quoted Jinja string literal that renders back to it."""
    escaped = text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n")
    return "'" + escaped + "'"


def _sr_history_header(literals: list[str], site: str) -> tuple[str, list[str]]:
    """The rendered assistant header, through *site*, that history turns repeat,
    and the generation prompt's full *literals* (rendered text) that start with it.

    Every generation-prompt branch opens with the same assistant header, and a
    history assistant turn renders that same header before its content
    (``<|start_of_role|>assistant<|end_of_role|>`` on 4.1,
    ``<|im_start|>assistant\\n<think>`` on 4.2, where the history turn continues
    ``</think>``). The full literals (4.2: ``...<think>\\n`` and
    ``...<think></think>``) are what a history turn renders when the template
    wrote the header itself, so matching them rather than the bare header keeps
    an answer that merely starts with *site* untouched.

    Raises:
        ValueError: If the branches share no prefix that contains *site*.
    """
    prefix = os.path.commonprefix(literals) if literals else ""
    cut = prefix.rfind(site)
    if cut == -1:
        raise ValueError(
            f"The generation prompt's branches share no prefix containing the "
            f"Shadow Residual substitution site {site!r} ({literals!r}), so the "
            f"history_adapters rewrite has no header to match."
        )
    header = prefix[: cut + len(site)]
    # Longest first, so a literal that extends another is tried before it.
    return header, sorted(set(literals), key=len, reverse=True)


def _wrap_message_loop_for_history_adapters(
    template: str,
    loop_var_source: str,
    header: str,
    site: str,
    literals: list[str] | None = None,
) -> str:
    """Let ``history_adapters`` put SR control tokens back into history turns.

    Rendering history from ``messages`` emits every assistant header with the
    SR *site* (the token the control token replaced at generation time), so the
    re-rendered ids diverge from the ones that were sent and the prefix cache
    misses. ``history_adapters[k]`` names the adapter that produced the k-th
    assistant message; this rewrites that message's header back so its *site*
    is the control token.

    The match is on each full generation-prompt *literal* (e.g. 4.2's
    ``<|im_start|>assistant\\n<think></think>`` and ``...<think>\\n``), each of
    which starts with *header*, not on *site* or *header* alone. Granite 4.2
    writes its own ``<think></think>`` only when the answer has no think tags,
    so for an answer that mentions ``<think>`` -- even at its very start -- the
    first ``<think>`` is the answer's text, and only the full literal tells the
    two apart. The thinking-on form a caller stores (``"<think>\\n"`` + answer)
    renders the ``...<think>\\n`` literal, so it still gets its token. Only an
    answer that itself starts with a full literal's tail (``<think>\\n`` or
    ``<think></think>``) is indistinguishable from the header. *literals*
    defaults to ``[header]``.

    The replacement applies to each message's rendered text rather than to
    each assistant emission in the source: the 4.2 template emits the assistant
    header from several branches and reads ``<think>`` in its own
    history-truncation logic, so a token placed in the source would be seen
    (and stripped, or misread) by that logic. Rendered-text replacement runs
    after it and is indifferent to which branch ran.

    Each message's body is wrapped in a ``{% filter %}`` that does the
    replacement. A ``{% continue %}`` / ``{% break %}`` would leave that filter
    before it prints, dropping the message's output, and HF's
    ``{% generation %}`` would take its assistant-mask offsets from text the
    filter has not printed yet. A message loop that uses either (a nested
    loop's own continue/break are fine), or has a ``{% else %}``, is rejected
    at compose time.

    Only applied when the current turn is SR (``ns.adapter_type == 'sr'``): a
    base turn after a kept SR token would generate under SR (latest-wins).

    ``history_adapters`` must have exactly one entry per assistant message
    (``None`` for a turn that had no adapter); any other length raises.

    Raises:
        ValueError: If *header* does not end in *site*, the template does not
            parse, has no main message loop with a matching ``endfor``, uses
            ``continue``/``break``, ``{% generation %}`` or ``{% else %}`` in
            that loop, or the tag scan misread a
            comment or string as the loop (the result does not parse, or the
            real loop is left unwrapped).
    """
    if not header.endswith(site):
        raise ValueError(
            f"history_adapters header {header!r} does not end in the Shadow "
            f"Residual substitution site {site!r}."
        )
    literals = literals or [header]
    try:
        tree = _TEMPLATE_PARSE_ENV.parse(template)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(
            f"The chat template does not parse ({exc}), so history_adapters "
            f"cannot be added to it."
        ) from exc
    loop = _message_loop_node(tree, loop_var_source)
    if loop is not None:
        # Each would misbehave inside the per-message filter: continue/break
        # leave it before it prints, dropping the message's output; HF's
        # generation block takes its assistant-mask offsets from text the
        # filter has not printed yet; an else block would land inside it.
        if loop.else_:
            unsupported = "an else block"
        elif any(
            _is_generation_block(node)
            for body_node in loop.body
            for node in [body_node, *body_node.find_all(jinja2.nodes.Scope)]
        ):
            unsupported = "a {% generation %} block"
        elif _has_own_loop_control(loop.body):
            unsupported = "continue/break"
        else:
            unsupported = None
        if unsupported is not None:
            raise ValueError(
                f"The chat template's message loop uses {unsupported}, which "
                f"history_adapters does not support (line {loop.lineno})."
            )
    open_tag = re.search(
        r"\{%[-+]?\s*for message in " + re.escape(loop_var_source) + r"\s*[-+]?%\}",
        template,
    )
    if open_tag is None:
        raise ValueError(
            f"No '{{%- for message in {loop_var_source} %}}' loop in the chat "
            f"template, so history_adapters has nothing to wrap."
        )
    depth = 1
    for tag in _FOR_TAG_RE.finditer(template, open_tag.end()):
        depth += 1 if tag.group(1) == "for" else -1
        if depth == 0:
            close_at = tag.start()
            break
    else:
        raise ValueError(
            "The chat template's message loop has no matching endfor, so "
            "history_adapters has nothing to wrap."
        )

    # Each inserted tag copies the whitespace control of the loop tag it sits
    # next to, so the wrap neither strips nor adds whitespace when unused.
    # ``+`` is copied too: under ``lstrip_blocks`` it keeps the indentation
    # before the tag, which a plain inserted tag would strip.
    def _control(char: str) -> str:
        return char if char in "-+" else ""

    lead = _control(open_tag.group(0)[2])
    trail = _control(open_tag.group(0)[-3])
    close_lead = _control(template[close_at + 2])
    # Checked once, before the loop: a list that does not line up one-to-one
    # with the assistant messages is a caller bug, and silently padding or
    # truncating it would put tokens on the wrong turns.
    precheck = (
        "{%" + lead + " if ns.adapter_type == '" + ANCHOR_MODE_SR + "'"
        " and history_adapters is defined and history_adapters is not none %}"
        "{% if history_adapters is string or history_adapters is mapping"
        " or history_adapters is not iterable %}"
        "{{ raise_exception('history_adapters must be a list of adapter names "
        "(or none), one per assistant message') }}"
        "{% endif %}"
        "{% set _gs_expected = " + loop_var_source + " | selectattr('role', "
        "'equalto', 'assistant') | list | length %}"
        "{% if history_adapters | length != _gs_expected %}"
        "{{ raise_exception('history_adapters has ' ~ (history_adapters | length)"
        " ~ ' entries but the conversation has ' ~ _gs_expected ~ ' assistant "
        "messages; pass exactly one entry (an adapter name or none) per "
        "assistant message') }}"
        "{% endif %}"
        "{% for _gs_entry in history_adapters %}"
        # ``is not string`` first: ``or`` short-circuits, so an unhashable entry
        # never reaches the ``in`` lookup and gets this message, not a TypeError.
        "{% if _gs_entry is not none and (_gs_entry is not string"
        " or _gs_entry not in adapter_map"
        " or adapter_map[_gs_entry]['type'] != '" + ANCHOR_MODE_SR + "') %}"
        "{{ raise_exception('history_adapters names ' ~ _gs_entry ~ ', which is "
        "not a Shadow Residual adapter of this checkpoint') }}"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
    )
    # Every literal gets a replace, but at most one matches the header: the
    # rest would need the full literal, role marker included, inside the answer.
    # With ``_gs_tok`` left at *site* every replace is a no-op.
    head = header[: len(header) - len(site)]
    replaces = " | ".join(
        "replace("
        + _jinja_string_literal(literal)
        + ", "
        + _jinja_string_literal(head)
        + " ~ _gs_tok ~ "
        + _jinja_string_literal(literal[len(header) :])
        + ", 1)"
        for literal in literals
    )
    # Picks this message's token before its body renders. The last tag copies
    # the loop tag's trailing whitespace control, since the body now follows it.
    choose = (
        "{% set _gs_tok = " + _jinja_string_literal(site) + " %}"
        "{% if message.role == 'assistant' %}"
        "{% if ns.adapter_type == '" + ANCHOR_MODE_SR + "'"
        " and history_adapters is defined and history_adapters is not none"
        " and history_adapters[ns.assistant_idx] is not none %}"
        "{% set _gs_tok = adapter_map[history_adapters[ns.assistant_idx]]['token'] %}"
        "{% endif %}"
        "{% set ns.assistant_idx = ns.assistant_idx + 1 %}"
        "{% endif %}"
        "{% filter " + replaces + " " + trail + "%}"
    )
    wrapped = (
        template[: open_tag.start()]
        + precheck
        + template[open_tag.start() : open_tag.end()]
        + choose
        + template[open_tag.end() : close_at]
        + "{%"
        + close_lead
        + " endfilter %}"
        + template[close_at:]
    )

    # The tag scan is textual, so it can misread a comment or a string as the
    # loop. Check the parsed result instead: a misread either leaves an inserted
    # tag unbalanced, or wraps text that is not the real loop, whose body then
    # has no filter.
    try:
        wrapped_tree = _TEMPLATE_PARSE_ENV.parse(wrapped)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(
            f"Wrapping the chat template's message loop for history_adapters "
            f"produced a template that does not parse ({exc}). The loop's "
            f"endfor was probably mis-identified, e.g. one inside a comment or "
            f"a string."
        ) from exc
    wrapped_loop = _message_loop_node(wrapped_tree, loop_var_source)
    if wrapped_loop is None or not any(
        isinstance(node, jinja2.nodes.FilterBlock) for node in wrapped_loop.body
    ):
        raise ValueError(
            "Wrapping the chat template's message loop for history_adapters "
            "wrapped text that is not the loop itself, e.g. a copy of it inside "
            "a comment or a string."
        )
    return wrapped


def _wrap_message_loop_for_role_header_alora(
    template: str, loop_var_source: str
) -> str:
    """Place a role-header aLoRA's control token at the LAST rendered user header.

    PEFT and vLLM aLoRA activate an adapter at the last occurrence of its
    ``alora_invocation_tokens`` in the prompt. When those tokens are the user
    role header (:data:`ALORA_SITE_ROLE_HEADER`), the occurrence is template
    markup: the header of the last user message, or the header the template
    writes before a group of tool results. Which message produced the last one
    depends on the template's own branches, so rather than re-deriving them, the
    message loop renders into ``_gs_role_body`` and the last occurrence of the
    header in that text is rewritten, exactly as Pass 2 rewrites content: the
    control token, then the header minus its first token's characters (the
    runtime token exchange swaps the control token back to that first token, the
    role-open marker, so the decoder sees the base sequence while the switch
    routes from the header on).

    The rewrite is gated on the active adapter being a role-header aLoRA; for
    any other adapter (or none) the captured text is emitted unchanged, so the
    render is byte-identical to the unwrapped template. The capture holds the
    whole loop, so the loop's own ``continue`` / ``break`` / ``else`` are
    unaffected. A ``{% generation %}`` block inside the loop is rejected: HF's
    assistant-mask offsets would be taken from text not yet printed.

    Raises:
        ValueError: If the template does not parse, has no main message loop
            with a matching ``endfor``, uses ``{% generation %}`` in it, or the
            tag scan misread a comment or string as the loop.
    """
    try:
        tree = _TEMPLATE_PARSE_ENV.parse(template)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(
            f"The chat template does not parse ({exc}), so the role-header aLoRA "
            f"placement cannot be added to it."
        ) from exc
    loop = _message_loop_node(tree, loop_var_source)
    if loop is not None and any(
        _is_generation_block(node)
        for body_node in loop.body
        for node in [body_node, *body_node.find_all(jinja2.nodes.Scope)]
    ):
        raise ValueError(
            f"The chat template's message loop uses a {{% generation %}} block, "
            f"which the role-header aLoRA placement does not support "
            f"(line {loop.lineno})."
        )
    open_tag = re.search(
        r"\{%[-+]?\s*for message in " + re.escape(loop_var_source) + r"\s*[-+]?%\}",
        template,
    )
    if open_tag is None:
        raise ValueError(
            f"No '{{%- for message in {loop_var_source} %}}' loop in the chat "
            f"template, so the role-header aLoRA placement has nothing to wrap."
        )
    depth = 1
    for tag in _FOR_TAG_RE.finditer(template, open_tag.end()):
        depth += 1 if tag.group(1) == "for" else -1
        if depth == 0:
            close_at = tag.start()
            break
    else:
        raise ValueError(
            "The chat template's message loop has no matching endfor, so the "
            "role-header aLoRA placement has nothing to wrap."
        )
    close_end = template.find("%}", close_at) + len("%}")

    # The opening tag copies the loop tag's leading whitespace control, so text
    # before the loop is trimmed (or kept) exactly as before. Every other added
    # tag sits directly against a tag or uses ``-`` on its own side only.
    lead = open_tag.group(0)[2] if open_tag.group(0)[2] in "-+" else ""
    site = ALORA_SITE_ROLE_HEADER
    emit = (
        "{%- if ns.adapter_token and ns.adapter_type == 'alora'"
        " and ns.adapter_invocation_site == '" + site + "' %}"
        "{%- set _gs_role_parts = _gs_role_body.rsplit(ns.adapter_invocation_text, 1) %}"
        "{%- if _gs_role_parts | length > 1 %}"
        "{{- _gs_role_parts[0] + ns.adapter_token"
        " + ns.adapter_invocation_text[ns.adapter_invocation_drop_chars:]"
        " + _gs_role_parts[1] }}"
        "{%- else %}{{- _gs_role_body }}{%- endif %}"
        "{%- else %}{{- _gs_role_body }}{%- endif %}"
    )
    wrapped = (
        template[: open_tag.start()]
        + "{%"
        + lead
        + " set _gs_role_body %}"
        + template[open_tag.start() : close_end]
        + "{%- endset %}"
        + emit
        + template[close_end:]
    )

    try:
        wrapped_tree = _TEMPLATE_PARSE_ENV.parse(wrapped)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(
            f"Wrapping the chat template's message loop for the role-header aLoRA "
            f"placement produced a template that does not parse ({exc}). The "
            f"loop's endfor was probably mis-identified, e.g. one inside a comment "
            f"or a string."
        ) from exc
    captured = [
        node
        for node in wrapped_tree.find_all(jinja2.nodes.AssignBlock)
        if isinstance(node.target, jinja2.nodes.Name)
        and node.target.name == "_gs_role_body"
    ]
    if len(captured) != 1 or _message_loop_node(captured[0], loop_var_source) is None:
        raise ValueError(
            "Wrapping the chat template's message loop for the role-header aLoRA "
            "placement wrapped text that is not the loop itself, e.g. a copy of "
            "it inside a comment or a string."
        )
    return wrapped


def add_control_tokens(
    tokenizer,
    discovered_adapters: list[tuple[str | None, str, str, str | None]],
    base_reset: bool = False,
) -> tuple[list[int], list[str]]:
    """Add control tokens to the tokenizer for each adapter.

    Each adapter gets one control token: ``<|adapter_name|>`` which activates that adapter.

    Args:
        tokenizer: HuggingFace tokenizer.
        discovered_adapters: List of ``(adapter_path, adapter_name, technology, source)`` tuples.
        base_reset: When True, prepend the return-to-base control token
            ``<|base_reset|>``, yielding ``num_adapters + 1`` ids. MultiSwitch
            reads ``adapter_token_ids[0]`` as the base-reset slot (expert id 0)
            precisely when the list is one longer than ``num_adapters``, so the
            token MUST be first — appended at the end it would fire adapter 1.

    Returns:
        ``(adapter_token_ids, special_tokens)``

        adapter_token_ids has length ``num_adapters``, or ``num_adapters + 1``
        when ``base_reset`` is set (base-reset slot first).

    Raises:
        ValueError: if ``base_reset`` is set and an adapter is already named
            ``base_reset`` — both would resolve to one token id.
    """
    print(f"\nAdding control tokens for {len(discovered_adapters)} adapter(s)...")

    special_tokens = []
    if base_reset:
        clashing = [
            a[1] for a in discovered_adapters if a[1] == BASE_RESET_ADAPTER_NAME
        ]
        if clashing:
            raise ValueError(
                f"--base-reset-token needs the name {BASE_RESET_ADAPTER_NAME!r}, but an "
                f"adapter already uses it. add_special_tokens de-duplicates, so the "
                f"base-reset slot and that adapter would share one token id: the config's "
                f"uniqueness check would reject the checkpoint, and the token-exchange LUT "
                f"would keep only one of the two substitutes. Rename the adapter (e.g. via "
                f"its io.yaml) or compose without --base-reset-token."
            )
        special_tokens.append(f"<|{BASE_RESET_ADAPTER_NAME}|>")
    for adapter_info in discovered_adapters:
        adapter_name = adapter_info[1]
        special_tokens.append(f"<|{adapter_name}|>")

    print(f"  Tokens to add: {special_tokens}")
    num_added = tokenizer.add_special_tokens(
        {"additional_special_tokens": special_tokens}
    )
    new_vocab_size = len(tokenizer)
    print(f"Added {num_added} special tokens")
    print(f"  New vocabulary size: {new_vocab_size}")

    # Get token IDs. Iterating ``special_tokens`` (not ``discovered_adapters``)
    # keeps id order identical to token order, so the base-reset slot stays at
    # index 0 by construction rather than by a second, parallel branch.
    print("\nToken ID mapping:")
    adapter_token_ids = []
    for token_name in special_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token_name)
        adapter_token_ids.append(token_id)
        print(f"  {token_name}: {token_id}")

    return adapter_token_ids, special_tokens


# Reserved slots in the Granite vocabulary that never appear as a training
# target. CONFIRMED with the Granite model authors: these ids are reserved and
# the model is trained not to emit them, so borrowing one of their output rows to
# suppress a newly added token is the intended use, not a trick.
#
# Independently measured on granite-4.1-3b and granite-4.2-3b before that
# confirmation, and the numbers are kept because they are a cheap way to re-check
# the property on a new base model: every <|unused_N|> row has collapsed to a
# single point — in 4.2's lm_head the 72 rows sit within 0.001 of each other, with
# a norm at the ~0.1st percentile of ordinary tokens. That is the signature of an
# id which only ever received downward pressure from the softmax denominator and
# never a target gradient. A future base whose unused rows look like ordinary
# tokens would not have this property, and this policy would need revisiting.
#
# The inventory is NOT stable across releases (4.1 has 69 of these, 4.2 has 72),
# so nothing may depend on a particular count or id range — hence the lookup in
# find_reserved_never_emitted_token_id rather than a hardcoded id.
_RESERVED_UNUSED_TOKEN_RE = re.compile(r"^<\|unused_\d+\|>$")


def find_reserved_never_emitted_token_id(tokenizer) -> int | None:
    """Id of a reserved ``<|unused_N|>`` token, or ``None`` if the vocab has none.

    Used to give a newly added placeholder token an output row that the base
    model was trained not to emit, instead of the arbitrary row
    ``resize_token_embeddings`` would leave behind.

    Any of the reserved slots serves equally well — they are numerically
    interchangeable — so the highest id is returned for determinism.
    """
    ids = [
        token_id
        for token, token_id in tokenizer.get_vocab().items()
        if _RESERVED_UNUSED_TOKEN_RE.match(token)
    ]
    return max(ids) if ids else None


def add_audio_token(
    tokenizer,
    marker: str = "<|audio|>",
    keep_special_tokens: list[str] | None = None,
) -> int:
    """Add the audio placeholder marker token to the tokenizer.

    Used for the audio cascade: this single special token is placed in the
    prompt and the vLLM ASR processor replaces it with the transcript tokens at
    request time (see granite_switch.vllm.audio). Registering it as one special
    token keeps the processor's prompt-replacement match clean.

    ``keep_special_tokens`` must list every token an earlier
    ``add_special_tokens({"additional_special_tokens": ...})`` call registered —
    in practice the adapter control tokens from :func:`add_control_tokens`.
    That call *replaces* the additional-special-tokens list instead of appending
    to it, and transformers exposes no way to read the current list back, so any
    token not re-passed here silently drops out of ``all_special_tokens`` and
    out of the saved ``tokenizer_config.json``. Re-passing an already-added
    token is free: it keeps its id and does not grow the vocabulary.

    Must be called before the model's embedding resize so the new row is sized
    in. Returns the marker's token id.
    """
    print(f"\nAdding audio marker token: {marker}")
    # Marker last so it takes the next free id and the kept tokens keep theirs.
    kept = [t for t in (keep_special_tokens or []) if t != marker]
    tokenizer.add_special_tokens({"additional_special_tokens": [*kept, marker]})
    token_id = tokenizer.convert_tokens_to_ids(marker)
    print(f"  {marker}: {token_id}")
    if kept:
        print(f"  (preserved {len(kept)} existing special token(s))")
    return token_id


# The text-only branch of the granite_format content-part loop, and the ChatML
# per-message content assignment. Each is the anchor its family's audio
# injection attaches to.
_GRANITE_TEXT_PART_BRANCH = (
    "                    {%- set content.val = content.val + entry.text %}\n"
    "                {%- endif %}"
)
_CHATML_CONTENT_SET = "{%- set content = message.content | string %}"


def _inject_audio_granite_format(template: str, marker: str) -> str:
    """Add an audio ``elif`` to the granite_format content-part loop.

    The loop already walks the parts for ``entry.type == 'text'`` and silently
    drops everything else, so audio only needs one more branch.
    """
    if _GRANITE_TEXT_PART_BRANCH not in template:
        raise ValueError(
            "Could not find the Granite content-part loop to inject audio "
            "handling; the base chat template may have changed."
        )
    new = (
        "                    {%- set content.val = content.val + entry.text %}\n"
        "                {%- elif 'audio' in entry.type %}\n"
        "                    {%- set content.val = content.val + '" + marker + "' %}\n"
        "                {%- endif %}"
    )
    return template.replace(_GRANITE_TEXT_PART_BRANCH, new, 1)


# Marker that identifies the ChatML content-normalize block (so the audio pass
# can find and upgrade a text-only block rather than inject a competing second
# one).
_CHATML_FLATTEN_SENTINEL = "{#- gs:chatml-content-normalize -#}"

# The ChatML message loop. The normalize pass is injected immediately before it,
# so every role-dispatch branch inside the loop sees a plain-string `content`.
_CHATML_MESSAGE_LOOP = "{%- for message in loop_messages %}"


def _chatml_content_flatten_block(marker: str | None) -> str:
    """The Jinja block that normalizes every ChatML message's ``content``.

    ChatML reads ``message.content`` at *seven* sites with different shapes of
    assumption: the user/system branch stringifies it (rendering a parts list as
    its Python repr ``[{'type': 'text', ...}]``), the assistant branch gates on
    ``content is string`` (silently DROPPING a parts list's text when the turn
    also carries tool calls), the tool branch emits it straight into
    ``<tool_response>``, and the catch-all ``else`` concatenates it to a string
    (``TypeError`` on a list). Under vLLM's ``openai`` content format *every*
    message arrives as a parts list, including assistant history, because vLLM
    wraps plain strings too.

    Patching those sites individually is only ever as complete as the list of
    sites someone remembered — three were missed on the first pass. So instead
    this rebuilds ``loop_messages`` with flattened content ONCE, before the loop,
    which is what the granite_format (4.1) family already does natively. Text
    parts are newline-joined in order; everything else is dropped. Role-agnostic
    by construction, so a role added to a future base template is covered
    without touching this code.

    ``dict(_m, content=...)`` makes a flattened *copy* — the messages are not
    mutated, which also keeps this working under the immutable Jinja sandbox
    ``transformers`` renders with.

    When *marker* is given (audio enabled) an extra branch emits it for audio
    parts, interleaved in part order so the ASR transcript lands where the clip
    sat. When *marker* is ``None`` the block is text-only. Note that normalizing
    centrally widens audio to *any* role, where the previous per-site injection
    reached user/system only; emitting a marker too widely is the safe direction,
    since a DROPPED audio part is what crashes vLLM's prompt replacement.

    The sentinel comment lets :func:`configure_audio_chat_template` recognize a
    text-only block already injected by :func:`configure_chat_template` and
    upgrade it in place, rather than stack a second competing block.
    """
    audio_branch = (
        (
            "            {%- if _e.type is defined and 'audio' in _e.type %}\n"
            "                {%- set _c.val = _c.val + '" + marker + "' %}\n"
            "            {%- elif _e.type is defined and _e.type == 'text' %}\n"
        )
        if marker is not None
        else "            {%- if _e.type is defined and _e.type == 'text' %}\n"
    )
    return (
        _CHATML_FLATTEN_SENTINEL + "\n"
        "{#- Normalize every message's content to a plain string before the loop:\n"
        " under vLLM's 'openai' content format each content arrives as a parts\n"
        " list, and the branches below variously repr it, drop it, or raise. -#}\n"
        "{%- set _norm = namespace(msgs=[]) %}\n"
        "{%- for _m in loop_messages %}\n"
        "    {%- if _m.content is not string and _m.content is iterable "
        "and _m.content is not mapping %}\n"
        "        {%- set _c = namespace(val='') %}\n"
        "        {%- for _e in _m.content %}\n"
        + audio_branch
        + "                {%- if _c.val != '' %}\n"
        "                    {%- set _c.val = _c.val + '\\n' %}\n"
        "                {%- endif %}\n"
        "                {%- set _c.val = _c.val + _e.text %}\n"
        "            {%- endif %}\n"
        "        {%- endfor %}\n"
        "        {%- set _norm.msgs = _norm.msgs + [dict(_m, content=_c.val)] %}\n"
        "    {%- else %}\n"
        "        {%- set _norm.msgs = _norm.msgs + [_m] %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- set loop_messages = _norm.msgs %}\n"
    )


# The ChatML preamble pulls the leading system message's content into a scalar
# `system_message` that is later concatenated with a string. A parts list there
# crashes the render ("can only concatenate str (not list)") before the main
# loop runs, so it needs the same flatten as the per-message user/system branch.
_CHATML_SYSTEM_MESSAGE_SET = '{%- set system_message = messages[0]["content"] %}'


def _inject_chatml_system_message_flatten(template: str) -> str:
    """Flatten a parts-list leading system message in the ChatML preamble.

    Appends a block after ``{%- set system_message = messages[0]["content"] %}``
    that, when that content is a non-string iterable, rebuilds it as the newline-
    joined text parts. Text-only: an audio part in the *leading system* message
    is still dropped (matching the per-message audio scope and the fact that no
    caller places a clip in the system turn).

    This site is NOT covered by the pre-loop normalize pass: the preamble reads
    ``messages[0]["content"]`` directly, before ``loop_messages`` exists.

    Raises:
        ValueError: if the anchor is absent. A silent no-op here would compose a
            checkpoint that renders a parts-list system turn as a ``TypeError``,
            with nothing failing until a prompt is served.
    """
    if _CHATML_SYSTEM_MESSAGE_SET not in template:
        raise ValueError(
            "Could not find the ChatML leading-system-message assignment "
            f"({_CHATML_SYSTEM_MESSAGE_SET!r}) to inject content flattening; "
            "the base chat template may have changed."
        )
    block = (
        "\n"
        "{%- if system_message is not string and system_message is iterable %}\n"
        "    {%- set _sys = namespace(val='') %}\n"
        "    {%- for entry in system_message %}\n"
        "        {%- if entry.type is defined and entry.type == 'text' %}\n"
        "            {%- if _sys.val != '' %}\n"
        "                {%- set _sys.val = _sys.val + '\\n' %}\n"
        "            {%- endif %}\n"
        "            {%- set _sys.val = _sys.val + entry.text %}\n"
        "        {%- endif %}\n"
        "    {%- endfor %}\n"
        "    {%- set system_message = _sys.val %}\n"
        "{%- endif %}"
    )
    return template.replace(
        _CHATML_SYSTEM_MESSAGE_SET, _CHATML_SYSTEM_MESSAGE_SET + block, 1
    )


def _inject_chatml_content_flatten(template: str, marker: str | None) -> str:
    """Insert (or upgrade) the ChatML content-normalize block.

    Inserted immediately *before* the message loop, so every role-dispatch
    branch inside the loop reads an already-flattened string. ALoRA Pass 1 is
    injected at the same anchor and must still see the ORIGINAL content shape —
    it scans for the invocation text in both string and parts form — so this
    block goes in first and Pass 1 lands before it.

    If a text-only block (marked by :data:`_CHATML_FLATTEN_SENTINEL`) is already
    present — injected by :func:`configure_chat_template` — and *marker* is
    given, the existing block is swapped for the audio-aware variant instead of
    stacking a second block that would re-normalize ``loop_messages``.

    Raises:
        ValueError: if the message-loop anchor is absent.
    """
    desired = _chatml_content_flatten_block(marker)
    if _CHATML_FLATTEN_SENTINEL in template:
        # A block is already installed; swap it wholesale (upgrade text-only ->
        # audio, or re-inject identically).
        existing = _chatml_content_flatten_block(None)
        if existing in template:
            return template.replace(existing, desired, 1)
        # Already the audio variant (or an unexpected shape): leave as-is.
        return template
    if _CHATML_MESSAGE_LOOP not in template:
        raise ValueError(
            "Could not find the ChatML message loop "
            f"({_CHATML_MESSAGE_LOOP!r}) to inject content normalization; the "
            "base chat template may have changed."
        )
    return template.replace(_CHATML_MESSAGE_LOOP, desired + _CHATML_MESSAGE_LOOP, 1)


def configure_audio_chat_template(tokenizer, marker: str = "<|audio|>") -> None:
    """Make the chat template emit the audio marker for audio content parts.

    vLLM passes multimodal chat content to the template as a *list of parts*.
    Neither Granite template family emits anything for an audio part on its own,
    so without this the ``<|audio|>`` marker never reaches the rendered prompt
    and the ASR processor's prompt replacement fails
    (``Failed to apply prompt replacement for mm_items['audio'][0]``).

    Both families are handled, dispatched on :func:`detect_template_format`:

    * **granite_format** (3.x / 4.0 / 4.1) — one ``elif`` added to the existing
      content-part loop. See :func:`_inject_audio_granite_format`.
    * **chatml** (Granite 4.2) — no content-part loop exists, so a normalize
      pass before the message loop rebuilds each ``content`` from its parts. A
      text-only pass is already installed by :func:`configure_chat_template`;
      this upgrades it in place to also emit the marker for audio parts. See
      :func:`_inject_chatml_content_flatten`.

    Matching on ``'audio' in entry.type`` covers ``audio`` / ``input_audio`` /
    ``audio_url`` in both.

    Call *after* :func:`configure_chat_template`, gated on audio being enabled;
    the ChatML path depends on that order.

    An audio part in the leading *system* message is dropped by both families —
    matching the pre-existing granite_format behaviour, and not a shape any
    caller sends. Otherwise ChatML's scope is now every role, because the
    normalize pass it upgrades is role-agnostic (granite_format remains
    per-message-loop). Widening the marker is the safe direction: a *dropped*
    audio part is what fails vLLM's prompt replacement, an extra marker in a
    role no caller uses is inert.

    Raises:
        ValueError: if the template family is unrecognized or its injection
            anchor is missing. Audio is explicitly requested by the time this
            runs, so failing to wire it is loud rather than silent.
    """
    template = tokenizer.chat_template
    if template is None:
        print("Warning: no chat template; skipping audio chat-template handling")
        return

    fmt = detect_template_format(template)
    if fmt is None:
        raise ValueError(
            "Could not detect the chat-template family (found neither "
            "<|im_start|> nor <|start_of_role|>), so audio handling cannot be "
            "injected even though audio was requested."
        )

    if fmt.name == "chatml":
        tokenizer.chat_template = _inject_chatml_content_flatten(template, marker)
    else:
        tokenizer.chat_template = _inject_audio_granite_format(template, marker)
    print(
        f"  Audio chat-template handling added for {fmt.name} "
        f"(emits {marker} for audio parts)"
    )


def build_substitute_token_ids(
    discovered_adapters: list[tuple[str | None, str, str, str | None]],
    lora_substitute_id: int,
    base_reset: bool = False,
    probe_slot_substitute_id: int | None = None,
) -> list[int]:
    """Build the token-exchange substitute ids, index-aligned with the control tokens.

    The substitute must mirror the token that appears right after the control
    token in the rendered prompt, so swapping the embedding keeps the residual
    stream in-distribution:

      * ALoRA: the first token of the adapter's ``alora_invocation_tokens``.
      * LoRA / built-in: ``lora_substitute_id`` — whatever the chat template
        emits at the start of a no-adapter turn (probed at compose time).
      * base-reset: ``lora_substitute_id`` as well. The token is placed at a turn
        boundary, where the role-open marker is exactly what the decoder expects
        at that position.
      * probe: ``probe_slot_substitute_id``, the base's role-open marker.

    Args:
        discovered_adapters: ``(adapter_path, adapter_name, technology, source)`` tuples.
        lora_substitute_id: Probed sequence-start token id.
        base_reset: When True, prepend the base-reset slot's substitute so the
            list stays aligned with ``add_control_tokens(base_reset=True)``.
        probe_slot_substitute_id: The base's role-open marker id.

    Returns:
        One substitute id per control token, in the same order.
    """
    substitute_ids = [lora_substitute_id] if base_reset else []
    for adapter_path, _name, technology, _source in discovered_adapters:
        if technology == "alora":
            substitute_ids.append(get_alora_first_invocation_token_id(adapter_path))
        elif technology == "probe":
            if probe_slot_substitute_id is None:
                raise ValueError("A probe slot needs probe_slot_substitute_id.")
            substitute_ids.append(probe_slot_substitute_id)
        else:
            substitute_ids.append(lora_substitute_id)
    return substitute_ids


def resolve_label_token_ids(tokenizer, label_names: list[str]) -> list[int]:
    """Turn each probe label word into its single token id."""
    token_ids: list[int] = []
    non_atomic: list[str] = []
    for word in label_names:
        # Same encode as the control-token check: bare word, no special tokens.
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if len(encoded) != 1:
            sub_tokens = tokenizer.convert_ids_to_tokens(encoded)
            non_atomic.append(f"{word!r} → {len(encoded)} tokens: {sub_tokens}")
        else:
            token_ids.append(encoded[0])

    if non_atomic:
        raise ValueError(
            f"{len(non_atomic)} probe label word(s) do not encode to a "
            f"single token, but the vLLM probe exit writes the verdict at "
            f"one token id per label. Choose a single-token synonym for each:\n  "
            + "\n  ".join(non_atomic)
        )

    return token_ids


def configure_chat_template(
    tokenizer,
    discovered_adapters: list[tuple[str | None, str, str, str | None]],
    head_adapters: dict[str, str] | None = None,
):
    """Inject adapter control token mappings into a Granite chat template.

    Modifies the tokenizer's chat template so that callers can pass
    ``adapter_name="..."`` to ``apply_chat_template()`` and have the
    correct control token inserted automatically:

    * **LoRA** adapters: token at the **beginning** of the sequence.
    * **ALoRA** adapters: token immediately before ``alora_invocation_tokens``
      in the last user message (e.g. before ``<requirements>`` for the
      requirement-checker), or right before the generation prompt for adapters
      whose invocation sequence is the assistant role token sequence and
      therefore does not appear in any user message.
    * **ALoRA, user-role-header invocation** (``alora_invocation_tokens`` decode
      to the template's user header, e.g. ``<|start_of_role|>user<|end_of_role|>``):
      the token replaces the role marker of the LAST rendered user header, the
      same position PEFT / vLLM aLoRA activate at (last occurrence of the
      invocation sequence). See :data:`ALORA_SITE_ROLE_HEADER`.

    ALoRA placement uses a two-pass Jinja2 approach embedded in the template:

    * **Pass 1** (before the message loop): scans messages for the last user
      message containing the decoded invocation text; stores its index in
      ``ns.alora_target_idx`` (stays ``-1`` when not found).
    * **Pass 2** (inside the message loop): when the current message is the
      target, splits ``content.val`` on the invocation text and rejoins with
      the control token inserted before the final occurrence.
    * **Fallback** (before ``add_generation_prompt``): fires when
      ``ns.alora_target_idx == -1``, covering adapters whose invocation
      sequence is the assistant role tokens.
    * **Role header** (only composed in when such an adapter is present): the
      message loop renders into a variable, and the last occurrence of the
      header in that text gets the control token in place of its role marker.
      Pass 1, Pass 2 and the fallback skip these adapters.

    The injection targets Granite-specific template patterns
    (``namespace()``, ``add_generation_prompt``, etc.).  The caller is
    responsible for gating invocation to Granite models only.

    A head slot that runs on an adapter (``head_adapters``, from its stream
    entry's ``adapter``) reads that adapter's state at its marker, the last
    token. The marker runs the adapter there. When the adapter would also run
    on earlier tokens -- a LoRA from the sequence start, an aLoRA invoked
    inside the last user message -- the template places the adapter's own
    token too, where it goes when the adapter is selected alone, so those
    tokens carry the adapter's K/V. Where the adapter would start at the
    marker's own position (an aLoRA invoked at the assistant header), or
    writes no K/V (Shadow Residual), the marker alone gives the same state.

    Args:
        tokenizer: HuggingFace tokenizer with a chat_template to modify.
        discovered_adapters: List of ``(adapter_path, adapter_name, technology, source)`` tuples.
        head_adapters: ``{head slot name: adapter slot name}`` for heads that
            run on an adapter.

    Returns:
        ``(template_format_name, sr_substitute_token_ids)``.  The second element
        maps each Shadow Residual adapter's name to the id of the token its
        control token displaced, which the runtime token exchange must restore.
        It is resolved here because the answer depends on the base model's
        template shape, not only on the adapter's config.
    """
    print("\nConfiguring chat template with adapter support...")

    if tokenizer.chat_template is None:
        print(
            "Warning: Base model does not have a chat template, "
            "skipping adapter configuration"
        )
        return None, {}

    base_chat_template = tokenizer.chat_template

    # Detect the template family so all injection is format-driven rather than
    # hardcoded to the granite_format role markers. Unknown templates are left verbatim.
    # Detected before the adapter mapping: an aLoRA whose invocation is the
    # format's user header is classified against it.
    fmt = detect_template_format(base_chat_template)
    if fmt is None:
        raise ValueError(
            "Chat template uses an unrecognized role-marker format "
            "(neither <|im_start|> nor <|start_of_role|> found). Adapter control "
            "tokens cannot be auto-inserted, so the composed checkpoint would ship "
            "with adapters that can never be activated via adapter_name=. Failing "
            "at compose time rather than producing a silently-broken checkpoint."
        )

    # Build adapter mapping. Adapters that declare an activation point (``alora``
    # or ``sr``) carry an anchor in their adapter_config.json; resolving it also
    # confirms which convention the checkpoint uses, and that decides placement:
    #
    #   ANCHOR_MODE_ALORA -> control token inserted *before* the invocation
    #                        sequence (or before the generation prompt).
    #   ANCHOR_MODE_SR    -> control token *replaces* the single anchor token at
    #                        the end of the generation prompt.
    #
    # ``lora`` means sequence-start placement. Shadow Residual must never take
    # that path: its adapter stream does not write the KV cache (it reuses the
    # base stream's K/V), so the adapter hidden states at prompt positions are
    # never read back, and activating before the anchor changes no output while
    # still costing compute. Callers therefore classify SR from the checkpoint
    # weights (``is_shadow_residual_adapter``) and pass ``sr`` here, rather than
    # trusting a directory label that no SR training run produces.
    # A probe slot arrives as technology ``probe``, like SR arrives as
    # ``sr``: the caller derives the placement mode (SR from the checkpoint
    # weights, probe from the manifest's ``kind``) and passes it in
    # the discovered tuple. ``technology`` is the placement axis this function
    # dispatches on; a probe is a fourth mode alongside lora / alora / sr.
    adapter_mapping: dict[str, dict[str, str]] = {}
    sr_anchors: set[str] = set()
    for adapter_info in discovered_adapters:
        adapter_path = adapter_info[0]
        adapter_name = adapter_info[1]
        technology = adapter_info[2]
        entry: dict[str, str] = {
            "token": f"<|{adapter_name}|>",
            "type": technology,
        }
        if technology in (ANCHOR_MODE_ALORA, ANCHOR_MODE_SR) and adapter_path:
            anchor_text, mode = resolve_activation_anchor(adapter_path, tokenizer)
            if technology == ANCHOR_MODE_SR and mode != ANCHOR_MODE_SR:
                raise ValueError(
                    f"Adapter '{adapter_name}' at {adapter_path} was classified as "
                    f"Shadow Residual from its weights, but its adapter_config.json "
                    f"carries 'alora_invocation_tokens' instead of "
                    f"'last_context_token'. SR activates by replacing a single "
                    f"anchor token, so the checkpoint and its metadata disagree."
                )
            entry["type"] = mode
            if mode == ANCHOR_MODE_SR:
                sr_anchors.add(anchor_text)
            else:
                if not _alora_markup_invocation_is_placeable(anchor_text, fmt):
                    raise ValueError(
                        f"Adapter '{adapter_name}' at {adapter_path} has "
                        f"alora_invocation_tokens that decode to {anchor_text!r}, "
                        f"which contains chat-template markup the composer cannot "
                        f"place. Supported aLoRA invocations are text inside the "
                        f"last user message (e.g. '### DECISION'), the user role "
                        f"header {fmt.user_role_header!r}, or the start of the "
                        f"assistant generation prompt "
                        f"{fmt.assistant_role_header!r}. Any other markup would "
                        f"activate the adapter at the generation prompt instead "
                        f"of where PEFT / vLLM aLoRA activate it (the last "
                        f"occurrence of the invocation)."
                    )
                entry["invocation_text"] = anchor_text
                # Chars the first invocation token spans; Pass 2 drops exactly
                # these from the tail so the runtime embedding swap does not
                # duplicate the first token (see _alora_invocation_drop_chars).
                # Re-encode the decoded invocation text with this tokenizer to
                # get the first token id (mirrors the SR encode round-trip).
                first_invocation_id = tokenizer.encode(
                    anchor_text, add_special_tokens=False
                )[0]
                entry["invocation_drop_chars"] = str(
                    _alora_invocation_drop_chars(first_invocation_id, tokenizer)
                )
                if anchor_text == fmt.user_role_header:
                    if fmt.name != _GRANITE_FORMAT.name:
                        raise ValueError(
                            f"Adapter '{adapter_name}' at {adapter_path} is invoked by "
                            f"the user role header {anchor_text!r}. Role-header "
                            f"invocation is implemented for the granite_format "
                            f"(<|start_of_role|>) template only, not {fmt.name}."
                        )
                    entry["invocation_site"] = ALORA_SITE_ROLE_HEADER
        adapter_mapping[adapter_name] = entry
    role_header_adapters = [
        name
        for name, info in adapter_mapping.items()
        if info.get("invocation_site") == ALORA_SITE_ROLE_HEADER
    ]
    if role_header_adapters and sr_anchors:
        raise ValueError(
            f"Role-header aLoRA adapters {role_header_adapters} cannot share a "
            f"checkpoint with Shadow Residual adapters."
        )

    # A head on a single-stream adapter (LoRA or aLoRA) carries that adapter's
    # token and placement in its own entry, under 'adapter_token' and the
    # adapter's placement fields; the template places the adapter's token
    # where it goes, then the head's marker last. A Shadow Residual adapter
    # needs no token of its own (see the docstring).
    for head, adapter in (head_adapters or {}).items():
        if head not in adapter_mapping or adapter not in adapter_mapping:
            raise ValueError(
                f"head_adapters names {head!r} -> {adapter!r}, but the chat "
                f"template has no such slot ({sorted(adapter_mapping)})."
            )
        target = adapter_mapping[adapter]
        if adapter_mapping[head]["type"] != ANCHOR_MODE_PROBE:
            raise ValueError(f"head_adapters key {head!r} is not a head slot.")
        if target["type"] == ANCHOR_MODE_SR:
            continue
        if target["type"] not in ("lora", ANCHOR_MODE_ALORA):
            raise ValueError(
                f"Head {head!r} runs on {adapter!r}, a {target['type']!r} slot; "
                "a head runs on a LoRA, aLoRA or Shadow Residual adapter."
            )
        adapter_mapping[head]["adapter_token"] = target["token"]
        adapter_mapping[head]["adapter_type"] = target["type"]
        for key in ("invocation_text", "invocation_drop_chars", "invocation_site"):
            if key in target:
                adapter_mapping[head][key] = target[key]

    if len(sr_anchors) > 1:
        raise ValueError(
            f"Shadow Residual adapters in one checkpoint must share a "
            f"last_context_token (it is baked into the chat template), but got "
            f"{sorted(sr_anchors)}. These adapters were trained against "
            f"different base models."
        )

    mapping_entries = []
    for adapter_name, info in adapter_mapping.items():
        # ``type`` is the placement mode: lora (sequence start) / alora (before
        # the invocation text) / sr (replaces the generation-prompt anchor) /
        # probe (very last token, after the last turn's close).
        fields = [f"'token': '{info['token']}'", f"'type': '{info['type']}'"]
        if "adapter_token" in info:
            fields += [
                f"'adapter_token': '{info['adapter_token']}'",
                f"'adapter_type': '{info['adapter_type']}'",
            ]
        if "invocation_text" in info:
            fields += [
                f"'invocation_text': '{info['invocation_text']}'",
                f"'invocation_drop_chars': {info['invocation_drop_chars']}",
            ]
            if "invocation_site" in info:
                fields.append(f"'invocation_site': '{info['invocation_site']}'")
        mapping_entries.append(f"    '{adapter_name}': {{" + ", ".join(fields) + "}")
    adapter_map_def = (
        "{%- set adapter_map = {\n" + ",\n".join(mapping_entries) + "\n} %}\n"
    )

    adapter_lookup = """{#- Look up adapter token, type, and invocation text from adapter_name -#}
{%- set adapter_token = '' %}
{%- set adapter_type = '' %}
{%- set adapter_invocation_text = '' %}
{%- set adapter_invocation_drop_chars = 1 %}
{%- set adapter_invocation_site = '' %}
{%- set head_token = '' %}
{%- if adapter_name is defined and adapter_name in adapter_map %}
{%- set adapter_token = adapter_map[adapter_name]['token'] %}
{%- set adapter_type = adapter_map[adapter_name]['type'] %}
{%- if adapter_type == 'probe' %}
{%- set head_token = adapter_token %}
{%- if 'adapter_token' in adapter_map[adapter_name] %}
{#- A head on a single-stream adapter: the adapter's own token goes where
    that adapter goes; the head's marker still goes last. -#}
{%- set adapter_token = adapter_map[adapter_name]['adapter_token'] %}
{%- set adapter_type = adapter_map[adapter_name]['adapter_type'] %}
{%- else %}
{%- set adapter_token = '' %}
{%- set adapter_type = '' %}
{%- endif %}
{%- endif %}
{%- if adapter_type == 'alora' %}
{%- set adapter_invocation_text = adapter_map[adapter_name]['invocation_text'] %}
{%- set adapter_invocation_drop_chars = adapter_map[adapter_name]['invocation_drop_chars'] %}
{%- if 'invocation_site' in adapter_map[adapter_name] %}
{%- set adapter_invocation_site = adapter_map[adapter_name]['invocation_site'] %}
{%- endif %}
{%- endif %}
{%- endif %}
{#- A probe reads its verdict at the marker, so nothing may follow it:
    drop the generation prompt even when the caller asks for one. -#}
{%- set probe_mode = head_token != '' %}
{%- if probe_mode %}
{%- set add_generation_prompt = false %}
{%- endif %}

"""

    marker = fmt.role_open_marker
    content_var = fmt.content_accessor

    # LoRA prefix: emit the control token at the sequence start AND arm
    # skip_next_role_marker so the template's very next role-open marker
    # emission is suppressed. This avoids a duplicate-embedding OOD at runtime:
    # the runtime swap replaces the control token's embedding with the
    # role-open marker's embedding, and without this drop the sequence would
    # carry two identical embeddings back-to-back.
    lora_prefix_insertion = """{#- For lora adapters: insert activation token at the very beginning -#}
{%- if adapter_token and adapter_type == 'lora' %}
{{- adapter_token }}
{%- set ns.skip_next_role_marker = true %}
{%- endif %}

"""

    # Pass 1: scan messages before the main loop to find the target user message.
    # We iterate with a different loop variable (_msg) to avoid shadowing the
    # main-loop variable. Using the last occurrence (not first) so multi-turn
    # conversations always activate on the final user turn, which is the one
    # being answered. We iterate the SAME source list the main loop walks
    # (``fmt.loop_var_source``) so ``loop.index0`` here aligns with the main
    # loop's ``loop.index0`` used in Pass 2 (ChatML strips the system message
    # into ``loop_messages``; using ``messages`` would misalign the index).
    alora_pass1 = (
        """{#- ALoRA Pass 1: find the last user message containing the invocation text.
     ns.alora_target_idx stays -1 when the invocation sequence is the assistant role
     token sequence (not present in any user message); the fallback insertion below
     handles that case. A role-header invocation is template markup, not content:
     it is skipped here (alora_target_idx stays -1, so Pass 2 is a no-op too) and
     placed by the role-header wrap of the message loop. -#}
{%- if ns.adapter_type == 'alora' and ns.adapter_invocation_text and ns.adapter_invocation_site != '"""
        + ALORA_SITE_ROLE_HEADER
        + """' %}
    {%- for _msg in """
        + fmt.loop_var_source
        + """ %}
        {%- if _msg.role == 'user' %}
            {%- if _msg.content is string and ns.adapter_invocation_text in _msg.content %}
                {%- set ns.alora_target_idx = loop.index0 %}
            {%- elif _msg.content is not string and _msg.content is iterable %}
                {%- set _msg_idx = loop.index0 %}
                {%- for _entry in _msg.content %}
                    {%- if _entry.type == 'text' and ns.adapter_invocation_text in _entry.text %}
                        {%- set ns.alora_target_idx = _msg_idx %}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
        {%- endif %}
    {%- endfor %}
{%- endif %}
"""
    )

    # Pass 2: runs inside the main message loop after the content variable is
    # assembled. rsplit(..., 1) splits on the last occurrence so the token
    # lands in the right place when the invocation text appears more than once
    # in the message.
    #
    # Token drop (mirrors the role-marker skip-once flag used for LoRA /
    # assistant-boundary ALoRA): we omit the FIRST TOKEN of the invocation
    # text. The runtime embedding swap replaces the control-token embedding with
    # the first-invocation-token's embedding; writing the full invocation text
    # after the control token would then produce two copies of that
    # first-invocation-token back to back — an OOD pattern at the swap site.
    #
    # Jinja can only slice the invocation *string*, not its tokens, so the drop
    # is expressed as a per-adapter character count baked into ``adapter_map``
    # (``invocation_drop_chars`` = the length of the first invocation token's
    # decoded text; see ``get_alora_invocation_drop_chars``). For most Granite
    # invocations the first token is a lone '<' (drop 1), but some — e.g.
    # ``<context>`` (first token ``<context``), ``<citation>``, ``<hallucination>``
    # under tokenizers >= 0.23.1 — tokenize with a multi-character first token,
    # where a hardcoded 1-char drop would leave a partial token in the tail.
    # Computing the count at compose time keeps the string slice equivalent to a
    # first-token drop regardless of the tokenizer's merges. For ChatML the
    # trained 4.2 adapters use the assistant-boundary invocation
    # (<|im_start|>assistant\\n) and therefore take the fallback path below, not
    # Pass 2. The invariant is guarded by the property test in
    # test_chat_template.py.
    #
    # ``content_var`` is ``content.val`` for the granite_format namespace-object content
    # or ``content`` for ChatML's plain-string content.
    alora_pass2 = (
        """    {#- ALoRA Pass 2: inject activation token AND drop the first token's
         chars of the invocation text so the runtime-swapped embedding doesn't duplicate. -#}
    {%- if loop.index0 == ns.alora_target_idx %}
        {%- set _parts = """
        + content_var
        + """.rsplit(ns.adapter_invocation_text, 1) %}
        {%- if _parts | length > 1 %}
            {%- set """
        + content_var
        + """ = _parts[0] + ns.adapter_token + ns.adapter_invocation_text[ns.adapter_invocation_drop_chars:] + _parts[1] %}
        {%- endif %}
    {%- endif %}
"""
    )

    # Fallback for adapters whose invocation sequence is the assistant role tokens:
    # Pass 1 never sets alora_target_idx >= 0 for those, so we emit here instead.
    # Also arm skip_next_role_marker so the generation-prompt role marker
    # that would immediately follow is suppressed — mirrors the LoRA rationale:
    # the runtime swap replaces the control token's embedding with the first
    # invocation token's embedding (the role-open marker), so without this drop
    # the sequence would carry two identical embeddings back-to-back. For ChatML
    # the generation prompt is ``<|im_start|>assistant\\n<think>...`` so the
    # suppressed marker is ``<|im_start|>`` and the trailing ``assistant\\n<think>``
    # is preserved.
    alora_insertion = (
        """{#- ALoRA fallback: insert activation token right before generation prompt.
     Only fires when Pass 1 found no user message with the invocation text
     (alora_target_idx == -1), meaning the adapter activates at the assistant
     role token boundary rather than inside a user message. Never fires for a
     role-header invocation, which the message-loop wrap places instead, nor for
     a head on this adapter: its marker takes exactly this position and runs the
     adapter there. -#}
{%- if ns.adapter_token and ns.adapter_type == 'alora' and ns.alora_target_idx == -1 and ns.adapter_invocation_site != '"""
        + ALORA_SITE_ROLE_HEADER
        + """' and not probe_mode %}
{{- ns.adapter_token }}
{%- set ns.skip_next_role_marker = true %}
{%- endif %}
"""
    )

    # Build the modified template
    modified_chat_template = adapter_map_def + adapter_lookup + base_chat_template

    # Merge adapter variables into the ns namespace so they survive loop
    # iterations. alora_target_idx initializes to -1; Pass 1 updates it at
    # render time. ChatML redefines ``ns`` after the system-message split, so we
    # merge into the LAST ``set ns = namespace(...)`` (fmt.ns_merge_last);
    # granite_format has a single ns definition, so we take the first. Done BEFORE the
    # LoRA-prefix insertion so the prefix can be anchored right after this ns
    # definition (the adapter vars must be in scope where the prefix runs).
    ns_pattern = r"(\{%- set ns = namespace\([^)]*)\)"
    ns_matches = list(re.finditer(ns_pattern, modified_chat_template))
    ns_end_after_merge = None
    if ns_matches:
        match = ns_matches[-1] if fmt.ns_merge_last else ns_matches[0]
        ns_def = match.group(1)
        if not ns_def.strip().endswith("("):
            ns_def += ","
        ns_def += (
            "\n                       adapter_token=adapter_token,"
            "\n                       adapter_type=adapter_type,"
            "\n                       adapter_invocation_text=adapter_invocation_text,"
            "\n                       adapter_invocation_drop_chars=adapter_invocation_drop_chars,"
            "\n                       adapter_invocation_site=adapter_invocation_site,"
            "\n                       alora_target_idx=-1,"
            # history_adapters state (SR only): the assistant message being visited.
            + ("\n                       assistant_idx=0," if sr_anchors else "")
            + "\n                       skip_next_role_marker=false"
            "\n                       )"
        )
        modified_chat_template = (
            modified_chat_template[: match.start()]
            + ns_def
            + modified_chat_template[match.end() :]
        )
        # Position just AFTER the closing ``%}`` of the (rewritten) ns tag —
        # the earliest point at which the adapter vars are in scope and outside
        # the Jinja statement block. The regex captured up to the ``)`` only, so
        # we advance past the ``%}`` that follows. (The unqualified
        # adapter_token/adapter_type in the LoRA prefix are qualified to ns.*
        # after the prefix is inserted below.)
        ns_close_search_from = match.start() + len(ns_def)
        close_idx = modified_chat_template.find("%}", ns_close_search_from)
        ns_end_after_merge = (
            close_idx + len("%}") if close_idx != -1 else ns_close_search_from
        )

    # Insert the LoRA prefix. It must run (a) after the ns definition carrying
    # the adapter vars and (b) before the first role-marker emission, so the
    # control token lands at sequence position 0.
    #
    # Legacy: the single ns is in the preamble and the first emission is the
    # optional system header; anchoring on the first message-start pattern
    # (which sits after that ns) works.
    #
    # ChatML: ``ns`` is redefined AFTER the system-message split but BEFORE the
    # system header is emitted, so we anchor right at the end of that ns
    # definition — after it the adapter vars are in scope and no role marker has
    # been emitted yet.
    if fmt.name == "chatml" and ns_end_after_merge is not None:
        lora_insert_at = ns_end_after_merge
        modified_chat_template = (
            modified_chat_template[:lora_insert_at]
            + "\n"
            + lora_prefix_insertion
            + modified_chat_template[lora_insert_at:]
        )
    else:
        message_start_patterns = [
            r"(\{%- if messages\[0\])",
            r"(\{%- if system_message)",
            r"(\{%- for message in " + fmt.loop_var_source + r")",
            r"(\{%- for message in)",
        ]
        lora_insert_at = None
        for pattern in message_start_patterns:
            m = re.search(pattern, modified_chat_template)
            if m:
                lora_insert_at = m.start()
                break
        if lora_insert_at is not None:
            modified_chat_template = (
                modified_chat_template[:lora_insert_at]
                + lora_prefix_insertion
                + modified_chat_template[lora_insert_at:]
            )
        else:
            modified_chat_template = (
                adapter_map_def
                + adapter_lookup
                + lora_prefix_insertion
                + modified_chat_template[len(adapter_map_def + adapter_lookup) :]
            )

    # The LoRA prefix uses unqualified adapter_token/adapter_type; qualify them
    # to ns.* now that the prefix has been inserted (the ns namespace carries
    # these vars so they survive loop iterations).
    modified_chat_template = modified_chat_template.replace(
        "{%- if adapter_token and adapter_type ==",
        "{%- if ns.adapter_token and ns.adapter_type ==",
    )
    modified_chat_template = modified_chat_template.replace(
        "{{- adapter_token }}", "{{- ns.adapter_token }}"
    )

    # Inject Pass 1 immediately before the main message loop
    for_loop_pattern = r"(\{%- for message in " + fmt.loop_var_source + r" %\})"
    match = re.search(for_loop_pattern, modified_chat_template)
    if match:
        insertion_point = match.start()
        modified_chat_template = (
            modified_chat_template[:insertion_point]
            + alora_pass1
            + modified_chat_template[insertion_point:]
        )

    # Inject Pass 2 inside the loop, after the content variable is built, before
    # the role-dispatch branch. For ChatML the content variable is assigned
    # inside the user/system branch (``{%- set content = message.content | string %}``)
    # AFTER the branch opens, so injecting Pass 2 right before the branch would
    # run before content exists. Instead, for ChatML we inject just after that
    # per-branch content assignment; for granite_format we inject before the branch
    # (content.val is already assembled at the top of the loop body).
    if fmt.name == "chatml":
        chatml_content_set = "{%- set content = message.content | string %}"
        idx = modified_chat_template.find(chatml_content_set)
        if idx != -1:
            insertion_point = idx + len(chatml_content_set)
            modified_chat_template = (
                modified_chat_template[:insertion_point]
                + "\n"
                + alora_pass2
                + modified_chat_template[insertion_point:]
            )
        # Normalize every message's content to a plain string BEFORE the loop.
        # vLLM's content-format auto-detector resolves to 'openai' whenever a
        # template iterates message.content (which the ALoRA Pass 1 scan above
        # does), and then feeds every content as a parts list — assistant history
        # included, since it wraps plain strings too. ChatML's branches variously
        # repr that list, silently drop it, or raise on it, so normalizing once
        # up front is what makes all of them correct; patching each branch is
        # only ever as complete as the list of branches someone remembered.
        # Text-only here; the audio pass upgrades this same block.
        modified_chat_template = _inject_chatml_content_flatten(
            modified_chat_template, marker=None
        )
        # Not covered by the pass above: the preamble reads messages[0]["content"]
        # directly, before loop_messages exists, and concatenates it to a string.
        modified_chat_template = _inject_chatml_system_message_flatten(
            modified_chat_template
        )
    else:
        match = re.search(fmt.user_role_anchor_re, modified_chat_template)
        if match:
            insertion_point = match.start()
            modified_chat_template = (
                modified_chat_template[:insertion_point]
                + alora_pass2
                + modified_chat_template[insertion_point:]
            )

    # Probe placement: the marker is the very last token, after the last
    # turn's close.
    if any(i["type"] == ANCHOR_MODE_PROBE for i in adapter_mapping.values()):
        modified_chat_template += "\n{%- if probe_mode %}{{- head_token }}{%- endif %}"

    # Insert alora fallback before generation prompt
    gen_prompt_pattern = r"(\{%- if add_generation_prompt %\})"
    match = re.search(gen_prompt_pattern, modified_chat_template)
    if match:
        insertion_point = match.start()
        modified_chat_template = (
            modified_chat_template[:insertion_point]
            + alora_insertion
            + modified_chat_template[insertion_point:]
        )
    else:
        modified_chat_template += "\n" + alora_insertion

    # Role-header aLoRA placement: only composed in when such an adapter exists,
    # so every other checkpoint's template keeps its exact shape.
    if role_header_adapters:
        modified_chat_template = _wrap_message_loop_for_role_header_alora(
            modified_chat_template, fmt.loop_var_source
        )

    # Shadow Residual placement: rewrite the generation prompt so its final
    # token (the adapter's ``last_context_token``) is emitted as the control
    # token instead. Runs before the skip-once wrappers below so it sees the
    # base template's original emission literals.
    sr_replacements = 0
    sr_site = ""
    sr_substitute_token_ids: dict[str, int] = {}
    if sr_anchors:
        (
            modified_chat_template,
            sr_site,
            sr_replacements,
            sr_header,
            sr_literals,
        ) = _replace_anchor_in_generation_prompt(
            modified_chat_template, next(iter(sr_anchors)), tokenizer
        )
        # The runtime swap must restore the token the control token displaced,
        # which is the resolved site — not necessarily the declared anchor.
        site_id = tokenizer.encode(sr_site, add_special_tokens=False)[0]
        sr_substitute_token_ids = {
            name: site_id
            for name, info in adapter_mapping.items()
            if info["type"] == ANCHOR_MODE_SR
        }
        modified_chat_template = _wrap_message_loop_for_history_adapters(
            modified_chat_template,
            fmt.loop_var_source,
            sr_header,
            sr_site,
            sr_literals,
        )

    # Skip-once wrapper for every role-open marker emission in the template.
    # ns.skip_next_role_marker is set to true immediately after a LoRA or
    # assistant-boundary ALoRA control token is emitted; the very next role
    # marker consumes the flag and is suppressed. Prevents a duplicate
    # embedding at position 1 (see lora_prefix_insertion / alora_insertion
    # comments).
    #
    # Every role-open marker in the base template appears inside a string
    # literal, either merged with the following role text
    # ('<|start_of_role|>user<|end_of_role|>' / "<|im_start|>system\\n") or
    # standalone ('<|start_of_role|>' + message.role + ... / '<|im_start|>' +
    # message.role + '\\n'). We split at the marker boundary and route only that
    # fragment through the skip-once Jinja block.
    skip_once_block = (
        "{%- if ns.skip_next_role_marker %}"
        "{%- set ns.skip_next_role_marker = false %}"
        "{%- else %}"
        "{{- '" + marker + "' }}"
        "{%- endif %}"
    )
    # Case A: role marker as a standalone literal at the start of a
    # concatenation ({{- '<marker>' + expr + ... }}). Replace the literal
    # emission with the skip block; the rest of the expression stays. Must run
    # before Case B so the standalone marker is consumed and the leftover
    # (``message.role + ...``) is not re-matched.
    modified_chat_template = re.sub(
        fmt.skip_once_re_standalone,
        skip_once_block + "\n        {{- ",
        modified_chat_template,
    )

    # Case B: merged role literal ('<marker>ROLE...'), with or without trailing
    # concatenation. Split the literal so only the marker prefix goes through
    # the skip block and the rest (role text + anything) emits normally. The
    # ChatML variant captures the quote char (group 1), the literal remainder
    # after the marker (group 2), and any trailing ``+``/``~`` concatenation
    # (group 3). The granite_format variant has no quote-char group: remainder is group
    # 1 and tail is group 2.
    def _split_merged(match: "re.Match") -> str:
        if fmt.name == "chatml":
            quote = match.group(1)
            remainder = match.group(2)
            tail = match.group(3)
        else:
            quote = "'"
            remainder = match.group(1)
            tail = match.group(2)
        return (
            skip_once_block
            + "\n        {{- "
            + quote
            + remainder
            + quote
            + tail
            + " }}"
        )

    modified_chat_template = re.sub(
        fmt.skip_once_re_merged,
        _split_merged,
        modified_chat_template,
    )

    tokenizer.chat_template = modified_chat_template
    print(f"Chat template configured with {len(adapter_mapping)} adapter mappings:")
    for adapter_name, info in adapter_mapping.items():
        if info["type"] == ANCHOR_MODE_PROBE:
            placement = "after the last turn's close (last token; read point = marker)"
        elif info["type"] == ANCHOR_MODE_SR:
            placement = f"replacing '{sr_site}' in the generation prompt"
            anchor = next(iter(sr_anchors))
            if sr_site != anchor:
                placement += (
                    f" (its last_context_token '{anchor}' is absent from some "
                    f"render paths; '{sr_site}' is common to all of them)"
                )
        elif info.get("invocation_site") == ALORA_SITE_ROLE_HEADER:
            placement = (
                f"replacing the role marker of the last rendered "
                f"'{info['invocation_text']}' (last occurrence, as PEFT aLoRA)"
            )
        elif "invocation_text" in info:
            placement = f"before '{info['invocation_text']}' in last user message"
        elif info["type"] == ANCHOR_MODE_ALORA:
            placement = "before generation prompt (fallback)"
        else:
            placement = "at the beginning of the sequence"
        print(f"  - {adapter_name}: {info['token']} ({info['type']}) → {placement}")
    print(f"  Template format: {fmt.name} (role marker {fmt.role_open_marker!r})")
    print("Adapter token insertion logic added:")
    print("  - LoRA tokens: inserted at BEGINNING of sequence")
    print(
        "  - ALoRA tokens (user-message invocation): before invocation text in last user message"
    )
    print("  - ALoRA tokens (role-token invocation): before generation prompt")
    if role_header_adapters:
        print(
            "  - ALoRA tokens (user-role-header invocation): replace the role marker "
            "of the last rendered user header"
        )
    if sr_replacements:
        print(
            f"  - SR tokens: substituted for {sr_site!r} in all "
            f"{sr_replacements} generation-prompt render path(s)"
        )
        print(
            f"  - SR history: history_adapters=[...] restores {sr_site!r} -> "
            f"control token in earlier assistant turns"
        )
    return fmt.name, sr_substitute_token_ids
