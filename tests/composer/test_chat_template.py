# SPDX-License-Identifier: Apache-2.0
"""Render-level tests for configure_chat_template() against the real Granite template.

Uses ``fixtures/granite_chat_template.jinja`` (copied from Granite 4.1, identical
to 4.0 at all injection anchor points) so that the injection code — regex search
for anchor patterns, ns namespace merge, Pass 1 / Pass 2 / fallback block
placement — is exercised against the real template rather than a hand-written
approximation.

``_decode_alora_invocation_text`` is patched in ``TestConfigureChatTemplate``;
those tests verify that the assembled template produces correct rendered output,
not adapter I/O.

``TestEndToEndAdapterConfigToRender`` exercises the full unpatched pipeline:
adapter_config.json → _decode_alora_invocation_text → configure_chat_template →
rendered output.  Uses minimal adapter fixtures in ``fixtures/``.

Code paths covered:
  - LoRA prefix path  (``ns.adapter_type == 'lora'``)
  - ALoRA Pass 1 + Pass 2  (invocation text found in last user message)
  - ALoRA fallback  (invocation text absent → ``ns.alora_target_idx == -1``)
  - No adapter  (``adapter_name`` undefined → no-op)
  - End-to-end: adapter_config.json → render (no patching)
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from jinja2 import Environment

from granite_switch.composer.tokenizer_setup import (
    ANCHOR_MODE_HEAD,
    _wrap_message_loop_for_history_adapters,
    add_control_tokens,
    configure_audio_chat_template,
    configure_chat_template,
    detect_template_format,
)

_PATCH_TARGET = "granite_switch.composer.tokenizer_setup._decode_alora_invocation_text"

_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
with open(os.path.join(_FIXTURES, "granite_chat_template.jinja")) as _f:
    _GRANITE_TEMPLATE = _f.read()
with open(os.path.join(_FIXTURES, "granite_chatml_template.jinja")) as _f:
    _CHATML_TEMPLATE = _f.read()


class _MarkerTokenizer(SimpleNamespace):
    """Minimal tokenizer for the mock-patched template tests. The canned
    invocations these tests use all begin with a standalone-tokenizing marker
    ('<' for granite_format, '<|im_start|>' for ChatML). ``encode`` returns that
    marker's stable id as token 0 and ``decode`` maps it back, so the compose
    path can size the Pass-2 first-token drop (len(marker)) without a full
    tokenizer. Longer markers are checked first so '<|im_start|>' wins over '<'.
    """

    # Stable id <-> marker table (ids well outside any real vocab range used here).
    _ID_TO_MARKER = {900001: "<|im_start|>", 900002: "<"}

    def encode(self, text, add_special_tokens=False):
        for marker_id, marker in self._ID_TO_MARKER.items():
            if text.startswith(marker):
                # marker id, then a single lumped id (1) for the remainder.
                return [marker_id] if text == marker else [marker_id, 1]
        return [1]

    def decode(self, token_ids, skip_special_tokens=False):
        ids = list(token_ids)
        if len(ids) == 1 and ids[0] in self._ID_TO_MARKER:
            return self._ID_TO_MARKER[ids[0]]
        raise KeyError(tuple(ids))


def _make_tokenizer():
    return _MarkerTokenizer(chat_template=_GRANITE_TEMPLATE)


def _render(tokenizer, **kwargs):
    return Environment().from_string(tokenizer.chat_template).render(**kwargs)


class TestConfigureChatTemplate:
    def test_lora_prefix_path(self):
        """LoRA: activation token emitted at the very start of the sequence.

        The skip-once flag set by lora_prefix_insertion suppresses the very
        next <|start_of_role|>, so the rendered output is
        '<|ctx_rel|>user<|end_of_role|>...', not
        '<|ctx_rel|><|start_of_role|>user<|end_of_role|>...'. This keeps the
        runtime embedding-swap from producing two identical consecutive
        embeddings (see tokenizer_setup.py lora_prefix_insertion comment).
        """
        tokenizer = _make_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "ctx_rel", "lora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
            adapter_name="ctx_rel",
        )
        assert result.startswith("<|ctx_rel|>user<|end_of_role|>"), (
            f"expected <|ctx_rel|> followed by 'user<|end_of_role|>' "
            f"(skip-once suppressed <|start_of_role|>), got {result[:80]!r}"
        )
        # Exactly one <|start_of_role|> should survive: the assistant turn.
        assert result.count("<|start_of_role|>") == 1

    def test_alora_pass1_pass2_path(self):
        """ALoRA Pass 1+2: token inserted in last user message, first char of
        invocation text dropped.

        Pass 1 finds the user message containing '<requirements>' and sets
        ns.alora_target_idx. Pass 2 splits content.val on '<requirements>'
        and rejoins with the control token followed by the invocation text
        MINUS its first character ('<' is dropped). The runtime swap
        replaces the control token's embedding with '<'s embedding, so the
        sequence tokenizes the same as '<requirements>' with no duplicate.
        The fallback block does NOT fire (alora_target_idx >= 0).
        """
        with patch(_PATCH_TARGET, return_value="<requirements>"):
            tokenizer = _make_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "req_check", "alora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "<requirements>req1\nreq2"}],
            add_generation_prompt=True,
            adapter_name="req_check",
        )
        # Token immediately precedes the invocation text (minus first char)
        # inside the user turn: "<|req_check|>requirements>" (no '<').
        user_turn_header = "<|start_of_role|>user<|end_of_role|>"
        assert user_turn_header + "<|req_check|>requirements>" in result
        # And the literal "<|req_check|><requirements>" should NOT appear —
        # the leading '<' must have been dropped.
        assert "<|req_check|><requirements>" not in result
        # Fallback did not fire: token is not immediately before generation prompt
        gen_prompt = "<|start_of_role|>assistant<|end_of_role|>"
        last_gen_pos = result.rindex(gen_prompt)
        assert (
            result[last_gen_pos - len("<|req_check|>") : last_gen_pos]
            != "<|req_check|>"
        )

    def test_alora_fallback_path(self):
        """ALoRA fallback: token emitted before generation prompt when invocation text is absent.

        Pass 1 scans all user messages and finds none containing the decoded invocation
        text (here the assistant role token sequence), so ns.alora_target_idx stays -1
        and the fallback block fires.
        """
        with patch(
            _PATCH_TARGET, return_value="<|start_of_role|>assistant<|end_of_role|>"
        ):
            tokenizer = _make_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "answerability", "alora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
            adapter_name="answerability",
        )
        assert "<|answerability|>" in result
        # Token appears immediately before what would have been the generation
        # prompt's <|start_of_role|>. The skip-once flag set by alora_insertion
        # suppresses that <|start_of_role|>, so the rendered output has
        # "<|answerability|>assistant<|end_of_role|>" — no role marker between
        # the control token and the role name. Prevents a duplicate-embedding
        # OOD at position 1 after the runtime swap (see tokenizer_setup.py
        # alora_insertion comment).
        token = "<|answerability|>"
        token_pos = result.index(token)
        after = result[token_pos + len(token) :]
        assert after.startswith("assistant<|end_of_role|>"), (
            f"expected 'assistant<|end_of_role|>' immediately after "
            f"{token!r}, got {after[:60]!r}"
        )
        # Only one <|start_of_role|> should survive: the one before the user turn.
        assert result.count("<|start_of_role|>") == 1

    def test_alora_pass1_pass2_iterable_content(self):
        """ALoRA Pass 1+2: token inserted correctly when message content is a list of parts.

        When content is iterable (multi-part), Pass 1 must record the *message* index
        (outer loop), not the entry index (inner loop).  A previous bug used the inner
        loop.index0, causing the wrong message to be targeted in Pass 2 and a
        subsequent crash on _parts[1] when rsplit found no separator.
        """
        with patch(_PATCH_TARGET, return_value="<requirements>"):
            tokenizer = _make_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "req_check", "alora")])

        messages = [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check this: <requirements>req1\nreq2"},
                ],
            },
        ]
        result = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="req_check",
        )
        # Token appears before the invocation text, and the invocation
        # text's first character ('<') has been dropped.
        assert "<|req_check|>requirements>" in result
        assert "<|req_check|><requirements>" not in result
        assert result.index("<|req_check|>") > result.index(
            "<|start_of_role|>user<|end_of_role|>"
        )
        # Fallback must NOT also fire
        gen_prompt = "<|start_of_role|>assistant<|end_of_role|>"
        last_gen_pos = result.rindex(gen_prompt)
        assert (
            result[last_gen_pos - len("<|req_check|>") : last_gen_pos]
            != "<|req_check|>"
        )

    def test_skip_once_is_single_shot(self):
        """Skip-once flag consumes itself: only the first <|start_of_role|>
        after a LoRA control token is suppressed; later role markers emit."""
        tokenizer = _make_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "my_lora", "lora")])

        # Two user turns so the template emits <|start_of_role|> three times:
        # once per user turn + once for the generation prompt. Only the very
        # first one should be suppressed.
        result = _render(
            tokenizer,
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "second"},
            ],
            add_generation_prompt=True,
            adapter_name="my_lora",
        )
        assert result.startswith("<|my_lora|>user<|end_of_role|>"), (
            f"first <|start_of_role|> should be suppressed; got {result[:80]!r}"
        )
        # Four role markers would be emitted normally (first user, assistant,
        # second user, assistant-generation-prompt). Skip-once removes the
        # first → exactly three survive.
        assert result.count("<|start_of_role|>") == 3

    def test_no_adapter_no_tokens(self):
        """Without adapter_name the rendered output is identical to the original template."""
        messages = [{"role": "user", "content": "Hello"}]
        original = _render(
            _make_tokenizer(), messages=messages, add_generation_prompt=True
        )

        with patch(_PATCH_TARGET, return_value="<requirements>"):
            tokenizer = _make_tokenizer()
            configure_chat_template(
                tokenizer,
                [("/path/a", "ctx_rel", "lora"), ("/path/b", "req_check", "alora")],
            )
        modified = _render(tokenizer, messages=messages, add_generation_prompt=True)

        assert modified == original


# Release tier: the property is about how the real BPE vocabulary splits these
# strings, which is exactly what the fake bases leave out (one token per byte), so
# there is no fake counterpart that would test anything.
@pytest.mark.release
class TestInvocationFirstCharDropProperty:
    """Standalone property test on a real Granite tokenizer for the invariant
    the Pass-2 edit relies on: dropping the first *token's worth of characters*
    from an ALoRA invocation text yields the same tail-token sequence as
    tokenizing the full invocation text and dropping its first token.

    Pass 2 slices the invocation *string* by a per-adapter character count
    (``invocation_drop_chars`` == ``len(decode(first_token))``, computed at
    compose time by ``get_alora_invocation_drop_chars``). This test confirms
    that character-level slice reconstructs a clean first-token drop even when
    the first token spans multiple characters (e.g. ``<context>`` ->
    ``<context`` under tokenizers >= 0.23.1). If a future tokenizer change made
    the tail retokenize differently after the split, this would catch it.
    """

    _INVOCATIONS = [
        "<requirements>",
        "<certainty>",
        "<guardian>",
        "<context>",
        "<citation>",
        "<hallucination>",
    ]

    def _get_tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("ibm-granite/granite-4.1-3b")

    def test_token_char_drop_equals_first_token_drop(self):
        """Dropping ``len(decode(first_token))`` characters from the string must
        equal dropping the first token from the id sequence."""
        tok = self._get_tokenizer()
        for invocation in self._INVOCATIONS:
            full_ids = tok(invocation, add_special_tokens=False).input_ids
            drop_chars = len(tok.decode([full_ids[0]], skip_special_tokens=False))
            dropped_ids = tok(
                invocation[drop_chars:], add_special_tokens=False
            ).input_ids
            assert full_ids[1:] == dropped_ids, (
                f"invocation {invocation!r}: dropping {drop_chars} char(s) of the "
                f"string produced tokens {dropped_ids} but the tail of the "
                f"full tokenization is {full_ids[1:]}"
            )

    def test_first_token_decodes_to_invocation_prefix(self):
        """Sanity: the first token must decode to a prefix of the invocation
        string, so the character-count drop lands on a token boundary."""
        tok = self._get_tokenizer()
        for invocation in self._INVOCATIONS:
            first_id = tok(invocation, add_special_tokens=False).input_ids[0]
            first_str = tok.decode([first_id], skip_special_tokens=False)
            assert invocation.startswith(first_str), (
                f"invocation {invocation!r}: first token decodes to "
                f"{first_str!r}, which is not a prefix of the invocation"
            )


class _FixtureTokenizer:
    """Tokenizer with a decode map for fixture adapter token IDs.

    ``decode_map`` maps an id-tuple to its text. ``decode`` looks up whole
    tuples; single-id decodes (used to size the Pass-2 first-token drop) fall
    back to a per-id map derived from the single-id entries. ``encode`` is the
    reverse of the whole-tuple map, so the compose path can recover the first
    invocation token id from the decoded invocation text.
    """

    def __init__(self, chat_template, decode_map):
        self.chat_template = chat_template
        self._decode_map = decode_map
        self._encode_map = {text: list(ids) for ids, text in decode_map.items()}
        self._single_id_decode = {
            ids[0]: text for ids, text in decode_map.items() if len(ids) == 1
        }

    def decode(self, token_ids, skip_special_tokens=False):
        key = tuple(token_ids)
        if key in self._decode_map:
            return self._decode_map[key]
        if len(key) == 1 and key[0] in self._single_id_decode:
            return self._single_id_decode[key[0]]
        raise KeyError(key)

    def encode(self, text, add_special_tokens=False):
        return list(self._encode_map[text])


class TestEndToEndAdapterConfigToRender:
    """End-to-end: adapter_config.json → _decode_alora_invocation_text →
    configure_chat_template → rendered output.  No patching."""

    # Fixture adapter paths
    _ANSWERABILITY = os.path.join(_FIXTURES, "answerability_adapter")
    _CONTEXT_REL = os.path.join(_FIXTURES, "context_relevance_adapter")
    _SUMMARIZATION = os.path.join(_FIXTURES, "summarization_adapter")

    @staticmethod
    def _make_tokenizer(decode_map):
        return _FixtureTokenizer(_GRANITE_TEMPLATE, decode_map)

    def test_alora_fallback_from_adapter_config(self):
        """ALoRA adapter whose invocation tokens decode to the assistant role
        sequence → fallback path (token before generation prompt)."""
        tokenizer = self._make_tokenizer(
            {
                # [100264, 78191, 100265] → assistant role sequence
                (100264, 78191, 100265): "<|start_of_role|>assistant<|end_of_role|>",
                # First-token decode, used to size the (unused-on-fallback) drop.
                (100264,): "<|start_of_role|>",
            }
        )
        configure_chat_template(
            tokenizer,
            [
                (self._ANSWERABILITY, "answerability", "alora"),
            ],
        )

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "Is this answerable?"}],
            add_generation_prompt=True,
            adapter_name="answerability",
        )
        # Fallback: token immediately before generation prompt, with the
        # generation-prompt <|start_of_role|> suppressed by the skip-once flag
        # armed in alora_insertion. Output is "<|answerability|>assistant<|end_of_role|>".
        token = "<|answerability|>"
        assert token in result
        token_pos = result.index(token)
        after = result[token_pos + len(token) :]
        assert after.startswith("assistant<|end_of_role|>"), (
            f"expected 'assistant<|end_of_role|>' immediately after "
            f"{token!r}, got {after[:60]!r}"
        )
        # Only the user-turn <|start_of_role|> should survive.
        assert result.count("<|start_of_role|>") == 1

    def test_alora_invocation_at_start_of_user_message(self):
        """ALoRA: invocation text is the first thing in the user message.

        Pass 2 drops the first character of the invocation text after
        inserting the control token, so "<context>" becomes
        "<|context_relevance|>context>" in the rendered output.
        """
        tokenizer = self._make_tokenizer({(27, 9998): "<context>", (27,): "<"})
        configure_chat_template(
            tokenizer,
            [
                (self._CONTEXT_REL, "context_relevance", "alora"),
            ],
        )

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "<context>some documents</context>"}],
            add_generation_prompt=True,
            adapter_name="context_relevance",
        )
        # Token injected right after the user role header; the '<' of
        # the invocation text is dropped.
        user_header = "<|start_of_role|>user<|end_of_role|>"
        assert user_header + "<|context_relevance|>context>" in result
        assert "<|context_relevance|><context>" not in result
        # Fallback must NOT fire
        gen_prompt = "<|start_of_role|>assistant<|end_of_role|>"
        last_gen_pos = result.rindex(gen_prompt)
        assert (
            result[last_gen_pos - len("<|context_relevance|>") : last_gen_pos]
            != "<|context_relevance|>"
        )

    def test_alora_invocation_mid_user_message(self):
        """ALoRA: invocation text appears in the middle of the user message.

        Same first-character drop as the start-of-message case.
        """
        tokenizer = self._make_tokenizer({(27, 9998): "<context>", (27,): "<"})
        configure_chat_template(
            tokenizer,
            [
                (self._CONTEXT_REL, "context_relevance", "alora"),
            ],
        )

        result = _render(
            tokenizer,
            messages=[
                {"role": "user", "content": "Please review: <context>docs</context>"}
            ],
            add_generation_prompt=True,
            adapter_name="context_relevance",
        )
        # Token injected mid-message, invocation text's '<' dropped.
        assert "Please review: <|context_relevance|>context>" in result
        assert "<|context_relevance|><context>" not in result
        user_header = "<|start_of_role|>user<|end_of_role|>"
        assert result.index("<|context_relevance|>") > result.index(user_header)
        # Fallback must NOT fire
        gen_prompt = "<|start_of_role|>assistant<|end_of_role|>"
        last_gen_pos = result.rindex(gen_prompt)
        assert (
            result[last_gen_pos - len("<|context_relevance|>") : last_gen_pos]
            != "<|context_relevance|>"
        )

    def test_alora_multiple_occurrences_targets_last(self):
        """ALoRA: invocation text appears twice — token injected before the last occurrence.

        rsplit(..., 1) splits on the last occurrence, so the control token must
        land before the second <context>, not the first. First occurrence
        remains intact with its '<'; only the second has its '<' dropped.
        """
        tokenizer = self._make_tokenizer({(27, 9998): "<context>", (27,): "<"})
        configure_chat_template(
            tokenizer,
            [
                (self._CONTEXT_REL, "context_relevance", "alora"),
            ],
        )

        result = _render(
            tokenizer,
            messages=[
                {
                    "role": "user",
                    "content": "<context>first batch</context> Also check <context>second batch</context>",
                }
            ],
            add_generation_prompt=True,
            adapter_name="context_relevance",
        )
        # First <context> untouched; second one has the control token
        # inserted with its '<' dropped.
        assert (
            "<context>first batch</context> Also check <|context_relevance|>context>second batch"
            in result
        )
        # Only one control token in the entire output
        assert result.count("<|context_relevance|>") == 1

    def test_lora_prefix_from_adapter_config(self):
        """LoRA adapter (no alora_invocation_tokens) → prefix path."""
        tokenizer = self._make_tokenizer({})  # no decode needed for LoRA
        configure_chat_template(
            tokenizer,
            [
                (self._SUMMARIZATION, "summarization", "lora"),
            ],
        )

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "Summarize this."}],
            add_generation_prompt=True,
            adapter_name="summarization",
        )
        assert result.startswith("<|summarization|>")
        # Skip-once suppresses the user-turn <|start_of_role|>: output is
        # "<|summarization|>user<|end_of_role|>...", not
        # "<|summarization|><|start_of_role|>user...". Keeps the adapter
        # substitute token from duplicating at runtime.
        assert result.startswith("<|summarization|>user<|end_of_role|>")

    def test_mixed_adapters_from_adapter_config(self):
        """All three adapter types composed together, each activated independently."""
        tokenizer = self._make_tokenizer(
            {
                (100264, 78191, 100265): "<|start_of_role|>assistant<|end_of_role|>",
                (100264,): "<|start_of_role|>",
                (27, 9998): "<context>",
                (27,): "<",
            }
        )
        configure_chat_template(
            tokenizer,
            [
                (self._ANSWERABILITY, "answerability", "alora"),
                (self._CONTEXT_REL, "context_relevance", "alora"),
                (self._SUMMARIZATION, "summarization", "lora"),
            ],
        )

        messages = [{"role": "user", "content": "<context>docs</context>"}]

        # Activate context_relevance → Pass 1+2 (drops first char of invocation).
        result = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="context_relevance",
        )
        assert "<|context_relevance|>context>" in result
        assert "<|context_relevance|><context>" not in result

        # Activate answerability → fallback (skip-once suppresses the
        # generation-prompt <|start_of_role|>).
        result = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="answerability",
        )
        token = "<|answerability|>"
        token_pos = result.index(token)
        after = result[token_pos + len(token) :]
        assert after.startswith("assistant<|end_of_role|>")

        # Activate summarization → prefix
        result = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="summarization",
        )
        assert result.startswith("<|summarization|>")

        # No adapter → no tokens
        result_none = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
        )
        assert "<|answerability|>" not in result_none
        assert "<|context_relevance|>" not in result_none
        assert "<|summarization|>" not in result_none


class TestHeadOnAnAdapter:
    """A head slot that runs on an adapter (its stream entry's ``adapter``).

    The marker, last, runs the adapter. When the adapter would run on earlier
    tokens too (a LoRA, an aLoRA invoked in the user message), the template
    places its token where it goes alone, so the prompt before the marker is
    the adapter-alone render without a generation prompt. Where the adapter
    would start at the marker's position (an aLoRA at the assistant header) or
    writes no K/V (Shadow Residual), the marker alone is the whole change.
    """

    _ANSWERABILITY = os.path.join(_FIXTURES, "answerability_adapter")
    _CONTEXT_REL = os.path.join(_FIXTURES, "context_relevance_adapter")
    _SUMMARIZATION = os.path.join(_FIXTURES, "summarization_adapter")
    _SR = os.path.join(_FIXTURES, "sr_answerability_adapter")
    _DECODE = {
        (100264, 78191, 100265): "<|start_of_role|>assistant<|end_of_role|>",
        (100264,): "<|start_of_role|>",
    }
    _MESSAGES = [{"role": "user", "content": "Summarize this."}]

    def _configure(self, adapter, technology, head_adapters):
        tokenizer = _FixtureTokenizer(_GRANITE_TEMPLATE, self._DECODE)
        configure_chat_template(
            tokenizer,
            [
                (adapter, "base_adapter", technology),
                (None, "tox", ANCHOR_MODE_HEAD),
                (None, "tox_on", ANCHOR_MODE_HEAD),
            ],
            head_adapters=head_adapters,
        )
        return tokenizer

    def _render(self, tokenizer, gen, **kwargs):
        return _render(
            tokenizer, messages=self._MESSAGES, add_generation_prompt=gen, **kwargs
        )

    def test_lora_adapter_token_first_marker_last(self):
        tokenizer = self._configure(
            self._SUMMARIZATION, "lora", {"tox_on": "base_adapter"}
        )
        paired = self._render(tokenizer, True, adapter_name="tox_on")
        alone = self._render(tokenizer, False, adapter_name="base_adapter")
        assert paired == alone + "<|tox_on|>"
        assert paired.startswith("<|base_adapter|>user<|end_of_role|>")

    def test_alora_invoked_in_the_message_keeps_its_token(self):
        """The aLoRA runs from its invocation in the user message: place it."""
        tokenizer = _FixtureTokenizer(
            _GRANITE_TEMPLATE, {(27, 9998): "<context>", (27,): "<"}
        )
        configure_chat_template(
            tokenizer,
            [
                (self._CONTEXT_REL, "base_adapter", "alora"),
                (None, "tox_on", ANCHOR_MODE_HEAD),
            ],
            head_adapters={"tox_on": "base_adapter"},
        )
        messages = [{"role": "user", "content": "<context>docs</context>"}]
        paired = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="tox_on",
        )
        alone = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=False,
            adapter_name="base_adapter",
        )
        assert paired == alone + "<|tox_on|>"
        assert "<|base_adapter|>context>docs" in paired

    def test_alora_at_the_assistant_header_needs_only_the_marker(self):
        """That aLoRA would start where the marker sits: the marker alone."""
        tokenizer = self._configure(
            self._ANSWERABILITY, "alora", {"tox_on": "base_adapter"}
        )
        paired = self._render(tokenizer, True, adapter_name="tox_on")
        assert paired == self._render(tokenizer, False) + "<|tox_on|>"
        assert "<|base_adapter|>" not in paired
        # Selected alone, the aLoRA is unchanged: its token, then the prompt.
        alone = self._render(tokenizer, True, adapter_name="base_adapter")
        assert alone.endswith("<|base_adapter|>assistant<|end_of_role|>")

    def test_head_on_base_is_unchanged(self):
        tokenizer = self._configure(
            self._SUMMARIZATION, "lora", {"tox_on": "base_adapter"}
        )
        plain = self._render(tokenizer, False)
        assert self._render(tokenizer, True, adapter_name="tox") == plain + "<|tox|>"

    def test_shadow_residual_adapter_needs_only_the_marker(self):
        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [49153]})
        configure_chat_template(
            tokenizer,
            [(self._SR, "base_adapter", "sr"), (None, "tox_on", ANCHOR_MODE_HEAD)],
            head_adapters={"tox_on": "base_adapter"},
        )
        paired = self._render(tokenizer, True, adapter_name="tox_on")
        assert paired == self._render(tokenizer, False) + "<|tox_on|>"
        assert "<|base_adapter|>" not in paired

    def test_unknown_pair_is_rejected(self):
        with pytest.raises(ValueError, match="no such slot"):
            self._configure(self._SUMMARIZATION, "lora", {"tox_on": "nope"})

    def test_only_a_head_runs_on_an_adapter(self):
        with pytest.raises(ValueError, match="is not a head slot"):
            self._configure(
                self._SUMMARIZATION, "lora", {"base_adapter": "base_adapter"}
            )


# ---------------------------------------------------------------------------
# Role-header aLoRA (alora_invocation_tokens = the user role header)
# ---------------------------------------------------------------------------

_USER_HEADER = "<|start_of_role|>user<|end_of_role|>"
_ROLE_MARKER = "<|start_of_role|>"


def _hf_tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # HF registers this filter in apply_chat_template. Jinja's builtin returns
    # Markup, and str + Markup HTML-escapes the str, which the tools / documents
    # system message would then show; HF's (and so vLLM's) render never does.
    return json.dumps(
        x,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
    )


def _plain_render(template, **kwargs):
    env = Environment()
    env.filters["tojson"] = _hf_tojson
    return env.from_string(template).render(**kwargs)


def _hf_like_render(template, **kwargs):
    """Render the way HF ``apply_chat_template`` does (sandbox, trim/lstrip, its tojson)."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = _hf_tojson
    return env.from_string(template).render(**kwargs)


class TestRoleHeaderAloraPlacement:
    """An aLoRA whose invocation tokens are the user role header activates, in
    PEFT and vLLM aLoRA, at the LAST occurrence of that header in the prompt.
    The composed template must put the control token there, in place of the
    header's role marker, so that the runtime swap (control token -> first
    invocation token, the role marker) restores the base render exactly."""

    _ROLE_HEADER = os.path.join(_FIXTURES, "role_header_adapter")
    _ANSWERABILITY = os.path.join(_FIXTURES, "answerability_adapter")
    _CONTEXT_REL = os.path.join(_FIXTURES, "context_relevance_adapter")
    _SUMMARIZATION = os.path.join(_FIXTURES, "summarization_adapter")
    _TOKEN = "<|router|>"

    _DECODE_MAP = {
        (100264, 882, 100265): _USER_HEADER,
        (100264, 78191, 100265): "<|start_of_role|>assistant<|end_of_role|>",
        (100264,): _ROLE_MARKER,
        (27, 9998): "<context>",
        (27,): "<",
    }

    def _compose(self, extra=()):
        tokenizer = _FixtureTokenizer(_GRANITE_TEMPLATE, dict(self._DECODE_MAP))
        configure_chat_template(
            tokenizer, [(self._ROLE_HEADER, "router", "alora"), *extra]
        )
        return tokenizer

    def _assert_at_last_header(self, rendered, base):
        """Token at the base render's last user header; swap restores base."""
        assert rendered.count(self._TOKEN) == 1, rendered
        assert rendered.index(self._TOKEN) == base.rindex(_USER_HEADER)
        assert rendered.replace(self._TOKEN, _ROLE_MARKER) == base

    _CASES = {
        "single_turn": dict(messages=[{"role": "user", "content": "Pick one."}]),
        "multi_turn_with_system": dict(
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {
                    "role": "user",
                    "content": "Question:\nwhich?\n\nOptions:\nA: x\nB: y",
                },
            ]
        ),
        # The 4.1 template writes a user header before a group of tool results,
        # so the last rendered user header is the tool group's, not the user's.
        "tool_results_after_last_user": dict(
            messages=[
                {"role": "user", "content": "weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_weather",
                                "arguments": {"c": "Paris"},
                            }
                        }
                    ],
                },
                {"role": "tool", "content": '{"t": 21}'},
                {"role": "tool", "content": '{"t": 22}'},
            ],
            tools=[{"type": "function", "function": {"name": "get_weather"}}],
        ),
        "documents_and_parts_content": dict(
            messages=[
                {"role": "user", "content": [{"type": "text", "text": "summarize"}]},
                {"role": "assistant", "content": "ok"},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Question: a or b?"}],
                },
            ],
            documents=[{"doc_id": 1, "text": "a document"}],
        ),
    }

    @pytest.mark.parametrize("case", sorted(_CASES))
    @pytest.mark.parametrize("renderer", ["plain", "hf_like"])
    def test_token_replaces_last_user_header_marker(self, case, renderer):
        tokenizer = self._compose()
        render = _plain_render if renderer == "plain" else _hf_like_render
        kwargs = dict(self._CASES[case], add_generation_prompt=True)
        rendered = render(tokenizer.chat_template, adapter_name="router", **kwargs)
        self._assert_at_last_header(rendered, render(_GRANITE_TEMPLATE, **kwargs))
        # The adapter must not also fire at the assistant header (fallback).
        assert rendered.endswith("<|start_of_role|>assistant<|end_of_role|>")

    @pytest.mark.parametrize("case", sorted(_CASES))
    def test_no_adapter_render_is_byte_identical(self, case):
        tokenizer = self._compose()
        kwargs = dict(self._CASES[case], add_generation_prompt=True)
        assert _plain_render(tokenizer.chat_template, **kwargs) == (
            _plain_render(_GRANITE_TEMPLATE, **kwargs)
        )
        assert _hf_like_render(tokenizer.chat_template, **kwargs) == (
            _hf_like_render(_GRANITE_TEMPLATE, **kwargs)
        )

    def test_other_adapters_unchanged_by_role_header_adapter(self):
        """LoRA prefix, Pass 1/2 and the assistant-header fallback render exactly
        as they do in a checkpoint without the role-header adapter."""
        others = [
            (self._ANSWERABILITY, "answerability", "alora"),
            (self._CONTEXT_REL, "context_relevance", "alora"),
            (self._SUMMARIZATION, "summarization", "lora"),
        ]
        with_router = self._compose(extra=others)
        without = _FixtureTokenizer(_GRANITE_TEMPLATE, dict(self._DECODE_MAP))
        configure_chat_template(without, others)
        messages = [
            {"role": "user", "content": "<context>docs</context>"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "<context>more</context> question"},
        ]
        for name in ("answerability", "context_relevance", "summarization"):
            kwargs = dict(
                messages=messages, add_generation_prompt=True, adapter_name=name
            )
            assert _plain_render(with_router.chat_template, **kwargs) == (
                _plain_render(without.chat_template, **kwargs)
            ), name
            assert _hf_like_render(with_router.chat_template, **kwargs) == (
                _hf_like_render(without.chat_template, **kwargs)
            ), name

    def test_no_user_header_means_no_token(self):
        """PEFT does not activate when the invocation never occurs; neither may
        the switch (and in particular not at the assistant header)."""
        tokenizer = self._compose()
        kwargs = dict(
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "assistant", "content": "hello"},
            ],
            add_generation_prompt=True,
        )
        rendered = _plain_render(
            tokenizer.chat_template, adapter_name="router", **kwargs
        )
        assert self._TOKEN not in rendered
        assert rendered == _plain_render(_GRANITE_TEMPLATE, **kwargs)

    def test_header_in_message_content_counts_as_last_occurrence(self):
        """The header literal inside content tokenizes to the same special
        tokens, so PEFT sees it as an occurrence too; the placement follows the
        rendered text, not the message roles."""
        tokenizer = self._compose()
        kwargs = dict(
            messages=[
                {"role": "user", "content": "real turn"},
                {"role": "assistant", "content": "quoted " + _USER_HEADER + " header"},
            ],
            add_generation_prompt=True,
        )
        rendered = _plain_render(
            tokenizer.chat_template, adapter_name="router", **kwargs
        )
        self._assert_at_last_header(
            rendered, _plain_render(_GRANITE_TEMPLATE, **kwargs)
        )

    def test_adapter_map_records_role_header_site(self):
        tokenizer = self._compose()
        assert "'invocation_site': 'role_header'" in tokenizer.chat_template
        assert "set _gs_role_body" in tokenizer.chat_template

    def test_template_without_role_header_adapter_is_not_wrapped(self):
        tokenizer = _FixtureTokenizer(_GRANITE_TEMPLATE, dict(self._DECODE_MAP))
        configure_chat_template(
            tokenizer, [(self._CONTEXT_REL, "context_relevance", "alora")]
        )
        assert "_gs_role_body" not in tokenizer.chat_template
        assert "invocation_site': " not in tokenizer.chat_template

    def test_chatml_role_header_invocation_rejected(self):
        with patch(_PATCH_TARGET, return_value="<|im_start|>user\n"):
            tokenizer = _MarkerTokenizer(chat_template=_CHATML_TEMPLATE)
            with pytest.raises(ValueError, match="granite_format"):
                configure_chat_template(tokenizer, [("/path/a", "router", "alora")])


class TestMarkupInvocationCheck:
    """An aLoRA invocation that contains chat-template markup can be placed
    only when it is the user role header or the start of the assistant
    generation prompt. Any other markup is never found in message content and
    would silently take the generation-prompt fallback, so composing it fails
    loudly instead. Invocations without markup are unaffected."""

    @staticmethod
    def _compose(template, invocation_text):
        with patch(_PATCH_TARGET, return_value=invocation_text):
            tokenizer = _MarkerTokenizer(chat_template=template)
            configure_chat_template(tokenizer, [("/path/a", "router", "alora")])
        return tokenizer

    @pytest.mark.parametrize(
        "invocation_text",
        [
            "<|start_of_role|>system<|end_of_role|>",  # another role's header
            "<|start_of_role|>user",  # part of the user header
            "<|end_of_role|>",  # role close marker alone
            "<|start_of_role|>user<|end_of_role|>### DECISION",  # header + text
            "<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>",  # turn boundary
        ],
    )
    def test_granite_unplaceable_markup_rejected(self, invocation_text):
        with pytest.raises(ValueError, match="chat-template markup"):
            self._compose(_GRANITE_TEMPLATE, invocation_text)

    @pytest.mark.parametrize(
        "invocation_text",
        ["<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n"],
    )
    def test_chatml_unplaceable_markup_rejected(self, invocation_text):
        with pytest.raises(ValueError, match="chat-template markup"):
            self._compose(_CHATML_TEMPLATE, invocation_text)

    @pytest.mark.parametrize(
        "invocation_text",
        [
            "<guardian>",  # in-content text, no markup
            "<|start_of_role|>assistant<|end_of_role|>",  # generation prompt
            "<|start_of_role|>",  # a prefix of the generation prompt
            "<|start_of_role|>user<|end_of_role|>",  # role-header placement
        ],
    )
    def test_granite_placeable_invocations_compose(self, invocation_text):
        tokenizer = self._compose(_GRANITE_TEMPLATE, invocation_text)
        assert "<|router|>" in tokenizer.chat_template

    @pytest.mark.parametrize(
        "invocation_text", ["<guardian>", "<|im_start|>assistant\n"]
    )
    def test_chatml_placeable_invocations_compose(self, invocation_text):
        tokenizer = self._compose(_CHATML_TEMPLATE, invocation_text)
        assert "<|router|>" in tokenizer.chat_template


# ---------------------------------------------------------------------------
# ChatML (Granite 4.2) render-level tests
# ---------------------------------------------------------------------------


def _make_chatml_tokenizer():
    return _MarkerTokenizer(chat_template=_CHATML_TEMPLATE)


class TestDetectTemplateFormat:
    """detect_template_format() classifies the two Granite template families."""

    def test_detects_chatml(self):
        fmt = detect_template_format(_CHATML_TEMPLATE)
        assert fmt is not None
        assert fmt.name == "chatml"
        assert fmt.role_open_marker == "<|im_start|>"
        assert fmt.content_accessor == "content"
        assert fmt.loop_var_source == "loop_messages"
        assert fmt.ns_merge_last is True

    def test_detects_granite_format(self):
        fmt = detect_template_format(_GRANITE_TEMPLATE)
        assert fmt is not None
        assert fmt.name == "granite_format"
        assert fmt.role_open_marker == "<|start_of_role|>"
        assert fmt.content_accessor == "content.val"
        assert fmt.loop_var_source == "messages"
        assert fmt.ns_merge_last is False

    def test_unknown_returns_none(self):
        assert detect_template_format("no markers here") is None
        assert detect_template_format("") is None
        assert detect_template_format(None) is None

    def test_chatml_wins_when_both_markers_present(self):
        both = "<|start_of_role|> and <|im_start|>"
        assert detect_template_format(both).name == "chatml"


class TestConfigureChatTemplateChatML:
    """configure_chat_template() against the real Granite 4.2 ChatML template.

    The trained 4.2 aLoRA adapters use the assistant-boundary invocation
    (``<|im_start|>assistant\\n``) → ALoRA fallback path. A hypothetical
    user-message invocation (``<context>``) exercises Pass 1 / Pass 2.
    """

    def test_lora_prefix_path(self):
        """LoRA: control token at sequence start, first <|im_start|> suppressed.

        The rendered output opens with ``<|my_lora|>system\\n`` (skip-once
        consumed the leading ``<|im_start|>``), not
        ``<|my_lora|><|im_start|>system``.
        """
        tokenizer = _make_chatml_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "my_lora", "lora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "Hello"}],
            add_generation_prompt=True,
            adapter_name="my_lora",
        )
        # apply_chat_template strips leading whitespace at tokenize time; the
        # jinja renderer leaves a leading newline, so strip before asserting.
        assert result.lstrip("\n").startswith("<|my_lora|>system\n"), (
            f"expected '<|my_lora|>system' at start (skip-once suppressed "
            f"<|im_start|>), got {result[:80]!r}"
        )
        # The control token must be followed by the role name, not <|im_start|>.
        pos = result.index("<|my_lora|>")
        after = result[pos + len("<|my_lora|>") :]
        assert not after.startswith("<|im_start|>")

    def test_skip_once_is_single_shot(self):
        """Only the first <|im_start|> after a LoRA token is suppressed."""
        tokenizer = _make_chatml_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "my_lora", "lora")])

        no_adapter = _render(
            _make_chatml_tokenizer(),
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "second"},
            ],
            add_generation_prompt=True,
        )
        with_adapter = _render(
            tokenizer,
            messages=[
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "second"},
            ],
            add_generation_prompt=True,
            adapter_name="my_lora",
        )
        # Exactly one <|im_start|> is suppressed relative to the no-adapter
        # render (and one control token is added).
        assert (
            with_adapter.count("<|im_start|>") == no_adapter.count("<|im_start|>") - 1
        )
        assert with_adapter.count("<|my_lora|>") == 1

    def test_alora_fallback_path(self):
        """ALoRA assistant-boundary: token before <|im_start|>assistant\\n<think>.

        The 4.2 adapters' invocation decodes to ``<|im_start|>assistant\\n``,
        which never appears in a user message, so Pass 1 leaves
        alora_target_idx == -1 and the fallback fires before the generation
        prompt. Skip-once suppresses the generation-prompt <|im_start|>, leaving
        ``<|gsm8k|>assistant\\n<think>`` — the runtime swap restores <|im_start|>.
        """
        with patch(_PATCH_TARGET, return_value="<|im_start|>assistant\n"):
            tokenizer = _make_chatml_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "gsm8k", "alora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "What is 2+2?"}],
            add_generation_prompt=True,
            adapter_name="gsm8k",
        )
        assert "<|gsm8k|>" in result
        pos = result.rindex("<|gsm8k|>")
        after = result[pos + len("<|gsm8k|>") :]
        # <|im_start|> is suppressed; assistant\n<think> is preserved.
        assert after.startswith("assistant\n<think>"), (
            f"expected 'assistant\\n<think>' immediately after <|gsm8k|>, "
            f"got {after[:40]!r}"
        )
        # Control token appears exactly once.
        assert result.count("<|gsm8k|>") == 1

    def test_alora_fallback_thinking_off(self):
        """ALoRA fallback works with enable_thinking=False (<think></think>)."""
        with patch(_PATCH_TARGET, return_value="<|im_start|>assistant\n"):
            tokenizer = _make_chatml_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "gsm8k", "alora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            enable_thinking=False,
            adapter_name="gsm8k",
        )
        pos = result.rindex("<|gsm8k|>")
        after = result[pos + len("<|gsm8k|>") :]
        assert after.startswith("assistant\n<think></think>"), f"got {after[:40]!r}"

    def test_alora_pass2_user_message(self):
        """ALoRA Pass 1+2 for a user-message invocation under ChatML.

        Uses a hypothetical ``<context>`` invocation to exercise the plain
        ``content`` string mutation (not ``content.val``). The control token is
        inserted before the invocation text with its first char dropped.
        """
        with patch(_PATCH_TARGET, return_value="<context>"):
            tokenizer = _make_chatml_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "ctxrel", "alora")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "<context>docs</context>"}],
            add_generation_prompt=True,
            adapter_name="ctxrel",
        )
        assert "<|ctxrel|>context>" in result
        assert "<|ctxrel|><context>" not in result
        # Fallback must NOT fire: no control token right before the gen prompt.
        gen = "<|im_start|>assistant\n"
        last = result.rindex(gen)
        assert result[last - len("<|ctxrel|>") : last] != "<|ctxrel|>"

    def test_alora_pass2_index_alignment_with_system(self):
        """Pass 1/Pass 2 index alignment when a system message is present.

        ChatML strips the system message into ``loop_messages``; Pass 1 must
        iterate the same list so its recorded index matches the main loop.
        A misaligned index would target the wrong message or crash.
        """
        with patch(_PATCH_TARGET, return_value="<context>"):
            tokenizer = _make_chatml_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "ctxrel", "alora")])

        result = _render(
            tokenizer,
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "first turn"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "<context>docs</context>"},
            ],
            add_generation_prompt=True,
            adapter_name="ctxrel",
        )
        assert "<|ctxrel|>context>" in result
        assert result.count("<|ctxrel|>") == 1

    def test_no_adapter_equals_original(self):
        """Without adapter_name the ChatML render is byte-identical to base."""
        messages = [{"role": "user", "content": "Hello"}]
        original = _render(
            _make_chatml_tokenizer(), messages=messages, add_generation_prompt=True
        )
        with patch(_PATCH_TARGET, return_value="<|im_start|>assistant\n"):
            tokenizer = _make_chatml_tokenizer()
            configure_chat_template(
                tokenizer,
                [("/path/a", "gsm8k", "alora"), ("/path/b", "my_lora", "lora")],
            )
        modified = _render(tokenizer, messages=messages, add_generation_prompt=True)
        assert modified == original

    def test_multi_turn_tool_conversation_single_control_token(self):
        """Regression: a full multi-turn conversation (system + tools +
        assistant + tool responses) renders with the ALoRA control token in
        exactly one place under ChatML's more complex message handling."""
        with patch(_PATCH_TARGET, return_value="<|im_start|>assistant\n"):
            tokenizer = _make_chatml_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "gsm8k", "alora")])

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "Let me check.",
            },
            {"role": "tool", "content": "sunny, 72F"},
            {"role": "user", "content": "Thanks, and in Paris?"},
        ]
        result = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="gsm8k",
        )
        assert result.count("<|gsm8k|>") == 1
        # Assistant-boundary fallback: control token right before final gen prompt.
        pos = result.rindex("<|gsm8k|>")
        after = result[pos + len("<|gsm8k|>") :]
        assert after.startswith("assistant\n<think>")


# NOTE: the ChatML content-format flattening (OpenAI-style parts list must not
# render as a Python list-repr) is covered end-to-end with the real 4.1/4.2
# tokenizers in ``test_chat_template_real_tokenizer.py``
# (``TestContentShapeRealTokenizer`` + ``TestContentFormatDetection``), which
# supersede an earlier mock-tokenizer version of these checks.


# ════════════════════════════════════════════════════════════════════
# Audio: <|audio|> marker preservation, and coexistence with adapters
# ════════════════════════════════════════════════════════════════════


def _audio_messages(text="transcribe this", audio_type="audio"):
    """A user turn whose content is a parts list carrying an audio clip."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": audio_type, audio_type: "clip-placeholder"},
            ],
        }
    ]


@pytest.mark.audio
class TestAudioChatTemplate:
    """configure_audio_chat_template emits the <|audio|> marker for audio parts."""

    def test_audio_part_emits_marker(self):
        tokenizer = _make_tokenizer()
        configure_audio_chat_template(tokenizer)
        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "<|audio|>" in result
        assert "transcribe this" in result

    def test_marker_dropped_without_injection(self):
        # Regression canary: the un-injected base template drops the audio part.
        tokenizer = _make_tokenizer()
        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "<|audio|>" not in result
        assert "transcribe this" in result

    def test_input_audio_and_audio_url_types_emit_marker(self):
        for audio_type in ("input_audio", "audio_url"):
            tokenizer = _make_tokenizer()
            configure_audio_chat_template(tokenizer)
            result = _render(
                tokenizer,
                messages=_audio_messages(audio_type=audio_type),
                add_generation_prompt=True,
            )
            assert "<|audio|>" in result, f"marker missing for type={audio_type!r}"

    def test_custom_marker_string(self):
        tokenizer = _make_tokenizer()
        configure_audio_chat_template(tokenizer, marker="<|snd|>")
        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "<|snd|>" in result

    def test_missing_anchor_raises(self):
        # A granite_format template (has the role marker) whose content-part
        # loop is gone: the family is known but the anchor is not.
        tokenizer = SimpleNamespace(
            chat_template="{{- '<|start_of_role|>user<|end_of_role|>' }}{{ messages }}"
        )
        with pytest.raises(ValueError, match="content-part loop"):
            configure_audio_chat_template(tokenizer)

    def test_unrecognized_format_raises(self):
        # Neither role marker present, so the family cannot be detected. Audio
        # was explicitly requested by this point, so this is loud, not silent.
        tokenizer = SimpleNamespace(chat_template="{{ messages }}")
        with pytest.raises(ValueError, match="detect the chat-template family"):
            configure_audio_chat_template(tokenizer)

    def test_none_template_is_noop(self):
        tokenizer = SimpleNamespace(chat_template=None)
        configure_audio_chat_template(tokenizer)
        assert tokenizer.chat_template is None

    def test_string_content_render_is_byte_identical(self):
        """Injection must not perturb a plain string-content render.

        ``_probe_lora_substitute_token_id`` runs *after* the audio injection and
        reads token 0 of a rendered string-content chat, so any drift here would
        silently change the LoRA substitute token.
        """
        messages = [{"role": "user", "content": "plain text"}]
        before = _render(
            _make_tokenizer(), messages=messages, add_generation_prompt=True
        )
        tokenizer = _make_tokenizer()
        configure_audio_chat_template(tokenizer)
        after = _render(tokenizer, messages=messages, add_generation_prompt=True)
        assert before == after


@pytest.mark.audio
class TestAudioAndAdapterInjectionsCompose:
    """Adapter and audio injections applied in sequence leave both intact."""

    def test_lora_prefix_and_audio_marker_coexist(self):
        tokenizer = _make_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "ctx_rel", "lora")])
        configure_audio_chat_template(tokenizer)

        result = _render(
            tokenizer,
            messages=_audio_messages(),
            add_generation_prompt=True,
            adapter_name="ctx_rel",
        )
        assert result.startswith("<|ctx_rel|>"), result[:80]
        assert "<|audio|>" in result
        assert "transcribe this" in result

    def test_no_adapter_still_emits_audio_marker(self):
        tokenizer = _make_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "ctx_rel", "lora")])
        configure_audio_chat_template(tokenizer)

        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "<|audio|>" in result
        assert "<|ctx_rel|>" not in result


# ════════════════════════════════════════════════════════════════════
# Audio on the ChatML (Granite 4.2) template family
# ════════════════════════════════════════════════════════════════════
#
# ChatML has no content-part loop at all — its user/system branch does
# ``{%- set content = message.content | string %}`` — so a parts list would
# render as that list's Python repr rather than dropping the audio part the way
# granite_format does. The failure mode is therefore *louder* and worse: the
# base64 audio payload would land in the prompt. These tests pin both the fix
# and that specific regression.


def _make_chatml_audio_tokenizer():
    return _MarkerTokenizer(chat_template=_CHATML_TEMPLATE)


def _chatml_user_turn(rendered):
    """The text between the user role header and its closing marker."""
    return rendered.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]


@pytest.mark.audio
class TestAudioChatTemplateChatML:
    """configure_audio_chat_template wires audio into the ChatML family too."""

    def test_audio_part_emits_marker(self):
        tokenizer = _make_chatml_audio_tokenizer()
        configure_audio_chat_template(tokenizer)
        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "<|audio|>" in result
        assert "transcribe this" in result

    def test_parts_repr_does_not_leak_into_prompt(self):
        """The clip payload must never reach the prompt.

        Without the flattening block ChatML stringifies the parts list, so the
        rendered prompt contains ``[{'type': 'audio', ...}]`` — payload included.
        """
        tokenizer = _make_chatml_audio_tokenizer()
        configure_audio_chat_template(tokenizer)
        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "clip-placeholder" not in result
        assert "'type'" not in result
        assert _chatml_user_turn(result) == "transcribe this<|audio|>"

    def test_uninjected_chatml_leaks_the_repr(self):
        """Regression canary for the pre-fix behaviour."""
        result = _render(
            _make_chatml_audio_tokenizer(),
            messages=_audio_messages(),
            add_generation_prompt=True,
        )
        assert "<|audio|>" not in result
        assert "clip-placeholder" in result

    def test_input_audio_and_audio_url_types_emit_marker(self):
        for audio_type in ("input_audio", "audio_url"):
            tokenizer = _make_chatml_audio_tokenizer()
            configure_audio_chat_template(tokenizer)
            result = _render(
                tokenizer,
                messages=_audio_messages(audio_type=audio_type),
                add_generation_prompt=True,
            )
            assert "<|audio|>" in result, f"marker missing for type={audio_type!r}"

    def test_custom_marker_string(self):
        tokenizer = _make_chatml_audio_tokenizer()
        configure_audio_chat_template(tokenizer, marker="<|snd|>")
        result = _render(
            tokenizer, messages=_audio_messages(), add_generation_prompt=True
        )
        assert "<|snd|>" in result

    def test_string_content_render_is_byte_identical(self):
        messages = [{"role": "user", "content": "plain text"}]
        before = _render(
            _make_chatml_audio_tokenizer(),
            messages=messages,
            add_generation_prompt=True,
        )
        tokenizer = _make_chatml_audio_tokenizer()
        configure_audio_chat_template(tokenizer)
        after = _render(tokenizer, messages=messages, add_generation_prompt=True)
        assert before == after

    def test_part_order_and_multiple_clips_preserved(self):
        """Marker position tracks the clip's position among the parts.

        The ASR processor replaces each marker with that clip's transcript, so a
        reordered or collapsed marker sequence would splice transcripts into the
        wrong place.
        """
        tokenizer = _make_chatml_audio_tokenizer()
        configure_audio_chat_template(tokenizer)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": "a"},
                    {"type": "text", "text": "and"},
                    {"type": "audio", "audio": "b"},
                ],
            }
        ]
        result = _render(tokenizer, messages=messages, add_generation_prompt=True)
        assert _chatml_user_turn(result) == "<|audio|>\nand<|audio|>"

    def test_pass2_anchor_survives_injection(self):
        """The ALoRA Pass 2 anchor must remain findable after audio injection.

        The normalize pass is inserted before the message loop rather than at the
        content assignment, so that assignment stays intact for
        configure_chat_template to anchor Pass 2 on, in either call order.
        """
        tokenizer = _make_chatml_audio_tokenizer()
        configure_audio_chat_template(tokenizer)
        assert (
            "{%- set content = message.content | string %}" in tokenizer.chat_template
        )

    def test_missing_chatml_anchor_raises(self):
        tokenizer = SimpleNamespace(
            chat_template="{{- '<|im_start|>user\\n' }}{{ messages }}"
        )
        with pytest.raises(ValueError, match="ChatML message loop"):
            configure_audio_chat_template(tokenizer)


@pytest.mark.audio
class TestAudioAndAdapterInjectionsComposeChatML:
    """Adapter + audio injection on ChatML, in the order compose applies them."""

    def test_lora_prefix_and_audio_marker_coexist(self):
        tokenizer = _make_chatml_audio_tokenizer()
        configure_chat_template(tokenizer, [("/path/a", "ctx_rel", "lora")])
        configure_audio_chat_template(tokenizer)

        result = _render(
            tokenizer,
            messages=_audio_messages(),
            add_generation_prompt=True,
            adapter_name="ctx_rel",
        )
        assert "<|ctx_rel|>" in result
        assert "<|audio|>" in result
        assert "clip-placeholder" not in result

    def test_alora_pass2_runs_on_flattened_content(self):
        """Pass 2 calls ``rsplit`` on ``content``, so it needs the flattened string.

        Compose applies configure_chat_template first, which anchors Pass 2 right
        after the content assignment; the audio block then lands between them.
        If that order inverted, Pass 2 would rsplit the list repr and the control
        token would never be placed.
        """
        with patch(_PATCH_TARGET, return_value="<requirements>"):
            tokenizer = _make_chatml_audio_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "req_check", "alora")])
            configure_audio_chat_template(tokenizer)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": "clip"},
                    {"type": "text", "text": "<requirements>r1"},
                ],
            }
        ]
        result = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="req_check",
        )
        # Control token placed before the invocation text, first char dropped,
        # with the audio marker still ahead of it in part order.
        assert _chatml_user_turn(result) == "<|audio|>\n<|req_check|>requirements>r1"


# ---------------------------------------------------------------------------
# Shadow Residual anchor placement
# ---------------------------------------------------------------------------


class _SRTokenizer:
    """Tokenizer that can encode a Shadow Residual anchor to a single id.

    ``encode_map`` pins the ids the tests assert on; everything else falls
    through to a greedy special-token-then-character split, which is enough for
    the composer's only question — is this candidate substitution site exactly
    one token?  Real Granite tokenizers answer yes for ``<think>`` and no for
    ``\\n<think>``, and so does this.
    """

    _SPECIALS = (
        "<|start_of_role|>",
        "<|end_of_role|>",
        "<|end_of_text|>",
        "<|im_start|>",
        "<|im_end|>",
        "</think>",
        "<think>",
    )

    def __init__(self, chat_template, encode_map):
        self.chat_template = chat_template
        self._encode_map = encode_map

    def encode(self, text, add_special_tokens=False):
        if text in self._encode_map:
            return self._encode_map[text]
        ids, pos = [], 0
        while pos < len(text):
            for special in self._SPECIALS:
                if text.startswith(special, pos):
                    ids.append(hash(special) % 10000)
                    pos += len(special)
                    break
            else:
                ids.append(ord(text[pos]))
                pos += 1
        return ids


class TestShadowResidualAnchorPlacement:
    """SR: the control token *replaces* last_context_token at the end of the
    generation prompt, so the post-swap id sequence equals a no-adapter render.

    Unlike aLoRA there is no invocation-sequence search and no first-character
    drop: the anchor is a single token by construction, and the runtime
    embedding swap puts its embedding back at the control token's position.
    """

    _SR_GRANITE = os.path.join(_FIXTURES, "sr_answerability_adapter")
    _SR_CHATML = os.path.join(_FIXTURES, "sr_answerability_adapter_chatml")

    def test_granite_anchor_replaces_generation_prompt_tail(self):
        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [49153]})
        configure_chat_template(tokenizer, [(self._SR_GRANITE, "answerability", "sr")])

        result = _render(
            tokenizer,
            messages=[{"role": "user", "content": "Is this answerable?"}],
            add_generation_prompt=True,
            adapter_name="answerability",
        )
        assert result.count("<|answerability|>") == 1
        # The generation prompt keeps its role marker and role name; only the
        # trailing <|end_of_role|> becomes the control token.
        assert result.endswith("<|start_of_role|>assistant<|answerability|>"), (
            f"expected the control token in place of the generation prompt's "
            f"<|end_of_role|>, got {result[-70:]!r}"
        )

    def test_granite_earlier_anchors_survive(self):
        """Only the generation prompt's anchor is replaced.

        <|end_of_role|> also closes every earlier role marker; replacing those
        would corrupt the history, so the transform is confined to the
        add_generation_prompt block.
        """
        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [49153]})
        configure_chat_template(tokenizer, [(self._SR_GRANITE, "answerability", "sr")])

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
        no_adapter = _render(
            _SRTokenizer(_GRANITE_TEMPLATE, {}),
            messages=messages,
            add_generation_prompt=True,
        )
        with_adapter = _render(
            tokenizer,
            messages=messages,
            add_generation_prompt=True,
            adapter_name="answerability",
        )
        # Exactly one <|end_of_role|> is consumed — the generation prompt's.
        assert with_adapter.count("<|end_of_role|>") == (
            no_adapter.count("<|end_of_role|>") - 1
        )
        # And substituting the anchor back reproduces the no-adapter render
        # verbatim: that is the invariant the embedding swap preserves.
        assert (
            with_adapter.replace("<|answerability|>", "<|end_of_role|>") == no_adapter
        )

    def test_granite_no_adapter_render_unchanged(self):
        """With no adapter_name the SR-patched template renders as the original."""
        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [49153]})
        configure_chat_template(tokenizer, [(self._SR_GRANITE, "answerability", "sr")])

        messages = [{"role": "user", "content": "Hello"}]
        assert _render(tokenizer, messages=messages, add_generation_prompt=True) == (
            _render(
                _SRTokenizer(_GRANITE_TEMPLATE, {}),
                messages=messages,
                add_generation_prompt=True,
            )
        )

    def test_chatml_anchor_replaces_opening_think_in_both_branches(self):
        """4.2: the site moves back to <think>, which both render paths emit.

        The declared last_context_token </think> only exists in the
        enable_thinking=False prompt, so substituting it would leave the
        *default* render with no control token and ship an inert adapter.
        <think> is the last token of the two branches' common prefix, so one
        control token with one substitute embedding serves both.
        """
        tokenizer = _SRTokenizer(_CHATML_TEMPLATE, {"</think>": [49154]})
        configure_chat_template(tokenizer, [(self._SR_CHATML, "answerability", "sr")])

        messages = [{"role": "user", "content": "Is this answerable?"}]
        for enable_thinking, expected_tail in (
            (False, "<|im_start|>assistant\n<|answerability|></think>"),
            (True, "<|im_start|>assistant\n<|answerability|>\n"),
        ):
            result = _render(
                tokenizer,
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                adapter_name="answerability",
            )
            assert result.count("<|answerability|>") == 1, (
                f"enable_thinking={enable_thinking}: expected exactly one "
                f"control token, got {result[-70:]!r}"
            )
            assert result.endswith(expected_tail), (
                f"enable_thinking={enable_thinking}: expected the control token "
                f"in place of <think>, got {result[-70:]!r}"
            )

    def test_chatml_history_think_tags_survive(self):
        """<think> appears in history and truncation logic, not only in emissions.

        A blanket literal replacement would break `.split('</think>')` and the
        assistant turns' own tags; the transform must only touch the generation
        prompt.  Substituting the site back reproduces the no-adapter render
        verbatim, in *both* thinking modes — that is the invariant the runtime
        embedding swap preserves.
        """
        tokenizer = _SRTokenizer(_CHATML_TEMPLATE, {"</think>": [49154]})
        configure_chat_template(tokenizer, [(self._SR_CHATML, "answerability", "sr")])

        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "<think>reasoning</think>reply"},
            {"role": "user", "content": "second"},
        ]
        for enable_thinking in (False, True):
            no_adapter = _render(
                _SRTokenizer(_CHATML_TEMPLATE, {}),
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            with_adapter = _render(
                tokenizer,
                messages=messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                adapter_name="answerability",
            )
            assert with_adapter.replace("<|answerability|>", "<think>") == no_adapter, (
                f"enable_thinking={enable_thinking}"
            )

    def test_chatml_substitute_id_is_the_resolved_site_not_the_anchor(self):
        """The returned substitute id restores <think>, not the declared </think>.

        The runtime swap keys on the control token's id, so there is exactly one
        substitute embedding per adapter; if it did not match the token actually
        displaced, the post-swap sequence would diverge from a no-adapter render.
        """
        tokenizer = _SRTokenizer(_CHATML_TEMPLATE, {"</think>": [49154]})
        _fmt, substitutes = configure_chat_template(
            tokenizer, [(self._SR_CHATML, "answerability", "sr")]
        )
        assert substitutes == {
            "answerability": tokenizer.encode("<think>", add_special_tokens=False)[0]
        }
        assert substitutes["answerability"] != 49154

    def test_every_generation_prompt_branch_must_be_patched(self):
        """A branch left without a control token is a compose-time error.

        This is the failure the old count>0 guard let through: on 4.2 only the
        enable_thinking=False branch emits </think>, so patching it satisfied
        "something was patched" while the *default* render shipped an adapter
        that never activates.
        """
        import pytest

        # Two branches whose only shared literal is the role marker, which the
        # anchor is not part of and which is not a candidate site here because
        # the branches diverge immediately after it.
        template = _CHATML_TEMPLATE.replace(
            "{{- '<|im_start|>assistant\\n<think>\\n' }}",
            "{{- '<|im_start|>assistant\\n' }}",
        )
        assert template != _CHATML_TEMPLATE
        tokenizer = _SRTokenizer(template, {"</think>": [49154]})
        with pytest.raises(ValueError, match="render paths that do not all emit"):
            configure_chat_template(
                tokenizer, [(self._SR_CHATML, "answerability", "sr")]
            )

    def test_sr_anchor_is_a_single_token(self):
        """A multi-token anchor is a compose-time error, not a silent miss.

        The runtime swap replaces exactly one embedding, so an anchor that does
        not encode to one id cannot be honored.
        """
        import pytest

        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [1, 2, 3]})
        with pytest.raises(ValueError, match="encodes to 3 tokens"):
            configure_chat_template(
                tokenizer, [(self._SR_GRANITE, "answerability", "sr")]
            )

    def test_sr_anchor_id_must_match_the_tokenizer(self):
        """A recorded id that disagrees with this tokenizer is a hard error.

        It means the adapter was trained against a different tokenizer, which
        would place the activation somewhere else entirely.
        """
        import pytest

        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [12345]})
        with pytest.raises(ValueError, match="last_context_token_id=49153"):
            configure_chat_template(
                tokenizer, [(self._SR_GRANITE, "answerability", "sr")]
            )


class TestShadowResidualHistoryAdapters:
    """``history_adapters`` restores SR control tokens in earlier assistant turns.

    For SR the token at a history position changes no KV (K/V come from the base
    stream) and no used output; what it buys is id equality with what was sent,
    which is what vLLM's prefix cache keys on. So the central property is a prefix
    relation: the turn-N prompt plus the model's answer must be a prefix of the
    turn-N+1 render.

    Renders use HF's whitespace flags (``trim_blocks``/``lstrip_blocks``), as
    ``apply_chat_template`` and vLLM do: under plain Jinja the 4.2 template's own
    history-truncation path leaks whitespace, so the prefix relation fails there
    even without this feature.
    """

    _ENV = Environment(trim_blocks=True, lstrip_blocks=True)

    _SR_GRANITE = os.path.join(_FIXTURES, "sr_answerability_adapter")
    _SR_CHATML = os.path.join(_FIXTURES, "sr_answerability_adapter_chatml")

    _MESSAGES = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
        {"role": "user", "content": "Q3"},
    ]

    @staticmethod
    def _raise(message):
        raise ValueError(message)

    def _granite(self):
        tokenizer = _SRTokenizer(_GRANITE_TEMPLATE, {"<|end_of_role|>": [49153]})
        configure_chat_template(
            tokenizer,
            [(self._SR_GRANITE, "sr1", "sr"), (self._SR_GRANITE, "sr2", "sr")],
        )
        return tokenizer

    def _chatml(self):
        tokenizer = _SRTokenizer(_CHATML_TEMPLATE, {"</think>": [49154]})
        configure_chat_template(
            tokenizer,
            [(self._SR_CHATML, "sr1", "sr"), (self._SR_CHATML, "sr2", "sr")],
        )
        return tokenizer

    def _render(self, tokenizer, messages, **kwargs):
        return self._ENV.from_string(tokenizer.chat_template).render(
            messages=messages,
            add_generation_prompt=True,
            raise_exception=self._raise,
            **kwargs,
        )

    def test_granite_history_headers_carry_their_control_tokens(self):
        result = self._render(
            self._granite(),
            self._MESSAGES,
            adapter_name="sr1",
            history_adapters=["sr1", "sr2"],
        )
        assert "<|start_of_role|>assistant<|sr1|>A1<|end_of_text|>" in result
        assert "<|start_of_role|>assistant<|sr2|>A2<|end_of_text|>" in result
        assert result.endswith("<|start_of_role|>assistant<|sr1|>")

    def test_granite_sent_prompt_is_prefix_of_next_turn(self):
        tokenizer = self._granite()
        sent = self._render(
            tokenizer, self._MESSAGES[:3], adapter_name="sr2", history_adapters=["sr1"]
        )
        nxt = self._render(
            tokenizer,
            self._MESSAGES,
            adapter_name="sr1",
            history_adapters=["sr1", "sr2"],
        )
        assert nxt.startswith(sent + "A2<|end_of_text|>\n")

    def test_chatml_no_thinking_sent_prompt_is_prefix_of_next_turn(self):
        tokenizer = self._chatml()
        sent = self._render(
            tokenizer,
            self._MESSAGES[:3],
            enable_thinking=False,
            adapter_name="sr2",
            history_adapters=["sr1"],
        )
        nxt = self._render(
            tokenizer,
            self._MESSAGES,
            enable_thinking=False,
            adapter_name="sr1",
            history_adapters=["sr1", "sr2"],
        )
        assert "<|im_start|>assistant\n<|sr1|></think>A1" in nxt
        assert nxt.startswith(sent + "A2<|im_end|>\n")

    def test_chatml_thinking_places_tokens_but_breaks_the_prefix(self):
        """With thinking on and the answer stored as returned, the sent prompt
        ends ``<|sr2|>\\n`` but history re-renders as ``<|sr2|></think>A``, so no
        prefix relation holds. The next test shows the caller-side fix.
        """
        tokenizer = self._chatml()
        sent = self._render(
            tokenizer,
            self._MESSAGES[:3],
            enable_thinking=True,
            adapter_name="sr2",
            history_adapters=["sr1"],
        )
        nxt = self._render(
            tokenizer,
            self._MESSAGES,
            enable_thinking=True,
            adapter_name="sr1",
            history_adapters=["sr1", "sr2"],
        )
        assert "<|im_start|>assistant\n<|sr2|></think>A2" in nxt
        assert not nxt.startswith(sent + "A2")

    @pytest.mark.parametrize("truncate", [False, True])
    def test_chatml_thinking_prefix_holds_with_think_restored(self, truncate):
        """With thinking on, the control token takes ``<think>``'s place in the sent
        prompt, so the model's text starts after it. Storing ``"<think>\\n"`` + that
        text gives the template its header back and the prefix holds -- but only
        with ``truncate_history_thinking=False``: truncation strips the reasoning
        out of every answer before the last user turn.
        """
        tokenizer = self._chatml()
        answers = ["R1\n</think>\nA1", "R2\n</think>\nA2"]
        messages = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think>\n" + answers[0]},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "<think>\n" + answers[1]},
            {"role": "user", "content": "Q3"},
        ]
        kwargs = {"enable_thinking": True, "truncate_history_thinking": truncate}
        sent = self._render(
            tokenizer,
            messages[:3],
            adapter_name="sr2",
            history_adapters=["sr1"],
            **kwargs,
        )
        nxt = self._render(
            tokenizer,
            messages,
            adapter_name="sr1",
            history_adapters=["sr1", "sr2"],
            **kwargs,
        )
        assert sent.endswith("<|im_start|>assistant\n<|sr2|>\n")
        assert nxt.startswith(sent + answers[1] + "<|im_end|>\n") is not truncate

    @pytest.mark.parametrize("fmt", ["granite", "chatml"])
    def test_base_turn_emits_no_history_tokens(self, fmt):
        tokenizer = self._granite() if fmt == "granite" else self._chatml()
        result = self._render(
            tokenizer, self._MESSAGES, history_adapters=["sr1", "sr2"]
        )
        assert "<|sr" not in result

    @pytest.mark.parametrize("fmt", ["granite", "chatml"])
    def test_history_adapters_none_is_a_no_op(self, fmt):
        tokenizer = self._granite() if fmt == "granite" else self._chatml()
        absent = self._render(tokenizer, self._MESSAGES, adapter_name="sr1")
        explicit_none = self._render(
            tokenizer, self._MESSAGES, adapter_name="sr1", history_adapters=None
        )
        all_none = self._render(
            tokenizer,
            self._MESSAGES,
            adapter_name="sr1",
            history_adapters=[None, None],
        )
        assert absent == explicit_none == all_none
        assert absent.count("<|sr1|>") == 1

    def test_absent_history_adapters_matches_the_unpatched_template(self):
        """The wrap is invisible when unused: undoing the generation-prompt
        substitution reproduces the original template's render exactly."""
        for enable_thinking in (False, True):
            base = self._ENV.from_string(_CHATML_TEMPLATE).render(
                messages=self._MESSAGES,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            patched = self._render(
                self._chatml(),
                self._MESSAGES,
                enable_thinking=enable_thinking,
                adapter_name="sr1",
            )
            assert patched.replace("<|sr1|>", "<think>") == base
        base = self._ENV.from_string(_GRANITE_TEMPLATE).render(
            messages=self._MESSAGES, add_generation_prompt=True
        )
        patched = self._render(self._granite(), self._MESSAGES, adapter_name="sr1")
        assert patched.replace("<|sr1|>", "<|end_of_role|>") == base

    def test_render_identical_under_plain_jinja(self):
        """The class renders with HF's flags; the filter block must not shift
        whitespace under plain Jinja either."""
        env = Environment()
        for tokenizer, site, base_template in (
            (self._granite(), "<|end_of_role|>", _GRANITE_TEMPLATE),
            (self._chatml(), "<think>", _CHATML_TEMPLATE),
        ):
            base = env.from_string(base_template).render(
                messages=self._MESSAGES, add_generation_prompt=True
            )
            patched = env.from_string(tokenizer.chat_template).render(
                messages=self._MESSAGES,
                add_generation_prompt=True,
                adapter_name="sr1",
                raise_exception=self._raise,
            )
            assert patched.replace("<|sr1|>", site) == base

    def test_index_counts_assistant_messages_only(self):
        messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "tool", "content": "T1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
            {"role": "user", "content": "Q3"},
        ]
        result = self._render(
            self._granite(),
            messages,
            adapter_name="sr1",
            history_adapters=[None, "sr2"],
        )
        assert "assistant<|end_of_role|>A1" in result
        assert "assistant<|sr2|>A2" in result

    @pytest.mark.parametrize(
        "history_adapters",
        [["sr2"], ["sr2", "sr2", "sr2"], []],
        ids=["too-short", "too-long", "empty"],
    )
    def test_length_mismatch_raises(self, history_adapters):
        """One entry per assistant message, no more and no fewer: a list that
        does not line up would put tokens on the wrong turns."""
        with pytest.raises(ValueError, match="has 2 assistant messages"):
            self._render(
                self._granite(),
                self._MESSAGES,
                adapter_name="sr1",
                history_adapters=history_adapters,
            )

    def test_length_is_not_checked_on_a_base_turn(self):
        """A base turn does not read the list, so a wrong length is not an error."""
        result = self._render(self._granite(), self._MESSAGES, history_adapters=["sr2"])
        assert "<|sr" not in result

    def test_unknown_adapter_raises(self):
        with pytest.raises(ValueError, match="not a Shadow Residual adapter"):
            self._render(
                self._granite(),
                self._MESSAGES,
                adapter_name="sr1",
                history_adapters=["nope", None],
            )

    def test_non_sr_checkpoint_is_unaffected(self):
        with patch(_PATCH_TARGET, return_value="<requirements>"):
            tokenizer = _make_tokenizer()
            configure_chat_template(tokenizer, [("/path/a", "req_check", "alora")])
        assert "history_adapters" not in tokenizer.chat_template
        assert "assistant_idx" not in tokenizer.chat_template

    def test_chatml_answer_containing_the_site_is_not_rewritten(self):
        """4.2 writes its own ``<think></think>`` header only when the answer has
        no think tags, so for this answer the first ``<think>`` is the answer's
        own text. Matching the full header leaves it alone."""
        messages = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "See <think> tag"},
            {"role": "user", "content": "Q2"},
        ]
        result = self._render(
            self._chatml(),
            messages,
            enable_thinking=False,
            adapter_name="sr1",
            history_adapters=["sr2"],
        )
        assert "<|im_start|>assistant\nSee <think> tag<|im_end|>" in result
        assert "<|sr2|>" not in result

    def test_bare_string_raises(self):
        """A string is a sequence of characters, not a list of names."""
        with pytest.raises(ValueError, match="must be a list"):
            self._render(
                self._granite(),
                self._MESSAGES,
                adapter_name="sr1",
                history_adapters="sr1",
            )

    def test_non_string_entry_raises_the_named_error(self):
        with pytest.raises(ValueError, match="not a Shadow Residual adapter"):
            self._render(
                self._granite(),
                self._MESSAGES,
                adapter_name="sr1",
                history_adapters=[["sr1"], None],
            )

    def test_wrap_rejects_a_result_that_does_not_parse(self):
        """An ``endfor`` inside a comment fools the tag scan; the wrapped
        template must fail at compose time, not at render time."""
        template = (
            "{%- set ns = namespace(adapter_type='') %}"
            "{%- for message in messages %}{# a {% endfor %} b #}"
            "{{ message.content }}{%- endfor %}"
        )
        with pytest.raises(ValueError, match="does not parse"):
            _wrap_message_loop_for_history_adapters(template, "messages", "<x>", "<x>")

    def test_wrap_counts_plus_whitespace_control_tags(self):
        """``{%+ for`` opens a loop like ``{%- for`` does."""
        template = (
            "{%- set ns = namespace(adapter_type='', assistant_idx=0) %}"
            "{%- for message in messages %}"
            "{%+ for x in [1] %}{{ message.content }}{% endfor %}"
            "{%- endfor %}"
        )
        wrapped = _wrap_message_loop_for_history_adapters(
            template, "messages", "<x>", "<x>"
        )
        rendered = self._ENV.from_string(wrapped).render(
            messages=[{"role": "user", "content": "a"}], adapter_map={}
        )
        assert rendered == "a"

    @pytest.mark.parametrize(
        "body",
        [
            "{{ message.content }}"
            "{%- if message.role == 'user' %}{% continue %}{% endif %}x",
            "{{ message.content }}"
            "{%- if message.content == 'b' %}{% break %}{% endif %}x",
            "{%- for x in [1] %}{% else %}{% continue %}{% endfor %}",
            "{% generation %}{{ message.content }}{% endgeneration %}",
            "{%- for x in [1] %}{% generation %}x{% endgeneration %}{% endfor %}",
            "{{ message.content }}{%- else %}empty",
        ],
        ids=[
            "continue",
            "break",
            "in-inner-else",
            "generation",
            "nested-generation",
            "for-else",
        ],
    )
    def test_wrap_rejects_what_the_filter_would_break(self, body):
        """Inside the per-message filter, continue/break drop the message's
        output, a ``{% generation %}`` block gets the wrong assistant-mask
        offsets, and an else block lands inside the filter, so compose refuses
        each."""
        template = (
            "{%- set ns = namespace(adapter_type='', assistant_idx=0) %}"
            "{%- for message in messages %}" + body + "{%- endfor %}END"
        )
        with pytest.raises(ValueError, match="does not support"):
            _wrap_message_loop_for_history_adapters(template, "messages", "<x>", "<x>")

    def test_wrap_rejects_a_template_that_does_not_parse(self):
        template = "{%- for message in messages %}{{ message.content }}"
        with pytest.raises(ValueError, match="does not parse"):
            _wrap_message_loop_for_history_adapters(template, "messages", "<x>", "<x>")

    def test_wrap_rejects_a_loop_copy_inside_a_comment(self):
        """A whole loop inside a comment fools the tag scan but still parses
        once wrapped; the real loop is left unwrapped, so compose refuses it."""
        template = (
            "{%- set ns = namespace(adapter_type='', assistant_idx=0) %}"
            "{# e.g. {% for message in messages %}x{% endfor %} #}"
            "{%- for message in messages %}{{ message.content }}{%- endfor %}"
        )
        with pytest.raises(ValueError, match="not the loop itself"):
            _wrap_message_loop_for_history_adapters(template, "messages", "<x>", "<x>")

    def test_wrap_parses_generation_blocks_outside_the_loop(self):
        """HF's ``{% generation %}`` tag parses here, so a template that uses it
        outside the message loop is still validated and wrapped."""
        template = (
            "{%- set ns = namespace(adapter_type='', assistant_idx=0) %}"
            "{%- for message in messages %}{{ message.content }}{%- endfor %}"
            "{% generation %}G{% endgeneration %}"
        )
        wrapped = _wrap_message_loop_for_history_adapters(
            template, "messages", "<x>", "<x>"
        )
        assert "{% filter " in wrapped

    @pytest.mark.parametrize("enable_thinking", [False, True])
    def test_chatml_answer_without_header_is_left_unchanged(self, enable_thinking):
        """A 4.2 answer stored mid-thought (no leading ``<think>``) renders no
        header, so its turn gets no control token and nothing raises: the
        render matches the one without ``history_adapters``."""
        messages = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "R1\n</think>\nA1"},
            {"role": "user", "content": "Q2"},
        ]
        kwargs = {"enable_thinking": enable_thinking, "adapter_name": "sr1"}
        tokenizer = self._chatml()
        with_history = self._render(
            tokenizer, messages, history_adapters=["sr2"], **kwargs
        )
        without = self._render(tokenizer, messages, **kwargs)
        assert with_history == without
        assert "<|sr2|>" not in with_history

    def test_wrap_allows_loop_controls_in_a_nested_loop(self):
        """A loop control in an inner loop stays inside that loop."""
        template = (
            "{%- set ns = namespace(adapter_type='', assistant_idx=0) %}"
            "{%- for message in messages %}"
            "{%- for x in [1, 2] %}{% if x == 2 %}{% break %}{% endif %}"
            "{{ message.content }}{% endfor %}"
            "{%- endfor %}"
        )
        wrapped = _wrap_message_loop_for_history_adapters(
            template, "messages", "<x>", "<x>"
        )
        env = Environment(extensions=["jinja2.ext.loopcontrols"])
        messages = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        assert env.from_string(wrapped).render(messages=messages) == "ab"

    @pytest.mark.parametrize(
        "template",
        [
            "X {% for message in messages %}{{ message.content }} {% endfor %}END",
            "X {%- for message in messages %}{{ message.content }}{% endfor %}END",
            "X {% for message in messages -%} {{ message.content }}{%- endfor %} END",
            "X {%- for message in messages -%}{{ message.content }}{%- endfor -%} END",
            "X\n{% for message in messages %}\n{{ message.content }}\n{% endfor %}\nEND",
            "X\n  {%+ for message in messages %}{{ message.content }}\n  {%+ endfor %}END",
            "X\n{% for message in messages +%}\n{{ message.content }}{% endfor %}END",
        ],
        ids=[
            "no-dash",
            "lead-dash",
            "trail-dash",
            "all-dash",
            "newlines",
            "plus",
            "trail-plus",
        ],
    )
    @pytest.mark.parametrize("hf_flags", [False, True], ids=["plain", "hf-flags"])
    def test_wrap_preserves_whitespace_when_unused(self, template, hf_flags):
        """The inserted tags copy the loop tags' whitespace control, so without
        ``history_adapters`` the render matches the original for any style."""
        template = (
            "{%- set ns = namespace(adapter_type='', assistant_idx=0) -%}" + template
        )
        wrapped = _wrap_message_loop_for_history_adapters(
            template, "messages", "<x>", "<x>"
        )
        env = Environment(trim_blocks=hf_flags, lstrip_blocks=hf_flags)
        messages = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        assert env.from_string(wrapped).render(messages=messages) == env.from_string(
            template
        ).render(messages=messages)

    @pytest.mark.parametrize("enable_thinking", [False, True])
    def test_chatml_answer_starting_with_the_site_is_not_rewritten(
        self, enable_thinking
    ):
        """An answer that *starts* with ``<think>`` completes the bare header
        text, so only matching the full generation-prompt literal leaves it
        alone. The restored thinking-on form still gets its token
        (``test_chatml_thinking_prefix_holds_with_think_restored``)."""
        messages = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think> is the tag"},
            {"role": "user", "content": "Q2"},
        ]
        result = self._render(
            self._chatml(),
            messages,
            enable_thinking=enable_thinking,
            adapter_name="sr1",
            history_adapters=["sr2"],
        )
        assert "<|im_start|>assistant\n<think> is the tag<|im_end|>" in result
        assert "<|sr2|>" not in result


class TestShadowResidualHistoryAdaptersTokenIds:
    """The prefix relation on token ids, with the real Granite tokenizers.

    vLLM's prefix cache keys on ids, not text; matching strings can still
    tokenize differently at a boundary such as the one right after a control
    token. Skipped when the tokenizer cannot be fetched.
    """

    _CASES = [
        (
            "ibm-granite/granite-4.1-3b",
            "sr_answerability_adapter",
            {},
            "<|end_of_text|>",
        ),
        (
            "ibm-granite/granite-4.2-3b",
            "sr_answerability_adapter_chatml",
            {"enable_thinking": False},
            "<|im_end|>",
        ),
    ]

    @staticmethod
    def _ids(out):
        # transformers 5.x returns a BatchEncoding here; 4.x returns a plain list.
        return list(out["input_ids"]) if hasattr(out, "keys") else list(out)

    @pytest.mark.parametrize(
        "model,fixture,kwargs,turn_end", _CASES, ids=["granite-4.1", "granite-4.2"]
    )
    def test_sent_ids_are_prefix_of_next_turn(
        self, model, fixture, kwargs, turn_end, tmp_path
    ):
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(model)
        except Exception as e:
            pytest.skip(f"could not fetch {model} tokenizer: {e}")
        # The fixture pins the fake tokenizer's site id; drop it so the composer
        # resolves the id against the real one.
        with open(os.path.join(_FIXTURES, fixture, "adapter_config.json")) as f:
            adapter_config = json.load(f)
        adapter_config.pop("last_context_token_id", None)
        adapter_path = str(tmp_path / fixture)
        os.makedirs(adapter_path)
        with open(os.path.join(adapter_path, "adapter_config.json"), "w") as f:
            json.dump(adapter_config, f)
        adapters = [
            (adapter_path, "sr1", "sr", None),
            (adapter_path, "sr2", "sr", None),
        ]
        add_control_tokens(tokenizer, adapters)
        configure_chat_template(tokenizer, [a[:3] for a in adapters])

        messages = TestShadowResidualHistoryAdapters._MESSAGES
        sent = self._ids(
            tokenizer.apply_chat_template(
                messages[:3],
                add_generation_prompt=True,
                adapter_name="sr2",
                history_adapters=[None],
                **kwargs,
            )
        )
        answer = tokenizer.encode(
            messages[3]["content"] + turn_end, add_special_tokens=False
        )
        nxt = self._ids(
            tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                adapter_name="sr1",
                history_adapters=[None, "sr2"],
                **kwargs,
            )
        )
        assert nxt[: len(sent) + len(answer)] == sent + answer
