# SPDX-License-Identifier: Apache-2.0
"""Head turns: a head asks about the conversation; it is not a turn in it.

A head shadow stream reads the hidden state at its marker, the prompt's last token,
and emits one token. Its prompt is built like any other turn's, so under
``PRESERVE_MIXED_HISTORY`` it appends to the kept ids. Recording it differs:
kept as ids, its marker would stay inside every later prompt, where it routes
the tokens after it through the head's shadow stream. So its verdict joins the
transcript as text, never as kept ids. These run on CPU against the real chat
template (``tests/shared/conversation_stubs``).
"""

import pytest

from granite_switch import Conversation, KVHistoryPolicy
from tests.shared.conversation_stubs import StubConfig, make_stub_tokenizer

AL, TOX = "uncertainty", "tox"
# An aLoRA invoked inside the user message, and a head on the base model.
ADAPTERS = [(AL, "alora", "<certainty>"), (TOX, "probe", None)]
PRESERVE = KVHistoryPolicy.PRESERVE_MIXED_HISTORY
RE_PREFILL = KVHistoryPolicy.RE_PREFILL


@pytest.fixture
def tok():
    return make_stub_tokenizer(ADAPTERS)


@pytest.fixture
def config(tok):
    names = [name for name, _tech, _inv in ADAPTERS]
    return StubConfig(
        [tok.token_id(f"<|{name}|>") for name in names],
        adapter_names=names,
        adapter_kinds=["lora", "probe"],
    )


def _token(tok, name):
    return tok.token_id(f"<|{name}|>")


def _controls(ids, config):
    return [t for t in ids if t in set(config.adapter_token_ids)]


def _scratch(conv, adapter):
    """The transcript rendered from text, with only this turn's control token."""
    return list(conv._encode(conv._render(conv._messages, gen=True, adapter=adapter)))


def _after_an_alora_turn(tok, config, policy):
    conv = Conversation(tok, policy=policy, config=config)
    conv.user("Is this answerable from the context? <certainty>")
    conv.build_prompt(adapter=AL)
    conv.record_answer("Yes, with high confidence.", adapter=AL)
    return conv


class TestHeadPrompt:
    def test_a_head_turn_appends_to_the_kept_ids(self, tok, config):
        """The history as served: the kept aLoRA token stays, the cache is reused."""
        conv = _after_an_alora_turn(tok, config, PRESERVE)
        kept = conv.sent_token_ids
        assert _token(tok, AL) in kept  # the history holds the aLoRA's token

        conv.user("Is the answer rude?")
        ids = list(conv.build_prompt(adapter=TOX))

        assert ids[: len(kept)] == kept
        assert ids[-1] == _token(tok, TOX)
        assert _controls(ids, config) == [_token(tok, AL), _token(tok, TOX)]
        assert conv.reprefills == 0

    def test_re_prefill_head_turn_has_only_its_marker(self, tok, config):
        conv = _after_an_alora_turn(tok, config, RE_PREFILL)
        conv.user("Is the answer rude?")
        ids = list(conv.build_prompt(adapter=TOX))
        assert _controls(ids, config) == [_token(tok, TOX)]
        assert ids[-1] == _token(tok, TOX)


class TestRecordingAHeadTurn:
    @pytest.mark.parametrize("policy", [PRESERVE, RE_PREFILL])
    def test_the_marker_never_reaches_a_later_prompt(self, tok, config, policy):
        conv = _after_an_alora_turn(tok, config, policy)
        kept = conv.sent_token_ids
        conv.user("Is the answer rude?")
        conv.build_prompt(adapter=TOX)
        assert conv.record_answer("no", adapter=TOX) == "no"

        # The verdict is in the transcript, as text.
        assert conv.messages[-2:] == [
            {"role": "user", "content": "Is the answer rude?"},
            {"role": "assistant", "content": "no"},
        ]
        # The kept ids are where they were: the next turn's delta carries the
        # head turn's text.
        assert conv.sent_token_ids == kept

        conv.user("Summarize it. <certainty>")
        ids = list(conv.build_prompt(adapter=AL))
        assert _token(tok, TOX) not in ids
        assert "Is the answer rude?" in tok.decode(ids)
        if policy is PRESERVE:
            assert ids[: len(kept)] == kept
        else:
            assert ids == _scratch(conv, AL)

    def test_a_head_turn_can_be_the_first_turn(self, tok, config):
        conv = Conversation(tok, policy=PRESERVE, config=config)
        conv.user("Is this rude?")
        ids = list(conv.build_prompt(adapter=TOX))
        assert ids[-1] == _token(tok, TOX)
        conv.record_answer("yes", adapter=TOX)
        assert conv.sent_token_ids == []

        conv.user("Why? <certainty>")
        ids = list(conv.build_prompt(adapter=AL))
        assert _token(tok, TOX) not in ids
        assert ids == _scratch(conv, AL)


class TestCompletionPayload:
    def test_a_head_turn_asks_for_one_token(self, tok, config):
        conv = Conversation(tok, policy=PRESERVE, config=config)
        conv.user("Is this rude?")
        assert conv.completion_payload(adapter=TOX)["max_tokens"] == 1
        assert conv.completion_payload(adapter=TOX, max_tokens=4)["max_tokens"] == 4

    def test_other_turns_are_unchanged(self, tok, config):
        conv = Conversation(tok, policy=PRESERVE, config=config)
        conv.user("Is it answerable? <certainty>")
        assert "max_tokens" not in conv.completion_payload(adapter=AL)
        assert "max_tokens" not in conv.completion_payload()
