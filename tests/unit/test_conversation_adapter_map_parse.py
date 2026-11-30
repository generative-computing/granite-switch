# SPDX-License-Identifier: Apache-2.0
"""The conversation suites' adapter-map parser against the template the composer emits.

``_parse_adapter_map`` reads name -> (token, type, invocation_text) back out of a
composed chat template. Both conversation suites (prefix-cache and concurrency)
depend on it, and both are GPU-gated, so a parser that silently stops matching
shows up only as "need >=2 alora adapters" on a GPU run that never happens.

That is what happened: configure_chat_template started writing
``'invocation_drop_chars': N`` after ``invocation_text`` on every aLoRA entry, the
regex still required ``}`` right after ``invocation_text``, and every aLoRA entry
dropped out. These tests build the map with the real ``configure_chat_template``
over the real Granite template fixtures (both families), so the next format change
fails here, on CPU.
"""

import pytest

from tests.integration._conversation_prefix_cache_worker import _parse_adapter_map
from tests.shared.conversation_stubs import make_stub_tokenizer

# (chatml, assistant invocation text) for each supported template family.
_FORMATS = pytest.mark.parametrize(
    "chatml, invocation",
    [
        (False, "<|start_of_role|>assistant<|end_of_role|>"),
        (True, "<|im_start|>assistant"),
    ],
    ids=["role-marker", "chatml"],
)


def _composed_template(adapters, chatml):
    return make_stub_tokenizer(adapters, chatml=chatml).chat_template


@_FORMATS
def test_alora_entry_with_drop_chars_is_parsed(chatml, invocation):
    template = _composed_template([("answerability", "alora", invocation)], chatml)
    assert "invocation_drop_chars" in template, (
        "the composer no longer writes invocation_drop_chars; this test's premise "
        "is stale"
    )
    amap = _parse_adapter_map(template)
    assert amap == {"answerability": ("<|answerability|>", "alora", invocation)}


@_FORMATS
def test_lora_and_alora_entries_are_both_parsed(chatml, invocation):
    template = _composed_template(
        [
            ("answerability", "alora", invocation),
            ("certainty", "alora", invocation),
            ("guardian", "lora", None),
        ],
        chatml,
    )
    amap = _parse_adapter_map(template)
    assert amap == {
        "answerability": ("<|answerability|>", "alora", invocation),
        "certainty": ("<|certainty|>", "alora", invocation),
        "guardian": ("<|guardian|>", "lora", None),
    }
