# SPDX-License-Identifier: Apache-2.0
"""Granite Switch decision adapters on vLLM's native decision routes.

vLLM 0.32+ reads a labelled question as the reply's first token and softmaxes over the
option-label logprobs, and serves that on ``/v1/systemone``; 0.33+ serves the same
reads on ``/v1/decisions`` too (the OpenAI Decisions API), from the one strategy
instance it builds for both. It knows nothing of Granite Switch adapters: its
``READ_STRATEGIES`` does not list our architectures, and its read never passes an
``adapter_name`` to the chat template, so it would read the base model's guess.
``/v1/decisions`` passes no ``chat_template_kwargs`` at all, so it always reads the
checkpoint's default decision adapter; only ``/v1/systemone`` can name another.

``GraniteSwitchDecisionStrategy`` (a ``NextTokenStrategy``) closes both gaps and keeps
no adapter knowledge itself. Which adapters answer decisions, and how each is asked
(marker, turns, option lines, labels, question types), comes from the checkpoint's
``config.json`` (``decision_adapter`` / ``decision_specs``), which the composer
resolves from each adapter's io.yaml ``decision:`` block (see
``granite_switch.decision_spec`` and docs/DECISION_ADAPTERS.md). The strategy forces
the chosen ``adapter_name`` into the chat template, escapes all caller text, and
reuses vLLM's read / softmax / response machinery.

``register_structured_decisions`` is the ``vllm.general_plugins`` entry point that
inserts the strategy into ``READ_STRATEGIES``.
"""

from __future__ import annotations

import importlib
import logging
import math
from types import ModuleType
from typing import Any

from granite_switch.config import VLLM_ARCHITECTURES
from granite_switch.decision_spec import (
    DecisionSpecError,
    build_label_pool,
    check_activation,
    control_token_id,
    render_question,
    special_strings,
    text_of,
    validate_decision_fields,
)

try:  # vLLM's logger when available; the stdlib one keeps this importable on CPU.
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

#: Where vLLM keeps ``strategies`` and ``question_types``, newest first: 0.33 moved
#: them out of the 0.32 package with their API unchanged.
DECISION_PACKAGES = (
    "vllm.entrypoints.openai.decisions",
    "vllm.entrypoints.generate.structured_decisions",
)
#: Arrived with the structured-decisions API (0.32) and has not moved since, so its
#: presence without either package above means the API moved again.
_LABEL_READS = "vllm.entrypoints.generate.label_reads"
#: ``QuestionRead`` fields that vLLM 0.33 added for the Decisions API's usage block,
#: each with the ``RequestOutput`` attribute it is read from. A line that does not
#: declare the field (0.32) is left without it: its dataclass would reject it.
_CACHE_USAGE = {
    "cached_tokens": "num_cached_tokens",
    "cache_write_tokens": "num_cache_creation_tokens",
}
#: Caller ``chat_template_kwargs`` keys a read accepts; the template renders the rest
#: unescaped, and ``adapter_name`` is checked against the declared decision adapters.
_CALLER_KWARGS = frozenset({"adapter_name", "enable_thinking"})
_NO_DECISION_ADAPTER = (
    "this checkpoint declares no decision adapter. Compose it with "
    "--decision-adapter NAME, or stamp it with "
    "`python -m granite_switch.composer.decision_config --model DIR "
    "--decision-adapter NAME`"
)


def load_decision_specs(hf_config) -> tuple[str | None, dict[str, dict]]:
    """``(default adapter, {name: spec})`` from a checkpoint config.

    Re-normalized here because ``--hf-overrides`` sets the fields after the config's
    own validation ran.
    """
    return validate_decision_fields(
        getattr(hf_config, "adapter_names", None),
        getattr(hf_config, "decision_adapter", None),
        getattr(hf_config, "decision_specs", None),
        getattr(hf_config, "adapter_kinds", None),
    )


def _decision_modules() -> tuple[ModuleType, ModuleType]:
    """``(strategies, question_types)`` from the first package this vLLM has.

    Raises ImportError when it has neither.
    """
    for package in DECISION_PACKAGES:
        try:
            strategies = importlib.import_module(f"{package}.strategies")
        except ImportError:
            continue
        return strategies, importlib.import_module(f"{package}.question_types")
    raise ImportError(f"no vLLM structured-decisions package among {DECISION_PACKAGES}")


def _module_exists(name: str) -> bool:
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def _build_strategy_class():
    """Build the class lazily: the base classes exist only on vLLM >= 0.32."""
    from vllm.entrypoints.generate.label_reads import next_token_label_reads

    strategies, question_types = _decision_modules()
    LABELS = question_types.LABELS
    StructuredDecisionError = question_types.StructuredDecisionError
    label_softmax = question_types.label_softmax
    DecisionLimits = strategies.DecisionLimits
    NextTokenStrategy = strategies.NextTokenStrategy
    QuestionRead = strategies.QuestionRead
    ReadContext = strategies.ReadContext
    ReadStrategy = strategies.ReadStrategy
    prompt_tail = strategies.prompt_tail
    declared = getattr(QuestionRead, "__dataclass_fields__", {})
    cache_usage = {k: v for k, v in _CACHE_USAGE.items() if k in declared}

    class GraniteSwitchDecisionStrategy(NextTokenStrategy):
        """Reads a Granite Switch decision adapter, as its spec declares."""

        def __init__(self, context: ReadContext):
            # NextTokenStrategy.__init__ also probes vLLM's own digit / yes-no label
            # sets, which these adapters were not trained on; only the tail is needed.
            ReadStrategy.__init__(self, context)
            # A declared decision adapter that is misconfigured, or that the served
            # template does not activate, must stop the server rather than answer from
            # the base model. vLLM builds the strategy under `except ValueError` and
            # only disables the route at DEBUG level, so raise a RuntimeError.
            try:
                self._load(context)
            except DecisionSpecError as e:
                raise RuntimeError(f"Granite Switch decision adapters: {e}") from e
            if self.specs:
                logger.info(
                    "Granite Switch decision adapters %s (default %r)",
                    sorted(self.specs),
                    self.default_adapter,
                )
            else:
                # Every Granite Switch server loads this plugin; most declare none.
                logger.info("decision routes: %s", _NO_DECISION_ADAPTER)

        def _load(self, context: ReadContext) -> None:
            tok = self._tokenizer()
            hf_config = context.engine_client.model_config.hf_config
            self.default_adapter, self.specs = load_decision_specs(hf_config)
            self.specials = special_strings(tok, self.specs)
            self.label_pools, self.tails, self.control_ids = {}, {}, {}
            for name, spec in self.specs.items():
                probe_ids = check_activation(
                    tok,
                    name,
                    spec,
                    chat_template=context.chat_template,
                    template_kwargs=context.default_chat_template_kwargs,
                )
                # From a rendered question with the adapter active, as real reads
                # are: an SR control token replaces the generation prompt's last
                # token, so the tail depends on the adapter.
                self.tails[name] = prompt_tail(tok, probe_ids)
                self.control_ids[name] = control_token_id(tok, name)
                self.label_pools[name] = build_label_pool(tok, spec["labels"])

        def limits(self) -> DecisionLimits:
            # vLLM's build_question caps a question at min(max_options, its own label
            # set): A..Z for choice. A wider pool cannot be served, so it is not
            # advertised (see docs/DECISION_ADAPTERS.md, "Limits").
            widest = max((len(p) for p in self.label_pools.values()), default=0)
            cap = len(LABELS)
            return DecisionLimits(max_questions=64, max_options=min(widest or cap, cap))

        def render_state(self, state: Any) -> str:
            return "" if state in ("", None, {}, []) else text_of(state)

        def _select_adapter(self, chat_template_kwargs: dict[str, Any] | None) -> str:
            kwargs = chat_template_kwargs or {}
            unknown = sorted(set(kwargs) - _CALLER_KWARGS)
            if unknown:
                raise StructuredDecisionError(
                    f"chat_template_kwargs {unknown} are not supported; a decision "
                    f"read takes only {sorted(_CALLER_KWARGS)}"
                )
            if kwargs.get("enable_thinking"):
                raise StructuredDecisionError(
                    "a read is the reply's first token, so thinking must be off"
                )
            if not self.specs:
                raise StructuredDecisionError(_NO_DECISION_ADAPTER)
            name = kwargs.get("adapter_name") or self.default_adapter
            if name not in self.specs:
                raise StructuredDecisionError(
                    f"adapter_name {name!r} is not a decision adapter of this "
                    f"checkpoint; decision adapters: {sorted(self.specs)}"
                )
            return name

        async def read(
            self,
            questions,
            instructions,
            state,
            *,
            request_id,
            chat_template_kwargs,
            lora_request,
            priority,
            cache_salt=None,
            trace_headers=None,
            media=None,
        ):
            if media and any(media.values()):
                raise StructuredDecisionError(
                    "Granite Switch decision adapters read text; this request "
                    f"carries {sorted(k for k, v in media.items() if v)}"
                )
            name = self._select_adapter(chat_template_kwargs)
            spec, pool, tail = (
                self.specs[name],
                self.label_pools[name],
                self.tails[name],
            )
            labels = [label for label, _ in pool]
            read_request = self._read_request(
                {"adapter_name": name, "enable_thinking": False}, cache_salt
            )

            slots, engine_inputs, params = [], [], []
            for q in questions:
                try:
                    messages, order = render_question(
                        spec,
                        qtype=q.type.name,
                        state=state,
                        instructions=text_of(q.instructions),
                        options=[(o.name, o.description) for o in q.options],
                        labels=labels,
                        specials=self.specials,
                        request_instructions=text_of(instructions) or None,
                    )
                except DecisionSpecError as e:
                    raise StructuredDecisionError(f"question {q.id!r}: {e}") from e
                engine_input, prompt_ids = await self._render(read_request, messages)
                # The startup probe rendered through the tokenizer; this is what vLLM
                # actually renders (content format, chat options), so check it too.
                activations = prompt_ids.count(self.control_ids[name])
                if activations != 1:
                    raise StructuredDecisionError(
                        f"question {q.id!r} rendered with {activations} <|{name}|> "
                        f"control tokens, not one; the read would not be the adapter's"
                    )
                if prompt_ids[len(prompt_ids) - len(tail) :] != tail:
                    raise StructuredDecisionError(
                        "these chat options end the prompt differently, so the "
                        "labels' tokens are unknown"
                    )
                # groups[i] answers caller option i; label j sits at rendered slot j.
                groups: list[list[int]] = [[] for _ in q.options]
                for slot, option in enumerate(order):
                    groups[option] = [pool[slot][1]]
                slots.append(groups)
                engine_inputs.append(self._read_input(engine_input, prompt_ids))
                params.append(
                    self._sampling_params([i for g in groups for i in g], prompt_ids)
                )

            label_reads = await next_token_label_reads(
                self.context.engine_client,
                engine_inputs,
                params,
                request_id,
                lora_request=lora_request,
                trace_headers=trace_headers,
                priority=priority,
            )

            reads = []
            for groups, label_read in zip(slots, label_reads):
                output = label_read.result.outputs[0]
                logprobs = iter(label_read.logprobs)
                reads.append(
                    QuestionRead(
                        probs=label_softmax(
                            [max(next(logprobs) for _ in g) for g in groups]
                        ),
                        label_mass=sum(math.exp(lp) for lp in label_read.logprobs),
                        argmax_is_label=bool(output.token_ids)
                        and any(output.token_ids[0] in g for g in groups),
                        input_tokens=len(label_read.result.prompt_token_ids or ()),
                        output_tokens=len(output.token_ids),
                        **{
                            field: getattr(label_read.result, attr, 0) or 0
                            for field, attr in cache_usage.items()
                        },
                    )
                )
            return reads

    return GraniteSwitchDecisionStrategy


def register_structured_decisions() -> None:
    """Insert the decision strategy into vLLM's ``READ_STRATEGIES``.

    Called by vLLM's plugin system at startup (``vllm.general_plugins``); re-entrant.
    A no-op on vLLM lines before the structured-decisions API (< 0.32). On a line that
    has the API somewhere this module does not know, it warns: the plugin then serves
    no decisions.
    """
    try:
        strategies, _ = _decision_modules()
    except ImportError:
        if _module_exists(_LABEL_READS):
            logger.warning(
                "this vLLM has %s but no structured-decisions strategies in any of "
                "%s; the Granite Switch decision strategy is NOT registered and "
                "the decision routes (/v1/systemone, and /v1/decisions on 0.33+) will not "
                "serve decision adapters",
                _LABEL_READS,
                ", ".join(DECISION_PACKAGES),
            )
        else:
            logger.debug("vLLM has no structured-decisions API; nothing to register")
        return

    strategy = _build_strategy_class()
    for arch in VLLM_ARCHITECTURES:
        strategies.READ_STRATEGIES[arch] = strategy
    logger.info(
        "Granite Switch decision strategy registered for %s",
        ", ".join(VLLM_ARCHITECTURES),
    )
