# SPDX-License-Identifier: Apache-2.0
"""CPU method tests for token-aligned, score-at-layer probe verdicts.

GPU capture/replay and packed-output transport are tested in
``test_probe_chunked_prefill.py``.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.sequence import IntermediateTensors

from granite_switch.config import GraniteSwitchConfig
from granite_switch.vllm.decoder.interface import (
    LoRADecoderInterface,
    SRDecoderInterface,
)
from granite_switch.vllm.granite_switch_model import (
    GraniteSwitchForCausalLM,
    GraniteSwitchModel,
)


class _StubProbeHead(torch.nn.Module):
    """Score = row * hidden[:, 0], so a score shows which row and source it read.

    A legacy config puts each probe shadow stream's head at row ``shadow_stream - 1``, and
    the model passes ``1 + row``, so here the row IS the shadow stream id.
    """

    def forward(self, x, rows):
        return (rows.to(x.dtype) * x[:, 0]).unsqueeze(-1).expand(-1, 2)


def _config(num_shadow_streams, read_layers=None, kinds=None):
    """A tiny legacy config: per 1-based shadow stream, its kind and read layer."""
    kinds = kinds or ["probe"] * num_shadow_streams
    read_layers = read_layers or [None] * num_shadow_streams
    return GraniteSwitchConfig(
        vocab_size=300,
        hidden_size=4,
        intermediate_size=8,
        # The parent config checks its (unused) Mamba sizes against hidden_size.
        mamba_n_heads=1,
        mamba_d_head=8,
        num_hidden_layers=12,  # 2 switch cache layers + 10 decoder layers
        num_attention_heads=1,
        num_key_value_heads=1,
        num_adapters=num_shadow_streams,
        adapter_token_ids=[89 + i for i in range(num_shadow_streams)],
        adapter_substitute_token_ids=[1] * num_shadow_streams,
        adapter_names=[f"shadow_stream{i + 1}" for i in range(num_shadow_streams)],
        adapter_kinds=kinds,
        probe_label_token_ids=[[100, 200] if k == "probe" else None for k in kinds],
        probe_read_layers=[
            layer if k == "probe" else None for k, layer in zip(kinds, read_layers)
        ],
        max_lora_rank=4,
        adapter_ranks=[4] * num_shadow_streams,
        switch_head_dim=16,
        embedding_multiplier=1.0,
    )


class _Model(torch.nn.Module):
    """Stands in for ``GraniteSwitchModel``: its real shadow stream tables, a stub head.

    ``read_layers``/``kinds`` are per 1-based slot; None reads the final layer.
    """

    _score_group = GraniteSwitchModel._score_group

    def __init__(
        self, shadow_stream_of_marker, read_layers=None, kinds=None, shadow_streams=None
    ):
        super().__init__()
        self.config = _config(max(shadow_stream_of_marker.values()), read_layers, kinds)
        if shadow_streams is not None:
            self.config = GraniteSwitchConfig.from_dict(
                {**self.config.to_dict(), "shadow_streams": shadow_streams}
            )
        GraniteSwitchModel._init_shadow_streams(self, self.config)
        self.probe_head = _StubProbeHead()


def _run(model, shadow_stream_of_marker, tokens):
    """Call ``_compute_head_outputs`` on a flat token list; hidden[t] = t + 1."""
    indices = [shadow_stream_of_marker.get(t, 0) for t in tokens]
    hidden = torch.arange(1.0, len(tokens) + 1).unsqueeze(1).expand(-1, 4)
    return GraniteSwitchModel._compute_head_outputs(
        model, hidden, torch.tensor(indices), torch.zeros(len(tokens), 2)
    )


def _score(model, layer, hidden_value, indices, scores):
    hidden = torch.full((len(indices), 4), hidden_value)
    (group,) = model._head_layer_groups[layer]
    return GraniteSwitchModel._score_group(
        model, group, hidden, torch.tensor(indices), scores
    )


def _final_group_shadow_streams(model):
    (group,) = model._head_final_groups
    return getattr(model, group[1]).tolist()


def test_every_marker_token_gets_its_slot_and_score():
    model = _Model({90: 2, 91: 3})
    scores, shadow_stream = _run(model, {90: 2, 91: 3}, [5, 6, 90, 7, 8, 9, 91])
    assert shadow_stream.tolist() == [0, 0, 2, 0, 0, 0, 3]
    assert scores[2].tolist() == [6.0, 6.0]  # slot 2 * hidden 3
    assert scores[6].tolist() == [21.0, 21.0]  # slot 3 * hidden 7


def test_marker_is_identified_by_id_at_any_position():
    model = _Model({90: 2, 91: 3})
    _, shadow_stream = _run(model, {90: 2, 91: 3}, [90, 5, 6, 91])
    assert shadow_stream.tolist() == [2, 0, 0, 3]


def test_repeated_marker_of_the_same_slot_is_reported_each_time():
    model = _Model({90: 2, 91: 3})
    _, shadow_stream = _run(model, {90: 2, 91: 3}, [90, 5, 90, 6])
    assert shadow_stream.tolist() == [2, 0, 2, 0]


def test_no_marker_is_all_zero():
    model = _Model({90: 2, 91: 3})
    scores, shadow_stream = _run(model, {90: 2, 91: 3}, [5, 6, 7])
    assert shadow_stream.tolist() == [0, 0, 0]
    assert not scores.any()


def test_transferred_marker_indices_need_no_input_ids():
    model = _Model({90: 2, 91: 3})
    scores, shadow_stream = GraniteSwitchModel._compute_head_outputs(
        model, torch.ones(3, 4), torch.tensor([0, 2, 0]), torch.zeros(3, 2)
    )
    assert shadow_stream.tolist() == [0, 2, 0]
    assert scores.tolist() == [[0.0, 0.0], [2.0, 2.0], [0.0, 0.0]]


def test_final_layer_scoring_leaves_intermediate_slot_scores_untouched():
    model = _Model({90: 2, 91: 3}, read_layers=[None, 1, None])
    pre_scores = torch.tensor([[0.0, 0.0], [99.0, 99.0], [0.0, 0.0]])
    scores, shadow_stream = GraniteSwitchModel._compute_head_outputs(
        model,
        torch.ones(3, 4),
        torch.tensor([0, 2, 3]),
        pre_scores,
    )
    assert shadow_stream.tolist() == [0, 2, 3]
    assert scores[1].tolist() == [99.0, 99.0]  # slot 2 reads layer 1
    assert scores[2].tolist() == [3.0, 3.0]


def test_each_intermediate_layer_scores_only_its_own_slots():
    model = _Model({90: 1, 91: 2}, read_layers=[3, 7])
    scores = _score(model, 3, 2.0, [0, 1, 2], torch.zeros(3, 2))
    assert scores[1].tolist() == [2.0, 2.0]
    assert scores[2].tolist() == [0.0, 0.0]
    scores = _score(model, 7, 5.0, [0, 1, 2], scores)
    assert scores[1].tolist() == [2.0, 2.0]  # layer 3's value kept
    assert scores[2].tolist() == [10.0, 10.0]


def test_slots_sharing_a_layer_form_one_group():
    model = _Model({90: 1, 91: 2})
    assert model._head_layer_groups == {}
    assert _final_group_shadow_streams(model) == [1, 2]
    scores, shadow_stream = _run(model, {90: 1, 91: 2}, [90, 5, 91])
    assert shadow_stream.tolist() == [1, 0, 2]
    assert scores[0].tolist() == [1.0, 1.0]
    assert scores[2].tolist() == [6.0, 6.0]


def test_lora_slots_form_no_group():
    model = _Model({91: 2}, kinds=["lora", "probe"])
    assert _final_group_shadow_streams(model) == [2]
    assert model._head_layer_groups == {}
    _, shadow_stream = _run(model, {91: 2}, [5, 91, 6])
    assert shadow_stream.tolist() == [0, 2, 0]


def test_profiling_random_slot_on_a_lora_slot_leaves_logits_untouched():
    """vLLM's profiling sampler run feeds random hidden states; 0.75 rounds to LoRA slot 1."""
    wrapper = GraniteSwitchForCausalLM.__new__(GraniteSwitchForCausalLM)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = _Model({91: 2}, kinds=["lora", "probe"])
    wrapper.config = wrapper.model.config
    logits = torch.randn(1, 300)
    expected = logits.clone()
    out = GraniteSwitchForCausalLM._apply_head_scores(
        wrapper, logits, torch.randn(1, 2), torch.tensor([0.75])
    )
    assert torch.equal(out, expected)


def test_head_output_rewrite_is_sync_free_and_exact():
    """The logits rewrite matches a per-row reference and reads nothing back.

    Shadow streams: 1 LoRA, 2 a select head (2 labels), 3 LoRA, 4 a merge head (3 ids,
    weight 0.5). One batch mixes head rows, LoRA rows, base rows and
    out-of-range shadow streams: a select row is -inf except its own label ids, which
    carry its own scores; a merge row adds 0.5 * its scores on its ids; every
    other row is unchanged.
    """
    from granite_switch.shadow_streams import routing as shadow_stream_routing

    wrapper = GraniteSwitchForCausalLM.__new__(GraniteSwitchForCausalLM)
    torch.nn.Module.__init__(wrapper)
    shadow_streams = [
        {"type": "lora"},
        {"type": "probe", "head_row": 0, "output": {"token_ids": [7, 9]}},
        {"type": "lora"},
        {
            "type": "probe",
            "head_row": 1,
            "output": {"mode": "merge", "token_ids": [11, 3, 5], "weight": 0.5},
        },
    ]
    model = _Model(
        {90: 2, 91: 4},
        kinds=["lora", "probe", "lora", "probe"],
        shadow_streams=shadow_streams,
    )
    wrapper.model, wrapper.config = model, model.config
    outputs = {2: ("select", [7, 9], 1.0), 4: ("merge", [11, 3, 5], 0.5)}
    assert shadow_stream_routing.head_outputs(model.config)["ids"].shape == (5, 3)

    g = torch.Generator().manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.randn(8, 40, generator=g).to(dtype)
        scores = torch.randn(8, 3, generator=g)
        shadow_stream = torch.tensor([0.0, 2.0, 1.0, 4.0, 3.0, 9.0, 2.0, -3.0])
        expected = logits.clone()
        for r, s in enumerate(shadow_stream.long().tolist()):
            if s in outputs:
                mode, ids, weight = outputs[s]
                own = scores[r, : len(ids)].to(dtype)
                if mode == "select":
                    expected[r] = float("-inf")
                    expected[r, ids] = own
                else:
                    expected[r, ids] = expected[r, ids] + weight * own

        reads = []
        names = ("__bool__", "nonzero", "tolist", "item", "__int__")
        originals = {n: getattr(torch.Tensor, n) for n in names}

        def counting(name):
            def f(t, *a, **k):
                reads.append(name)
                return originals[name](t, *a, **k)

            return f

        for n in names:
            setattr(torch.Tensor, n, counting(n))
        try:
            out = GraniteSwitchForCausalLM._apply_head_scores(
                wrapper, logits, scores, shadow_stream
            )
        finally:
            for n in names:
                setattr(torch.Tensor, n, originals[n])
        assert reads == [], f"host reads in the logits rewrite: {reads}"
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_scoring_resolves_replaced_registered_buffers():
    model = _Model({90: 1, 91: 2}, read_layers=[None, 0])
    old_buffers = list(model.buffers())
    # Device moves replace buffers; poison the old storage to catch stale aliases.
    model._apply(lambda tensor: tensor.clone())
    for tensor in old_buffers:
        tensor.zero_()
    scores = _score(model, 0, 3.0, [1, 2], torch.zeros(2, 2))
    scores, shadow_streams = GraniteSwitchModel._compute_head_outputs(
        model,
        torch.full((2, 4), 5.0),
        torch.tensor([1, 2]),
        scores,
    )
    assert scores.tolist() == [[5.0, 5.0], [6.0, 6.0]]
    assert shadow_streams.tolist() == [1.0, 2.0]


@pytest.mark.parametrize("sr", [False, True], ids=["lora", "sr"])
@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pipeline_handoff_without_later_token_ids(monkeypatch, sr, stages, dtype):
    """Run the real forward and decoder strategies, with deterministic layer outputs.

    A layer-0 probe crosses the boundary; another probe and final norm are scored
    on the last rank. With three stages, the middle rank only relays scores.
    Distinct values expose resets, wrong layers, stream selection and reliance
    on input_ids. The switch keeps the latest slot, like MultiSwitch, so only
    the markers themselves may carry a probe index. Markers route out of
    the LoRA stream; the trailing LoRA token reads the adapted SR stream. The
    token slice matches vLLM's PP buffer contract.
    """
    from granite_switch.vllm import granite_switch_model as model_module

    class Switch:
        def __call__(self, input_ids, **kwargs):
            control_slot = {89: 1, 90: 2, 91: 3, 92: 4}
            active, indices = 0, []
            for token in input_ids.tolist():
                active = control_slot.get(token, active)
                indices.append(active)
            return torch.tensor(indices), input_ids

        def split_indices(self, indices):
            is_probe = indices >= 2
            zeros = torch.zeros_like(indices)
            return (
                torch.where(is_probe, zeros, indices),
                torch.where(is_probe, indices, zeros),
            )

    class Layer(torch.nn.Module):
        def forward(self, positions, hidden_states, residual=None):
            if sr:
                base, adapted = hidden_states.chunk(2)
                return torch.cat([base + 1, adapted + 10])
            if residual is None:
                residual = torch.zeros_like(hidden_states)
            return hidden_states + 1, residual

    model = _Model(
        {90: 2, 91: 3, 92: 4},
        read_layers=[None, 0, stages - 1, None],
        kinds=["lora", "probe", "probe", "probe"],
    )
    model.switch = Switch()
    model.adapter_token_ids = torch.tensor([89, 90, 91, 92])
    assert model.head_control_token_ids_t.tolist() == [90, 91, 92]
    model.lora_meta = model.lora_ctx = None
    model.decoder_interface = SRDecoderInterface() if sr else LoRADecoderInterface()
    model.layers = torch.nn.ModuleList([Layer() for _ in range(stages)])
    model.norm = torch.nn.Identity()
    model._compute_head_outputs = GraniteSwitchModel._compute_head_outputs.__get__(
        model
    )
    model.start_layer, model.end_layer = 0, 1
    monkeypatch.setattr(
        model_module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False),
    )
    wire = GraniteSwitchModel.forward(
        model,
        torch.tensor([5, 90, 91, 92, 89]),
        torch.arange(5),
        inputs_embeds=torch.ones(5, 4, dtype=dtype),
    )[1:]
    assert isinstance(wire, IntermediateTensors)
    assert wire["head_indices"].tolist() == [2, 3, 4, 0]
    assert wire["head_scores"][:, 0].tolist() == [4, 0, 0, 0]
    buffers = GraniteSwitchModel.make_empty_intermediate_tensors(
        model, 4, dtype, torch.device("cpu")
    )
    assert buffers.tensors.keys() == wire.tensors.keys()
    for key, tensor in wire.items():
        assert tensor.shape == buffers[key].shape
        assert tensor.dtype == buffers[key].dtype
        buffers[key].copy_(tensor)

    for rank in range(1, stages):
        model.start_layer, model.end_layer = rank, rank + 1
        group = SimpleNamespace(is_first_rank=False, is_last_rank=rank == stages - 1)
        monkeypatch.setattr(model_module, "get_pp_group", lambda group=group: group)
        packed = GraniteSwitchModel.forward(
            model, None, torch.arange(4), intermediate_tensors=buffers
        )
        if not group.is_last_rank:
            assert torch.equal(packed["head_scores"], wire["head_scores"])
            for key, tensor in packed.items():
                buffers[key].copy_(tensor)
    assert packed[:, -1].tolist() == [2, 3, 4, 0]
    # Markers read the base stream; the LoRA token reads the adapted SR stream.
    source = 1 + stages
    assert packed[:, 4].tolist() == [4, 3 * source, 4 * source, 0]
    assert packed[-1, 0] == 1 + (10 if sr else 1) * stages


def test_sr_pipeline_stack_partitions_post_attention_metadata():
    """A later PP stage must retain 2*M through attention and metadata slicing.

    Concatenating independently symbolic PP inputs produces a late 2*((A+B)//2)
    slice bound. vLLM moves that metadata getitem to its producer's partition,
    creating a cycle. The real SR entry hook must allow splitting and reuse for
    changed token counts, without changing the two streams' values.
    """
    from vllm.compilation.backends import split_graph

    @torch.library.custom_op("granite_switch_test::sr_pp_attention", mutates_args=())
    def attention(query: torch.Tensor) -> torch.Tensor:
        return query.clone()

    @attention.register_fake
    def fake_attention(query):
        return torch.empty_like(query)

    interface = SRDecoderInterface()
    compilations = []

    def backend(graph, inputs):
        compilations.append(graph)
        return split_graph(graph, ["granite_switch_test::sr_pp_attention"])[0].forward

    def stage(base, adapted, indices):
        metadata = torch.cat([torch.zeros_like(indices), indices]).unsqueeze(0)
        hs = interface.enter_decoder_stack(base, adapted).hs
        m = hs.shape[0] // 2
        query = torch.cat([hs[:m], hs[m:]], dim=1)
        attended = attention(query)
        stacked = torch.cat([attended[:, :4], attended[:, 4:]], dim=0)
        remapped = metadata[0, : stacked.shape[0]]
        return stacked + remapped.unsqueeze(-1).to(stacked.dtype)

    compiled = torch.compile(stage, backend=backend, dynamic=True, fullgraph=True)
    for m in (4, 6):
        base = torch.arange(m * 4, dtype=torch.float32).reshape(m, 4)
        adapted = base + 17
        indices = torch.arange(1, m + 1)
        for tensor in (base, adapted, indices):
            torch._dynamo.mark_dynamic(tensor, 0)
        expected = torch.cat([base, adapted + indices.unsqueeze(-1)])
        assert torch.equal(compiled(base, adapted, indices), expected)
    assert len(compilations) == 1
