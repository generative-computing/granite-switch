# SPDX-License-Identifier: Apache-2.0
"""In-place adapter updates into the fused LoRA layout (vLLM backend), on CPU.

An update after finalize writes only the rows of updatable adapters, and must
leave every fused buffer exactly as a fresh load of the new weights would build
it, in the same memory, with the layout unchanged. Checked for each fused module
kind: single slice (o_proj), gate/up with the fused SwiGLU, qkv, and SR's
cross-stream shunt. Also the refusals, and how a model routes composed tensor
names to modules.

Finalize and the writes are plain torch, so this needs vLLM installed but no GPU.
The GPU behaviour (CUDA graphs, compile, TP) is in
tests/vllm/test_adapter_update_serving.py.
"""

import pytest
import torch
from torch import nn

lora_mod = pytest.importorskip("granite_switch.vllm.core.lora")
from granite_switch.vllm.decoder import interface
from granite_switch.vllm.decoder.shadow_residual.wcross_shunt import (
    WCrossShunt,
)

SwitchedLoRALinear = lora_mod.SwitchedLoRALinear

K = 64
MAX_RANK = 32
# Row 0 is promoted from 8 to the 16 tier (padded); rows 0, 1 and 3 share that
# tier and row 2 has its own.
RANKS = [8, 16, 32, 16]
UPDATABLE = [1]  # zero at load, kept in the layout
SLICES = {"o_proj": (64,), "gate_up": (64, 64), "qkv": (64, 32, 32), "shunt": (K,)}


@pytest.fixture(autouse=True)
def _single_rank(monkeypatch):
    """One tensor-parallel rank, without initializing torch.distributed."""
    monkeypatch.setattr(lora_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(lora_mod, "get_tensor_model_parallel_rank", lambda: 0)


def _make(kind):
    if kind == "shunt":
        return WCrossShunt(K, len(RANKS), MAX_RANK, torch.device("cpu"), torch.bfloat16)
    slices = SLICES[kind]
    base = nn.Linear(K, sum(slices), bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base.weight.copy_(
            torch.randn(sum(slices), K, generator=torch.Generator().manual_seed(1))
        )
    return SwitchedLoRALinear(
        base,
        len(RANKS),
        MAX_RANK,
        num_slices=len(slices),
        output_slices=slices if len(slices) > 1 else None,
        fuse_swiglu=kind == "gate_up",
    )


def _params(layer):
    """``[(kind, slice, checkpoint-format parameter), ...]`` of a module."""
    if getattr(layer, "num_slices", 1) == 1:
        return [("a", 0, layer.lora_A), ("b", 0, layer.lora_B)]
    return [("a", s, p) for s, p in enumerate(layer.lora_A_slices)] + [
        ("b", s, p) for s, p in enumerate(layer.lora_B_slices)
    ]


def _weights(layer, rows, seed):
    """Composed-checkpoint tensors for ``layer``: ``rows`` filled at their rank.

    float32, as composed checkpoints are: the bfloat16 model rounds them at load.
    """
    g = torch.Generator().manual_seed(seed)
    out = []
    for kind, _, p in _params(layer):
        t = torch.zeros(p.shape)
        for row in rows:
            r = RANKS[row]
            fill = t[row, 0, :r] if kind == "a" else t[row, 0, :, :r]
            fill.copy_(torch.randn(fill.shape, generator=g) * 0.1)
        out.append(t)
    return out


def _finalized(kind, weights, updatable=UPDATABLE):
    layer = _make(kind)
    for (_, _, p), t in zip(_params(layer), weights):
        getattr(p, "weight_loader", lambda p, w: p.data.copy_(w))(p, t)
    ranks = [MAX_RANK] * len(RANKS) if kind == "shunt" else RANKS
    layer.finalize_weights(ranks, updatable_rows=updatable)
    return layer


def _fused(layer):
    names = ["remap_table", "slice_col_r", "tile_to_slice", "_lb_packed"]
    names.append("w_ext_cross" if isinstance(layer, WCrossShunt) else "w_ext")
    return {n: getattr(layer, n) for n in names}


@pytest.mark.parametrize("payload", ["one_adapter", "full"])
@pytest.mark.parametrize("kind", list(SLICES))
def test_update_in_place_matches_a_fresh_load(kind, payload):
    """Only the updatable row changes, whether the other rows come as zeros (what
    a trainer updating one adapter sends) or as their current values."""
    layer = _make(kind)
    w1 = _weights(layer, rows=[0, 2], seed=2)  # row 1 updatable but zero at load
    new = _weights(layer, rows=[1], seed=3)  # row 3 stays zero: absent
    w2 = [a + b for a, b in zip(w1, new)]  # disjoint rows
    live, fresh = _finalized(kind, w1), _finalized(kind, w2)
    ptrs = {n: t.data_ptr() for n, t in _fused(live).items()}
    layout = (live._na, live._num_applicable)

    # In float32, so "full" re-sends other rows' values only as loaded (rounded
    # to bfloat16): the check that they are unchanged must compare as stored.
    sent = new if payload == "one_adapter" else w2
    for (k, s, _), t in zip(_params(live), sent):
        assert live.write_lora_tensor(k, s, t) == 1  # row 1 only

    for name, expected in _fused(fresh).items():
        assert torch.equal(_fused(live)[name], expected), name
    assert {n: t.data_ptr() for n, t in _fused(live).items()} == ptrs
    assert (live._na, live._num_applicable) == layout
    # The updatable row has a place although it was zero at load; row 3 has none.
    assert live.remap_table[2] > 0 and live.remap_table[4] == 0


@pytest.mark.parametrize(
    "case, match",
    [
        (
            "absent_row",
            "LoRA row 3 has non-zero values for a module where it has no place",
        ),
        ("past_rank", "past its rank 16"),
        ("changed_row", "LoRA row 0 is not in updatable_adapters"),
        ("shape", r"must be \[4, 1, 32, 64\]"),
    ],
)
def test_update_refuses_what_it_cannot_take(case, match):
    w1 = _weights(_make("o_proj"), rows=[0, 2], seed=2)
    live = _finalized("o_proj", w1)
    before = live.w_ext.clone()
    a = torch.zeros(len(RANKS), 1, MAX_RANK, K)
    a[1, 0, 0, 0] = 1.0  # a valid write to the updatable row, that must not land
    if case == "absent_row":
        a[3, 0, 0, 0] = 1.0
    elif case == "past_rank":
        a[1, 0, 20, 0] = 1.0  # row 1 sits in the 16 tier
    elif case == "changed_row":
        a[0] = w1[0][0]
        a[0, 0, 0, 0] += 1.0  # row 0 is present, but not updatable
    else:
        a = torch.zeros(len(RANKS), 1, MAX_RANK, K + 32)
    with pytest.raises(ValueError, match=match):
        live.write_lora_tensor("a", 0, a)
    assert torch.equal(live.w_ext, before)  # checked before anything is written


def test_without_updatable_adapters_nothing_changes():
    w1 = _weights(_make("o_proj"), rows=[0, 2], seed=2)
    live = _finalized("o_proj", w1, updatable=())
    before = live.w_ext.clone()
    # Current values, or zeros (nothing sent): accepted, and nothing is written.
    assert live.write_lora_tensor("a", 0, w1[0]) == 0
    assert live.write_lora_tensor("a", 0, torch.zeros_like(w1[0])) == 0
    changed = w1[0].clone()
    changed[0, 0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="LoRA row 0 is not in updatable_adapters"):
        live.write_lora_tensor("a", 0, changed)
    assert torch.equal(live.w_ext, before)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.qkv_proj = _make("qkv")
        self.cross_stream = _make("shunt")


def test_sr_update_routes_composed_names_to_modules():
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([_Layer()])
    for m in (
        model.model.layers[0].self_attn.qkv_proj,
        model.model.layers[0].cross_stream,
    ):
        ranks = [MAX_RANK] * len(RANKS) if isinstance(m, WCrossShunt) else RANKS
        m.finalize_weights(ranks, updatable_rows=UPDATABLE)
    model._adapter_update = interface._update_table(
        model, (SwitchedLoRALinear, WCrossShunt), ("other", "rl", "c", "d")
    )
    sr = interface.SRDecoderInterface()
    p = "model.layers.0."
    qkv = p + "self_attn.qkv_proj."

    def lora(kind, width, row=1):
        t = torch.zeros(
            len(RANKS), 1, *((MAX_RANK, width) if kind == "a" else (width, MAX_RANK))
        )
        t[row, 0, 0, 0] = 0.5
        return t

    written = sr.update_weights(
        model,
        [
            (qkv + "lora_A_slices.0", lora("a", K)),
            (qkv + "lora_B_slices.0", lora("b", 64)),
            (qkv + "lora_A_slices.1", lora("a", K)),  # K lora_A: written
            (qkv + "lora_B_slices.1", torch.zeros(len(RANKS), 1, 32, MAX_RANK)),  # zero
            (p + "cross_stream.lora_A", lora("a", K)),
            (p + "cross_stream.base_layer.weight", torch.zeros(K, K)),  # not loaded
        ],
    )
    assert written == {
        qkv + "lora_A_slices.0",
        qkv + "lora_A_slices.1",
        qkv + "lora_B_slices.0",
        p + "cross_stream.lora_A",
    }
    with pytest.raises(ValueError, match="does not adapt K/V"):
        sr.update_weights(model, [(qkv + "lora_B_slices.2", lora("b", 32))])
    # Errors name the adapter, by its LoRA row.
    with pytest.raises(ValueError, match="adapter 'other' .*not in updatable_adapters"):
        sr.update_weights(model, [(p + "cross_stream.lora_B", lora("b", K, row=0))])
    for name in (qkv + "base_layer.weight", p + "nope"):
        with pytest.raises(ValueError, match="is not an adapter tensor"):
            sr.update_weights(model, [(name, torch.zeros(1))])
