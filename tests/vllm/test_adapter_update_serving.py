# SPDX-License-Identifier: Apache-2.0
"""In-place adapter updates on a live vLLM engine (docs/IN_PLACE_ADAPTER_UPDATES.md).

A tiny Shadow Residual checkpoint with two adapters, ``rl`` (updatable) and
``other``, is served; then ``rl``'s new weights are loaded into the live model
through ``load_weights()``, the way an RL trainer's weight sync reaches it: the
composed LoRA tensors with ``other``'s rows zero. For every case the outputs
after the update must:

* differ from before for ``rl``: the update reached the kernels, which stale
  CUDA graphs or compiled code would hide;
* equal, exactly, a fresh engine started from the new weights;
* stay bit-identical for the base prompt and the ``other`` adapter;
* return exactly to the first outputs when a second update loads the starting
  weights back, as every later RL step does. That one sends ``other``'s current
  values rather than zeros, which must be skipped too.

Cases: eager; torch.compile without CUDA graphs (layout ints are compiled in);
CUDA graphs; an ``rl`` that starts all zero (kept in the layout by
``updatable_adapters``, active after the update); and TP=2. The refusals (absent
rows, ranks, names, SR's K/V) need no GPU: tests/unit/test_adapter_update.py.

Requires GPU + vLLM; the TP=2 case needs two GPUs.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
    pytest.mark.skipif(
        importlib.util.find_spec("vllm") is None, reason="requires vLLM"
    ),
]

WORKER = os.path.join(os.path.dirname(__file__), "_adapter_update_worker.py")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(WORKER)))


def _run(argv, out_path, timeout=1800):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_REPO, env.get("PYTHONPATH")) if p)
    proc = subprocess.run(
        [sys.executable, WORKER, *argv, out_path],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    label = " ".join(argv[:1] + argv[2:])
    if not os.path.exists(out_path):
        pytest.fail(
            f"{label}: worker wrote no result\nstdout={proc.stdout[-1500:]}\n"
            f"stderr={proc.stderr[-1500:]}",
            pytrace=False,
        )
    res = json.load(open(out_path))
    if "fatal" in res:
        pytest.fail(f"{label}: worker crashed:\n{res['fatal'][:2000]}", pytrace=False)
    return res


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    out = tmp_path_factory.mktemp("adapter_update")
    return _run(["compose", str(out)], str(out / "compose.json"))


def _serve(ckpt, mode, tp, update, out_dir):
    name = f"{os.path.basename(ckpt)}_{mode}_tp{tp}.json"
    return _run(["serve", ckpt, mode, str(tp), update], str(out_dir / name))


@pytest.fixture(scope="module")
def fresh(ckpts, tmp_path_factory):
    """Outputs of an engine started from the new weights, per (mode, tp)."""
    out = tmp_path_factory.mktemp("adapter_update_fresh")
    cache = {}

    def get(mode, tp):
        if (mode, tp) not in cache:
            cache[mode, tp] = _serve(ckpts["fresh"], mode, tp, "-", out)["before"]
        return cache[mode, tp]

    return get


_TWO_GPUS = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two GPUs"
)


@pytest.mark.parametrize(
    "start, mode, tp",
    [
        ("start", "eager", 1),
        ("start", "compile", 1),
        ("start", "graphs", 1),
        ("zero", "graphs", 1),
        pytest.param("start", "graphs", 2, marks=_TWO_GPUS),
    ],
    ids=["eager", "compile", "graphs", "zero_start", "graphs_tp2"],
)
def test_update_matches_a_fresh_load(ckpts, fresh, tmp_path, start, mode, tp):
    res = _serve(ckpts[start], mode, tp, ckpts["update"], tmp_path)
    # Every rank wrote every LoRA tensor but SR's zero K/V lora_B.
    assert res["written"] == [ckpts["written"]] * tp
    before, after = res["before"], res["after"]
    assert after["rl"] != before["rl"]
    assert after == fresh(mode, tp)
    for name in ("base", "other"):
        assert after[name] == before[name], name
    assert res["reverted"] == before
