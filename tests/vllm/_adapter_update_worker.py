# SPDX-License-Identifier: Apache-2.0
"""Worker for ``test_adapter_update_serving.py``: in-place adapter updates through vLLM.

Each mode runs in its own subprocess, so only one engine is resident::

    compose <out_dir> <out.json>
        CPU, before any CUDA init: compose a tiny Shadow Residual checkpoint with
        two adapters, ``rl`` and ``other``, and write three variants of it:
        ``start`` (W1), ``fresh`` (W2: ``rl`` redrawn), ``zero`` (``rl`` all zero),
        plus ``update.safetensors``: ``rl``'s new rows in the composed LoRA names
        and shapes, every other row zero, as a trainer updating one adapter
        sends them.
    serve <ckpt> <eager|compile|graphs> <tp> <update.safetensors|-> <out.json>
        GPU: serve ``ckpt`` with ``updatable_adapters=["rl"]``, generate for a base,
        an ``rl`` and an ``other`` prompt. Then, if given, load the update through
        the live model's load_weights() and generate again; then load ``ckpt``'s
        own LoRA tensors back (``other`` at its current values) and generate a
        third time.
"""

import functools
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

NAMES = ("rl", "other")
RL_ROW = 0  # no heads, so adapter i owns LoRA row i
LOGPROBS = 5


def _prompts():
    from tests.composer.test_sr_compose_e2e import CONTROL_TOKEN_ID

    return {
        "base": [10, 21, 20, 30],
        "rl": [10, CONTROL_TOKEN_ID, 20, 30],
        "other": [10, CONTROL_TOKEN_ID + 1, 20, 30],
    }


def _is_lora(name):
    return name.endswith((".lora_A", ".lora_B")) or any(
        f".lora_{ab}_slices." in name for ab in "AB"
    )


def compose(out_dir, out_path):
    import torch
    from safetensors.torch import load_file, save_file

    from granite_switch.composer import GraniteSwitchComposer
    from tests.composer.test_sr_compose_e2e import (
        CONTROL_TOKEN_ID,
        _create_base_model,
        _create_sr_adapter,
    )

    out = Path(out_dir)
    base = out / "base"
    base.mkdir(parents=True)
    _create_base_model(base)
    for name in NAMES:
        _create_sr_adapter(out / name)
    model = GraniteSwitchComposer.from_base_and_adapters(
        base_model_name_or_path=str(base),
        adapter_paths=[str(out / n) for n in NAMES],
        adapter_token_ids=[CONTROL_TOKEN_ID + i for i in range(len(NAMES))],
        adapter_substitute_token_ids=[1, 2],
        adapter_names=list(NAMES),
        switch_head_dim=16,
    ).eval()
    start = out / "start"
    model.save_pretrained(start)

    weights = load_file(str(start / "model.safetensors"))
    lora = {n: t for n, t in weights.items() if _is_lora(n)}
    g = torch.Generator().manual_seed(7)

    def redraw(t):
        # New values where rl's row has any (its rank), at the same scale; zeros
        # (rank padding, the zero K/V lora_B) stay zero.
        t = t.clone()
        row = t[RL_ROW]
        mask = row.ne(0)
        if mask.any():
            new = torch.randn(row.shape, generator=g, dtype=row.dtype) * row[mask].std()
            t[RL_ROW] = torch.where(mask, new, torch.zeros_like(row))
        return t

    def zeroed(t):
        t = t.clone()
        t[RL_ROW] = 0
        return t

    def rl_only(t):
        sent = torch.zeros_like(t)
        sent[RL_ROW] = t[RL_ROW]
        return sent

    redrawn = {n: redraw(t) for n, t in lora.items()}
    save_file(
        {n: rl_only(t) for n, t in redrawn.items()}, str(out / "update.safetensors")
    )
    for variant, tensors in (
        ("fresh", redrawn),
        ("zero", {n: zeroed(t) for n, t in lora.items()}),
    ):
        shutil.copytree(start, out / variant)
        save_file({**weights, **tensors}, str(out / variant / "model.safetensors"))

    json.dump(
        {
            **{v: str(out / v) for v in ("start", "fresh", "zero")},
            "update": str(out / "update.safetensors"),
            # Every LoRA tensor is written, except the K/V lora_B slices, which
            # stay zero in SR and are skipped.
            "written": sorted(
                n
                for n in lora
                if not any(f"qkv_proj.lora_B_slices.{s}" in n for s in (1, 2))
            ),
        },
        open(out_path, "w"),
    )


def load_update(path, model):
    """Runs on each worker: the LoRA tensors in ``path``, through load_weights()."""
    from safetensors.torch import load_file

    lora = [(n, t) for n, t in load_file(path).items() if _is_lora(n)]
    return sorted(model.load_weights(lora))


def serve(ckpt, mode, tp, update, out_path):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if tp > 1:
        # Only trusted, importable test callbacks cross the RPC boundary.
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    # By its module name, not __main__'s, so TP workers can unpickle it.
    from tests.vllm._adapter_update_worker import load_update

    kw = dict(
        model=ckpt,
        skip_tokenizer_init=True,
        enforce_eager=mode == "eager",
        dtype="bfloat16",
        gpu_memory_utilization=0.3,
        max_model_len=128,
        max_num_seqs=8,
        max_logprobs=LOGPROBS,
        # Off, so the second generate recomputes rather than reads cached blocks.
        enable_prefix_caching=False,
        tensor_parallel_size=tp,
        hf_overrides={"updatable_adapters": ["rl"]},
    )
    if tp > 1:
        kw["distributed_executor_backend"] = "mp"
    if mode == "compile":
        kw["compilation_config"] = {"cudagraph_mode": "NONE"}
    elif mode == "graphs":
        # Decode batches replay full graphs; the 12-token prefill is padded to 16
        # and replays a piecewise one, so both read the LoRA buffers from a graph.
        kw["compilation_config"] = {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
        }
    llm = LLM(**kw)
    sampling = SamplingParams(max_tokens=4, temperature=0.0, logprobs=LOGPROBS)
    prompts = _prompts()

    def run():
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts.values()], sampling
        )
        return {
            name: {
                "tokens": list(o.outputs[0].token_ids),
                "logprobs": [
                    {str(t): lp.logprob for t, lp in step.items()}
                    for step in o.outputs[0].logprobs
                ],
            }
            for name, o in zip(prompts, outputs)
        }

    result = {"before": run()}
    if update != "-":
        result["written"] = llm.apply_model(functools.partial(load_update, update))
        result["after"] = run()
        # A second update, back to the weights the server started with.
        own = str(Path(ckpt) / "model.safetensors")
        llm.apply_model(functools.partial(load_update, own))
        result["reverted"] = run()
    json.dump(result, open(out_path, "w"))


def main():
    mode = sys.argv[1]
    out_path = sys.argv[-1]
    try:
        if mode == "compose":
            compose(sys.argv[2], out_path)
        elif mode == "serve":
            serve(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], out_path)
        else:
            raise SystemExit(f"unknown mode {mode!r}")
    except Exception as e:
        json.dump({"fatal": f"{e}\n{traceback.format_exc()}"}, open(out_path, "w"))
        raise


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[1] == "serve" and int(sys.argv[4]) > 1:
        # Contain distributed-worker teardown, as the other TP workers do, so a
        # completed run cannot hang in Python finalizers.
        code = 1
        try:
            main()
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(code)
    else:
        main()
