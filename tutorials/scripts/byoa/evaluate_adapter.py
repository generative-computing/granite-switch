#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Score a composed Granite Switch model on a test split, with and without an adapter.

Each test row is a chat-format conversation whose last message is the expected
JSON answer (the format prepare_data.py writes). The prompt (every message but the
last) goes to the model twice: once with ``adapter_name`` set, which makes the
chat template insert the adapter's control token, and once without it, which is
the plain base model. A prediction is correct when the first JSON object in the
output equals the expected one.

Usage:
    python evaluate_adapter.py --model ./composed-model \\
        --adapter-name prompt_injection --test-file ./data/test.jsonl
"""

import argparse
import json
import re
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

import granite_switch.hf  # noqa: F401  (registers the Granite Switch model classes)


def first_json_object(text: str):
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match is None:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def generate(model, tokenizer, messages, adapter_name, max_new_tokens) -> str:
    extra = {"adapter_name": adapter_name} if adapter_name else {}
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
        **extra,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model", required=True, help="Composed Granite Switch model directory"
    )
    parser.add_argument("--adapter-name", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--limit", type=int, help="Score only the first N rows")
    args = parser.parse_args()

    # The composed model keeps each adapter's io.yaml; take the output budget from it.
    io_yaml = Path(args.model) / "io_configs" / args.adapter_name / "io.yaml"
    parameters = yaml.safe_load(io_yaml.read_text())["parameters"]
    max_new_tokens = parameters["max_completion_tokens"]

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = model.to(device).eval()

    rows = [
        json.loads(line)
        for line in Path(args.test_file).read_text(encoding="utf-8").splitlines()
        if line
    ]
    rows = rows[: args.limit] if args.limit else rows

    correct = {"adapter": 0, "base model": 0}
    for i, row in enumerate(rows, 1):
        messages = row["messages"][:-1]
        expected = json.loads(row["messages"][-1]["content"])
        for mode, adapter_name in (
            ("adapter", args.adapter_name),
            ("base model", None),
        ):
            output = generate(model, tokenizer, messages, adapter_name, max_new_tokens)
            correct[mode] += first_json_object(output) == expected
            if i <= 3:
                print(
                    f"[{i}] {mode:10s} expected {json.dumps(expected)}, got {output!r}"
                )

    for mode, n in correct.items():
        print(f"{mode:10s} accuracy: {n}/{len(rows)} = {n / len(rows):.1%}")


if __name__ == "__main__":
    main()
