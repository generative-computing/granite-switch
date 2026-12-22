#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train an aLoRA or LoRA adapter for a Granite base model with Hugging Face PEFT.

Reads chat-format JSONL files (``train.jsonl`` and ``validation.jsonl``). Each row
holds one conversation under ``"messages"``; its last message is the assistant
answer to learn, and the loss is taken on that answer only. Every row is rendered
with the base model's own chat template, so training sees exactly the prompt the
model sees at inference.

The adapter is written in the library layout the Granite Switch composer reads:

    <output-dir>/<adapter-name>/<base-model-name>/<alora|lora>/
        adapter_config.json
        adapter_model.safetensors
        io.yaml

Usage:
    python train_adapter.py \\
        --base-model ibm-granite/granite-4.1-3b \\
        --data-dir ./data \\
        --adapter-name prompt_injection \\
        --invocation-string "<injection>" \\
        --io-yaml io.yaml \\
        --max-length 512 \\
        --output-dir ./my-adapters

Runs on a CUDA GPU (bf16), on Apple silicon (MPS), or, slowly, on CPU.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def render(tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids and labels for one conversation; labels are -100 except the answer.

    The prompt is rendered the way inference renders it (generation prompt on), and
    the answer is the rest of the full conversation: the answer text and the
    end-of-turn token, so the adapter also learns where to stop.
    """
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message of every row must be the assistant answer")
    # enable_thinking=False matters on Granite 4.2, whose template otherwise opens
    # a <think> block in the generation prompt; Granite 4.1 ignores it.
    prompt = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, tokenize=False, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False
    )
    if not full.startswith(prompt):
        raise ValueError(
            "the chat template renders the prompt differently with the answer"
        )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    return prompt_ids + answer_ids, [-100] * len(prompt_ids) + answer_ids


def contains(sequence: list[int], sub: list[int]) -> bool:
    return any(
        sequence[i : i + len(sub)] == sub for i in range(len(sequence) - len(sub) + 1)
    )


def load_split(path: Path, tokenizer, invocation_ids, max_length: int) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    examples, too_long = [], 0
    for i, row in enumerate(rows):
        input_ids, labels = render(tokenizer, row["messages"])
        if len(input_ids) > max_length:
            too_long += 1
            continue
        # PEFT turns an aLoRA on only after the invocation tokens. A row without
        # them would train nothing, silently, so refuse it instead.
        prompt_ids = input_ids[: labels.count(-100)]
        if invocation_ids and not contains(prompt_ids, invocation_ids):
            raise ValueError(
                f"{path}:{i + 1}: the prompt does not contain the invocation string's "
                f"tokens {invocation_ids}; put the invocation string in the last user "
                f"turn of every row, at the start of the turn"
            )
        examples.append({"input_ids": input_ids, "labels": labels})
    print(
        f"{path}: {len(examples)} rows"
        + (f", {too_long} longer than {max_length} skipped" if too_long else "")
    )
    return examples


class PadCollator:
    """Right-pad a batch; padding is masked out of both attention and loss.

    Padding is marked by position, never by token id: on Granite 4.2 the pad token
    is the end-of-turn token, and masking it by id would hide where answers end.
    """

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        width = max(len(ex["input_ids"]) for ex in batch)

        def pad(seq, value):
            return seq + [value] * (width - len(seq))

        return {
            "input_ids": torch.tensor(
                [pad(ex["input_ids"], self.pad_id) for ex in batch]
            ),
            "attention_mask": torch.tensor(
                [pad([1] * len(ex["input_ids"]), 0) for ex in batch]
            ),
            "labels": torch.tensor([pad(ex["labels"], -100) for ex in batch]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--base-model",
        required=True,
        help="Hub id or local path of the Granite base model",
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory with train.jsonl and validation.jsonl",
    )
    parser.add_argument(
        "--adapter-name",
        required=True,
        help="The adapter's name; becomes its control token",
    )
    parser.add_argument(
        "--output-dir", required=True, help="Root of the adapter library to write into"
    )
    parser.add_argument("--technology", choices=["alora", "lora"], default="alora")
    parser.add_argument(
        "--invocation-string", help="Text that turns an aLoRA on (required for alora)"
    )
    parser.add_argument(
        "--io-yaml",
        required=True,
        help="The adapter's io.yaml, copied next to the weights",
    )
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="Skip rows longer than this many tokens",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.technology == "alora" and not args.invocation_string:
        parser.error("--invocation-string is required for --technology alora")
    if args.technology == "lora" and args.invocation_string:
        parser.error("--invocation-string applies to aLoRA only")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    invocation_ids = None
    if args.invocation_string:
        invocation_ids = tokenizer.encode(
            args.invocation_string, add_special_tokens=False
        )
        print(
            f"Invocation string {args.invocation_string!r} -> tokens {invocation_ids}"
        )

    data_dir = Path(args.data_dir)
    train = load_split(
        data_dir / "train.jsonl", tokenizer, invocation_ids, args.max_length
    )
    validation = load_split(
        data_dir / "validation.jsonl", tokenizer, invocation_ids, args.max_length
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    on_accelerator = torch.cuda.is_available() or torch.backends.mps.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16 if on_accelerator else torch.float32
    )
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=args.target_modules.split(","),
        alora_invocation_tokens=invocation_ids,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    adapter_dir = (
        Path(args.output_dir)
        / args.adapter_name
        / Path(args.base_model).name
        / args.technology
    )
    training_args = TrainingArguments(
        output_dir=tempfile.mkdtemp(),  # nothing is checkpointed; the adapter is saved below
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        bf16=use_bf16,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()

    model.save_pretrained(adapter_dir)
    shutil.copy(args.io_yaml, adapter_dir / "io.yaml")
    print(f"\nAdapter written to {adapter_dir}")


if __name__ == "__main__":
    main()
