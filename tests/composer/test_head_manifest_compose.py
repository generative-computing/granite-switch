# SPDX-License-Identifier: Apache-2.0
"""Head shadow streams declared in a compose manifest, composed through the CLI.

The other head tests compose through the Python API (``shadow_streams=``). This one
runs the compose CLI on a YAML manifest with two head entries:

* ``tox``: a probe with no ``type`` key (a head's marker always goes last);
* ``nudge``: the example plugin type, in merge mode, with ``settings``.

A second compose puts a built-in (empty) adapter next to the LoRA and the probe.

The plugin is visible only through its ``granite_switch.shadow_streams`` entry point
(a dist-info on PYTHONPATH), so the compose process must discover it.

A tiny random base carries the granite-4.1-3b tokenizer, which the chat template
needs, so the compose takes seconds. On PRs the tokenizer is the fake's
(tests/shared/model_sources.py): its tokenizer_config.json is captured from the
real one, so the chat template and special tokens are the real ones, and "yes" and
"no" keep their real ids. The release tier repeats the module
with the tokenizer from the Hub.
"""

import json
import os
import subprocess
import sys

import pytest
import torch
import yaml
from safetensors.torch import save_file

from tests.shared import model_sources

_BASE_NAME = "granite-4.1-3b"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WIDTH = 8


def _io_yaml(path, name):
    (path / "io.yaml").write_text(f"name: {name}\nmodel: ~\n")


def _plugin_site(root):
    info = root / "site" / "gs_manifest_test_plugins-0.0.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: gs-manifest-test-plugins\nVersion: 0.0.0\n"
    )
    (info / "entry_points.txt").write_text(
        "[granite_switch.shadow_streams]\n"
        "mlp_head = tests.shared.shadow_stream_plugins.mlp_head:MLPHeadType\n"
    )
    return str(root / "site")


@pytest.fixture(
    scope="module",
    params=model_sources.sources(real_marks=(pytest.mark.requires_model,)),
)
def assets(request, tmp_path_factory):
    """A tiny base with the granite-4.1-3b tokenizer, and the manifest's entries."""
    from transformers import AutoConfig, AutoTokenizer

    from tests.shared.base_models import dims_from_config, write_tiny_granite_base
    from tests.shared.synthetic_adapters import (
        PROFILES,
        attn_modules,
        base_weight_norms,
        mlp_modules,
        synthesize_adapter,
    )

    root = tmp_path_factory.mktemp("head_manifest")
    tok = AutoTokenizer.from_pretrained(
        model_sources.base_model(request.param, _BASE_NAME)
    )
    base = write_tiny_granite_base(root / "base", vocab_size=len(tok))
    tok.save_pretrained(base)
    hidden = AutoConfig.from_pretrained(str(base)).hidden_size

    dims = dims_from_config(AutoConfig.from_pretrained(str(base)))
    lora = root / "lo" / "lo" / "tiny" / "lora"
    synthesize_adapter(
        lora,
        dims,
        base_weight_norms(base),
        PROFILES["light"],
        seed=7,
        modules=attn_modules() + mlp_modules(dims),
    )
    _io_yaml(lora, "lo")

    g = torch.Generator().manual_seed(0)
    probe = {"weight": torch.randn(2, hidden, generator=g), "bias": torch.zeros(2)}
    heads = {}
    for name in ("tox", "nudge"):
        d = root / name / name / "tiny" / "lora"
        d.mkdir(parents=True)
        _io_yaml(d, name)
        heads[name] = str(d)
    save_file(probe, os.path.join(heads["tox"], "probe_head.safetensors"))
    save_file(
        {
            "w1": torch.randn(WIDTH, hidden, generator=g),
            "w2": torch.randn(2, WIDTH, generator=g),
        },
        os.path.join(heads["nudge"], "mlp_head.safetensors"),
    )
    _plugin_site(root)
    manifest = {
        "lo": {"path": str(lora), "type": "lora"},
        "tox": {"path": heads["tox"], "kind": "probe", "labels": ["yes", "no"]},
        "nudge": {
            "path": heads["nudge"],
            "kind": "mlp_head",
            "labels": ["yes", "no"],
            "output": {"mode": "merge", "weight": 0.5},
            "settings": {"width": WIDTH},
        },
    }
    return root, base, tok, manifest


def _compose(root, base, manifest, out, *extra_args):
    """Run the compose CLI on ``manifest``; return its stdout."""
    manifest_path = root / f"{out.name}.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False))
    # Extend, don't replace, the caller's PYTHONPATH: it may name the source
    # tree under test.
    paths = [_REPO, str(root / "site"), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "granite_switch.composer.compose_granite_switch",
            "--base-model",
            str(base),
            "--adapters",
            str(manifest_path),
            "--output",
            str(out),
            *extra_args,
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    assert proc.returncode == 0, (
        f"compose failed (exit {proc.returncode})\nSTDOUT:\n{proc.stdout[-3000:]}\n"
        f"STDERR:\n{proc.stderr[-3000:]}"
    )
    return proc.stdout


@pytest.fixture(scope="module")
def composed(assets):
    root, base, tok, manifest = assets
    out = root / "model"
    return out, _compose(root, base, manifest, out), tok


@pytest.fixture(scope="module")
def composed_with_built_in(assets):
    from tests.shared.synthetic_adapters import PROFILES

    root, base, _tok, manifest = assets
    out = root / "model_built_in"
    lora_and_probe = {name: manifest[name] for name in ("lo", "tox")}
    # A built-in adapter must have the external adapters' rank.
    rank = str(PROFILES["light"].rank)
    _compose(
        root,
        base,
        lora_and_probe,
        out,
        "--built-in-adapters",
        "spare",
        "--lora-rank",
        rank,
    )
    return out


def test_compose_writes_every_head_entry(composed):
    out, stdout, tok = composed
    config = json.loads((out / "config.json").read_text())
    assert config["adapter_names"] == ["lo", "tox", "nudge"]
    labels = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "no")]
    assert config["shadow_streams"] == [
        {"type": "lora"},
        {
            "type": "probe",
            "read_layer": None,
            "head_row": 0,
            "output": {"mode": "select", "token_ids": labels},
        },
        {
            "type": "mlp_head",
            "read_layer": None,
            "head_row": 0,
            "output": {"mode": "merge", "weight": 0.5, "token_ids": labels},
            "settings": {"width": WIDTH},
        },
    ]
    assert "Head shadow streams:" in stdout
    assert "tox (probe) → select" in stdout
    assert "nudge (mlp_head) → merge" in stdout


def test_template_places_each_head(composed):
    out, _stdout, _tok = composed
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(out))
    msgs = [{"role": "user", "content": "Is this rude?"}]

    def ids(**kw):
        return list(
            tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, **kw
            )["input_ids"]
        )

    tid = {n: tok.convert_tokens_to_ids(f"<|{n}|>") for n in ("lo", "tox")}
    plain = list(
        tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False, return_dict=True
        )["input_ids"]
    )
    assert ids(adapter_name="tox") == [*plain, tid["tox"]]
    assert ids(adapter_name="lo")[0] == tid["lo"]


def test_each_head_is_labelled_with_its_type(composed):
    """BUILD.md, adapter_index.json and the template map name each head's type."""
    out, _stdout, _tok = composed
    from transformers import AutoTokenizer

    index = json.loads((out / "adapter_index.json").read_text())
    assert [a["technology"] for a in index["adapters"]] == ["lora", "probe", "mlp_head"]
    build = (out / "BUILD.md").read_text()
    assert "| tox | probe |" in build
    assert "| nudge | mlp_head |" in build
    template = AutoTokenizer.from_pretrained(str(out)).chat_template
    assert "'tox': {'token': '<|tox|>', 'type': 'probe'}" in template


def test_built_in_adapters_take_the_shadow_streams_after_the_heads(
    composed_with_built_in,
):
    """A built-in (empty) adapter composes next to a head, in the last shadow stream.

    The composer reads the first shadow streams as the external ones (the manifest's)
    and the rest as built-ins, so a head must not be sorted behind a built-in.
    """
    from granite_switch.config import GraniteSwitchConfig

    out = composed_with_built_in
    config = json.loads((out / "config.json").read_text())
    assert config["adapter_names"] == ["lo", "tox", "spare"]
    assert [entry["type"] for entry in config["shadow_streams"]] == [
        "lora",
        "probe",
        "lora",
    ]
    # The LoRA tensors hold rows for the adapter shadow streams only: lo and spare.
    assert GraniteSwitchConfig.from_pretrained(str(out)).num_lora_rows == 2
