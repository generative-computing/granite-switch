# SPDX-License-Identifier: Apache-2.0
"""The `addopts` marker filter that keeps the release tier out of plain test runs.

Dropping `not release` from `addopts` fails nothing on its own: a plain `pytest`
run quietly includes the whole release tier, downloading real models (a merge
once lost it and doubled the GPU runtime). This pins it.

The `-m` filters in the CI workflows replace `addopts` and must repeat the
exclusions themselves; they are not checked here (see the comments beside them
in `.github/workflows/gpu-tests.yaml`).
"""

import shlex
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _pytest_ini() -> dict:
    with open(REPO / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["tool"]["pytest"]["ini_options"]


def test_addopts_excludes_deep_and_release():
    addopts = _pytest_ini()["addopts"]
    args = shlex.split(addopts) if isinstance(addopts, str) else list(addopts)
    assert "-m" in args, f"addopts has no -m filter: {addopts!r}"
    expr = args[args.index("-m") + 1]
    assert "not deep" in expr and "not release" in expr, (
        f"addopts -m {expr!r} must exclude both deep and release; without them a "
        "plain `pytest` run includes the deep suite and the whole release tier"
    )


def test_release_marker_is_registered():
    markers = _pytest_ini()["markers"]
    assert any(m.split(":", 1)[0].strip() == "release" for m in markers)
