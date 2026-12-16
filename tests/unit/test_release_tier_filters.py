# SPDX-License-Identifier: Apache-2.0
"""The `addopts` marker filter that keeps the release tier out of plain test runs.

Dropping `not release` from `addopts` fails nothing on its own: a plain `pytest`
run quietly includes the whole release tier, downloading real models (a merge
once lost it and doubled the GPU runtime). This pins it.

The `-m` filters in the CI workflows replace `addopts` and must repeat the
exclusions themselves; they are not checked here (see the comments beside them
in `.github/workflows/gpu-tests.yaml`).
"""

import ast
import itertools
import shlex
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _pytest_ini() -> dict:
    with open(REPO / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["tool"]["pytest"]["ini_options"]


def _selects(expr: str, markers: set[str]) -> bool:
    """Evaluate a pytest `-m` expression against a test carrying *markers*.

    Evaluated rather than substring-matched: `not deep or not release` contains
    both phrases but still selects a test marked only `release`.
    """

    def ev(node: ast.AST) -> bool:
        if isinstance(node, ast.BoolOp):
            values = [ev(v) for v in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not ev(node.operand)
        if isinstance(node, ast.Name):
            return node.id in markers
        raise AssertionError(f"unsupported -m syntax in {expr!r}: {ast.dump(node)}")

    return ev(ast.parse(expr, mode="eval").body)


def test_addopts_excludes_deep_and_release():
    addopts = _pytest_ini()["addopts"]
    args = shlex.split(addopts) if isinstance(addopts, str) else list(addopts)
    assert "-m" in args, f"addopts has no -m filter: {addopts!r}"
    expr = args[args.index("-m") + 1]
    tiers = ("deep", "release")
    for picked in itertools.chain.from_iterable(
        itertools.combinations(tiers, n) for n in range(len(tiers) + 1)
    ):
        markers = {"gpu", *picked}  # an unrelated marker must not change the result
        assert _selects(expr, markers) == (not picked), (
            f"addopts -m {expr!r} must select a test only when it is neither deep "
            f"nor release; it gets a test marked {sorted(markers)} wrong. Without "
            "this a plain `pytest` run includes the deep suite and the release tier"
        )


def test_release_marker_is_registered():
    markers = _pytest_ini()["markers"]
    assert any(m.split(":", 1)[0].strip() == "release" for m in markers)
