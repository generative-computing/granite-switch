# SPDX-License-Identifier: Apache-2.0
"""Run an inner GPU test file once, and report its result per test class.

A GPU test file under ``tests/vllm/`` keeps its CUDA work in an inner
``_*_tests.py`` file that runs in a subprocess, so the parent pytest process
never holds the device (``tests/vllm/conftest.py`` explains why). Starting that
subprocess costs 10 to 30 seconds before any test runs: Python, vLLM, CUDA. The
wrappers used to start one per inner class, with ``-k <Class>``, which paid that
start-up ten times over for ``test_model_forward.py`` alone.

This runs the whole inner file in ONE subprocess and reads each test's outcome
from its JUnit XML report. The wrapper keeps one test per inner class, so test
ids and per-class failure reports are unchanged:

    @pytest.fixture(scope="module")
    def inner(tmp_path_factory):
        return run_inner_file(_INNER, tmp_path_factory, timeout=1800)

    class TestModelInstantiation:
        def test_suite(self, inner):
            inner.assert_passed("TestModelInstantiation")

Add ``test_every_inner_class_is_reported`` (``inner.assert_all_claimed``) so an
inner class that no wrapper names fails loudly instead of running unseen.
"""

import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import pytest

_OUTPUT_TAIL = 4000


@dataclass
class _Case:
    name: str
    outcome: str  # "passed", "failed", "error" or "skipped"
    message: str = ""


@dataclass
class InnerRun:
    path: str
    returncode: int
    stdout: str
    stderr: str
    cases: dict = field(default_factory=dict)  # class name -> list[_Case]

    def assert_passed(self, *class_names):
        """Fail unless every test of these inner classes passed or was skipped.

        A class with no tests in the report fails too: it was renamed, removed,
        or the subprocess died before reaching it. A class whose tests were all
        skipped is reported as skipped, not passed.
        """
        cases = [c for name in class_names for c in self.cases.get(name, [])]
        label = ", ".join(class_names)
        # 0: all passed; 1: some test failed, which the per-class check below
        # attributes. Anything else (interrupted, internal or usage error, a
        # signal) means the report cannot be trusted, so every class fails.
        if self.returncode not in (0, 1):
            raise AssertionError(
                f"{label}: {self.path} did not complete "
                f"(subprocess exit {self.returncode}).\n{self._output()}"
            )
        if not cases:
            raise AssertionError(
                f"{label}: no tests reported by {self.path} "
                f"(subprocess exit {self.returncode}).\n{self._output()}"
            )
        bad = [c for c in cases if c.outcome in ("failed", "error")]
        if bad:
            lines = [f"  {c.outcome.upper()} {c.name}: {c.message}" for c in bad]
            raise AssertionError(
                f"{label}: {len(bad)} of {len(cases)} inner tests failed\n"
                + "\n".join(lines)
                + f"\n{self._output()}"
            )
        if all(c.outcome == "skipped" for c in cases):
            pytest.skip(f"{label}: every inner test skipped: {cases[0].message}")

    def assert_all_claimed(self, claimed):
        """Fail if the inner file has a class that no wrapper test checks."""
        unclaimed = sorted(set(self.cases) - set(claimed))
        if unclaimed:
            raise AssertionError(
                f"{self.path} has classes no wrapper reports on: {unclaimed}. "
                f"Add a wrapper test that calls assert_passed for each."
            )

    def _output(self):
        out = f"--- stdout (tail) ---\n{self.stdout[-_OUTPUT_TAIL:]}"
        if self.stderr:
            out += f"\n--- stderr (tail) ---\n{self.stderr[-_OUTPUT_TAIL // 2 :]}"
        return out


def run_inner_file(path, tmp_path_factory, *, timeout, extra_args=()):
    """Run ``path`` under pytest in one subprocess and collect per-class outcomes."""
    report = tmp_path_factory.mktemp("inner-suite") / "report.xml"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(path),
        "-v",
        "-s",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        f"--junitxml={report}",
        *extra_args,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    # Printed once for the whole file: the inner run's own timing tables
    # (--durations, slowest files) land in the parent's log this way.
    if result.stdout:
        print(result.stdout[-_OUTPUT_TAIL:])
    if result.stderr:
        print("STDERR:", result.stderr[-_OUTPUT_TAIL // 2 :])

    run = InnerRun(str(path), result.returncode, result.stdout, result.stderr)
    if report.exists():
        for case in ET.parse(report).getroot().iter("testcase"):
            class_name = case.get("classname", "").rsplit(".", 1)[-1]
            outcome, message = "passed", ""
            for kind in ("failure", "error", "skipped"):
                child = case.find(kind)
                if child is not None:
                    outcome = {"failure": "failed"}.get(kind, kind)
                    message = (child.get("message") or "").splitlines()[0:1]
                    message = message[0] if message else ""
                    if kind != "skipped" and child.text:
                        # The traceback: with one subprocess per file, the
                        # FAILURES section is rarely in the output tail.
                        message += "\n" + child.text.strip()
                    break
            run.cases.setdefault(class_name, []).append(
                _Case(case.get("name", ""), outcome, message)
            )
    return run
