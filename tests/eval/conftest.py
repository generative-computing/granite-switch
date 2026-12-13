# SPDX-License-Identifier: Apache-2.0
"""Registers this suite's two markers, so pyproject.toml does not have to.

`eval` and `eval_record` used to be declared in the public pyproject.toml's
`markers` list. They were removed along with everything else that only served
this gate: a marker declared for tests that are not in the tree describes
coverage that does not exist, and a reviewer reading `markers` would reasonably
expect `pytest -m eval` to select something.

Registering them here instead means the declaration arrives and leaves with the
tests it describes. Injection stays a path-preserving copy of whole files, with
no patching of public files that would have to be un-patched later.

pytest reads markers out of every conftest on the collection path, so this is
equivalent for selection purposes. It is not quite equivalent for warnings: an
unregistered marker is a PytestUnknownMarkWarning, and `addopts` here carries no
`--strict-markers`, so a missing registration would be a warning rather than an
error. That is exactly why this file is small and has no other job -- it is easy
to not notice it missing, so it must be impossible to notice it doing anything
else.
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "eval: adapter-output eval against a recorded baseline; run with: pytest -m eval",
    )
    # Also marked `deep`, so the default `-m "not deep"` hides it: this one
    # RECORDS the baselines the `eval` marker checks against, and must only ever
    # run when asked for by name.
    config.addinivalue_line(
        "markers",
        "eval_record: records eval baselines on the GPU runner; run with: pytest -m eval_record",
    )
