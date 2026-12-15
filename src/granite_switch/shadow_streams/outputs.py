# SPDX-License-Identifier: Apache-2.0
"""What a head shadow stream does to its row's logits.

Two output modes, applied by the same function on both backends:

* ``select`` -- the row becomes the head's scores on ``token_ids`` and ``-inf``
  everywhere else, so the sampler can only emit one of those tokens. This is
  the activation probe: one label word per request.
* ``merge`` -- the head's scores are added to the LM head's row on
  ``token_ids``, scaled by ``weight``; every other token keeps its logit.

The head returns one score per entry of ``token_ids`` (``num_outputs`` of them,
padded to the checkpoint's widest head; padded columns are never read).

The rewrite reads nothing back to the host: every table is built once from the
config (:func:`output_tables`), and each row gathers its shadow stream's entries from
them. That keeps the logits step free of GPU waits and lets it run inside a
captured graph.
"""

import torch

OUTPUT_MODES = ("select", "merge")


def fit_head_scores(
    scores: torch.Tensor,
    num_tokens: int,
    min_width: int,
    target: torch.Tensor,
    name: str,
) -> torch.Tensor:
    """Validate a module's output, then fit it to the shared score buffer.

    Only tensor metadata is inspected, so these checks are safe during graph
    capture. Missing scores are an error; padding is only for wider *other*
    head types in the checkpoint.
    """
    if (
        not isinstance(scores, torch.Tensor)
        or not scores.is_floating_point()
        or scores.ndim != 2
        or scores.shape[0] != num_tokens
        or scores.shape[1] < min_width
    ):
        raise ValueError(
            f"Head {name!r} must return a floating tensor [tokens, width] with "
            f"{num_tokens} rows and at least {min_width} columns."
        )
    width = target.shape[-1]
    scores = scores[:, :width].to(target.dtype)
    return torch.nn.functional.pad(scores, (0, width - scores.shape[-1]))


def output_tables(specs, num_shadow_streams: int) -> dict:
    """Per 1-based shadow stream (row 0 and non-head shadow streams unused), from the shadow stream specs.

    Returns ``{"ids", "cols", "select", "merge", "weight"}``:

    * ``ids`` / ``cols`` ``[num_shadow_streams + 1, width]`` long -- a head shadow stream's
      output token ids and the score column each one takes. Padded to the
      widest head by repeating the first id and column, so a padded write
      repeats a real one with the same value.
    * ``select`` / ``merge`` ``[num_shadow_streams + 1]`` bool -- the shadow stream's output mode.
    * ``weight`` ``[num_shadow_streams + 1]`` float -- a merge shadow stream's weight.
    """
    heads = [s for s in specs if s.is_head]
    width = max((s.num_outputs for s in heads), default=0) or 1
    ids = torch.zeros(num_shadow_streams + 1, width, dtype=torch.long)
    cols = torch.zeros(num_shadow_streams + 1, width, dtype=torch.long)
    select = torch.zeros(num_shadow_streams + 1, dtype=torch.bool)
    merge = torch.zeros(num_shadow_streams + 1, dtype=torch.bool)
    weight = torch.zeros(num_shadow_streams + 1)
    for s in heads:
        n, pad = s.num_outputs, width - s.num_outputs
        ids[s.shadow_stream] = torch.tensor([*s.token_ids, *[s.token_ids[0]] * pad])
        cols[s.shadow_stream] = torch.tensor([*range(n), *[0] * pad])
        select[s.shadow_stream] = s.mode == "select"
        merge[s.shadow_stream] = s.mode == "merge"
        weight[s.shadow_stream] = s.weight
    return {
        "ids": ids,
        "cols": cols,
        "select": select,
        "merge": merge,
        "weight": weight,
    }


def apply_head_scores(
    logits: torch.Tensor,
    shadow_streams: torch.Tensor,
    scores: torch.Tensor,
    tables: dict,
) -> torch.Tensor:
    """Write each head row's scores into its ``logits`` row, in place; return it.

    Branch-free, with no host reads. Each row gathers its shadow stream's output ids and
    score columns. A ``select`` row is blanked to ``-inf`` and gets its scores;
    a ``merge`` row adds ``weight * scores`` to its LM logits; any other row
    writes back the values it already had.

    Args:
        logits: ``[rows, vocab]``.
        shadow_streams: ``[rows]`` long, each row's 1-based shadow stream (0 or a non-head shadow stream
            for rows the heads leave alone). Must lie in ``[0, num_shadow_streams]``.
        scores: ``[rows, >= width]`` each row's head scores (only head rows'
            are read).
        tables: :func:`output_tables`, on ``logits``' device.
    """
    is_select = tables["select"][shadow_streams].unsqueeze(-1)
    is_merge = tables["merge"][shadow_streams].unsqueeze(-1)
    ids = tables["ids"][shadow_streams]
    own = scores.gather(1, tables["cols"][shadow_streams]).to(logits.dtype)
    logits.masked_fill_(is_select, float("-inf"))
    current = logits.gather(1, ids)
    weight = tables["weight"][shadow_streams].unsqueeze(-1).to(logits.dtype)
    new = torch.where(
        is_select, own, torch.where(is_merge, current + weight * own, current)
    )
    logits.scatter_(1, ids, new)
    return logits
