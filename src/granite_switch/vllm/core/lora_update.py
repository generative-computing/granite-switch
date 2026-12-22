# SPDX-License-Identifier: Apache-2.0
"""In-place writes into the fused LoRA layout, for adapter updates on a live server.

Finalize (``SwitchedLoRALinear.finalize_weights``, ``WCrossShunt.finalize_weights``)
packs each LoRA row's lora_A into rows of ``w_ext`` and its lora_B into
``_lb_packed``, then frees the checkpoint-format tensors. It also records here,
for every LoRA row present in the module, views onto exactly those places. An
update copies new values into the views. The memory stays the same, so CUDA
graphs and compiled code keep reading it, and the layout (which rows are present,
at which rank) never changes: the module's tier counts and offsets stay valid.

A row that finalize left out of a module (all-zero lora_A there, and not listed
in ``updatable_adapters``) has no place to write to, so an update that gives it
non-zero values is refused rather than dropped.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RowSlot:
    """Where one LoRA row lives in a finalized module.

    ``rank`` is the row's rank in the fused layout (promoted to a supported tier).
    ``a[s]`` is the ``[rank, K]`` view of ``w_ext`` holding slice ``s``'s lora_A rows;
    ``b[s]`` is the ``[N_s, rank]`` view of ``_lb_packed`` holding its lora_B.
    """

    rank: int
    a: tuple[torch.Tensor, ...]
    b: tuple[torch.Tensor, ...]


def mark_updatable(
    applicable: list[bool], updatable_rows, adapter_ranks: list[int]
) -> None:
    """Keep every updatable row in the layout, even where its weights are zero."""
    for row in updatable_rows:
        if not 0 <= row < len(applicable):
            raise ValueError(
                f"updatable LoRA row {row} is out of range for {len(applicable)} rows"
            )
        if adapter_ranks[row] <= 0:
            raise ValueError(f"updatable LoRA row {row} has rank {adapter_ranks[row]}")
        applicable[row] = True


def record_row_slots(
    w_ext: torch.Tensor,
    a_row0: int,
    lb_packed: torch.Tensor,
    tiers: dict[int, list[int]],
    slice_sizes: tuple[int, ...],
) -> dict[int, RowSlot]:
    """Views onto each present LoRA row's place in the fused layout.

    Mirrors how finalize packs: tiers in ascending rank order; in ``w_ext`` (from
    row ``a_row0``, after the base rows) each tier holds its rows in order, each
    row its slices in order, each slice ``rank`` rows; in ``lb_packed`` each tier
    is a row-major ``[n_rows, N_total, rank]`` block, slices stacked along
    ``N_total``.

    Args:
        tiers: ``{rank: [row, ...]}``, the rows of each rank tier in packing order.
        slice_sizes: output width of each slice on this rank.
    """
    num_slices = len(slice_sizes)
    n_total = sum(slice_sizes)
    bounds = [0]
    for n in slice_sizes:
        bounds.append(bounds[-1] + n)

    slots = {}
    a_off, b_off = a_row0, 0
    for rank in sorted(tiers):
        rows = tiers[rank]
        for pos, row in enumerate(rows):
            a0 = a_off + pos * num_slices * rank
            a = tuple(
                w_ext[a0 + s * rank : a0 + (s + 1) * rank] for s in range(num_slices)
            )
            b0 = b_off + pos * n_total * rank
            block = lb_packed[b0 : b0 + n_total * rank].view(n_total, rank)
            b = tuple(block[bounds[s] : bounds[s + 1]] for s in range(num_slices))
            slots[row] = RowSlot(rank=rank, a=a, b=b)
        a_off += len(rows) * num_slices * rank
        b_off += len(rows) * n_total * rank

    if tiers:
        # The packing above must account for every fused row and element exactly.
        assert a_off == w_ext.shape[0], (a_off, tuple(w_ext.shape))
        assert b_off == lb_packed.numel(), (b_off, lb_packed.numel())
    return slots


def write_rows(
    slots: dict[int, RowSlot],
    kind: str,
    slice_idx: int,
    tensor: torch.Tensor,
    num_rows: int,
    width: int,
    max_rank: int,
) -> None:
    """Copy a checkpoint-format LoRA tensor's rows into their fused places.

    ``tensor`` has the composed checkpoint's shape, already sharded for this
    tensor-parallel rank: lora_A ``[num_rows, 1, max_rank, width]`` (``kind="a"``,
    ``width`` = K) or lora_B ``[num_rows, 1, width, max_rank]`` (``kind="b"``,
    ``width`` = this slice's output size). Every row with a slot gets its first
    ``min(max_rank, rank)`` rank rows (A) or columns (B) copied, as a fresh load
    would pack them; any rest of the slot is the zero padding finalize added.

    Checks the whole tensor before writing any of it, and raises if a row without
    a slot has non-zero values, or a row has non-zero values past its rank.
    """
    if kind not in ("a", "b"):
        raise ValueError(f"kind must be 'a' or 'b', got {kind!r}")
    name = "lora_A" if kind == "a" else "lora_B"
    expected = (
        (num_rows, 1, max_rank, width)
        if kind == "a"
        else (num_rows, 1, width, max_rank)
    )
    if tuple(tensor.shape) != expected:
        raise ValueError(
            f"{name} must be {list(expected)} (the composed checkpoint's shape, "
            f"one entry per LoRA row), got {list(tensor.shape)}"
        )

    # [num_rows, max_rank]: which rank rows (A) / columns (B) hold a non-zero; one
    # host sync for the whole tensor.
    nonzero = (
        tensor[:, 0].ne(0).any(dim=-1)
        if kind == "a"
        else tensor[:, 0].ne(0).any(dim=-2)
    ).tolist()
    for row, flags in enumerate(nonzero):
        slot = slots.get(row)
        limit = slot.rank if slot is not None else 0
        if any(flags[limit:]):
            if slot is None:
                raise ValueError(
                    f"{name}: LoRA row {row} has non-zero values, but it is absent "
                    "from this module (its weights were zero here at load, and it is "
                    "not in updatable_adapters), so there is no place to write them."
                )
            raise ValueError(
                f"{name}: LoRA row {row} has non-zero values past its rank "
                f"{slot.rank} in this module."
            )

    for row, slot in slots.items():
        n = min(max_rank, slot.rank)
        src = tensor[row, 0]
        if kind == "a":
            slot.a[slice_idx][:n].copy_(src[:n])
        else:
            slot.b[slice_idx][:, :n].copy_(src[:, :n])
