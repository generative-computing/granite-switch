# SPDX-License-Identifier: Apache-2.0
"""In-place writes into the fused LoRA layout, for adapter updates on a live server.

Finalize (``SwitchedLoRALinear.finalize_weights``, ``WCrossShunt.finalize_weights``)
packs each LoRA row's lora_A into rows of ``w_ext`` and its lora_B into
``_lb_packed``, then frees the checkpoint-format tensors. It also records here,
for every LoRA row present in the module, views onto exactly those places. An
update copies new values into the views. The memory stays the same, so CUDA
graphs and compiled code keep reading it, and the layout (which rows are present,
at which rank) never changes: the module's tier counts and offsets stay valid.

Only the rows of adapters listed in ``updatable_adapters`` are written. A
composed tensor carries every row, and a trainer that updates one adapter sends
zeros for the others, so every other row must hold zeros or its current values:
either way it is skipped, and anything else is refused rather than dropped. So is
a non-zero value for a row that finalize left out of a module (all-zero lora_A
there, and not updatable), which has no place to go.
"""

from dataclasses import dataclass

import torch


class RowUpdateError(ValueError):
    """A LoRA row's values an update cannot take; ``problem`` completes a sentence
    that starts with the row (or its adapter's name)."""

    def __init__(self, tensor: str, row: int, problem: str):
        self.tensor, self.row, self.problem = tensor, row, problem
        super().__init__(f"{tensor}: LoRA row {row} {problem}")


_NOT_UPDATABLE = (
    "is not in updatable_adapters, so its weights cannot change; list it there "
    "(at serve time, e.g. with --hf-overrides) to update it"
)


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
    updatable,
    kind: str,
    slice_idx: int,
    tensor: torch.Tensor,
    num_rows: int,
    width: int,
    max_rank: int,
) -> int:
    """Copy the updatable rows of a checkpoint-format LoRA tensor into their places.

    ``tensor`` has the composed checkpoint's shape, already sharded for this
    tensor-parallel rank: lora_A ``[num_rows, 1, max_rank, width]`` (``kind="a"``,
    ``width`` = K) or lora_B ``[num_rows, 1, width, max_rank]`` (``kind="b"``,
    ``width`` = this slice's output size). Each row in ``updatable`` gets its first
    ``min(max_rank, rank)`` rank rows (A) or columns (B) copied, zeros included, as
    a fresh load would pack them; any rest of its slot is the zero padding finalize
    added. Every other row must be all zero (not sent) or equal to its current
    values, and is skipped.

    Checks the whole tensor before writing any of it. Raises ``ValueError`` for a
    wrong shape, and ``RowUpdateError`` (naming the row) for values past a row's
    rank, non-zero values for a row with no slot, or a change to a row that is not
    updatable. Returns the rows written.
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

    def dest(slot):
        n = min(max_rank, slot.rank)
        return (
            (slot.a[slice_idx][:n], n) if kind == "a" else (slot.b[slice_idx][:, :n], n)
        )

    def src(row, n):
        return tensor[row, 0, :n] if kind == "a" else tensor[row, 0, :, :n]

    # [num_rows, max_rank]: which rank rows (A) / columns (B) hold a non-zero; one
    # host sync for the whole tensor.
    nonzero = (
        tensor[:, 0].ne(0).any(dim=-1)
        if kind == "a"
        else tensor[:, 0].ne(0).any(dim=-2)
    ).tolist()
    sent = []  # rows that are not updatable but carry values: must be unchanged
    for row, flags in enumerate(nonzero):
        slot = slots.get(row)
        if slot is None:
            if any(flags):
                raise RowUpdateError(
                    name,
                    row,
                    "has non-zero values for a module where it has no place (its "
                    f"weights were zero here at load) and {_NOT_UPDATABLE}",
                )
            continue
        if any(flags[slot.rank :]):
            raise RowUpdateError(
                name,
                row,
                f"has non-zero values past its rank {slot.rank} in this module",
            )
        if row not in updatable and any(flags):
            sent.append(row)

    if sent:
        # Compared as they would be stored: cast to the fused dtype, on its device.
        unchanged = []
        for row in sent:
            view, n = dest(slots[row])
            unchanged.append(view.eq(src(row, n).to(view.device, view.dtype)).all())
        for row, same in zip(sent, torch.stack(unchanged).tolist()):
            if not same:
                raise RowUpdateError(
                    name,
                    row,
                    f"{_NOT_UPDATABLE}; send zeros or its current values for it",
                )

    written = 0
    for row in sorted(updatable):
        slot = slots.get(row)
        if slot is None:
            continue
        view, n = dest(slot)
        view.copy_(src(row, n))
        written += 1
    return written
