# In-place adapter updates (vLLM)

A running Granite Switch vLLM server can take new weights for chosen adapters
without a restart. This is meant for RL training, where a trainer pushes an
adapter's weights into the inference server every step. The base model can't
change, and neither can adapters you didn't choose.

## Background: why it needs care

After loading, GS repacks every adapter's LoRA weights into a fused layout that its
kernels read (see [SWITCH_KERNELS.md](SWITCH_KERNELS.md)). That step, **finalize**,
also decides the layout from the weights: an adapter whose weights are all zero in
a module gets no place there. It then frees the checkpoint-format copies.

CUDA graphs and torch.compile capture that layout: the memory the kernels read,
and how many adapters each module holds. So an update must write into the same
memory and keep the same layout. Rebuilding the fused buffers would leave captured
graphs reading the old memory.

## How it works

1. **Fixed layout.** Adapters named in `updatable_adapters` keep their full rank in
   every fused module, even where their weights start at zero. Other adapters keep
   the layout their loaded weights give, as before.
2. **Write-through.** Finalize records where each adapter's LoRA rows live in the
   fused buffers. An update copies the new values of the `updatable_adapters` rows
   there, and writes no other row. Nothing is allocated, and no buffer is replaced.
3. **Later loads are updates.** The first `load_weights()` call loads and finalizes,
   as before. Any later call updates adapter tensors in place, and may carry any
   subset of them. The update keeps its own references to the fused buffers, since
   vLLM's layerwise reload swaps a layer's tensors out while an update is in
   progress.

After an update, outputs match a server started fresh from the new weights.

## Turning it on

Name the adapters at serve time:

```bash
vllm serve <gs-model> --hf-overrides '{"updatable_adapters": ["my_rl_adapter"]}'
```

Or set `updatable_adapters` in the checkpoint's config. Only the adapters you
name can change. Without the setting, none can: an update that would change any
adapter's weights is refused.

## What to send

Tensors in the composed checkpoint's names and shapes, full size. Each
tensor-parallel rank cuts its own shard.

| Tensor | Shape |
|---|---|
| `…<module>.lora_A`, `…<module>.lora_A_slices.N` | `[lora_rows, 1, max_lora_rank, in]` |
| `…<module>.lora_B`, `…<module>.lora_B_slices.N` | `[lora_rows, 1, out, max_lora_rank]` |
| `…cross_stream.lora_A` / `lora_B` (SR) | `[lora_rows, 1, cross_stream_rank, H]` / `[lora_rows, 1, H, cross_stream_rank]` |

A tensor holds every LoRA row. The rows of every adapter in
`updatable_adapters` are written, zeros included. The rows of other adapters are
skipped: send zeros for them, or their current values. Anything else is refused,
so an update can't overwrite an adapter you didn't list. An adapter's LoRA row is
its position among the LoRA adapters. Head shadow streams have no row.

**Listing several adapters.** Then every tensor must carry each listed adapter's
intended values, because their rows are always written. For example, with
`["a", "b"]` listed, a payload that updates only `a` and sends zeros for `b`
wipes `b`. To update `a` alone, send `b`'s current values.

From inside a vLLM worker, `model.update_adapter_weights(weights)` does the same as
a later `load_weights(weights)` call.

## What is refused

Each of these raises, and that tensor writes nothing:

- a name that isn't an adapter LoRA tensor: base weights, heads, unknown names;
- new values for an adapter that isn't in `updatable_adapters`: anything other
  than zeros or its current values;
- non-zero values for an adapter in a module where it has no place: zero there at
  load, and not in `updatable_adapters`;
- non-zero values past an adapter's rank, or a tensor of the wrong shape;
- for Shadow Residual, non-zero K/V `lora_B` slices of `qkv_proj` (SR doesn't adapt
  K/V). Zero ones are skipped.

Checks run one tensor at a time. If a payload fails partway, the tensors before the
failure are already written.

## Notes

- **Tested so far:** direct `load_weights()` and `update_adapter_weights()` calls
  on a live engine. vLLM's weight-transfer engines (start, update, finish) pass each
  chunk to `load_weights()` too, so they should reach the same path, but that cycle
  is not tested yet. At finish, expect vLLM to warn "Failed to load weights" for
  each layer: nothing goes through its own per-layer loaders, so it puts every
  layer's original tensors back, and those already hold the new values.
- Shadow Residual takes K/V only from its frozen base stream. An adapter update
  doesn't change any cached K/V, so the prefix cache should stay valid. That
  follows from the design and isn't tested yet; until it is, resetting the prefix
  cache after an update is the safe choice. Plain LoRA models must reset it.
- Pause generation during an update, as for any weight sync.
- Adding or removing adapters, or changing a rank, still needs a re-compose and a
  restart.
