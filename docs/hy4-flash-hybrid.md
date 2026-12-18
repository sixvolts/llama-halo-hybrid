# Hy4 Flash hybrid placement

Hy4 Flash (`general.architecture = hy_v4_flash`) runs across Strix Halo and R9700.

- `ROCm0` (R9700, gfx1201): trunk, attention, KV cache, output head.
- `ROCm1` (Radeon 8060S, gfx1151): routed experts and the vision tower.
- Engram tables stay in host page cache. Do not pin `per_layer_token_embd`.

Text and vision are supported. MTP and DFly2 are optional draft paths.

## Quick start

Set the model paths once:

```sh
export MAYA=/path/to/Hy4-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf
export MTP=/path/to/Hy4-Flash-mtp-Q4_K.gguf
```

Preferred serving command:

```sh
LLAMA_PLE_THREADS=16 LLAMA_LANES_SPLIT_MIN=640 \
llama-server --host 0.0.0.0 --port 8080 --jinja \
  -m "$MAYA" -md "$MTP" \
  -dev ROCm0,ROCm1 -ts 1,0 --fit off -ngl 999 -fa on \
  -devd ROCm0 -ngld 999 -np 1 \
  -ot '\.([5-9]|[1234][0-9])\..*exps=ROCm1' \
  --spec-type draft-mtp --spec-draft-n-max 6 \
  --spec-draft-n-max-sampled 6 --spec-draft-p-min 0.5 \
  --prefill-lanes 2 -c 524288 -b 2048 -ub 1024
```

Key points:

- `-ot` puts blocks 5-41 on ROCm1. Block 0 is dense, so this leaves four
  expert layers on the card.
- Do not enable `LLAMA_HY4_KV_STREAM` at `-c 524288`. The context is already
  the card prefix, so streaming only adds host mirroring and gather work.
- Warm the page cache with one request. The first request after load can run
  `900-1100` tok/s where the next runs `1383-1473` tok/s on the same prompt.
- Greedy gates: no-think `9688ba26`, predict-table `c2e25f52`.
  Both are byte-identical with MTP enabled.
- Common kill switches: `GGML_CUDA_FA_MLA64=0`, `LLAMA_FUSED_TOP_K_MASK=0`,
  `GGML_CUDA_MMID_F16=0`, `LLAMA_NO_HC_MIX=1`, `LLAMA_PREFETCH_HINT=0`.

Rule of thumb on this box: warm marginal prefill at the depth shown, not the
full-prompt average, and MTP decode:

| Context | Prefill | Decode |
| --- | ---: | ---: |
| 0 / ~1K | `~1450` tok/s | `30-80` tok/s |
| ~512K | `~900` tok/s | `20-45` tok/s |
| ~1M | `~680` tok/s | `15-30` tok/s |

The high decode numbers need predictable greedy text and high draft acceptance.
Sampled or thinking output sits near the low end.

### Dense 1M alternative

For a resident 1M context without KV streaming:

```sh
LLAMA_PLE_THREADS=16 LLAMA_LANES_SPLIT_MIN=640 \
llama-server --host 0.0.0.0 --port 8080 --jinja \
  -m "$MAYA" -md "$MTP" \
  -dev ROCm0,ROCm1 -ts 1,0 --fit off -ngl 999 -fa on \
  -ctk q8_0 -devd ROCm0 -ngld 999 -np 1 \
  -ot 'exps=ROCm1' \
  --spec-type draft-mtp --spec-draft-n-max 6 \
  --spec-draft-n-max-sampled 6 --spec-draft-p-min 0.5 \
  --prefill-lanes 2 -c 1048576 -b 2048 -ub 1024
```

`-ctk q8_0` quantizes only the 12 DSA MLA caches. The indexer and 30 SWA caches
stay F16. All Hy4 caches are K-only, so `-ctv` and `-ctvd` are no-ops. All routed
experts move to ROCm1 because the card budget is tight.

The resident 1M run reports `0/0` graph reallocs and unchanged short gates.

### APU-only (Strix Halo)

On a Strix Halo-only machine the APU is `ROCm0`. If a R9700 is also installed,
the APU is `ROCm1`; use that device id instead.

```sh
LLAMA_PLE_THREADS=16 llama-server \
  --host 0.0.0.0 --port 8080 --jinja \
  -m "$MAYA" -md "$MTP" \
  -dev ROCm0 --fit off -ngl 999 -fa on \
  -devd ROCm0 -ngld 999 -np 1 -t 1 -ts 1 \
  --spec-type draft-mtp --spec-draft-n-max 6 \
  --spec-draft-n-max-sampled 6 --spec-draft-p-min 0.5 \
  -c 524288 -b 4096 -ub 2048
```

Add `-mm ... -mmdev ROCm0 --mmproj-offload` for vision (use the APU device id).
Warm pp2048 is `720-840` tok/s depending on Engram table cache; MTP decode is
about `50` tok/s and plain decode about `19` tok/s. `-ctk q8_0` is supported on
the gfx1151 MLA64 path too (warm pp2048 about `700` tok/s, PPL `1.0340`); use it
for 1M contexts (`-c 1048576 -ctk q8_0`).

### Precision alternative

For slightly lower PPL at lower speed, use the Q4_K main with an external Q8_0
PLE table:

```sh
export MAIN=/path/to/Hy4-flash-main-Q4_K-Q8_0.gguf
export PLE=/path/to/Hy4-flash-ple-Q8_0.gguf

# Use the preferred command with:
#   -m "$MAIN" --ple "$PLE"
```

PPL is `33.9148` against `34.3072` for Maya-L, within noise. Decode is about
6-9% slower on the coding-agent session. Keep the PLE file on a filesystem with
small records so lazy row reads stay cheap.

## Placement and graph basics

- The Hy4 graph uses MLA geometry for both sparse and sliding-window layers.
  The 12 sparse layers have 32 query heads; the 30 sliding-window layers have
  64 and a 512-token window.
- Pooled indexer keys use value and gate rows from the indexer cache.
  The pooled key is built in the graph, so K-shift leaves cached rows alone.
- Hy4 Flash needs one KV stream. With `-np > 1` the context forces a unified
  KV cache.
- Maya-L omits `mrope_section`. The loader falls back to the reference
  `[12, 10, 10]` and applies the same sections to the MTP head.
- A sampled token sequence may not re-tokenize to the same ids when sent back
  as a prompt. The server matches cached pieces against the rendered text and
  reuses the longest safe prefix. This keeps the KV prefix across tool turns.
- Checkpoints are saved every 512 generated tokens. Use `LLAMA_CKPT_GEN_STEP=0`
  to disable periodic saves.

## Prefill

Use two prefill lanes. The second scheduler has its own compute buffers, so the
host can prepare the next ubatch while the previous graph runs. It also enables
stream-ordered input copies and eager cross-device copies.

```sh
# Already set in the serving commands above:
--prefill-lanes 2 -b 2048 -ub 1024
```

Set `LLAMA_LANES_SPLIT_MIN=640` so short batches also split across both lanes.

`-b` must be an even multiple of `-ub`. The lanes consume ubatches in pairs;
an odd count leaves one "lone" ubatch running the serial card -> APU -> card
chain. At `-ub 1024`, measured prefill is about `1370` tok/s for a pair and
`1141` tok/s for a lone ubatch. Anything from `2x` to `8x -ub` is equal;
`b = 2x ub` is simplest. `-ub` is the lever: `-ub 512` costs about 17%.

Set `LLAMA_PLE_THREADS=16` for the host-side Engram decode. Eight threads is
slower and noisier; 32 or more adds nothing. Rows are deduped per gather and
cached in a 64 MiB decoded-row cache.

### Allocator layouts

`ggml_gallocr` keeps one layout per graph shape in the same buffers and serves
a graph from the most recent layout with the same wiring, buffer assignment,
and room. `llama_context` reserves the widest graph of each class per lane and
cache state: full prompt ubatch, prompt tail, and verify batch. A streamed KV
cache is capped at its card prefix so batches below it share one shape.

Result: `graph reallocs 0/0` on the serve gates.
Diagnostics:

- `GGML_SCHED_RESERVE_LOG=1`: every re-reserve and graph size.
- `GGML_GALLOCR_DEBUG_PLAN=1`: why a layout did not fit.

### Attention

`GGML_CUDA_FA_MLA64` is on by default on RDNA4 and RDNA3.5. Set it to `0` to
restore the tile/MMA kernel and dense masks.

- Dense calls take the split MLA64 kernel from two queries. One query keeps MMA
  on RDNA4; RDNA3.5 also uses native WMMA for single-query SWA calls.
- Sparse DSA calls with 2-8 queries take the compact cell list once the cache
  is at least four times the 2048-cell selection bound.
- The cell list is built directly from picks and positions. The dense
  `kq_mask` and `TOP_K_MASK` tensors are not built on the list path.
- The MLA64 kernel skips fully masked key tiles. This cut the SWA split from
  `18.0` to `12.6` ms per 1024 tokens.

`GGML_FA_MLA64_PERF=1` prints the per-call timing table.

### Routed experts and indexer

- Q4_K, Q5_K, Q8_0, and IQ4_XS experts use f16 WMMA at prefill widths by
  default. `GGML_CUDA_MMID_F16=0` restores MMQ.
- The routed GEMM uses the widest f16 tile so an expert bucket is not
  re-streamed per 16-token tile. `GGML_CUDA_MMID_F16_BN` overrides it.
- IQ4_XS uses register-staged prefetch on gfx1151. The MoE column hint asks
  for `J >= 48` from 512 tokens and `J >= 64` from 1024 tokens.
- The 16-head lightning indexer uses WMMA on gfx12 from 16 query rows up.
  Decode and short verify batches keep the vector kernel.

Warm pp8192 reached `1297` tok/s on Maya-L and `1371` tok/s on the Q4_K
command. Backend-op slices and `test-llama-archs` cover both GPUs.

## Decode and MTP

### MTP draft head

Maya ships the draft block as a separate BF16 GGUF with no vocabulary. Its
`.gguf_file` drafts also load directly with `-md`: they declare
`general.type = mtp`, so the loader borrows the target tokenizer and shared
tensors and skips the Engram map that only the trunk uses.

Export a draft-only file that borrows the target embeddings and output tensors:

```sh
export BLOCK=/path/to/Hy4-Flash-mtp-BF16.gguf
export DRAFT=/path/to/Hy4-Flash-mtp-draft-q8_0.gguf

python3 scripts/halo-hybrid/export_mtp.py "$MAYA" "$DRAFT" \
  --block-from "$BLOCK" --quantize q8_0
```

Pass the result with `-md`. Without `--spec-type draft-mtp` the draft tensors
stay skipped and the text-only load is unchanged.

On the 1007-token no-think request, MTP n-max 6 raises decode from
`26.9` to `61.3` tok/s at acceptance `0.964`, with a byte-identical answer.
Prompt eval drops from `860` to `842` tok/s because of draft ingest.

Practical details:

- The Hy4 chat template defaults to `reasoning_effort: high`. For greedy gates,
  send `"chat_template_kwargs": {"reasoning_effort": "no_think"}`.
- n-max 6 is the sweet spot. Longer windows lose more drafts than they add.
- Q3_K heads are smaller but reduce acceptance on predictable text. Q4_K is
  the default.
- `--spec-draft-vocab 32768` scores only the common and special token ranges.
  It helps table-like text by about 3% and is inert on Chinese. It changes
  proposals, so near ties can move; it is opt-in.

### Decode fusions

Inside-graph HIP graph traces drove these changes at `n_tokens <= 8`:

- `hy4_cell_list` is parallel: `145 -> 11 us` per DSA layer.
- `mla_merge` and `mla_v_q8` are vectorized and skip empty segments.
- `topk_moe_cuda_512_fast` uses a four-barrier warp-bitonic merge:
  `12.5 -> 3.4 us`.
- MMVQ/permute fusions cover 5-8 verify rows.
- `hy4-decode.cu` fuses KV/Q prep, indexer prep, Engram apply, and MTP norm
  chains.
- Local GPU contexts default `LLAMA_ASYNC_INPUTS` on. `=0` disables it.
- Identity `out_ids` at `n_outputs == n_tokens <= 8` skips `get_rows`.

The verify split fell from `0.664` to `0.478` ms and the draft step from 61 to
39 kernels. Short greedy gates stayed byte-identical.

### Hyper-connection boundary

The no-comb hyper-connection prologue is one `GGML_OP_DSV4_HC_MIX` node, and
the CUDA backend absorbs the surrounding post/norm work. This changes one
short greedy near tie (`trivial` -> `straightforward`), which is accepted.
`LLAMA_NO_HC_MIX=1` restores the old chain.

## Long context

### Mask-free DSA graphs

The list path is the default where MLA64 is available. It removes two
`[n_kv, n_tokens]` masks per DSA layer from the graph. At `-c 524288` this cut
target compute from `3390.58` to `1086.58` MiB per lane after the f16 score
change. `GGML_CUDA_FA_MLA64=0` restores dense masks.

DFly2 taps use `GGML_OP_HY4_CELL_MASK`, built from picks and positions, so the
DFly2 target also takes the list path.

### f16 indexer score

Hy4 writes pooled-indexer scores as F16. Only `TOP_K`, the selection mask, and
the cell list consume them. This removed 768 MiB of card compute at 524K with
no resolved accuracy cost.

### KV streaming

`LLAMA_HY4_KV_STREAM=1` keeps a card prefix and mirrors the full MLA cache to
pinned host memory. Past the prefix, picked rows are unioned, gathered once per
ubatch, and mapped by the list kernel.

Use it only for 1M contexts. Requirements:

- MLA64 list path (`GGML_CUDA_FA_MLA64=1` on RDNA3).
- Pinned host memory (`GGML_CUDA_NO_PINNED` unset).
- One sequence (`-np 1`).
- `LLAMA_HY4_KV_CARD` below `-c`.

A 1M cache reserves about 13.5 GiB of host RAM. At 1M, streaming pays a cliff
past the prefix because the ubatch union exceeds `LLAMA_HY4_KV_UNION_MAX` and
the card reads scattered host rows over a negotiated PCIe 4.0 x4 link. The
dense `-ctk q8_0` alternative above is the better 1M default here.

### Verify-step Engram rows

Drafted rows are hinted immediately after drafting so their Engram gather runs
while the checkpoint is saved and the verify graph is built. This cut verify
`set_inputs` from `11-36` ms to `0.1-0.3` ms at 66K.
`LLAMA_PREFETCH_HINT=0` disables it.

### Graph replay

Verify graphs replay once their shape has been seen. The graph key uses every
node's shape plus the first and last node's op and name. Per-shape allocator
layouts keep tensor addresses stable. Host submit on a 66K DFly2 step fell from
`9.34` to `6.0-7.4` ms.

Do not read `other` from `LLAMA_SPEC_BREAKDOWN=1` as capture time. On DFly2 it
is the context checkpoint save.

## Vision

The Tencent BF16 projector loads through mtmd with
`clip.projector_type = hy_v4_flash`. It is a 27-block ViT tower with a learned
position grid, RMSNorm, 2x2 stride-2 conv, GELU, 1x1 conv, and a learned
newline column after each merged row.

```sh
export MAYA_MAIN=/path/to/Hy4-flash-main-Q4_K-Q8_0.gguf
export PLE=/path/to/Hy4-flash-ple-Q8_0.gguf
export MMPROJ=/path/to/mmproj-Hy4-flash-bf16.gguf

llama-server \
  -m "$MAYA_MAIN" --ple "$PLE" -mm "$MMPROJ" \
  -mmdev ROCm1 --mmproj-offload \
  -dev ROCm0,ROCm1 -ts 1,0 --fit off -ngl 999 -fa on \
  -np 1 -ot 'exps=ROCm1' -c 524288 -b 2048 -ub 1024 \
  --prefill-lanes 2 --port 8080
```

Put the tower on ROCm1. The R9700 has no room for it next to a 524K KV cache.

`-b` is the vision token budget. The server caps `--image-max-tokens` to
`n_batch` because image rows share their temporal position and the SWA ring
cannot recycle cells while they are placed.

Vision matches a float64 reference to `1.7e-4`-`8.5e-4` relative RMS on CPU and
`7.8e-3` on ROCm1. BF16 weights load as F32, and the MLP GELU is the reference's
erf form.

## DFly2

DFly2 has a draft model, block/head graphs, and a server spec-decoding driver.
It is experimental and slower than MTP on repetitive text, but useful as an
oracle for draft correctness.

Export the published draft first:

```sh
export DFLY2=/path/to/Hy4-Flash-Maya-L-drafter.dfly2
export DFLY2_GGUF=/path/to/dfly2-fork.gguf

python3 scripts/halo-hybrid/export_dfly2.py "$MAYA" "$DFLY2" "$DFLY2_GGUF"
```

Use `-md "$DFLY2_GGUF" --spec-type draft-dfly2`. The export only rewrites the
header; tensor bytes are unchanged. The loader borrows embeddings and output
tensors from the target.

What works:

- Five-layer block over eight slots.
- Target taps: normed final state, picked cells, and their mask.
- Whole-block bidirectional attention, matching gufo's layout.
- Sampled drafting with lossless rejection sampling. `LLAMA_SPEC_RS=0`
  falls back to draft-token comparison and changes the output distribution.
- Device taps behind `LLAMA_DFLY2_DEVICE_TAPS=1`.
- Adaptive draft length for heads without a confidence score.

Greedy no-think acceptance is about `0.99` at n-max 6. Repetitive prompts reach
about `60.5` tok/s against MTP's `67.3` tok/s; the gap is accepted. DFly2 keeps
`GGML_CUDA_MMID_F16=0` and `LLAMA_ASYNC_INPUTS=0` in the server because its
acceptance follows the target's numerics and device tap rows must stay
synchronous.

`LLAMA_SPEC_BREAKDOWN=1` logs server-loop phases. Device taps cut
`spec_process` from about 1 s to 0.1 ms. Multi-sequence taps are not supported.

### DFly2-B6

AngelSlim's B6 drafter is opt-in. It uses three MoE layers and an
attentive-correction head. Export with
`scripts/halo-hybrid/export_dfly2_b6.py`, then use it with
`--spec-type draft-dfly2`.

`tests/ref-dfly2-b6.py` checks 77 stages against a float64 reference. B6 is
weaker than Tencent's drafter here: `50/59` tok/s on the short gates versus
`67/71` for Tencent.

## Verification

```sh
./build/bin/test-llama-archs -a hy_v4_flash -b CPU
./build/bin/test-llama-archs -a hy_v4_flash -b ROCm0
./build/bin/test-llama-archs -a hy_v4_flash -b ROCm1
./build/bin/test-backend-ops test -o LIGHTNING_INDEXER -b ROCm1 -p 'nh=16'
./build/bin/test-backend-ops test -o TOP_K_MASK -b ROCm0
./build/bin/test-backend-ops test -o TOP_K_MASK -b ROCm1
./build/bin/test-backend-ops test -b ROCm0 \
  -o HY4_MLA_KV_PREP,HY4_MLA_Q_PREP,HY4_IDX_K_PREP,HY4_IDX_Q_ROPE, \
     HY4_ENGRAM_APPLY,HY4_MTP_EH_NORM,HY4_NORM_ADD_NORM,HY4_CELL_LIST, \
     DSV4_HC_BOUNDARY
./build/bin/test-backend-ops test -b ROCm0 -o TOPK_MOE -p 512
TBO_HY4_MOE_EVAL=1 ./build/bin/test-backend-ops test -o MUL_MAT_ID -b ROCm1
TBO_HY4_MOE_EVAL=q3_K ./build/bin/test-backend-ops test \
  -o MUL_MAT_ID,MOE_BLOCK -b ROCm0
./build/bin/test-ple-gather
```

`TBO_HY4_MOE_EVAL=1` selects Maya IQ4_XS experts. A type name runs the same
shapes for the MTP head's expert type.

Expected gates: PPL `1.0340-1.0342`, no-think `9688ba26`, predict-table
`c2e25f52`, and `0/0` graph reallocs on the serve command.

## Historical trade-offs

- Prefill HIP graphs do not replay because the padded `n_kv` re-reserves DSA
  indexer tensors. A full-context reserve would need too much VRAM; the launch
  tail is under 3% of a split.
- Compact and lossy MoE expert-slot schemes were reverted. They cost more or
  changed tokens.
- Sharing pooled-key tensors across decode graph slots cost more VRAM than it
  saved.
- A second stream for draft prefill was correct but gave no repeatable pp gain.
- A fused AC attention kernel for DFly2-B6 was correct but not faster.
- The MTP draft-vocab window threshold is not the lever; the set size is.
