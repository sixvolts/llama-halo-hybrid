# Upstream sync ledger

How this tree follows [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), what it keeps as its own, and the
checklist for the next merge. [HALO-HYBRID.md](HALO-HYBRID.md) describes the changes themselves.

## Base

| | |
|---|---|
| Last merge | upstream `ec7630a64` (b11344, 2026-10-01), merged in four stages: `2a829def2`, `cd9ed2a1d`, `e1f188251`, `d8bc069d6` |
| Fork delta | `git diff ec7630a64 -- <file>` is the authoritative fork change to a file; `halo-hybrid` comments only help reading it |
| Taken since, ahead of the next merge | `134b2bb75` (CPY to a transposed non-contiguous dst), `51ce9c11a` (per-thread padding memset), `8ae386707` (ggml_acc out of bounds), `65840ed53` (CLAMP non-contiguous), a hand port of `dd266785c` / `fc9ce6b9d` (MMQ src1 padding), `e467e5b5e` (plain KV PARTIAL_ONLY), `08246a28f` (strided CUDA unary ops), `071b553fb` (drop redundant `ggml_cont` before unary), `d0b490f25` (greedy fast-path at temp=0), `ed019cd8b` (skip logits alloc when unused), `436f6f89e` (single recurrent state gather), `fda186661` (norm/rope grid-dim clamping), `a11f57ba9` (DFlash head sharing), `c35b66744` (looped PAD kernel), `b6334e37e` (4 GB CUDA pinned host cap), `61ad80bf9` (SWA reuse off-by-two), `1b43d3116` (tiled 4-head lightning indexer + 4-head `supports_op`/eval tests), `033df86b6` (context checkpoints in slot save/restore), `ea736c1d5` (draft state in slot file), `71ad0590f` (row-chunked radix TOP_K + algorithm selection), `50e3e3e48` (fused SSM_SCAN state-snapshot copy), `972b5fcc1` (compute graph reallocation reporting), `f851e244d` (`GGML_CUDA_GRAPH_DEBUG` and cached env reads), MoE cache + Direct I/O stack (`6753a033f`, `d6cf9acb2`, `c811cb8f0`, `33d6135cb`, `c4fb57969`, CPU hunks of `701fd25b3`, `e95426f16`, `a2b301831`, `cf34d3113`, `3bce8bd50`, `951d465f5`, `c56be864f`, `4c4a0f0a4`, `e7ec6361d`, `2ed8d0971`, `e58e01624`, `64aa64d1d`, `4f70dda52`, `d454a204e` / `55672a519` (generalized top-k mask op; appended as a fork op for Hy4 Flash)), v1.2.0+ picks (`cbb75a96b` grammar empty-successor skip, `c67eecf64` DFlash/Spark erf GELU, `cb892788b` disable mmap prefetch on oversized models, `4e3b93a46` mmvq one-column MUL_MAT_ID bounds fix, `d316259b1` shared draft compute buffers, `f8b2ea0be` prefill scratch borrowed as MoE cache) |

## Method

Merges, never rebases: `main` is published. A sync is a series of staged merges of upstream commits in a separate
worktree, each stage built and tested before the next, with its conflict resolutions written in the merge message
and summarised in a row below. Upstream pull requests are not opened from this tree.

| Sync | Stages | Notes |
|---|---|---|
| 2026-10-01, to `ec7630a64` | 4 | dual graph arenas apply to lane 0; this tree's MMQ kept (upstream's W4A4 `prec_src1` is Blackwell-only); upstream GLM-5.3 support (`glm5-next`) carried beside this tree's `glm5next`; the MTP driver ported to `common_batch`; upstream's qwen4exp k-pool / MTP rewrite (#29751, #29761) not taken (same design as this tree's) |

## Ownership

| Kind | Files | At a merge |
|---|---|---|
| Ours | `src/models/qwen4exp.*`, `conversion/qwen4exp.py`, `src/llama-memory-hybrid-idx.*`, `src/llama-kv-cache-kpool.*`, `src/models/glm5next.*` and its converter and vision code, `ggml/src/ggml-cuda/mmq*.cu/.cuh` and their instances, `fattn-mma-f16.cuh` + `fattn-swizzle.cuh`, `mmvq.cu`, `ggml/src/ggml-rpc/*` | keep ours; read upstream's commits to these files one by one and port, mark not applicable, or defer (list them in the sync's row) |
| Union | `src/llama-arch.*`, hparams, `gguf-py` tables, op enums (`ggml.h`, `ggml.c`), backend iface structs | take both sides; the fork's entries stay in their `halo-hybrid` blocks |
| Theirs | everything else | resolve from upstream, then re-apply the fork's hunks |

## Declined or carried differently

| Upstream | Here |
|---|---|
| #24364 Blackwell FP4 activation precision (W4A4/W4A8, `GGML_CUDA_MMQ_PREC`) | not taken; this tree's MMQ is RDNA-tuned |
| #28536, #29152, #28770, #29298 NVIDIA flash-attention changes | not taken; this tree keeps its `fattn-mma-f16.cuh` and `fattn-swizzle.cuh` |
| #29440 RDMA completion channel | not taken (RDMA is off on the test hosts; the polling loop stays) |
| #29751, #29761 qwen4exp k-pool and MTP rewrite | not taken; carried as this tree's qwen4exp |
| `glm5-next` converter route | upstream's architecture is carried and loads; this tree's converter writes `glm5next` |
| #29184 shared-expert fusion | covered here by the MoE-tail kernel and quantize-once |
| #30103 | fixed differently (`fattn-mma-f16.cuh`) |
| #27694 probabilistic draft sampling (after the base) | this tree has its own rejection sampling; decide at the next merge |
| #30223 static backend sampling graph (`a518119d3`) | not taken; runs `n_slots * n_outputs_max_per_seq` full-vocab sampling chains on every step (+2.5 ms/step decode, +290 ms prefill with `prompt-lookup,draft-mtp`); `LLAMA_DEC_GRAPH_CACHE` keeps per-width graph reuse without dummy sampling work |
| RPC protocol | fork-local major 107 and command ids from 128; upstream's RPC changes are ported, never merged as-is |
| `llama_model_params::model_shared` | added in the middle of the struct (the MTP draft shares the target's tensors): this libllama's ABI differs from upstream's, so a program must be built against this tree's `llama.h` |
| `clip.vision.swiglu_limit` (glm5next vision) | carried beside upstream's `clip.vision.swiglu_clamp` (GLM5V): the same clamp of the gate and up branches under two keys; keep both until one converter writes one |
| MoE expert sum: fusion pattern (D), `k_weighted_sum` (`hc.cu`) | duplicates upstream's MoE weighted reduction (#25952), which matches first and stops at 15 experts per token, so (D) only runs above that; no model on the test hosts goes above (Qwen3.8 10, GLM-5.3 8; DSV4, bailingmoe3, dots3 not checked): kept, covered by test-backend-ops |

## Checklist for the next merge

1. `git diff <old> <new> -- ggml/include/ggml.h ggml/src/ggml.c ggml/include/ggml-rpc.h ggml/src/ggml-backend-impl.h`:
   op enum and count, iface order, upstream's backend API version (bump `GGML_BACKEND_API_VERSION` = upstream's + 1000).
2. `git log -S'LLM_ARCH_GLM5_NEXT' -S'LLM_ARCH_QWEN4EXP' <old>..<new> -- src common tools`: mirror new sites of the twin
   architectures.
3. Backend registry names in the strided-mask allowlist, converter routes in `conversion/__init__.py`.
4. `.github`: `git rm` every modify/delete conflict and read newly added upstream workflows before keeping any.
5. Lane-aware scopes (`prepare_ubatch`, `extract_outputs`, `extract_layer_inputs`, `graph_reserve`, `graph_get_cb`,
   the lane loop in `decode`) name their scheduler `sched`, shadowing the member, so a merged-in `sched.get()` fails to
   compile there: resolve each such line to the local, never to `this->sched`.
6. Speculative decoding: `batch.set_embd` in the early ingest becomes `set_embd_state` when upstream 781dbc5ac lands;
   trim the draft queue next to `result.resize(dp.n_max)`.
7. `generate_cu_files.py` must still emit the three DKQ=512 sparse instances (regenerate: zero diff).
8. Per-file triage of upstream commits to the "ours" files (above).
9. Wire changes: rebuild both RPC hosts; bump the fork's protocol minor (or major) on any wire change.
10. Update `UPSTREAM_BASE` in `tests/halo/lib/env_check.py`, the prebuilt UI version in `tools/ui/CMakeLists.txt`
    (`b` + upstream's `git rev-list --count <base>`) and the base row above; run `tests/halo` base full and the
    GPU suites before the merge lands on `main`.

## Markers

In upstream's files a fork hunk carries a `// halo-hybrid: why` comment, and fork entries in upstream's enums and
tables sit between `// halo-hybrid ...: begin` and `// halo-hybrid ...: end` lines (the op enum and its name tables,
the scheduler declarations in `ggml-backend.h`). Files only this tree has need no markers. Markers help reading; the
diff against the base is what counts.

## Adding a fork op

A new `GGML_OP_*`: add it at the end of the enum's `halo-hybrid ops` block and of the two name tables in `ggml.c`,
give it a CPU implementation (the reference for test-backend-ops), a `supports_op` answer on every backend that can
see it (RPC included: the server answers), test-backend-ops cases, and bump the RPC protocol (the handshake compares
`GGML_OP_COUNT`).

## Version strings

`git describe --tags --match 'halo-*'` is the version; tags are dated (`halo-YYYY-MM-DD`) and pushed by name.
`build-info.cmake` is upstream's (build number = commit count) until a merge decides otherwise.
