# Configuration: flags and environment switches

Everything this tree adds on top of upstream llama.cpp's options. Upstream's own variables (`GGML_CUDA_DISABLE_FUSION`,
`GGML_CUDA_DISABLE_GRAPHS`, `LLAMA_ARG_*`, ...) work as upstream documents them. The defaults are what the cookbook
numbers were measured with: a normal run sets nothing from this page except the production settings.

**Values.** A switch (on/off) is off for `0`, `false`, `off`, `no` or an empty value, and on for anything else; unset
means its default. A number must be a whole integer (or a float where noted); anything else is ignored with a
warning and the default is used. Each process reads a switch once, at first use. The environment names of the
flags below are read by the argument parser of the llama.cpp tools instead, like the flags: there a bad value stops
the program with an error.

**Startup line.** `llama-server` prints every `GGML_*` and `LLAMA_*` variable set in its environment
(`environment: ...`), so a bug report carries them and a typo shows up as an unknown name. `LLAMA_ARG_*` variables
are left out, and names containing KEY, TOKEN, SECRET or PASS show `<redacted>`.

**Where a switch acts.** Library switches act in the process that runs the code: `GGML_CUDA_*` on the host that owns
the GPU, `GGML_SCHED_*` in the process whose scheduler splits the graph (`llama-server`, or an `rpc-server` with
`GGML_RPC_COMPOSITE=1`), `GGML_RPC_*` on the client unless marked "server". With two machines, set a kernel switch on
the host whose device runs the kernel.

## Production settings

| Flag | Environment | Default | What |
|---|---|---|---|
| `--prefill-lanes N` | `LLAMA_PREFILL_LANES` | off | Two-lane prefill: consecutive prompt ubatches on two schedulers so the card and the APU overlap ([HALO-HYBRID.md](../HALO-HYBRID.md#two-lane-prefill-llama_prefill_lanes2)). Needs two GPU devices and `-b` at least twice `-ub`. 1 = off, 2 = two local lanes; with an RPC device 2 runs the rolling pipeline and 4 the paired one. |
| `--qsa-chunk-mb N` | `LLAMA_QSA_CHUNK_MB` | 2048 | Build the QSA indexer's prefill scratch (Qwen3.8 and other `qwen4exp` models) in chunks of at most N MiB per tensor, for ubatches holding one sequence. 256 fits 256K of context on a 32 GB card. 0 = no chunking. |
| `--spec-draft-ubatch-size N` | `LLAMA_SPEC_DRAFT_UB` | 0 | Physical batch size of the draft context (0 = the target's `-ub`); the draft otherwise sizes its compute buffer for the target's ubatch although it runs one layer. Not for block drafts (DFlash, DSpark). |
| `--spec-draft-n-max-sampled N` | `LLAMA_SPEC_NMAX_SAMPLED` | 2 | Sampled (T > 0) requests with an MTP draft draft at most N tokens; greedy requests use `--spec-draft-n-max`. 0 = no cap. |
| `--spec-type prompt-lookup,draft-mtp` | — | off | Prompt lookup ahead of the MTP head: a draft that copies up to `--spec-lookup-n-max` (7) tokens from the prompt when the last tokens match at least `--spec-lookup-min-match` (12; 24 for sampled requests, prompt only, after a 5-token resume) prompt tokens; the MTP head drafts otherwise and its drafts are extended by copies. Lossless (point-mass draft probabilities under rejection sampling). |
| `--spec-rs-seq N` | — | 0 | Recurrent-state rollback slots per sequence (0 = the longest draft: 7 with prompt lookup). Each slot is one copy of the recurrent state per sequence on its device (~200 MiB for Qwen3.8 at `-np 2`); a longer draft saves a checkpoint and replays when more than N of its tokens are rejected. 3 keeps the R9700 layouts at MTP-only VRAM with prompt lookup. |
| `--spec-draft-vocab N` | — | 0 | The MTP head scores only the first N vocabulary rows plus the special tokens while the request's last 32 tokens hold at most one token outside them, the full head otherwise. Exact: the target verifies every draft. 98304 on Qwen3.8 (+7-10% APU-only prose decode); 32768 on Hy4 Flash (+3% on table-like text, neutral on technical prose). 0 = full head. |
| `--checkpoint-min-new N` | `LLAMA_ARG_CHECKPOINT_MIN_NEW` | see `--help` | Skip the checkpoint (and the prompt split) at the last user message unless at least N new tokens follow it, so a short chat turn runs as one batch with one checkpoint. Models that use context checkpoints only. |

Either form works. `--prefill-lanes` and `--qsa-chunk-mb` set their environment variable for the library, so the
startup line shows them; the two draft settings and `--checkpoint-min-new` are parameters of the server and are not
on that line.

| Environment | Default | What |
|---|---|---|
| `LLAMA_ASYNC_INPUTS=1` | on for local GPU contexts | Stream-ordered host input copies without the second lane (GLM-5.3 over RPC: its sparse-attention pool inputs are read by dozens of splits per token). `=0` disables. `--spec-type draft-dfly2` sets `0` unless the variable is set: the device tap rows are copied on the target's stream and stayed stale with the async copies (acceptance `0.83 -> 0.03`). |
| `GGML_RPC_COMPOSITE=1` | off | A multi-device `rpc-server` schedules its half of the graph itself ([multi-machine.md](multi-machine.md)). Set on the client (the server needs nothing). |
| `LLAMA_UBATCH_TAPER=N` | 0 | Shape the first and last ubatches of a prompt so a pipeline fills sooner: 1 = half a ubatch first and an equal final pair, 2 = equal final pair only, 3 = partial first ubatch. |
| `LLAMA_MTP_EARLY_MIN=N` | 256 | The MTP draft ingests a prompt per target ubatch, inside the target's prefill, for prompts of at least N tokens. 0 = after the prefill, as upstream. |
| `LLAMA_MTP_DRAFT_TOPK=N` | 20 | Top-k candidates kept per MTP draft step (backend and CPU draft sampler; matches `--top-k 20` under rejection sampling). |
| `LLAMA_MTP_P_CUM=F` | 0 | Cumulative top-1 confidence threshold for early-stopping MTP drafts (`0` = off; e.g. `0.50` stops once `prod(p_top1) < 0.50`). |
| `LLAMA_MTP_P_CUM_PRE=0` | on | With `LLAMA_MTP_P_CUM`, keep the token that crossed the threshold and stop further drafting (`0` = discard it as well). |
| `LLAMA_MOE_CACHE_DIRECT_IO=0/1` | auto | Override direct I/O (`O_DIRECT`) expert streaming for `--moe-cache-mib` when mmap'd host experts exceed `1.2×` available RAM (`0` = stay on mmap, `1` = force direct I/O; see [docs/moe-cache.md](../docs/moe-cache.md)). |
| `LLAMA_SHARE_COMPUTE_BUFFERS=0` | on | Share target compute buffers with draft contexts (MTP/DFlash/Eagle3/draft) when both use the same devices and neither uses pipeline parallelism or MoE-cache scratch borrowing (`0` = separate buffers). |
| `GGML_CUDA_ALLOW_MIXED_GENERATIONS=1` | off | Run with discrete GPUs of different generations visible (refused by default: untested). |
| `LLAMA_FUSED_TOP_K_MASK=1` | on | Build the sparse-attention mask for Hy4 Flash's pooled indexer in one `TOP_K_MASK` op (a copy of the mask cells of the live picks, instead of `fill` + `get_rows` + `set_rows` + `add`). Disabled automatically if the op lands on a different device than the layer; `=0` restores the expanded-cells path. Only used on dense-mask paths, so it is a no-op when the MLA64 compact cell list is active. |
| `LLAMA_DFLY2_DEVICE_TAPS=1` | off | DFly2 drafts from the target's taps on the device (stream-ordered row copies) instead of reading them back to the host; disabled for the AC head. |

## Kill switches

Each row turns off one change that is on by default, to compare against upstream's path or to isolate a problem.
The tables of [HALO-HYBRID.md](../HALO-HYBRID.md#changes-on-by-default) say what each change does and what it gained.

### Scheduler and copies

| Switch | What it turns off |
|---|---|
| `GGML_SCHED_NO_EVENTS=1` | GPU-side event waits at split boundaries between local GPUs (back to host synchronizes) |
| `GGML_SCHED_IGPU_EVENTS=0` | the same events for an integrated GPU (the APU); an `rpc-server` sets 0 itself |
| `GGML_SCHED_NO_COPY_BATCH=1` | one event for all eager copies of a consumer split (one record/wait pair per copy instead) |
| `GGML_SCHED_NO_EAGER_PRODUCER_ALLOC=1` | allocating eager copies at their producer's position (back to the consumer's) |
| `GGML_SCHED_NO_INPUT_ORDER=1` | sending a remote split's host inputs before the tensors produced by earlier splits |
| `GGML_SCHED_NO_VIEW_ROUTE=1` | copying a crossing tensor once and reading its views from the copy (one copy per view instead) |
| `GGML_SCHED_OVERLAP_CUT=0` | cutting a split where it consumes the previous split's output, so the head overlaps it (a number: the fewest nodes before the cut, default 4) |
| `GGML_SCHED_PAIR_HAZARD=0` | interleaving lane pairs whose split names differ but have no cache hazards (the name guard alone decides) |
| `GGML_CUDA_NO_PEER_COPY_BATCH=1` | one peer-copy kernel for a consumer's small cross-device inputs |
| `LLAMA_REMOTE_FETCH=0` | fetching remote boundary tensors without draining the remote's queue (two-host pipeline) |
| `LLAMA_LANES_SMALL_EAGER=0` | eager copies for decode-size batches without a remote device (default: on without a remote, off with one) |
| `LLAMA_MTP_INGEST_DEFER=0` | running the MTP draft's ingest behind the next lane pair instead of between pairs |
| `LLAMA_PREFETCH_HINT=0` | telling the memory module which tokens come next, so the next ubatch's inputs start early |
| `GGML_RPC_NO_GRAPH_SLOTS=1` | a second graph slot on the `rpc-server` for small graphs, so a decode step's two graphs both stay cached |

### Matrix-vector products (decode)

| Switch | What it turns off |
|---|---|
| `GGML_CUDA_MMVQ_NO_WIDE=1` | 8-warp blocks for 2-8 columns on RDNA4 (2-4 on RDNA3) and RDNA4's two-rows-a-wave launch at 5-8 columns (back to one wave per row) |
| `GGML_CUDA_NO_R4_MMQ_VERIFY=1` | MMQ for q8_0 matrices of 4096+ rows at 5-8 columns on RDNA4 (back to the vector kernel) |
| `GGML_CUDA_MMVQ_NO_SMALLK=1` | the small-K rows-per-block GEMV mode on RDNA4 (upstream disables it on RDNA) |
| `GGML_CUDA_MMVQ_NO_TALL=1` | the launch that steps clear of gfx1201's / gfx1101's wave-slot dispatch cliff |
| `GGML_CUDA_MMVQ_GROUPED=0` | reading each distinct expert once per verify batch (back to one pass per token-expert pair) |
| `GGML_CUDA_NO_MMVQ_GROUP=1` | grouping GEMVs that read the same activation (one quantize for the group), and the hoist below |
| `GGML_CUDA_NO_GEMV_GROUP=1` | the one-launch kernel for such a group (back to one launch per matrix) |
| `GGML_CUDA_NO_GEMV_HOIST=1` | moving such GEMVs next to each other in the graph so they group |
| `GGML_CUDA_NO_GEMV_PAIR=1` | gate, up and GLU as one member of such a group |
| `GGML_CUDA_MMVQ_FUSE_N1=1` | the fused gate/up/GLU GEMV at 2-4 columns (upstream fuses at 1 column only) |
| `GGML_CUDA_NO_MMVF_SWAP=1` | thin f32 matrices at prefill widths as a swapped GEMV plus a transpose |
| `GGML_CUDA_MMVF_NO_CLIFF=1` | stepping f32 GEMV blocks clear of the gfx1201 dispatch cliff |
| `GGML_CUDA_NO_MOE_TAIL=1` | the MoE tail at decode in one launch (expert down projections, router weighting, shared expert, residual) |
| `GGML_CUDA_NO_Q8_SIDE=1` | q8_1 copies written by fused producers for the GEMVs after them |
| `GGML_CUDA_NO_MMQ_SIDE=1` | the same for MMQ consumers |
| `GGML_CUDA_NO_TOPK_SMALL=1` | the single-block top-k for short rows on HIP (the DSA indexer's pool selection at decode) |
| `GGML_CUDA_QSA_TK_REG=0` | the register variant of the QSA cell top-k (back to one row per block) |

### Matrix-matrix products (prefill)

| Switch | What it turns off |
|---|---|
| `GGML_CUDA_Q8_WMMA=0` | dense q8_0 GEMMs on WMMA with weights dequantized once per K tile (on by default on RDNA3 and RDNA4) |
| `GGML_CUDA_Q8_WMMA_NARROW=0` | 32x128 WMMA tiles for q8_0 weights of at most 640 rows on RDNA3 (Qwen3.8 hc down projection, the shared expert) |
| `GGML_CUDA_NO_HC_MIX_GEMM=1` | the qwen4exp hc up projection with the hc mix as its WMMA epilogue (RDNA3) |
| `GGML_CUDA_NO_F16_SIDE=0` | producer-written f16 copies (off by default; each WMMA GEMM rounds f32 itself) |
| `GGML_CUDA_KQ_WMMA=0` | q4_K / q5_K / q6_K GEMMs on WMMA (RDNA3 and RDNA4) |
| `GGML_CUDA_BF16_WMMA=0` | native bf16 WMMA GEMMs on RDNA4 (back to rocBLAS) |
| `GGML_CUDA_MMID_F16=0` | the f16 routed expert GEMM (on by default for every eligible RDNA3 shape; `llama-server` turns it off for `--spec-type draft-dfly2`, whose acceptance drops `0.832 -> 0.763` on it) |
| `GGML_CUDA_MMID_F16_PAIR=0` | gate and up of the f16 expert GEMM as one paired kernel with the GLU in its epilogue |
| `GGML_CUDA_MMID_F16_NO_COMPACT_ACT=1` | compacting the f16 expert GEMM's activations into contiguous per-expert buckets (back to indirect gather) |
| `GGML_CUDA_MMID_F16_NO_FUSE_REDUCE=1` | fusing the trailing MoE weighted sum into the f16 down-projection epilogue |
| `GGML_CUDA_NO_MMID_F16_SKIP_CPY=1` | feeding the cross-device f16 buffer straight into the f16 expert GEMM (back to the f16 -> f32 CPY + f32 -> f16 prepass) |
| `GGML_CUDA_MMQ_GATEUP=0` | sharing gate/up's quantize and expert sort (1) and the fused gate+up+GLU MMQ kernel (2, default) |
| `GGML_CUDA_MMQ_MOE_TILE_LIST=0` | the compact list of non-empty expert tiles (back to launching empty blocks) |
| `GGML_CUDA_MMQ_SUBTILE_SKIP=0` | skipping 16-column subtiles past the last token |
| `GGML_CUDA_MMQ_KTAIL_SKIP=0` | skipping the half K iteration that lies past the end of K |
| `GGML_CUDA_NO_F32_TILE=1` | the tiled f32 GEMM for the MoE router shape (back to rocBLAS) |
| `LLAMA_MOE_F16_CROSS=0` | sending the expert input across devices as f16 where the f16 expert GEMM takes it |

### Attention and the KV cache

| Switch | What it turns off |
|---|---|
| `GGML_CUDA_FA_NO_SPARSE=1` | the sparse flash-attention walk on RDNA for top-k-selected attention (GLM-5.3 DSA, D=512) |
| `GGML_CUDA_FA_SPARSE_D256=0` | the same for Qwen3.8's QSA layers (D=256) at prefill widths |
| `GGML_CUDA_FA_GQA12=0` | the RDNA3/RDNA4 QSA prefill attention kernel with 4 queries x 12 heads per block (back to the MMA kernel's 16 x 4 union walk) |
| `GGML_CUDA_FA_GQA12_R4=0` | the RDNA4 path of `GGML_CUDA_FA_GQA12` |
| `GGML_CUDA_NO_FA_GATE_FUSE=1` | the qwen4exp attention output gate in that kernel's epilogue |
| `GGML_CUDA_FA_SPARSE_PAIRS=0` | two queries sharing one gathered tile at prefill |
| `GGML_CUDA_FA_NCOLS16=0` | 16 heads of one query per tile for one-query-per-sequence batches (back to 8) |
| `GGML_CUDA_FA_TILE_SPARSE=0` | the sparse walk in the tile kernel (RDNA2, RDNA3.5, RDNA4) |
| `LLAMA_QSA_SPARSE_FA=0` | passing the per-query bound to flash attention (back to the dense walk under a mask) |
| `LLAMA_QSA_HEAD_SUM=0` | the indexer's relu + head sum + bias as one op |
| `LLAMA_QSA_BLOCK_TOPK=0` | the block-level top-k of the QSA indexer |
| `LLAMA_QSA_SHARED=0` | per-sequence QSA groups in a shared (`-kvu`) pool |
| `LLAMA_QSA_BLK_CACHE=0` | the block-key cache |
| `LLAMA_QSA_INPUT_FAST=0` | the O(n_kv) QSA input fill for the decode layout |
| `GGML_CUDA_NO_QSA_SCORE=1` | the fused QSA indexer block scoring kernels (decode and prefill) |
| `GGML_CUDA_NO_QSA_SCORE_WIDE=1` | the fused QSA indexer block scoring at prefill widths only (score MUL_MAT + head sum in one f32 kernel) |
| `LLAMA_NO_MASK_DEVICE=1` | building attention masks on the device (back to uploading them) |
| `LLAMA_FUSED_LID_DISABLE=1` | the fused lightning-indexer op of the DSA layers (it sums heads in another order, so near-tied top-k picks can differ) |
| `LLAMA_KV_NO_WINDOW=1` | the per-sequence KV window of a unified (`-kvu`) cache |
| `LLAMA_KV_NO_SPANS=1` | per-sequence spans in that window (each sequence's attention covers only its own cells) |
| `LLAMA_KV_NO_MOVE=1` | moving cells to make a sequence's cells contiguous |
| `LLAMA_MTP_NO_WINDOW=1` | the KV window for the qwen4exp MTP head |

### Gated DeltaNet / KDA

| Switch | What it turns off |
|---|---|
| `GGML_CUDA_GDN_BF16=0` | the bf16 WMMA chunked GDN prefill on RDNA3/RDNA4 (back to the fp32 chunked path) |
| `GGML_CUDA_NO_GDN_CHUNKED=1` | the chunked GDN prefill altogether (back to the token loop) |
| `GGML_CUDA_NO_GDN_CONV_FRONT=1` | the qwen4exp GDN conv front as one launch at decode |
| `GGML_CUDA_NO_GDN_CONV_FRONT_LONG=1` | the same conv front at prefill widths (the graph reordering and allocation dependencies stay: the baseline for an exactness check) |
| `GGML_CUDA_NO_GDN_CONV_QK_SKIP=1` | the prefill conv front also writes the Q/K heads' SiLU output, which only its fused L2 norm reads (the baseline for an exactness check) |
| `GGML_CUDA_NO_GDN_CONV_GEMM=1` | the prefill conv front as the qkv projection's GEMM epilogue on RDNA3 (x is then written only at the GEMM tiles' edges; off: the separate conv front kernel) |
| `GGML_CUDA_NO_GDN_HEAD_MAJOR=1` | the prefill conv front writes q/k (the l2 output) and v (the SiLU output) in the plain token-major layout instead of head-major for the recurrence on RDNA3 (token strides that are multiples of 4 KiB cost the gfx11 bf16 scan ~25% and kkt ~65%) |
| `GGML_CUDA_NO_PLE_CONV=1` | qwen4exp's PLE conv (per-tap transposed copies, multiplies, the add chain, SiLU and a copy) as the separate graph ops instead of one launch (the baseline for an exactness check) |
| `GGML_CUDA_NO_QSA_MASK=1` | qwen4exp's sparse attention mask (fill with -inf, scatter zeros at the top-k cells, add the KQ mask) as the separate graph ops instead of one launch (the baseline for an exactness check) |
| `GGML_CUDA_NO_QSA_MASK_LISTS=1` | write qwen4exp's sparse attention mask even when the RDNA3 QSA attention kernel is its only reader (by default that kernel builds its key lists from the top-k indices and reads the KQ mask, and the 1 GiB-per-layer mask at 128K is never written) |
| `GGML_CUDA_NO_NORM_MROPE=1` | the attention Q/K RMS norm, its weight and the mrope / imrope rotation as separate launches instead of one (the baseline for an exactness check) |
| `GGML_CUDA_NO_NORM_ROPE_WARP=1` | the fused norm + rope with one block per row instead of one warp per row (rows of up to 512 columns) |
| `GGML_CUDA_NO_BF16_SIDE=1` | each bf16 cuBLAS GEMM converts its f32 input itself instead of reusing the previous GEMM's bf16 copy of the same input (qwen4exp's indexer q and k projections) |
| `GGML_CUDA_NO_GDN_OUT_FUSE=1` | the GDN output RMS norm, weight and sigmoid gate as one launch at prefill |
| `GGML_CUDA_NO_KDA_CONV_L2=1` | conv + SiLU + Q/K l2 norms as one launch at decode |
| `GGML_CUDA_NO_KDA_CONV_ROWS=1` | the KDA conv-input assembly (concats and state copies) as one launch at decode |
| `GGML_CUDA_NO_KDA_GATE_PROLOGUE=1` | the gate GEMV with its sigmoid prologue as one launch |
| `GGML_CUDA_NO_KDA_STATE_GATHER=1` | reading recurrent states in place instead of a get_rows copy |
| `GGML_CUDA_NO_CONCAT_ROWS=1` | the row kernel for few-column concats (the conv-state concat) |

### Model graphs and fusions

| Switch | What it turns off |
|---|---|
| `LLAMA_GLM5_NEXT_UPSTREAM=1` | loading a `glm5-next` GLM-5.3 GGUF (upstream's converter, unsloth's files since 2026-10-05) as this tree's `glm5next`; upstream's graph has no MTP |
| `LLAMA_NO_GRAPH_FUSE=1` | graph shortcuts in the model builders (the identity recurrent-state gather as a view, one l2_norm over q and k) |
| `LLAMA_NO_HC_MIX=1` | the hyper-connection prologue as one op (DeepSeek-V4 style models) |
| `GGML_CUDA_NO_HC_FUSE=1` | the qwen4exp hyper-connection mix/combine, gate chains and MoE weighted sum fused by pattern |
| `GGML_CUDA_NO_HC_NORM_FUSE=1` | hc_post + rms_norm as one launch |
| `GGML_CUDA_NO_HC_POST_FUSE=1` | only the hc_post part of that fusion |
| `GGML_CUDA_NO_HC_BOUNDARY=1` | the qwen4exp hc boundary (=1 both halves, =2 only the fused combine + norm kernel) |
| `GGML_CUDA_NO_HC_INJECT_FUSE=1` | the next mix's inject projection inside the hc boundary kernel at prefill (RDNA3) |
| `GGML_CUDA_NO_HC_MOE_FUSE=1` | the MoE layer's routed sum and gated shared expert inside the hc boundary kernel at prefill (RDNA3; =1 also the graph reorder, =2 only the kernel) |
| `GGML_CUDA_NO_HC_XN16=1` | the hc boundary's f16 copy of the normed streams for the hc down GEMM, and with it the unwritten f32 copy below (RDNA3 prefill) |
| `GGML_CUDA_NO_HC_XN_LAZY=1` | the hc boundary writes the normed streams in f32 again instead of leaving them to the mix epilogue to rebuild (RDNA3 prefill) |
| `GGML_CUDA_NO_F32_TILE_PAIR=1` | two thin f32 projections of the same activations (qwen4exp ssm_beta + ssm_alpha) as one f32 tile launch at prefill (AMD) |
| `GGML_CUDA_NO_F16_ONLY=1` | the GDN output norm+gate writes its f32 result again instead of only the f16 copy its ssm_out GEMM reads (that GEMM then runs inside the fusion; RDNA prefill) |
| `GGML_CUDA_NO_MMQ_ONLY=1` | the GDN output norm+gate writes its f32 result again instead of only the q8_1 MMQ copy its ssm_out GEMM reads (RDNA4 prefill) |
| `GGML_CUDA_NO_HC_MIX_F16=1` | the hc up GEMM's mix epilogue writes no f16 copy of the mixed rows (the next GEMMs convert them themselves again; RDNA3 prefill) |
| `GGML_CUDA_NO_HC_MIX_SPLIT=1` | the multi-block hc mix kernel (back to one block per token) |
| `GGML_CUDA_NO_EWCHAIN=1` | generic element-wise chain fusion |
| `GGML_CUDA_NO_KPOOL_COMPRESS=1` | the GLM-5.3 indexer pool compressor as one launch |
| `GGML_CUDA_NO_MLA_V_PERMUTE=1` | the MLA attention tail's GEMV writing the permuted layout directly |
| `LLAMA_PLE_GET_ROWS=1` | the host-side gather of Qwen3.8's per-layer embeddings (back to a get_rows split) |
| `LLAMA_PLE_PREFETCH=0` | starting that gather early for the next ubatch |

### Speculative decoding and the server

| Switch | What it turns off |
|---|---|
| `LLAMA_SPEC_RS=0` | lossless rejection sampling of drafts for sampled (T > 0) requests (back to comparing tokens) |
| `LLAMA_MTP_INGEST_FULL=1` | the K/V-only draft ingest (back to full attention for ingest batches) |
| `LLAMA_SERVER_SLOT_CONTIG=0` | choosing idle slots that keep the busy ones contiguous (back to similarity / LRU) |
| `LLAMA_DFLASH_SWA_BIDIR=1` | causal sliding-window layers in the DFlash drafter (back to all-bidirectional) |
| `LLAMA_TAIL_CKPT=2` | the single tail checkpoint under the prefill lanes (restores the second one) |
| `LLAMA_CKPT_MIN_PREFIX=N` (default 128) | the user-message prompt split after a prefix of fewer than N tokens (0 = always split, as before) |

## Tunables

| Switch | Default | What |
|---|---|---|
| `GGML_SCHED_OVERLAP_CUT_BACKEND` | 0 | the backend whose splits the overlap cut applies to (0 = the card) |
| `GGML_CUDA_MAX_GRAPHS` | 1024 | HIP/CUDA graph instances cached per device (at least 1) |
| `GGML_CUDA_KERNEL_COPY_MAX` | 262144 | largest copy (bytes) the batched peer-copy kernel takes |
| `GGML_CUDA_FA_MMA256_MIN` | 64 | columns from which D=256 attention takes the MMA kernel (-1 = never) |
| `GGML_CUDA_FA_MMA512_MIN` | 8 | the same for D=512 |
| `GGML_CUDA_FA_SPARSE_MIN_RATIO` | 3 (RDNA4), 5 (other) | cache / selection ratio from which the D=512 sparse walk is used at prefill |
| `GGML_CUDA_FA_SPARSE_D256_MIN_RATIO` | 4 | the same for D=256 |
| `GGML_CUDA_FA_SPARSE_HEADS` | 32 | heads of one query per sparse tile (16 = the older tiles) |
| `GGML_CUDA_FA_SPARSE_NCOLS1` | 16 | queries per D=256 sparse tile (8 = 32-column tiles) |
| `GGML_CUDA_FA_TILE_SPARSE_COLS` | 32 | columns per sparse tile (576/512 uses 16) |
| `GGML_CUDA_FA_TILE_SPARSE_MIN_RATIO` | 3 | ratio from which the tile sparse walk is used |
| `GGML_CUDA_GDN_CHUNK_MIN` | 64 | fewest tokens for the chunked GDN path |
| `GGML_CUDA_GEMV_GROUP_MINROWS` | 512 | fewest total rows for a GEMV group (smaller groups run per matrix) |
| `GGML_CUDA_GEMV_GROUP_F32ROWS` | 0 | fewest rows of an f32 member of a GEMV group |
| `GGML_CUDA_MMID_F16_MIN` | 64 | fewest tokens for the f16 expert GEMM |
| `GGML_CUDA_MMID_F16_BN` | 0 (auto) | override the f16 expert GEMM column tile width (`16`, `32`, `48`, `64`, `80`, `96`, `112`; `0` picks by mean rows/expert) |
| `GGML_CUDA_MMID_HIST_MIN` | 1 | fewest tokens for the expert histogram kernel (0 = off) |
| `GGML_CUDA_MMID_WIDE_MIN` | 512 | fewest tokens for the wide expert-sort kernel (0 = off) |
| `GGML_CUDA_MMID_MMVQ_MAX_RDNA3` | 0 (built-in table) | cap the expert GEMV path at N tokens for the k-quants on RDNA3 (lowering only) |
| `GGML_CUDA_MMID_MMVQ_MAX_RDNA4` | 0 (built-in table) | the same on RDNA4 |
| `GGML_CUDA_MMQ_GATEUP_MIN_J` | 24 (RDNA3.5), 8 | smallest column tile of the fused gate+up MMQ kernel |
| `GGML_CUDA_MMQ_MOE_J_FACTOR` | 1.0 (float) | size the MoE column tile for this many times the expected tokens per expert (0 = the whole ubatch) |
| `GGML_CUDA_MOE_TAIL_ROWS` | 0 (built-in) | rows per wave of the MoE tail kernel: 1, 2, 4 or 8 |
| `GGML_CUDA_Q8_WMMA_PREPASS_MIN` | 1048576 | M x K above which the q8_0 WMMA GEMM converts the activations to f16 first |
| `LLAMA_KQ_MASK_THREADS` | 8 | host threads that fill a large attention mask |
| `LLAMA_KQ_MASK_MIN_CELLS` | 4194304 | mask size from which those threads are used |
| `LLAMA_LANES_SPLIT_MIN` | 1024 | batches between this and 2 x `-ub` tokens are split into two ubatches so both lanes work (0 = off) |
| `LLAMA_LANES_SPLIT_FRAC` | 0.55 (float, 0.1-0.9) | the first ubatch's share of such a split |
| `LLAMA_PIPELINE_MIN_TOKENS` | 32 | smallest ubatch the two-host rolling pipeline takes |
| `LLAMA_MTP_EH_PROJ_2D_MIN` | 256 | ingest batches of at least this many tokens take one 2D GEMM for the draft's eh projection (0 = never) |
| `LLAMA_PLE_THREADS` | 8 | host threads for the per-layer embedding gather |
| `LLAMA_QSA_GATHER` | 16384 (card), 24576 (APU) | context from which QSA decode gathers the selected cells instead of a dense walk (0 = never) |
| `LLAMA_DFLASH_PMIN_FROM` | 4 | the DFlash `--spec-draft-p-min` cut applies from this block position on |
| `LLAMA_CKPT_GEN_STEP` | 512 | generated tokens between two context checkpoints on a slot |
| `LLAMA_HY4_KV_STREAM` | off | opt-in: keep the first `LLAMA_HY4_KV_CARD` MLA cells on the card, mirror every row to pinned host memory and gather a batch's picked cells past the prefix per ubatch |
| `LLAMA_HY4_KV_CARD` | 524288 | cells of the DSA cache kept on the card under `LLAMA_HY4_KV_STREAM` |
| `LLAMA_HY4_KV_UNION_MAX` | 16384 | cells gathered per batch for a streamed DSA cache; a batch whose union is larger reads the host rows directly |

## Experiments

Measured, kept for comparison, off by default. They may be removed.

| Switch | What |
|---|---|
| `GGML_CUDA_MMVQ_BIG_WIDE=1` | keep the wide GEMV launch for matrices of 2^25 weights and more |
| `GGML_CUDA_MOE_WR_COLS=1` | the column-wise MoE weighted-reduction kernel |
| `GGML_CUDA_MMQ_GATEUP_DECODE=1` | the fused gate+up MMQ kernel at verify widths too |
| `GGML_SCHED_PAIR_LOCKSTEP=1` | with a remote backend, run the two lanes in lockstep instead of one through its remote split first |
| `LLAMA_LAYER_EXPAND=1` | expand each GLM-5.3 layer's output early (two-host split shape) |
| `LLAMA_MTP_EH_PROJ_2D=1` | the 2D eh projection for every draft batch |
| `LLAMA_QSA_ALWAYS_SCORE=1` | compute the QSA block scores even when the window fits the top-k |
| `LLAMA_PREFILL_LANES_RPC=1` | with a remote device, the older pair schedule instead of the rolling pipeline |
| `GGML_CUDA_FA_MLA64=1` | the Hy4 Flash 576/512 attention as one block per query (rocWMMA on RDNA4; native WMMA, the compact DSA cell list and single-query dense sliding-window calls on RDNA3.5), on by default on RDNA4 and RDNA3.5 (RDNA3 remains opt-in with `=1`); `=0` restores the tile kernel and dense masks. A key tile whose mask entries are all -inf is skipped, which cuts the sliding-window layers' walk from the window plus ubatch to the window |
| `GGML_CUDA_NO_HY4_ATTN_TAIL=1` | disables the fused Hy4 attention tail (wv_b + sigmoid gate + binary16 output) and its F16 attention side output |

## Diagnostics

They log at the library's INFO level, which `llama-server` and `llama-cli` show with `-lv 4`; the op timer
(`GGML_CUDA_TIME_OPS`) prints to stderr directly.

| Switch | What |
|---|---|
| `GGML_CUDA_TIME_OPS=1` | per-op GPU time table; needs `GGML_CUDA_DISABLE_GRAPHS=1` |
| `GGML_CUDA_TIME_OPS_EVERY=N` | graphs between two tables (200) |
| `GGML_CUDA_TIME_OPS_TOP=N` | rows per table (40) |
| `GGML_CUDA_TIME_OPS_NAMES=1` | split the table's rows by weight name |
| `GGML_CUDA_DUMP_GRAPH=N` | print the N-th graph's node list once |
| `GGML_CUDA_GRAPH_STATS=N` | every N graphs, how many were replayed, captured or run directly |
| `GGML_CUDA_FA_UNION_STATS=1` | sparse attention: mean / max union length per call (with `GGML_CUDA_DISABLE_GRAPHS=1`) |
| `GGML_CUDA_GEMV_GROUPS=1` | report GEMVs that share an activation but run separately |
| `GGML_CUDA_MMVQ_DEBUG=1` | the GEMV planner's launch decisions |
| `GGML_SCHED_TRACE_WAITS=1` | per graph, the scheduler's host-blocking points and submit time |
| `GGML_SCHED_TRACE_SPLITS=N` | the split structure of the first N large graphs |
| `GGML_SCHED_TIME=1` | split and allocation time of graphs that take over 1 ms |
| `GGML_SCHED_PAIR_DEBUG=1` | the cache hazards of every lane pair (2 adds a self-test; the test suites use it) |
| `GGML_SCHED_ZERO_BUFFERS=1` | zero the compute buffers after every allocation (2: the remote ones too); a changed result means a read before a write |
| `LLAMA_LANES_DEBUG=1` | per prefill pair: tokens, splits, wall time (2-4 add detail) |
| `LLAMA_KQ_MASK_VERIFY=1` | fill every mask on one thread as well and abort if the threaded fill differs |
| `LLAMA_QSA_LAYOUT_CHECK=1` | verify every cell of the shared-pool QSA layout |
| `GGML_CUDA_HC_MIX_GEMM_DEBUG=1` | why a hc up projection did not take the fused WMMA mix |
| `LLAMA_LOOKUP_TRACE=1` | every prompt-lookup copy: position, match length, accepted tokens |
| `LLAMA_MTP_DV_TRACE=1` | per request, MTP drafts on the draft vocabulary vs the full head |
| `LLAMA_MOE_CACHE_TRACE=path` | write selected MoE experts per lookup to `path` for offline cache simulation (`scripts/moe-cache-tune.py`) |
| `GGML_RPC_SEND_TRACE=1` | phase timing of bulk RPC sends (8 MiB and more) |
| `GGML_CUDA_TIME_SPLITS=N` | per graph compute: busy time and gaps per device stream, the largest gaps named; N = every N-th graph, negative = also log every split |
| `GGML_CUDA_TIME_OPS_SPLIT=1` | tag the op table's rows with the split's first node |
| `GGML_CUDA_GRAPH_STATS_REASON=1` | with `GGML_CUDA_GRAPH_STATS`, why each graph was not replayed |
| `GGML_SCHED_RESERVE_LOG=1` | log every gallocr reserve and the graph that caused it |
| `GGML_GALLOCR_DEBUG_PLAN=N` | why each cached layout did not serve a graph (`2` = the reason per plan) |
| `LLAMA_SPEC_BREAKDOWN=1` | per request, the speculative loop's time by phase (sync, draft, tap, submit) |

## Unsafe diagnostic switches

Each restores a behaviour that produced wrong output or a crash, and logs a warning when set. Use them only to
reproduce the original problem.

| Switch | What it re-opens |
|---|---|
| `GGML_SCHED_NO_OUTPUT_EVENTS=1` | the next graph can overwrite output tensors whose reads are still in flight (MTP drafts with several sequences) |
| `GGML_SCHED_NO_EAGER_FENCE=1` | eager copies onto the APU can overwrite memory its pending output reads still use |
| `GGML_RPC_NO_SUPPORTS_OP=1` | assumes the `rpc-server` supports every op, so an op its kernels cannot run aborts the server |
| `GGML_SCHED_IGPU_EVENTS=1` on an `rpc-server` | the APU split events that faulted the server's scheduler (GLM-5.3 two-host, 2026-09-28) |
| `GGML_CUDA_GDN_PERTURB=x` (float) | scales every GDN output by 1 + x to measure the KLD noise floor; output is wrong on purpose |

## Adding a switch

A new switch needs, in the same commit: a row on this page (the `tests/halo` base suite fails on a name the code
reads but this page does not list), a default, and a read through `ggml_env_flag` / `ggml_env_int` /
`ggml_env_float` (`ggml/include/ggml-env.h`) cached in a function-local static. Names:

- `GGML_<BACKEND>_NO_<FEATURE>=1` turns off a default-on feature; `LLAMA_NO_<FEATURE>` / `LLAMA_<FEATURE>=0` in libllama.
- `<PREFIX>_<FEATURE>_<PARAM>=N` tunes one; say the unit (tokens, MiB, columns, a ratio).
- `*_DEBUG`, `*_TRACE`, `*_STATS`, `*_CHECK`, `*_VERIFY` are diagnostics; they only log or abort.
- An experiment that loses its measurement is deleted, not left switched off; one that is kept gets a dated
  "measured, kept" line in its comment and a row under Experiments.
- A per-device default is resolved per call, not cached in the static (the static holds only the environment value).
