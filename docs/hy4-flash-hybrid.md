# Hy4 Flash hybrid placement

Hy4 Flash (`general.architecture = hy_v4_flash`) runs across Strix Halo and R9700.

- `ROCm0` (R9700, gfx1201): trunk, attention, KV cache, output head.
- `ROCm1` (Radeon 8060S, gfx1151): routed experts.
- Engram tables stay in host page cache. Do not pin `per_layer_token_embd`.

## Serve

```sh
export MAYA=/path/to/Hy4-Flash-Maya-L-IQ4_XS-00001-of-00002.gguf

LLAMA_PLE_THREADS=16 LLAMA_LANES_SPLIT_MIN=640 \
llama-server --host 0.0.0.0 --port 8080 --jinja \
  -m "$MAYA" \
  -dev ROCm0,ROCm1 -ts 1,0 --fit off -ngl 999 -fa on \
  -devd ROCm0 -ngld 999 -np 1 \
  -ot '\.([5-9]|[1234][0-9])\..*exps=ROCm1' \
  --prefill-lanes 2 -c 524288 -b 2048 -ub 1024
```

`-ot` puts the routed experts on ROCm1. Block 0 is dense, so the four card
expert layers are blocks 1-4.

The Hy4 graph uses pooled indexer keys and one KV stream. With `-np > 1` the
context forces a unified KV cache. Maya-L omits `mrope_section`; the loader
falls back to the reference `[12, 10, 10]`.

## Prefill

Use two prefill lanes. The second scheduler has its own compute buffers, so the
host can prepare the next ubatch while the previous graph runs.

Set `LLAMA_PLE_THREADS=16` for the host-side Engram decode. Rows are deduped per
gather and cached in a 64 MiB decoded-row cache.

Set `LLAMA_LANES_SPLIT_MIN=640` so short batches also split across both lanes.

`-b` must be an even multiple of `-ub`. At `-ub 1024`, a pair reaches about
`1370` tok/s; a lone ubatch is much slower because it runs the serial card ->
APU -> card chain. Use `-b 2048 -ub 1024`.

`ggml_gallocr` keeps one layout per graph shape in the same buffers. The
context reserves the widest graph of each class per lane and cache state, so
the serve command reports `graph reallocs 0/0`.

## Correctness

Text-only greedy prompts match the upstream oracle with `-t 1 --seed 42`.
CPU and hybrid perplexity over the same 5K-token file are both `1.0341`.

The short greedy gates are:

- no-think: `9688ba26`
- predict-table: `c2e25f52`

## Decode and MTP

### MTP draft head

Maya ships the draft block as a separate BF16 GGUF with no vocabulary. Export
a draft-only file that borrows the target embeddings and output tensors:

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

