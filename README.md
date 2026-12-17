# llama-halo-hybrid - Strix Halo + dGPU

llama-halo-hybrid is designed to run larger (120B+) mixture-of-experts models on an AMD Strix Halo (and soon Gorgon Halo) with an added Radeon card as an accelerator. In many cases, this can dramatically improve prefill and decode speeds, such as on models like Qwen-3.8-flash-next, GLM-5.3-flash, and Hy4 Flash. The idea is that you can take an AMD GPU from most of the Navi Generations (2,3,4), and place dense parts of the model, KV, and some of the layers on the GPU and let the APU take the rest of the model. You can add the extra GPU through a PCIe extender (like on the framework desktop), Occulink, or a thunderbolt dock depending on which machine you have. This is not some custom inference engine that requires a custom quant to run. This is llama.cpp modified to run whatever you want, albeit mostly tuned for Qwen, GLM, and Hy4 Flash families. The tuning is done by adding updated kernels and fixes for the model architectures. It keeps llama.cpp's models and tools and remains completely open source; the AMD (ROCm/HIP) build is what this fork tests, while the other backends (CUDA, Vulkan) still compile but are untested here and may differ from upstream. Recent builds now perform better than DGX Spark running Qwen-3.8-flash-next and slightly better yet with the Swift-1.5 variant. Better performance at a lower cost: a Strix+GPU is $5k or less compared to the now $7k cost of 128GB DGX Spark.


Upfront/Note - if you are just using Strix Halo by itself, this is probably not the right tool. Check out Gufo (https://github.com/gufo-org/gufo), which looks very promising.
<p>
    Decode and Prefill Performance with Qwen-3.8-flash-next (Swift 1.5 fine tune) at Q4_K_XL with an R9700:
    <img src="halo-cookbook/8oct2026-perf-swift1.5-Q4_K_XL.png" alt="Decode and Prefill Performance with Qwen-3.8-flash-next (Swift 1.5 fine tune) at Q4_K_XL">
    <br/>
</p>

## Which configuration?

You can run this fork on Strix Halo alone (but again, look at gufo), with a Radeon card next to it (in a slot or a USB4 dock), or across two
boxes. Start with the [cookbook's getting-started page](halo-cookbook/README.md) (build, kernel setup, placement
rules, model prep); each row of the table below links to the page with that card's launch lines. The kernel and
scheduler changes behind them are in [HALO-HYBRID.md](HALO-HYBRID.md).

Build from source: upstream llama.cpp's releases, Docker images and llama.app (linked further down this README) do
not contain these changes.

<p>
<img src="halo-cookbook/build.jpeg" width="51%" alt="The build: Framework Strix Halo board with the R9700 on an x4 riser, Noctua on the APU, Seasonic PSU">
<img src="halo-cookbook/build-dual.jpeg" width="45%" alt="The dual setup: two Strix Halo boxes stacked in an open rack, each with an R9700, joined by a direct 100G cable">
</p>

| Hardware | Model it runs here | Status | Numbers |
|---|---|---|---|
| [+ R9700 or RX 9070 XT (RDNA4)](halo-cookbook/rdna4.md) | Qwen3.8-Flash-Next, Swift 1.5, Qwen3.5-122B, GLM-5.3-Flash (UD-Q2_K_XL) | production | 63 tok/s, ~2,300 tok/s prefill at 16K (Qwen3.8); GLM-5.3-Flash Q2 44 tok/s; 9070 XT (16 GB, simulated) 68 tok/s |
| [+ RX 7800 XT (RDNA3, 16 GB)](halo-cookbook/rdna3.md) | Qwen3.8-Flash-Next, GLM-5.3-Flash (UD-Q2_K_XL) | measured | 60 tok/s, 1,538 / 1,327 / 989 tok/s prefill at 7K / 28K / 113K |
| [+ Radeon Pro V620 (RDNA2, 32 GB)](halo-cookbook/rdna2.md) | Qwen3.8-Flash-Next, Swift 1.5, GLM-5.3-Flash (UD-Q2_K_XL) | measured | 58 tok/s, 1,517 / 1,324 / 1,023 tok/s prefill at 7K / 28K / 113K; needs `amdgpu.ras_enable=0` |
| [Any card in a USB4 / Thunderbolt dock](halo-cookbook/usb4-thunderbolt.md) | as the card's page | measured (RX 7800 XT) | same decode as a PCIe x4 slot; needs `thunderbolt.host_reset=false` |
| [Two Strix Halos over a 100G link](halo-cookbook/multi-machine.md) | GLM-5.3-Flash (200 GB) | last measured 2026-09-28 (an R9700 on each) | 896 tok/s prefill / 30 tok/s decode at 25.8K |


What that means:

- **With the card**, prefill is 1.5-1.6x the best APU-only engine and decode ~1.8x, and long context barely costs
  anything (63 -> 62 tok/s at 20K).
- **APU only**, decode is ahead of gufo and behind halogen; prefill is still 30-42% behind gufo, and the gap grows
  with context. What's left there is the hyper-connection memory traffic and the sparse-attention kernel itself.
- **Swift 1.5 with a q8_0 trunk** runs at the base model's speed within a few percent (and at ~3% lower perplexity
  than the fine-tune's published Q4_K_M).

The launch line for the Strix Halo + R9700 layout:

```
LLAMA_PREFILL_LANES=2 \
llama-server -m UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -dev ROCm0,ROCm1 -ts 1,0 --fit off -fa on -ngl 999 -c 40960 -b 5120 -ub 2560 -np 1 \
  -ot 'blk\.(1[1-9]|[2-4][0-9])\.ffn_(gate|up|down)_exps=ROCm1' \
  -md mtp-Qwen3.8-Flash-Next-shared-exps-q4k-head-q4_K.gguf -devd ROCm0 -ngld 999 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 0.0.0.0 --port 8080
```

`--host 0.0.0.0` makes the server reachable from your network with no authentication; add `--api-key` or bind to
`127.0.0.1` on a network you don't fully trust.

On the Strix Halo alone: `-dev ROCm0` (the iGPU when it's the only device), no `-ot`, `-b 4096 -ub 4096`, and the
same draft on the iGPU. The draft head gets its own q4_K output layer (commands in the [cookbook](halo-cookbook/README.md#draft-head-with-its-own-lm-head)).

Where the model lives: the weights sit in the R9700's VRAM (dense trunk, KV cache, experts of the first 11 layers,
the draft head) and in the APU's GTT (the rest of the experts, ~51 GB). The 26.8 GB n-gram / per-layer-embedding
table stays on the CPU side and is read through the page cache (lazy mode, the default): it is mapped, only the ~16
rows a token needs are read, and once touched those pages stay in host RAM, so nothing streams from disk in steady
state. Don't force a resident copy with `-ot per_layer_token_embd=CPU` / `-lzm off` - that adds a 26.8 GB anonymous
allocation for no speed, and on the Strix Halo alone it is the difference between ~39 GB and ~12 GB of free memory.

### Against a DGX Spark (2026-09-30)

The target: one Strix Halo + one R9700 should beat one NVIDIA DGX Spark (GB10, 128 GB, 273 GB/s) on the same model.
The reference is the fastest single-Spark result for Qwen3.8-Flash-Next that we know of
([tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark)
at commit 6ad1c8f, 2026-09-06: vLLM with NVIDIA's NVFP4 checkpoint, an MTP3 draft, 262K context). The Spark column
below is copied from that repo's README and result files, not measured by us. We ran **its own scripts** on our box:
`bench_categories.py` (40 prompts, 8 categories, T=0, thinking off) and `stress_prefill.py` (needle in a
repeated filler, cold).

Two changes to the scripts:
- **Prefix caching off (`cache_prompt: false`).** It matches the Spark's no-prefix-cache runs.
- **Thinking off in the prefill script.** Otherwise the model spends its 16-token answer budget thinking.

Token counts are matched: llama.cpp tokenizes the filler to 0.88x of vLLM's counts, so we ran it longer to hit the
Spark's 7,060 / 28,255 / 112,738 tokens.

Model: Qwen3.8-Flash-Next UD-Q4_K_XL (~4.8 bits per weight, against NVFP4's ~4.5), with the q4_K-head MTP draft.
Two numbers in a cell mean two runs; every other cell is a single run. The same preset's decode median varies by
about ±3 tok/s between sessions (65.5 to 69.6 over four sessions on the prefill preset). The concurrency-preset
prefill was measured before the fused head-sum op.

| | DGX Spark | Strix Halo + R9700, 128K (prefill preset) | Strix Halo + R9700, 128K (concurrency preset) | Strix Halo + R9700, 262K | Strix Halo alone, 128K |
|---|---|---|---|---|---|
| Decode median, 1 stream (tok/s) | 43.9 | 65.5 / 67.3 | 70.6 | 67.8 | 47.4 |
| Prose (tok/s) | 29.0 | 55.0 / 55.0 | 59.8 | 57.1 | 40.7 |
| Prefill 7K (tok/s) | 1,269 | 2,265 / 2,322 | 2,120 | 2,081 | 937 |
| Prefill 28K | 1,757 | 2,195 / 2,190 | 2,133 | 2,108 | 841 |
| Prefill 113K | 1,760 | 1,707 / 1,790 | 1,694 | 1,671 | 677 |
| Per stream at 2 / 4 / 6 streams | 33.4 / 26.4 / 21.7 | 41.8 / 31.1 / 20.2 | 48.1 / 32.2 / 21.5 | - | 27.5 / 15.9 / 14.4 |
| Quality auto-score | 0.88 | 0.85 | 0.82 | 0.82 | 0.88 |

Presets:
- **128K prefill preset:** all experts on the APU, `-ub 4096 -b 8192`.
- **128K concurrency preset:** experts 5-47 on the APU, `-ub 2560 -b 5120`.
- **262K:** experts 5-47 on the APU, `-ub 2560`, with `LLAMA_QSA_CHUNK_MB=256 LLAMA_SPEC_DRAFT_UB=512` (next section).

The table is at `--spec-draft-n-max 2`. With `--spec-draft-n-max 3` on the prefill preset (sampled MTP requests are
still capped at 2 drafts, `LLAMA_SPEC_NMAX_SAMPLED`), the per-prompt median on this bench rises from ~69.5 to ~74.9
tok/s (ABBA in one session). Short answers dominate that median; the token-weighted throughput barely moves (65.0 ->
65.8).

Swift 1.5 on the 128K prefill preset measured 2,382 / 2,178 / 1,752 prefill and 67.1 tok/s decode.

What that means:
- **Decode:** the card wins clearly, 1.5x the Spark single-stream and 2x on prose. Even the Strix Halo alone is ahead.
- **Prefill:** 1.7-1.8x at 7K and ~1.25x at 28K. At 113K it's a tie, between 1,707 and 1,790 across runs.
- **Several streams:** we win at 2 and 4 streams. At 6 streams the concurrency preset ties (21.5 against 21.7) and
  the prefill preset is 7% behind (20.2). Every extra token in a decode step touches ~1 GB of
  new experts, which is a memory-bandwidth wall the Spark shares.
- **Where the time goes at long context:** the card's sparse attention (a 16-query tile walks ~12K cells, 6x what
  one query needs) and the indexer's top-k. Those are the levers left.
- **Quality:** the auto-score misses are word-count limits in both setups. The quants differ, so compare the
  quality columns as indicative only.

### Long context: 256K on the Strix Halo + R9700

The model's full 256K window fits on the hybrid layout. The KV cache is small (~27 KiB per token, ~7 GB at 256K:
only 12 of the 48 layers are attention). What grows is the prefill scratch on the card, which scales with context x
ubatch. Since 2026-09-30 the QSA indexer builds that scratch in chunks.

At 256K, run the fast layout with a 256 MB chunk budget and a smaller draft ubatch:

```
LLAMA_PREFILL_LANES=2 LLAMA_QSA_CHUNK_MB=256 LLAMA_SPEC_DRAFT_UB=512 \
llama-server -m UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -dev ROCm0,ROCm1 -ts 1,0 --fit off -fa on -ngl 999 -c 262144 -b 5120 -ub 2560 -np 1 \
  -ot 'blk\.([5-9]|[1-4][0-9])\.ffn_(gate|up|down)_exps=ROCm1' \
  -md mtp-Qwen3.8-Flash-Next-shared-exps-q4k-head-q4_K.gguf -devd ROCm0 -ngld 999 \
  --spec-type draft-mtp --spec-draft-n-max 2
```

On the Spark needle prompts at 7K / 28K / 113K it measures 2,081 / 2,108 / 1,671 tok/s, with 67.8 tok/s decode.
The chunking applies to a single sequence's cache. Several slots don't need it: with `-np N` each slot's cache is
n_ctx/N. For example, `-np 2 -c 262144` starts unchunked (4.4 GB compute buffer) and measured 2,140 / 1,745 tok/s at
7K / 113K. The
earlier 256K recipe (`-ub 1024`) read 1,386 tok/s at 77K, 1,161 at 155K and 979 at 251K. Those numbers are from before
the chunking and top-k changes, and they're kept here for the record.

I kept going on tuning, and tried to reduce the number of kernel launches, which seemed to be holding back
performance. I wasn't hitting anywhere near the right numbers per the theoretical bandwidth for each device. The
kernel and scheduler changes that came out of that are listed in [HALO-HYBRID.md](HALO-HYBRID.md).

### Hy4 Flash

Hy4 Flash (`hy_v4_flash`) is supported on Strix Halo + R9700 and on Strix Halo
alone: text, vision, MTP, and opt-in DFly2. See
[docs/hy4-flash-hybrid.md](docs/hy4-flash-hybrid.md) for commands, placement,
flags, and measurements.

Headline numbers: hybrid with four expert layers on the card warms at about
`1,300` tok/s pp8192 and `74-80` tok/s MTP decode; APU-only with F16 KV reaches
about `720-840` tok/s warm pp2048 and `50` tok/s MTP decode. `-ctk q8_0` is also
supported on the gfx1151 MLA64 path for 1M contexts.

### Versions and bug reports

There are no binary releases. Dated tags (`halo-YYYY-MM-DD`) mark tested states of `main`; the last upstream sync was
ggml-org/llama.cpp `ec7630a64` (2026-10-01). When you report a problem, include the output of
`git describe --tags --match 'halo-*' --always --dirty` and `llama-server --version`, and use the issue form: it asks for the setup,
card, ROCm version and launch line that a hybrid setup needs. With two machines over RPC, both must run the same
commit.

### Credits and ported code

| Source | What came from it | License |
|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | the base this fork tracks; some of its pull requests were cherry-picked before they landed (authors kept in the git history) | MIT |
| [halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp) | RDNA3.5 MMQ tile configs and the split-J Q8_0 tile, the Gated DeltaNet recurrence's waves per block on gfx1151 | MIT |
| [asf0/strix-llama.cpp](https://github.com/asf0/strix-llama.cpp) | the histogram `mm_ids` helper, the threaded KQ mask fill | MIT |
| [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | the bf16 WMMA chunked Gated DeltaNet prefill | MIT ([licenses/LICENSE-llama-cpp-rdna-boosts](licenses/LICENSE-llama-cpp-rdna-boosts)) |
| libr4d, now part of [radiance](https://codeberg.org/StillDeadcode/radiance) (Deadcode and the radiance contributors) | the WMMA kernels behind that prefill | Apache-2.0 ([licenses/LICENSE-radiance-libr4d](licenses/LICENSE-radiance-libr4d)) |
| [gufo](https://github.com/gufo-org/gufo) | the routed F16-WMMA expert GEMM for RDNA3 / RDNA3.5 prefill (`mmid-f16.cu`) | MIT ([licenses/LICENSE-gufo](licenses/LICENSE-gufo)) |
| [ucicelos/flashnext-hybrid](https://github.com/ucicelos/flashnext-hybrid) | the QSA row gather at depth for decode | MIT |
| [pwilkin/llama.cpp](https://github.com/pwilkin/llama.cpp) | column-ordered TOP_K tie gathering | MIT |
| [sixvolts/llama-navi21-furnace](https://github.com/sixvolts/llama-navi21-furnace) | RDNA2 (Navi21) flash attention and GEMV tuning | MIT |
| [sixvolts/llamacpp-gfx906-furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace) | fused QSA block scoring, the per-sequence window in the shared KV pool | MIT |



---

# llama.cpp

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)


## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
