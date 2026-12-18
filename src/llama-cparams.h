#pragma once

#include "llama.h"

#include <array>
#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    // halo-hybrid: MTP draft vocabulary - the head scores rows [0, draft_vocab_prefix) and [draft_vocab_tail, n_vocab)
    // only (0: all rows)
    int32_t  draft_vocab_prefix = 0;
    int32_t  draft_vocab_tail   = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool dfly2_taps = false;      // target: export the taps a DFly2 drafter reads
    bool dfly2_device_taps = false; // target: leave the taps on the device for a P2P handoff
    bool dfly2_causal = false;      // draft block: causal instead of bidirectional (test oracle)
    std::array<int32_t, 8> dfly2_tap_layers{};
    uint32_t dfly2_n_tap_layers = 0;
    int32_t dfly2_tap_row = 0;    // draft: which of the target's kept tap rows (the last accepted one) the block reads
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool mask_device;        // halo-hybrid: build the attention / pool masks on the device (ggml_kq_mask_build)
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool fused_dsv4_hc_mix;    // halo-hybrid: whole prologue (norm + hc_fn + gates + comb + pre) as one op at decode
    bool fused_hy4_hc;         // use that op for Hy4's no-comb prologue (default on; reorders the mix sums)
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask (halo-hybrid, default on)
    bool auto_ftkm;
    bool fused_hy4_kpool;    // fused Hy4 pooled indexer key (softmax + weighted value + RMSNorm)
    uint32_t hy4_kv_union_max; // KV streaming: rows a batch's picked-cell gather can stage on the card
    bool hy4_attn_list;      // build the compact cell list instead of the dense DSA masks when the call takes the list kernel
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    uint32_t prefill_lanes; // halo-hybrid: 2 = compute consecutive prefill ubatches on two schedulers with interleaved splits
    bool training;           // set by llama_opt_init()

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;
};
