#include "llama-context.h"
#include "ggml-env.h"   // halo-hybrid

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "models/models.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

// halo-hybrid: what GGML_SCHED_NO_OUTPUT_EVENTS=1 re-opens (read in decode and encode)
static const char * unsafe_no_out_ev =
    "lets the next graph overwrite output tensors whose reads are still in flight (MTP drafts with several sequences)";

//
// llama_context
//

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
        case LLAMA_CONTEXT_TYPE_DFLY2_BLOCK : return LLM_GRAPH_TYPE_DECODER_DFLY2_BLOCK;
        case LLAMA_CONTEXT_TYPE_DFLY2_HEAD  : return LLM_GRAPH_TYPE_DECODER_DFLY2_HEAD;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_mix_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_MIX,
    /*.name             =*/ "fused DeepSeek V4 HC mix (halo-hybrid)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    if (model.arch == LLM_ARCH_HY_V4_FLASH_DFLY2 && hparams.dfly2_has_ac) {
        const int64_t n_lat = hparams.n_lora_kv + hparams.n_rot();
        dfly2_ac_kv.assign((size_t) n_lat * hparams.dfly2_block_size, 0.0f);
        dfly2_ac_key.assign((size_t) n_lat, 0.0f);
    }

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // kept for every architecture, cparams.ctx_other only for the ones that read the parent's state
    ctx_parent = params.ctx_other;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    // the DFly2 block reads the target's frontier taps through ctx_other; the head pass does not need it
    if (model.arch == LLM_ARCH_HY_V4_FLASH_DFLY2) {
        cparams.ctx_other = params.ctx_other;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    // halo-hybrid: masks built on the device from per-cell/per-query ints instead of [n_kv, n_tokens] uploads
    cparams.mask_device = !ggml_env_flag("LLAMA_NO_MASK_DEVICE", false);
    cparams.auto_flid = false;

    {
        // the fused kernel sums heads in a different order, so a near-tied top-k can differ
        if (ggml_env_flag("LLAMA_FUSED_LID_DISABLE", false)) {
            cparams.fused_lid = false;
            cparams.auto_flid = false;
        }
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.fused_dsv4_hc_mix  = !ggml_env_flag("LLAMA_NO_HC_MIX", false);
    cparams.fused_hy4_hc       = !ggml_env_flag("LLAMA_NO_HC_MIX", false);
    cparams.auto_fhc           = true;

    // on by default; the probe disables it if the op lands on another device than the layer, and =0 keeps the
    // expanded-cells path
    cparams.fused_top_k_mask = ggml_env_flag("LLAMA_FUSED_TOP_K_MASK", true);
    cparams.auto_ftkm        = cparams.fused_top_k_mask;

    cparams.fused_hy4_kpool = true;
    cparams.hy4_kv_union_max = (uint32_t) std::max<int64_t>(1, ggml_env_int("LLAMA_HY4_KV_UNION_MAX", 16384));
    // the DSA layers' dense [n_kv, n_tokens] masks exist only to be compacted into the MLA list kernel's key
    // list, so build the list directly while the call is one the kernel takes. The kernel is gated by
    // GGML_CUDA_FA_MLA64; on RDNA3.5 and RDNA4 it defaults on together with the list.
    bool hy4_list_default = false;
    for (const auto & md : model.devices) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(md.dev);
        using has_mla64_fn = bool (*)(ggml_backend_dev_t);
        auto fn = reinterpret_cast<has_mla64_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dev_uses_mla64"));
        if (fn != nullptr && fn(md.dev)) {
            hy4_list_default = true;
            break;
        }
    }
    cparams.hy4_attn_list = ggml_env_flag("GGML_CUDA_FA_MLA64", hy4_list_default);

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    // taps set before the reserve keep the first DFly2 target graph on the dense-mask path (without it
    // the reserve builds the list-mode graph and llama_set_dfly2_taps re-reserves it on the first compute)
    cparams.dfly2_taps = params.dfly2_taps;

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }


    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    ggml_env_log_set(__func__);   // halo-hybrid: the GGML_* / LLAMA_* switches this run uses, once per process
    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            // halo-hybrid V3: a composite RPC device exposes a scratch buffer type for the scheduler's compute
            // buffer; the server places it on its roomiest device and schedules the graph itself, so the card never
            // pays for intermediates it does not hold
            {
                auto * dev = ggml_backend_get_device(backend.get());
                auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                using scratch_fn_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
                auto scratch_fn = reg ? (scratch_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_scratch_buffer_type") : nullptr;
                if (scratch_fn) {
                    auto * scratch = scratch_fn(dev);
                    if (scratch) {
                        LLAMA_LOG_INFO("%s: %s compute buffer -> %s\n", __func__, ggml_backend_name(backend.get()), ggml_backend_buft_name(scratch));
                        buft = scratch;
                    }
                }
            }
            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // halo-hybrid: two-lane prefill. With experts on a second device every ubatch is a chain of
        // device-alternating splits, and the scheduler's in-order streams make ubatch k+1 queue behind
        // ubatch k, so pipeline parallelism never overlaps the devices. Instead, consecutive prefill
        // ubatches are built on two schedulers and their splits are submitted alternately
        // (ggml_backend_sched_graph_compute_async_pair). Costs a second set of compute buffers.
        // LLAMA_PREFILL_LANES=2 enables it; needs two non-CPU backends, no pipeline parallelism.
        cparams.prefill_lanes = 1;
        {
            const int64_t lanes_req = ggml_env_int("LLAMA_PREFILL_LANES", 1);
            int n_gpu = 0;
            for (auto & backend : backends) {
                if (ggml_backend_dev_type(ggml_backend_get_device(backend.get())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    n_gpu++;
                }
            }
            bool has_remote = false;
            for (auto & backend : backends) {
                has_remote = has_remote || ggml_backend_is_remote(backend.get());
            }
            // with a remote device the lanes run as a rolling pipeline (prefill_pipeline: the remote computes
            // ubatch k while the local devices run k+1; see decode); LLAMA_PREFILL_LANES_RPC=1 keeps the older
            // pair schedule for comparison
            static const bool lanes_rpc = ggml_env_flag("LLAMA_PREFILL_LANES_RPC", false);
            has_remote_backend = has_remote;
            if (lanes_req >= 2 && has_remote && !lanes_rpc) {
                prefill_pipeline = true;
            }
            // a draft-only MTP head keeps one lane: its prefill is small and the second set of compute buffers
            // would not fit next to the target's on the R9700
            if (lanes_req >= 2 && !model.hparams.mtp_only) {
                if (n_gpu >= 2 && !cparams.pipeline_parallel && !model.hparams.no_alloc) {
                    cparams.prefill_lanes = 2;
                    LLAMA_LOG_INFO("%s: two-lane prefill enabled (LLAMA_PREFILL_LANES)\n", __func__);
                    if (cparams.n_batch <= cparams.n_ubatch) {
                        LLAMA_LOG_WARN("%s: two-lane prefill pairs the ubatches of one batch: with n_batch = n_ubatch = %u a batch "
                                       "holds one and the lanes never overlap (raise -b)\n", __func__, cparams.n_ubatch);
                    }
                } else {
                    // (parsed by tests/halo/lib/sched_check.py: keep the text)
                    LLAMA_LOG_WARN("%s: LLAMA_PREFILL_LANES ignored (n_gpu = %d, pipeline_parallel = %d)\n", __func__, n_gpu, cparams.pipeline_parallel);
                }
            }
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.hparams.no_alloc, backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.get_vocab().n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // registered last, so that a constructor that throws leaves no dangling child in the parent
    if (sched_child) {
        ctx_parent->ctx_children.push_back(this);
    }
}

void llama_context::ingest_flush(bool run) {
    for (const auto & pi : ingest_pending) {
        if (run) {
            ggml_backend_event_synchronize(pi.ev);
            ubatch_done_cb(ubatch_done_ud, embd_nextn.data, pi.i0, pi.n);
        }
        ingest_ev_free.push_back(pi.ev);
    }
    ingest_pending.clear();
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed, and for the deferred
    // MTP ingest's recorded events before they are destroyed
    synchronize();
    ingest_pending.clear();
    for (auto * ev : ingest_ev_all) {
        ggml_backend_event_free(ev);
    }

    // the children allocate their graphs in the compute buffers of this context, they must be freed first
    GGML_ASSERT(ctx_children.empty());

    if (sched_child) {
        auto & children = ctx_parent->ctx_children;
        children.erase(std::remove(children.begin(), children.end(), this), children.end());
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.hparams.no_alloc && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else if ((sched_child || !ctx_children.empty()) && size_act > size_exp) {
                // shared compute buffers also fit the graphs of the parent or child contexts
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, shared with the parent or child contexts, expectation %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        resolve(llm_fused_op_dsv4_hc_mix_probe,  cparams.fused_dsv4_hc_mix);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

// the graph classes a reservation is kept for
enum llm_plan_class {
    LLM_PLAN_DECODE,      // a decode or verify step: at most n_decode_widest rows, every row an output
    LLM_PLAN_PROMPT,      // a prompt ubatch: a full ubatch wide, its output rows selected
    LLM_PLAN_PROMPT_TAIL, // the last few tokens of a prompt: decode-sized, its output rows selected
};

// a reserved (lane, class, widest rows, cache fill)
static uint64_t plan_key(int lane, llm_plan_class cls, uint32_t rows, uint32_t cap) {
    return ((uint64_t) cap << 40) | ((uint64_t) rows << 24) | ((uint64_t) cls << 8) | (uint64_t) lane;
}

static const char * plan_class_name(llm_plan_class cls) {
    switch (cls) {
        case LLM_PLAN_DECODE:      return "decode";
        case LLM_PLAN_PROMPT_TAIL: return "prompt tail";
        default:                   return "prompt";
    }
}

bool llama_context::plan_reserve_enabled() const {
    return !model.hparams.no_alloc && !cparams.pipeline_parallel && !cparams.training && cparams.cb_eval == nullptr;
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    // a draft context becomes a child of its parent when its first scheduler is created
    llama_context * parent = sched == nullptr ? sched_shared_parent() : nullptr;

    // the children allocate their graphs in the compute buffers of this scheduler, and a child in the ones of its parent:
    // neither is replaced (only a pipeline parallelism fallback replaces a scheduler, and both run without it)
    GGML_ASSERT(!sched || (ctx_children.empty() && !sched_child));

    ggml_backend_sched_t sched_next = parent != nullptr
        ? ggml_backend_sched_new_child(parent->sched.get(),
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload)
        : ggml_backend_sched_new(
                backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload);

    sched.reset(sched_next);

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    if (parent != nullptr) {
        sched_child = true;

        LLAMA_LOG_INFO("%s: sharing the compute buffers of the parent context\n", __func__);

        // the first reservation can grow the shared compute buffers
        sched_sync_family();
    }

    sched_params_cur = params;
}

std::vector<std::pair<ggml_backend_t, size_t>> llama_context::moe_cache_borrow_reserve(const llama_memory_context_i * mctx) {
    std::vector<std::pair<ggml_backend_t, size_t>> res;

    const std::vector<ggml_backend_t> backends = moe_cache->borrow_backends();
    if (backends.empty()) {
        return res;
    }

    // a decode step (one token per sequence) must be a small ubatch
    const uint32_t n_tokens = moe_cache->borrow_n_tokens();
    if (n_tokens == 0) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: every ubatch copies the host experts to the device\n", __func__);
        return res;
    }
    if (std::min(cparams.n_ctx, cparams.n_ubatch) <= n_tokens || cparams.n_seq_max > n_tokens) {
        LLAMA_LOG_INFO("%s: the MoE cache does not use the compute buffer: needs n_ubatch > %u and n_seq_max <= %u\n", __func__, n_tokens, n_tokens);
        return res;
    }

    // the buffers of the new scheduler are still empty, so this reserve gives the size that the small ubatches need
    // a ubatch of all the sequences works with a unified KV cache and with a stream per sequence, the size grows about linearly with its tokens
    const uint32_t n_seqs     = cparams.n_seq_max;
    const uint32_t n_measured = n_tokens/n_seqs*n_seqs;
    if (!graph_reserve(n_measured, n_seqs, std::min(n_measured, cparams.n_outputs_max), mctx)) {
        LLAMA_LOG_WARN("%s: the MoE cache does not use the compute buffer: failed to reserve a small ubatch graph\n", __func__);
        return res;
    }
    for (ggml_backend_t backend : backends) {
        res.emplace_back(backend, (size_t) ((uint64_t) ggml_backend_sched_get_buffer_size(sched.get(), backend)*n_tokens/n_measured));
    }
    return res;
}

// a context with a parent (the target of a draft context: MTP, DFlash, Eagle3, a draft model) never computes at the same
// time as it, so it can allocate its graphs in the compute buffers of the parent
llama_context * llama_context::sched_shared_parent() const {
    llama_context * parent = ctx_parent;
    if (parent == nullptr) {
        return nullptr;
    }

    // a draft graph can overwrite the experts that the parent keeps between decode steps
    if (parent->moe_cache && parent->moe_cache->borrow_active()) {
        LLAMA_LOG_INFO("%s: the MoE cache uses the parent compute buffers, not sharing them\n", __func__);
        return nullptr;
    }

    {
        const char * env = getenv("LLAMA_SHARE_COMPUTE_BUFFERS");
        if (env && atoi(env) == 0) {
            return nullptr;
        }
    }

    // pipeline parallelism keeps several copies of the split inputs in flight
    bool ok = parent->sched != nullptr && !cparams.pipeline_parallel && !parent->get_cparams().pipeline_parallel &&
            parent->backend_ptrs.size() == backend_ptrs.size();

    for (size_t i = 0; ok && i < backend_ptrs.size(); i++) {
        ok = ggml_backend_get_device(backend_ptrs[i]) == ggml_backend_get_device(parent->backend_ptrs[i]) &&
            backend_buft[i] == parent->backend_buft[i];
    }

    if (!ok) {
        LLAMA_LOG_INFO("%s: the parent context uses other backends, not sharing its compute buffers\n", __func__);
        return nullptr;
    }

    return parent;
}

void llama_context::sched_sync_family() {
    llama_context * root = sched_child ? ctx_parent : this;
    if (root != this) {
        ggml_backend_sched_synchronize(root->sched.get());
    }
    for (llama_context * child : root->ctx_children) {
        if (child != this) {
            ggml_backend_sched_synchronize(child->sched.get());
        }
    }
}

void llama_context::sched_reserve() {
    // the contexts that share the compute buffers must be done with them, before this context uses or grows them
    sched_sync_family();

    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    plans_reserved.clear();

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    gf_res_prev_active = nullptr;
    reset_dec_cache(true);
    {
        const int64_t env_slots = ggml_env_int("LLAMA_DEC_GRAPH_CACHE", 8);
        dec_cache_slots = env_slots <= 0 ? 0u : (uint32_t) std::min<int64_t>(env_slots, DEC_CACHE_MAX_TOKENS);
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    sched_lane.reset();
    gf_res_prev_lane.reset();
    for (int x = 0; x < 2; ++x) {
        sched_lane_x[x].reset();
        gf_res_prev_lane_x[x].reset();
    }
    pair_pipeline = false;

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.hparams.no_alloc && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({ max_nodes, false, cparams.op_offload });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t have   = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0);
    }

    // halo-hybrid: borrowed MoE cache banks live in this->sched's compute buffer, so keep small ubatches on this->sched
    if (moe_cache && moe_cache->borrow_active()) {
        dec_cache_slots = 0;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.hparams.no_alloc);
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    // every lane now holds the widest prompt graph of the whole cache; without a drafter the tg graph is the
    // widest decode step
    if (plan_reserve_enabled()) {
        plans_reserved.push_back(plan_key(0, LLM_PLAN_PROMPT, 0, 0));
        if (sched_lane) {
            plans_reserved.push_back(plan_key(1, LLM_PLAN_PROMPT, 0, 0));
        }
        for (int x = 0; x < 2; ++x) {
            if (sched_lane_x[x]) {
                plans_reserved.push_back(plan_key(2 + x, LLM_PLAN_PROMPT, 0, 0));
            }
        }
        if (!spec_decode_batching()) {
            plans_reserved.push_back(plan_key(0, LLM_PLAN_DECODE, n_decode_widest(), 0));
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    // halo-hybrid: stream-ordered host input copies without the second lane (LLAMA_ASYNC_INPUTS=1). Every split
    // that reads a host-resident input otherwise pays a host wait for that device plus a synchronous copy;
    // GLM-5.3-Flash's sparse-attention pool inputs and Hy4's MTP draft inputs otherwise pay ~10 syncs per step.
    // Enabled by default for local GPU contexts (backends.size() > 1, no remote); LLAMA_ASYNC_INPUTS=0 disables.
    {
        const bool default_async = !has_remote_backend && backends.size() > 1;
        if (ggml_env_flag("LLAMA_ASYNC_INPUTS", default_async) && !model.hparams.no_alloc) {
            async_inputs = true;
            ggml_backend_sched_set_async_inputs(sched.get(), true);
            LLAMA_LOG_INFO("%s: stream-ordered graph input copies enabled (LLAMA_ASYNC_INPUTS)\n", __func__);
        }
    }

    // halo-hybrid: second prefill lane - its own scheduler and compute buffers, reserved for the pp graph
    if (cparams.prefill_lanes >= 2) {
        async_inputs = true;
        gf_res_prev_lane.reset(new llm_graph_result(max_nodes));
        sched_lane.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
        ggml_backend_sched_set_copy_callback(sched_lane.get(), sched_copy_experts, this);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), false, nullptr, 1);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute buffers for the second prefill lane");
        }

        // graph inputs live in host memory; by default the scheduler copies each one to its device with a host
        // wait for that device's previous split, which blocks the host mid-graph (the output-row selector is
        // first used at the last layer) and defeats the lane interleaving. Stream-ordered copies instead;
        // prepare_ubatch synchronizes a lane before rewriting its host inputs.
        ggml_backend_sched_set_async_inputs(sched.get(),      true);
        ggml_backend_sched_set_async_inputs(sched_lane.get(), true);
        // and copies issued right behind their producer, otherwise the copy of one lane's output queues behind
        // the other lane's split on the producing device and the consumer waits for both
        ggml_backend_sched_set_eager_copies(sched.get(),      true);
        ggml_backend_sched_set_eager_copies(sched_lane.get(), true);
        if (prefill_pipeline) {
            // remote boundaries without draining the remote's queue, on both lanes (LLAMA_REMOTE_FETCH=0 reverts
            // to the synchronous copies; the pipeline then only overlaps the local work of one lane)
            const bool remote_fetch = ggml_env_flag("LLAMA_REMOTE_FETCH", true);
            remote_fetch_enabled = remote_fetch;
            ggml_backend_sched_set_remote_fetch(sched.get(),      remote_fetch);
            ggml_backend_sched_set_remote_fetch(sched_lane.get(), remote_fetch);
            const int64_t mt = ggml_env_int("LLAMA_PIPELINE_MIN_TOKENS", 0);
            if (mt > 0) {
                pipe_min_tokens = (uint32_t) mt;
            }
            LLAMA_LOG_INFO("%s: rolling two-lane prefill pipeline across the remote device (remote fetch %s, ubatches of >= %u tokens)\n",
                    __func__, remote_fetch ? "on" : "off", pipe_min_tokens);
        }
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(sched_lane.get(), backend_ptrs[i]);
            if (size > 1) {
                LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB (prefill lane 2)\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0);
            }
        }

        // halo-hybrid: LLAMA_PREFILL_LANES=4 with a remote device - two more lanes, so a pair of ubatches can run its
        // heads interleaved on the local devices while the previous pair is on the remote
        if (prefill_pipeline && ggml_env_int("LLAMA_PREFILL_LANES", 1) >= 4) {
            for (int x = 0; x < 2; ++x) {
                gf_res_prev_lane_x[x].reset(new llm_graph_result(max_nodes));
                sched_lane_x[x].reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                ggml_backend_sched_set_copy_callback(sched_lane_x[x].get(), sched_copy_experts, this);
                auto * gfx = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), false, nullptr, 2 + x);
                if (!gfx) {
                    throw std::runtime_error("failed to allocate compute buffers for a paired prefill lane");
                }
                ggml_backend_sched_set_async_inputs(sched_lane_x[x].get(), true);
                ggml_backend_sched_set_eager_copies(sched_lane_x[x].get(), true);
                ggml_backend_sched_set_remote_fetch(sched_lane_x[x].get(), remote_fetch_enabled);
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    const size_t size = ggml_backend_sched_get_buffer_size(sched_lane_x[x].get(), backend_ptrs[i]);
                    if (size > 1) {
                        LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB (prefill lane %d)\n", __func__,
                                ggml_backend_buft_name(backend_buft[i]), size / 1024.0 / 1024.0, 3 + x);
                    }
                }
            }
            pair_pipeline = true;
            LLAMA_LOG_INFO("%s: paired four-lane prefill pipeline (heads of two ubatches interleaved on the local devices)\n", __func__);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::sync_dec_cache() {
    if (!dec_sync_pending) {
        return;
    }
    for (auto & e : dec_cache) {
        if (e.dirty && e.sched) {
            ggml_backend_sched_synchronize(e.sched.get());
            e.dirty = false;
        }
    }
    dec_sync_pending = false;
}

void llama_context::reset_dec_cache(bool free_slots) {
    sync_dec_cache();
    if (free_slots) {
        dec_cache.clear();
        dec_cache_tick = 0;
        return;
    }
    for (auto & e : dec_cache) {
        if (e.res) {
            e.res->reset();
        }
        if (e.sched) {
            ggml_backend_sched_reset(e.sched.get());
        }
    }
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    if (sched_lane) {
        ggml_backend_sched_synchronize(sched_lane.get());
    }
    for (int x = 0; x < 2; ++x) {
        if (sched_lane_x[x]) {
            ggml_backend_sched_synchronize(sched_lane_x[x].get());
        }
    }
    sync_dec_cache();

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

void llama_context::prefetch_hint(const llama_token * tokens, int32_t n_tokens, int32_t n_lead, llama_pos pos0, llama_seq_id seq_id) {
    static const bool enabled = ggml_env_flag("LLAMA_PREFETCH_HINT", true);
    if (!enabled || !memory || tokens == nullptr || n_lead < 0 || n_tokens <= n_lead || seq_id < 0 ||
            seq_id >= (llama_seq_id) cparams.n_seq_max) {
        return;
    }
    // the ubatches the next llama_decode would cut from a batch holding only these tokens (at most n_batch of them: both
    // lanes of a pair), each led by the n_lead tokens before it
    const int32_t n_next = std::min<int32_t>(n_tokens - n_lead, (int32_t) cparams.n_batch);
    const int32_t n_ub   = (int32_t) cparams.n_ubatch;
    llama_seq_id                sid = seq_id;
    std::vector<llama_token>    tok;
    std::vector<llama_pos>      pos;
    std::vector<int32_t>        n_seq_id;
    std::vector<llama_seq_id *> seq_ptr;
    for (int32_t c0 = 0; c0 < n_next; c0 += n_ub) {
        const int32_t n     = std::min(n_ub, n_next - c0);
        const int32_t first = c0;   // index in tokens of this ubatch's first lead token
        const int32_t n_all = n_lead + n;
        tok.assign(tokens + first, tokens + first + n_all);
        pos.resize(n_all);
        for (int32_t i = 0; i < n_all; ++i) {
            pos[i] = pos0 + first + i;
        }
        n_seq_id.assign(n_all, 1);
        seq_ptr.assign(n_all, &sid);
        llama_ubatch ub = {};
        ub.n_tokens     = (uint32_t) n_all;
        ub.n_seq_tokens = (uint32_t) n_all;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = 1;
        ub.n_pos        = 1;
        ub.token        = tok.data();
        ub.pos          = pos.data();
        ub.n_seq_id     = n_seq_id.data();
        ub.seq_id       = seq_ptr.data();
        ub.seq_id_unq   = &sid;
        model.prefetch_hint(ub, (uint32_t) n_lead, memory.get());
    }
}

uint32_t llama_context::n_prefill_lanes() const {
    return cparams.prefill_lanes;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    bool reserve = true;

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;
        reset_dec_cache(false);

        reserve = mctx->needs_reserve();

        // the memory update graphs use the compute buffer without the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    if (reserve) {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.get_vocab().n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_dfly2_hidden() {
    synchronize();

    return dfly2_hidden.data;
}

int32_t * llama_context::get_dfly2_picks_ith(int32_t i) {
    synchronize();

    if (i < 0 || i >= (int32_t) dfly2_picks.size()) {
        return nullptr;
    }

    return dfly2_picks[i].data;
}

float * llama_context::get_dfly2_masks_ith(int32_t i) {
    synchronize();

    if (i < 0 || i >= (int32_t) dfly2_masks.size()) {
        return nullptr;
    }

    return dfly2_masks[i].data;
}

size_t llama_context::get_dfly2_n_picks() const {
    return model.hparams.indexer_kpool ? model.hparams.indexer_n_sel_cells() : 0;
}

ggml_tensor * llama_context::get_dfly2_pick_tensor(uint32_t i) const {
    return i < dfly2_pick_tensors.size() ? dfly2_pick_tensors[i] : nullptr;
}

ggml_tensor * llama_context::get_dfly2_mask_tensor(uint32_t i) const {
    return i < dfly2_mask_tensors.size() ? dfly2_mask_tensors[i] : nullptr;
}

ggml_backend_t llama_context::get_dfly2_pick_backend(uint32_t i) const {
    return i < dfly2_pick_backends.size() ? dfly2_pick_backends[i] : nullptr;
}

ggml_backend_t llama_context::get_dfly2_mask_backend(uint32_t i) const {
    return i < dfly2_mask_backends.size() ? dfly2_mask_backends[i] : nullptr;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.get_vocab().n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.get_vocab().n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.get_vocab().n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.get_vocab().n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn == value && cparams.embeddings_nextn_masked == masked) {
        return;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the hidden states of every row move the crop to the output rows behind the head, so the prompt graphs no
    // longer have the shape sched_reserve reserved (see plans_reserved)
    plans_reserved.clear();
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_dfly2_taps(bool value) {
    if (cparams.dfly2_taps != value) {
        cparams.dfly2_taps = value;
        sched_need_reserve = true;
    }
}

void llama_context::set_dfly2_tap_layers(const int32_t * layers, uint32_t n) {
    if (n != cparams.dfly2_n_tap_layers ||
            std::memcmp(layers, cparams.dfly2_tap_layers.data(), n * sizeof(int32_t)) != 0) {
        cparams.dfly2_n_tap_layers = std::min<uint32_t>(n, cparams.dfly2_tap_layers.size());
        std::copy_n(layers, cparams.dfly2_n_tap_layers, cparams.dfly2_tap_layers.begin());
        sched_need_reserve = true;
    }
}

void llama_context::set_dfly2_tap_row(int32_t row) {
    cparams.dfly2_tap_row = std::max(0, row);
}

void llama_context::set_ubatch_done_callback(llama_ubatch_done_callback cb, void * user_data) {
    ubatch_done_cb = cb;
    ubatch_done_ud = user_data;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_draft_vocab(int32_t prefix, int32_t tail) {
    cparams.draft_vocab_prefix = std::max(0, prefix);
    cparams.draft_vocab_tail   = std::max(cparams.draft_vocab_prefix, tail);
}

void llama_context::set_seq_keep_whole(uint32_t n) {
    balloc->n_keep_whole = n;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    // upstream: no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds
    // the graph. halo-hybrid: qwen4exp's QSA block path (C4/C6) is causal-only, so a non-causal graph has the wider
    // per-cell bias - keep the reserve
    sched_need_reserve = true;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

ggml_backend_sched_t llama_context::lane_sched(int lane) const {
    switch (lane) {
        case 0:  return sched.get();
        case 1:  return sched_lane.get();
        case 2:  return sched_lane_x[0].get();
        case 3:  return sched_lane_x[1].get();
        default: return nullptr;
    }
}

llm_graph_result_ptr & llama_context::lane_res(int lane) {
    switch (lane) {
        // lane 0: upstream's two arenas (#28549), batches with and without outputs, so the MTP draft's alternating
        // ingest and draft graphs both keep their CUDA graphs
        case 0: {
            auto & res = gf_res_prev[n_outputs > 0];
            if (!res) {
                res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
            }
            return res;
        }
        case 1:  return gf_res_prev_lane;
        case 2:  return gf_res_prev_lane_x[0];
        default: return gf_res_prev_lane_x[1];
    }
}

// whether a drafter's verify batches are narrower than a batch: the decode class is then the verify batch of
// n_outputs_max_per_seq rows (see n_decode_widest)
bool llama_context::spec_decode_batching() const {
    const uint32_t n_verify = cparams.n_outputs_max_per_seq;
    // n_outputs_max_per_seq is n_batch when the caller does not batch sampled outputs (no speculative decoding)
    return n_verify > 1 && n_verify < cparams.n_batch && cparams.n_ubatch >= n_verify;
}

uint32_t llama_context::n_decode_widest() const {
    return spec_decode_batching() ? cparams.n_outputs_max_per_seq : cparams.n_seq_max;
}

// widest prompt graph, as sched_reserve reserves it, on a context shaped like the batch at hand. The prompt ubatches
// of one context share their wiring whatever rows the batch marks as outputs: a drafter that reads every row's
// hidden state only moves the crop to the output rows behind the head (crop_early in the graph builders).
ggml_cgraph * llama_context::reserve_prompt_plan(const llama_memory_context_i * like, int lane) {
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
    return graph_reserve(n_tokens, cparams.n_seq_max, std::min(n_tokens, cparams.n_outputs_max), like, false, nullptr, lane);
}

// widest decode step: `rows` rows of one sequence, every row an output (one sequence holding every row when the
// batch is narrower than one token per sequence)
ggml_cgraph * llama_context::reserve_decode_plan(const llama_memory_context_i * like, uint32_t rows) {
    return graph_reserve(rows, std::min(cparams.n_seq_max, rows), rows, like);
}

// widest prompt tail: `rows` rows of one sequence with one output row
ggml_cgraph * llama_context::reserve_tail_plan(const llama_memory_context_i * like, uint32_t rows) {
    return graph_reserve(rows, 1, 1, like);
}

bool llama_context::ensure_lane_plan(int lane, const llama_ubatch & ubatch, const llama_memory_context_i * like,
        const std::function<ggml_status()> & flush, ggml_status & ret) {
    if (!plan_reserve_enabled() || memory == nullptr || like == nullptr) {
        return true;
    }

    // a decode step is at most n_decode_widest rows with every row an output, a prompt tail as many rows with
    // only the batch's output rows; this member carries the ubatch's output count (decode sets it before
    // preparing the ubatch)
    const bool small = ubatch.n_tokens <= n_decode_widest();
    const llm_plan_class cls = !small ? LLM_PLAN_PROMPT
        : (int64_t) n_outputs == (int64_t) ubatch.n_tokens ? LLM_PLAN_DECODE : LLM_PLAN_PROMPT_TAIL;

    // the widest graph of the class: a full ubatch, else the widest decode step that has the shape of this one
    const uint32_t n_dec = n_decode_widest();
    const uint32_t rows = cls == LLM_PLAN_PROMPT ? std::min(cparams.n_ctx, cparams.n_ubatch)
        : model.decode_shape_rows(cparams, cls == LLM_PLAN_DECODE ? ubatch.n_tokens : n_dec, n_dec);

    // the cache fills the reservation covers: up to the memory's own boundary (a streamed cache's card prefix),
    // and short of a fill at which the model's graph changes shape above the one at hand; the reservation is
    // built at that fill, so it has the shape of the batches it covers
    uint32_t cap = memory->get_reserve_cap(like);
    if (const uint32_t bound = model.kv_shape_bound(cparams, rows, memory->get_n_kv(like)); bound > 0) {
        cap = std::min<uint32_t>(cap > 0 ? cap : bound - 1, bound - 1);
    }
    const uint64_t key    = plan_key(lane, cls, rows, cap);

    if (std::find(plans_reserved.begin(), plans_reserved.end(), key) != plans_reserved.end()) {
        return true;
    }

    if (flush && flush() != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to finish the pending graphs before a reservation\n", __func__);
        ret = GGML_STATUS_FAILED;
        return false;
    }

    const auto mctx_res = memory->init_full_capped(cap);
    if (!mctx_res) {
        LLAMA_LOG_ERROR("%s: failed to initialize the memory context for a reservation\n", __func__);
        ret = GGML_STATUS_FAILED;
        return false;
    }

    const int64_t t_start_us = ggml_time_us();
    ggml_cgraph * gf = cls == LLM_PLAN_DECODE      ? reserve_decode_plan(mctx_res.get(), rows)
        : cls == LLM_PLAN_PROMPT_TAIL ? reserve_tail_plan(mctx_res.get(), rows)
                                      : reserve_prompt_plan(mctx_res.get(), lane);
    if (!gf) {
        // not fatal: the ubatch is then allocated the old way, by re-reserving with its own shape
        LLAMA_LOG_WARN("%s: failed to reserve the widest %s graph (%u rows, cache fill %u)\n", __func__,
                plan_class_name(cls), rows, cap);
        return true;
    }
    plans_reserved.push_back(key);

    LLAMA_LOG_INFO("%s: reserved the widest %s graph (%u rows) for lane %d at cache fill %u in %.1f ms\n", __func__,
            plan_class_name(cls), rows, lane, cap, (ggml_time_us() - t_start_us) / 1000.0);

    return true;
}

llm_graph_result * llama_context::prepare_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, int lane) {
    GGML_ASSERT(lane_sched(lane) != nullptr);

    ggml_backend_sched_t sched = lane_sched(lane);   // halo-hybrid: shadows the member (UPSTREAM.md, checklist 5)

    static const bool prep_debug = ggml_env_flag("LLAMA_LANES_DEBUG", false);
    const int64_t tp0 = prep_debug ? ggml_time_us() : 0;

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // halo-hybrid: start the host-side input work (qwen4exp: the PLE table gather, ~170 ms per 4096 tokens) of this
    // ubatch and, on lane 0 of a pair, of lane 1's, before the wait for the previous graph below: it then runs while
    // the GPUs finish that graph instead of after it. set_inputs() uses a result only if it computes the same rows
    if (mctx && ubatch.n_tokens >= 64) {
        model.prefetch_inputs(ubatch, mctx, false);
        if (lane == 0 && cparams.prefill_lanes >= 2) {
            if (const llama_ubatch * next = mctx->peek_ubatch(1); next && next->n_tokens >= 64) {
                model.prefetch_inputs(*next, mctx, true);
            }
        }
    }
    const int64_t tp1 = prep_debug ? ggml_time_us() : 0;
    int64_t tp2 = tp1, tp3 = tp1, tp4 = tp1;
    bool reused = false;

    // the widest graph of this ubatch's shape class, reserved once per cache state and lane: what follows then
    // finds a plan it fits instead of re-reserving with this batch's own shape (see plans_reserved)
    if (!ensure_lane_plan(lane, ubatch, mctx, flush_before_reserve, ret)) {
        return nullptr;
    }

    auto * res = lane_res(lane).get();
    auto * gf  = res->get_gf();

    // a pipelined graph must not wait for the other lane's remote graph when its allocation is re-planned
    ggml_backend_sched_set_local_sync(sched, pipeline_active);

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype, lane);

    // (the active-arena check is lane 0's: the other lanes have one result each)
    // the graph is no longer allocated if a context that shares the compute buffers reallocated them
    if (!graph_reuse_disable && (lane != 0 || gf_res_prev_active == res) && res->can_reuse(gparams) && ggml_backend_sched_can_reuse(sched)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched);
        }

        n_reused++;
        reused = true;
    } else {
        if (lane == 0) {
            gf_res_prev_active = nullptr;
        }
        res->reset();

        ggml_backend_sched_reset(sched);
        if (lane == 0) {
            ggml_backend_sched_set_eval_callback(sched, cparams.cb_eval, cparams.cb_eval_user_data);
        }

        //const auto t_start_us = ggml_time_us();

        sched_build = sched;
        gf = model.build_graph(gparams);
        sched_build = nullptr;
        tp2 = prep_debug ? ggml_time_us() : 0;

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        // halo-hybrid: GGML_SCHED_OVERLAP_CUT only for decode-sized graphs (the paired prefill pipeline assumes the
        // uncut split structure: the cut gave wrong prefill logits with four lanes, exact with one)
        ggml_backend_sched_set_overlap_cut(sched, ubatch.n_tokens < 32);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            // a failed allocation can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
            if (moe_cache) {
                moe_cache->borrow_invalidate();
            }
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        tp3 = prep_debug ? ggml_time_us() : 0;

        if (lane == 0) {
            gf_res_prev_active = res;
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // with async input copies the host inputs of this lane may still be in flight from its previous graph
        if (async_inputs) {
            if (pipeline_active) {
                // the remote consumes host inputs at enqueue (copied into the message) and orders its compute
                // buffers itself; a full synchronize would wait for the other lane's remote graph
                ggml_backend_sched_synchronize_local(sched);
            } else {
                ggml_backend_sched_synchronize(sched);
            }
        }

        tp4 = prep_debug ? ggml_time_us() : 0;
        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }
    static const int prep_debug_lvl = (int) ggml_env_int("LLAMA_LANES_DEBUG", 0);
    if (prep_debug && ubatch.n_tokens < 32 && prep_debug_lvl >= 2) {
        const int64_t tp5 = ggml_time_us();
        LLAMA_LOG_INFO("prep-debug-us: %u tokens: %s build %lld, alloc %lld, sync %lld, set_inputs %lld\n", ubatch.n_tokens,
            reused ? "reused," : "new,", (long long) (tp2 - tp1), (long long) (tp3 - tp2), (long long) (tp4 - tp3), (long long) (tp5 - tp4));
    }
    if (prep_debug && ubatch.n_tokens >= 32) {
        const int64_t tp5 = ggml_time_us();
        LLAMA_LOG_INFO("prep-debug: lane %d, %u tokens: apply %.0f ms, %s build %.0f ms, alloc %.0f ms, sync %.0f ms, set_inputs %.0f ms\n",
            lane, ubatch.n_tokens, (tp1 - tp0) / 1000.0, reused ? "reused," : "", (tp2 - tp1) / 1000.0, (tp3 - tp2) / 1000.0,
            (tp4 - tp3) / 1000.0, (tp5 - tp4) / 1000.0);
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    auto * res = prepare_ubatch(ubatch, gtype, mctx, ret, 0);
    if (!res) {
        return nullptr;
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    size_t n_embd_enc = hparams.n_embd_inp_enc();
    if (batch_inp.n_embd > 0 && batch_inp.n_embd != n_embd_enc) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, n_embd_enc);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.get_vocab().n_tokens();

    // note: during encode, we always output all tokens and skip position continuity checks (output_all=true)
    if (!balloc->init(batch_inp, model.get_vocab(), true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    if (auto * t = res->get_dfly2_conf()) {
        auto backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        GGML_ASSERT(n_tokens <= (int32_t) dfly2_conf.size);
        ggml_backend_tensor_get_async(backend, t, dfly2_conf.data, 0, n_tokens*sizeof(float));
    }

    if (auto * t = res->get_dfly2_ac_key()) {
        auto backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        GGML_ASSERT((size_t) t->ne[0] == dfly2_ac_key.size());
        ggml_backend_tensor_get_async(backend, t, dfly2_ac_key.data(), 0, dfly2_ac_key.size()*sizeof(float));
        dfly2_ac_ready = true;
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }


    // halo-hybrid: as in decode's extract_outputs - the reads above were queued after the split events were recorded
    {
        static const bool no_out_ev = ggml_env_flag_unsafe("GGML_SCHED_NO_OUTPUT_EVENTS", false, unsafe_no_out_ev);
        if (!no_out_ev) {
            ggml_backend_sched_record_output_events(sched.get());
        }
    }
    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const auto & vocab   = model.get_vocab();
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // halo-hybrid: with two prefill lanes a batch of fewer than two full ubatches would leave a lopsided pair
    // (2048 + 687) or a lone ubatch that runs on one device at a time; split it into two ubatches, the first taking
    // LLAMA_LANES_SPLIT_FRAC of it (rounded up to 64 tokens, the chunked-GDN chunk). Only batches of at least
    // LLAMA_LANES_SPLIT_MIN tokens (default 1024); LLAMA_LANES_SPLIT_MIN=0 disables. Batches above 2 x n_ubatch keep
    // the plain split.
    uint32_t n_ubatch_eff = cparams.n_ubatch;
    if (cparams.prefill_lanes >= 2 && sched_lane && cparams.cb_eval == nullptr) {
        static const uint32_t split_min  = (uint32_t) ggml_env_int("LLAMA_LANES_SPLIT_MIN", 1024);
        static const double   split_frac = std::clamp(ggml_env_float("LLAMA_LANES_SPLIT_FRAC", 0.55), 0.1, 0.9);
        const uint32_t n = (uint32_t) n_tokens_all;
        if (split_min > 0 && n >= split_min && n < 2*cparams.n_ubatch) {
            n_ubatch_eff = std::min(cparams.n_ubatch, (uint32_t) GGML_PAD((uint32_t) (n*split_frac + 0.5), 64));
        }
    }

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch_eff, output_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    // halo-hybrid: also returned when llama_kv_cache::plan_moves queued cell moves (a -kvu shared pool):
                    // memory_update applies them and the retry places the batch (plan_moves skips planning once,
                    // moves_done), so "failed to find a memory slot" below means no slot even after the moves
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // count the outputs of a ubatch
    auto count_outputs = [&](const llama_ubatch & ubatch) -> int32_t {
        if (n_outputs_all == n_tokens_all) {
            return ubatch.n_tokens;
        }
        int32_t n_outputs_new = 0;
        for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
            n_outputs_new += (int32_t) (ubatch.output[i] != 0);
        }
        return n_outputs_new;
    };

    // a ubatch failed or was aborted -> remove all positions of the given ubatches from the memory module
    bool ingest_defer_active = false;   // set below once the lanes are known to be local (deferred early ingest)
    auto handle_failure = [&](std::initializer_list<const llama_ubatch *> ubatches, ggml_status status) -> int {
        ingest_flush(false);   // the draft catches up after llama_decode for whatever was not ingested
        llama_pos pos_min[LLAMA_MAX_SEQ];
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            pos_min[s] = std::numeric_limits<llama_pos>::max();
        }

        for (const auto * ub : ubatches) {
            for (uint32_t i = 0; i < ub->n_tokens; ++i) {
                const auto & seq_id = ub->seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ub->pos[i]);
            }
        }

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                continue;
            }

            LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

            memory->seq_rm(s, pos_min[s], -1);
        }

        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
        return -3;
    };

    // read back the outputs of a computed ubatch (async copies; synchronize() completes them)
    auto extract_outputs = [&](const llm_graph_result * res, const llama_ubatch & ubatch, int32_t n_outputs_cur, ggml_backend_sched_t sched) {
        n_outputs = n_outputs_cur;

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens, sched);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched, t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        // the DFly2 taps: the last rows of the last ubatch of every batch, which is where the drafter's
        // frontier (its last accepted position) is read from after this decode
        if (cparams.dfly2_taps) {
            dfly2_n_rows = std::min<uint32_t>(ubatch.n_tokens, LLAMA_DFLY2_TAP_ROWS);
            dfly2_hidden_tensor = res->get_dfly2_hidden();
            dfly2_hidden_backend = dfly2_hidden_tensor
                ? ggml_backend_sched_get_tensor_backend(sched, dfly2_hidden_tensor) : nullptr;
            dfly2_pick_tensors.assign(cparams.dfly2_n_tap_layers, nullptr);
            dfly2_mask_tensors.assign(cparams.dfly2_n_tap_layers, nullptr);
            dfly2_pick_backends.assign(cparams.dfly2_n_tap_layers, nullptr);
            dfly2_mask_backends.assign(cparams.dfly2_n_tap_layers, nullptr);
            if (!cparams.dfly2_device_taps) {
                if (auto * t = dfly2_hidden_tensor) {
                    GGML_ASSERT(dfly2_hidden_backend != nullptr);
                    const size_t n = (size_t) t->ne[0] * t->ne[1];
                    GGML_ASSERT(n <= dfly2_hidden.size);
                    ggml_backend_tensor_get_async(dfly2_hidden_backend, t, dfly2_hidden.data, 0, n * sizeof(float));
                }
            }
            for (uint32_t il = 0; il < cparams.dfly2_n_tap_layers; ++il) {
                const int32_t layer = cparams.dfly2_tap_layers[il];
                dfly2_pick_tensors[il] = res->get_dfly2_picks(layer);
                dfly2_mask_tensors[il] = res->get_dfly2_masks(layer);
                dfly2_pick_backends[il] = dfly2_pick_tensors[il]
                    ? ggml_backend_sched_get_tensor_backend(sched, dfly2_pick_tensors[il]) : nullptr;
                dfly2_mask_backends[il] = dfly2_mask_tensors[il]
                    ? ggml_backend_sched_get_tensor_backend(sched, dfly2_mask_tensors[il]) : nullptr;
                if (cparams.dfly2_device_taps) {
                    continue;
                }
                if (auto * t = dfly2_pick_tensors[il]; t != nullptr && dfly2_picks[il].data != nullptr) {
                    GGML_ASSERT(dfly2_pick_backends[il] != nullptr);
                    const size_t n = (size_t) t->ne[0] * t->ne[1];
                    GGML_ASSERT(n <= dfly2_picks[il].size);
                    ggml_backend_tensor_get_async(dfly2_pick_backends[il], t, dfly2_picks[il].data, 0, n * sizeof(int32_t));
                }
                if (auto * t = dfly2_mask_tensors[il]; t != nullptr && dfly2_masks[il].data != nullptr) {
                    GGML_ASSERT(dfly2_mask_backends[il] != nullptr);
                    const size_t n = (size_t) t->ne[0] * t->ne[1];
                    GGML_ASSERT(n <= dfly2_masks[il].size);
                    ggml_backend_tensor_get_async(dfly2_mask_backends[il], t, dfly2_masks[il].data, 0, n * sizeof(float));
                }
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched, &sampling.candidates_count);
        }

        // halo-hybrid: the scheduler's split events (on by default for local GPUs, n_copies == 1) were recorded when
        // the graph finished, before the output reads above were queued. The next ubatch's user-input copies only wait
        // on those events, so a differently-allocated next graph could overwrite this ubatch's output tensors while
        // their reads were still in flight (MTP drafts with several sequences read hidden-state floats as token ids).
        // Re-record the events behind the reads. GGML_SCHED_NO_OUTPUT_EVENTS=1 restores the old behaviour.
        {
            static const bool no_out_ev = ggml_env_flag_unsafe("GGML_SCHED_NO_OUTPUT_EVENTS", false, unsafe_no_out_ev);
            if (!no_out_ev) {
                ggml_backend_sched_record_output_events(sched);
            }
        }

        // halo-hybrid: per-ubatch hook (the MTP draft's early ingest). The rows above are async copies: complete them
        // on their own device only - a remote backend's queue may already hold the next pipelined graph, so a
        // ubatch whose rows live there is skipped (the consumer then ingests it after llama_decode returns)
        if (ubatch_done_cb && t_h_nextn && embd_nextn.data && !cparams.embeddings_nextn_masked &&
                cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
            ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched, t_h_nextn);
            if (backend_h && !ggml_backend_is_remote(backend_h)) {
                // deferred (two local lanes): record an event behind the h rows' copy; the hook runs after the next
                // pair is submitted, so the draft overlaps it instead of stalling both devices (LLAMA_MTP_INGEST_DEFER=0)
                static const bool defer_env = ggml_env_flag("LLAMA_MTP_INGEST_DEFER", true);
                if (defer_env && ingest_defer_active) {
                    ggml_backend_event_t ev = nullptr;
                    if (!ingest_ev_free.empty()) {
                        ev = ingest_ev_free.back();
                        ingest_ev_free.pop_back();
                    } else {
                        ev = ggml_backend_event_new(ggml_backend_get_device(backend_h));
                        if (ev) { ingest_ev_all.push_back(ev); }
                    }
                    if (ev) {
                        ggml_backend_event_record(ev, backend_h);
                        ingest_pending.push_back({ ev, (int32_t) n_tokens_prev, (int32_t) ubatch.n_tokens });
                        n_outputs_prev += n_outputs;
                        n_tokens_prev  += ubatch.n_tokens;
                        return;
                    }
                }
                ggml_backend_synchronize(backend_h);
                ubatch_done_cb(ubatch_done_ud, embd_nextn.data, (int32_t) n_tokens_prev, (int32_t) ubatch.n_tokens);
            }
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    };

    // halo-hybrid: two-lane prefill - consecutive multi-token ubatches are prepared on the two schedulers and
    // computed with their splits interleaved, so the experts of one on the second device overlap the
    // attention of the other on the first (see llama_context constructor)
    const bool use_lanes = cparams.prefill_lanes >= 2 && sched_lane && cparams.cb_eval == nullptr;
    ingest_defer_active = use_lanes && !prefill_pipeline && ubatch_done_cb != nullptr;

    // pipeline state (see the pipeline branch below): the ubatch whose head is submitted and whose tail is due
    bool               pipe_pending   = false;
    llm_graph_result * pipe_res       = nullptr;
    llama_ubatch       pipe_ubatch    = {};
    int32_t            pipe_n_outputs = 0;
    int                pipe_lane      = 0;
    int                pipe_next_lane = 0;
    auto pipe_flush = [&]() -> ggml_status {
        pipe_pending = false;
        ggml_status st = graph_compute_tail(pipe_lane);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        extract_outputs(pipe_res, pipe_ubatch, pipe_n_outputs, lane_sched(pipe_lane));
        return GGML_STATUS_SUCCESS;
    };

    // halo-hybrid: paired pipeline state (pair_pipeline): the pair whose heads are submitted and whose tails are due
    struct pair_group {
        bool               pending = false;
        bool               have_b  = false;
        int                la      = 0;
        int                lb      = 1;
        llm_graph_result * res_a   = nullptr;
        llm_graph_result * res_b   = nullptr;
        llama_ubatch       ua      = {};
        llama_ubatch       ub      = {};
        int32_t            na      = 0;
        int32_t            nb      = 0;
    };
    pair_group pg;
    int        pg_next = 0;
    auto pair_flush = [&]() -> ggml_status {
        pg.pending = false;
        ggml_status st = graph_compute_tail(pg.la);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        extract_outputs(pg.res_a, pg.ua, pg.na, lane_sched(pg.la));
        if (pg.have_b) {
            st = graph_compute_tail(pg.lb);
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            extract_outputs(pg.res_b, pg.ub, pg.nb, lane_sched(pg.lb));
        }
        return GGML_STATUS_SUCCESS;
    };

    const auto gtype = ctx_type_to_graph_type(cparams.ctx_type);

    // ensure any prior async decode-cache compute finished before overwriting output/input buffers
    sync_dec_cache();

    // a reservation made while ubatches are in flight (ensure_lane_plan) must come after their tails were submitted
    flush_before_reserve = [&]() -> ggml_status {
        ggml_status st = GGML_STATUS_SUCCESS;
        if (pg.pending) {
            st = pair_flush();
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
        if (pipe_pending) {
            st = pipe_flush();
        }
        return st;
    };
    struct flush_guard {
        std::function<ggml_status()> & slot;
        ~flush_guard() { slot = nullptr; }
    } flush_guard_{ flush_before_reserve };

    bool more = true;

    while (more) {
        const llama_ubatch ubatch = mctx->get_ubatch();

        // needs to happen before the graph is built
        const int32_t n_outputs_a = count_outputs(ubatch);
        n_outputs = n_outputs_a;

        ggml_status status;

        // halo-hybrid: rolling pipeline across the remote device. Ubatch k's graph is submitted up to and
        // including its remote split (the remote then works on it asynchronously), ubatch k+1 is prepared on the
        // other lane and submitted the same way while the remote computes k, and only then k's tail runs and
        // its outputs are read. The remote's inputs and outputs cross with queue-ordered copies (remote fetch),
        // so neither side waits for the other's whole queue. Small ubatches (decode, the draft's verify
        // batches) never enter the pipeline.
        // small graphs (decode, verify batches) on lane 0 run without eager copies and remote fetch: both are
        // tuned for the multi-token pipeline and halved the decode rate with the draft head when left on
        if (use_lanes) {
            // halo-hybrid: without a remote device (card + APU on one host) eager copies help decode too (keyed on
            //     has_remote_backend, not prefill_pipeline: LLAMA_PREFILL_LANES_RPC=1 keeps a remote without the pipeline): the
            // crossing copies go out right behind their producer (base Qwen3.8 real-content decode 40.0 -> 39.0
            // ms/step). LLAMA_LANES_SMALL_EAGER=0/1 forces it off/on.
            const bool small_eager = ggml_env_flag("LLAMA_LANES_SMALL_EAGER", !has_remote_backend);
            const bool big = ubatch.n_tokens >= pipe_min_tokens;
            ggml_backend_sched_set_eager_copies(sched.get(), big || small_eager);
            ggml_backend_sched_set_remote_fetch(sched.get(), prefill_pipeline && (big || small_eager) && remote_fetch_enabled);
        }

        if (use_lanes && prefill_pipeline && pair_pipeline && ubatch.n_tokens >= pipe_min_tokens) {
            const int la = 2*pg_next;
            const int lb = la + 1;
            pg_next ^= 1;

            static const bool pipe_debug = ggml_env_flag("LLAMA_LANES_DEBUG", false);
            const int64_t t0_us = pipe_debug ? ggml_time_us() : 0;

            pipeline_active = true;
            auto * res_a = prepare_ubatch(ubatch, gtype, mctx.get(), status, la);
            if (!res_a) {
                pipeline_active = false;
                if (pg.pending) { pair_flush(); }
                return handle_failure({&ubatch}, status);
            }

            // take the next ubatch as the partner if it is big enough to pipeline
            llama_ubatch       ubatch_b    = {};
            llm_graph_result * res_b       = nullptr;
            int32_t            n_outputs_b = 0;
            bool               have_b      = false;
            more = mctx->next();
            if (more && mctx->get_ubatch().n_tokens >= pipe_min_tokens) {
                ubatch_b    = mctx->get_ubatch();
                n_outputs_b = count_outputs(ubatch_b);
                n_outputs   = n_outputs_b;
                res_b = prepare_ubatch(ubatch_b, gtype, mctx.get(), status, lb);
                if (!res_b) {
                    pipeline_active = false;
                    if (pg.pending) { pair_flush(); }
                    return handle_failure({&ubatch, &ubatch_b}, status);
                }
                have_b = true;
            }
            const int64_t t1_us = pipe_debug ? ggml_time_us() : 0;

            if (ggml_backend_sched_last_remote_split(lane_sched(la)) < 0 ||
                    (have_b && ggml_backend_sched_last_remote_split(lane_sched(lb)) < 0)) {
                // no remote split: compute whole, in order
                if (pg.pending) { pair_flush(); }
                status = graph_compute_lane(res_a->get_gf(), la);
                if (status == GGML_STATUS_SUCCESS) {
                    extract_outputs(res_a, ubatch, n_outputs_a, lane_sched(la));
                }
                if (status == GGML_STATUS_SUCCESS && have_b) {
                    status = graph_compute_lane(res_b->get_gf(), lb);
                    if (status == GGML_STATUS_SUCCESS) {
                        extract_outputs(res_b, ubatch_b, n_outputs_b, lane_sched(lb));
                    }
                }
                pipeline_active = false;
                if (status != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch}, status);
                }
                if (have_b) {
                    more = mctx->next();
                }
                continue;
            }

            status = have_b ? graph_compute_head_pair(la, lb) : graph_compute_head(la);
            const int64_t t2_us = pipe_debug ? ggml_time_us() : 0;
            if (status != GGML_STATUS_SUCCESS) {
                pipeline_active = false;
                LLAMA_LOG_ERROR("%s: failed to compute paired graph head, compute status: %d\n", __func__, status);
                return handle_failure({&ubatch}, status);
            }

            const bool had_pending = pg.pending;
            if (pg.pending) {
                status = pair_flush();
                if (status != GGML_STATUS_SUCCESS) {
                    pipeline_active = false;
                    LLAMA_LOG_ERROR("%s: failed to compute graph tail, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch}, status);
                }
            }
            if (pipe_debug) {
                const int64_t t3_us = ggml_time_us();
                LLAMA_LOG_INFO("pipe-debug: pair lanes %d/%d, %u+%u tokens: prepare %.0f ms, heads %.0f ms, %s %.0f ms\n",
                        la, lb, ubatch.n_tokens, have_b ? ubatch_b.n_tokens : 0, (t1_us - t0_us) / 1000.0, (t2_us - t1_us) / 1000.0,
                        had_pending ? "previous tails+wait" : "no previous", (t3_us - t2_us) / 1000.0);
            }

            pg.pending = true;
            pg.have_b  = have_b;
            pg.la      = la;
            pg.lb      = lb;
            pg.res_a   = res_a;
            pg.res_b   = res_b;
            pg.ua      = ubatch;
            pg.ub      = ubatch_b;
            pg.na      = n_outputs_a;
            pg.nb      = n_outputs_b;

            if (have_b) {
                more = mctx->next();
            }
            if (!more) {
                const int64_t t4_us = pipe_debug ? ggml_time_us() : 0;
                status = pair_flush();
                if (pipe_debug) {
                    LLAMA_LOG_INFO("pipe-debug: final tails+wait %.0f ms\n", (ggml_time_us() - t4_us) / 1000.0);
                }
                pipeline_active = false;
                if (status != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: failed to compute graph tail, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch}, status);
                }
            }
            continue;
        }

        if (use_lanes && prefill_pipeline && ubatch.n_tokens >= pipe_min_tokens) {
            const int lane = pipe_next_lane;
            pipe_next_lane ^= 1;

            static const bool pipe_debug = ggml_env_flag("LLAMA_LANES_DEBUG", false);
            const int64_t t0_us = pipe_debug ? ggml_time_us() : 0;

            pipeline_active = true;
            auto * res = prepare_ubatch(ubatch, gtype, mctx.get(), status, lane);
            const int64_t t1_us = pipe_debug ? ggml_time_us() : 0;
            if (!res) {
                pipeline_active = false;
                if (pipe_pending) { pipe_flush(); }
                return handle_failure({&ubatch}, status);
            }

            ggml_backend_sched_t sched = lane_sched(lane);   // halo-hybrid: shadows the member (UPSTREAM.md, checklist 5)
            if (ggml_backend_sched_first_remote_split(sched) < 0) {
                // no remote split in this graph: compute it whole, in order
                if (pipe_pending) { pipe_flush(); }
                status = graph_compute_lane(res->get_gf(), lane);
                pipeline_active = false;
                if (status != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch}, status);
                }
                extract_outputs(res, ubatch, n_outputs_a, sched);
                more = mctx->next();
                continue;
            }

            status = graph_compute_head(lane);
            const int64_t t2_us = pipe_debug ? ggml_time_us() : 0;
            if (status != GGML_STATUS_SUCCESS) {
                pipeline_active = false;
                LLAMA_LOG_ERROR("%s: failed to compute graph head, compute status: %d\n", __func__, status);
                return handle_failure({&ubatch}, status);
            }

            const bool had_pending = pipe_pending;
            if (pipe_pending) {
                status = pipe_flush();
                if (status != GGML_STATUS_SUCCESS) {
                    pipeline_active = false;
                    LLAMA_LOG_ERROR("%s: failed to compute graph tail, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch}, status);
                }
            }
            if (pipe_debug) {
                const int64_t t3_us = ggml_time_us();
                LLAMA_LOG_INFO("pipe-debug: lane %d, %u tokens: prepare %.0f ms, head %.0f ms (splits %d, cut at %d), %s %.0f ms\n",
                        lane, ubatch.n_tokens, (t1_us - t0_us) / 1000.0, (t2_us - t1_us) / 1000.0,
                        ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_last_remote_split(sched),
                        had_pending ? "previous tail+wait" : "no previous", (t3_us - t2_us) / 1000.0);
            }

            pipe_pending   = true;
            pipe_res       = res;
            pipe_ubatch    = ubatch;
            pipe_n_outputs = n_outputs_a;
            pipe_lane      = lane;

            more = mctx->next();
            if (!more) {
                const int64_t t4_us = pipe_debug ? ggml_time_us() : 0;
                status = pipe_flush();
                if (pipe_debug) {
                    LLAMA_LOG_INFO("pipe-debug: final tail+wait %.0f ms\n", (ggml_time_us() - t4_us) / 1000.0);
                }
                pipeline_active = false;
                if (status != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: failed to compute graph tail, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch}, status);
                }
            }
            continue;
        }

        if (pg.pending) {
            // a small ubatch follows a pipelined pair: finish it first, in order
            status = pair_flush();
            pipeline_active = false;
            if (status != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute graph tail, compute status: %d\n", __func__, status);
                return handle_failure({&ubatch}, status);
            }
        }

        if (pipe_pending) {
            // a small ubatch follows the pipelined ones: finish those first, in order
            status = pipe_flush();
            pipeline_active = false;
            if (status != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute graph tail, compute status: %d\n", __func__, status);
                return handle_failure({&ubatch}, status);
            }
        }

        // halo-hybrid: multi-width decode graph+scheduler cache (LLAMA_DEC_GRAPH_CACHE).
        // Keeps separate lightweight schedulers per (n_tokens, n_outputs) for small single-ubatch decode/verify steps
        // so varying speculative draft lengths keep 100% graph reuse and HIP/CUDA graph replay.
        const bool can_dec_cache =
            dec_cache_slots > 0 &&
            !graph_reuse_disable &&
            !cparams.pipeline_parallel &&
            !cparams.training &&
            !pipeline_active &&
            ubatch.n_tokens >= 1 && ubatch.n_tokens <= DEC_CACHE_MAX_TOKENS &&
            n_outputs_a > 0 &&
            (gtype == LLM_GRAPH_TYPE_DEFAULT || gtype == LLM_GRAPH_TYPE_DECODER) &&
            !(use_lanes && ubatch.n_tokens > 1 && mctx->peek_ubatch(1) && mctx->peek_ubatch(1)->n_tokens > 1);

        if (can_dec_cache) {
            if (cparams.prefill_lanes >= 2 && lanes_sync_pending) {
                ggml_backend_sched_synchronize(sched.get());
                ggml_backend_sched_synchronize(sched_lane.get());
                for (int x = 0; x < 2; ++x) {
                    if (sched_lane_x[x]) {
                        ggml_backend_sched_synchronize(sched_lane_x[x].get());
                    }
                }
                lanes_sync_pending = false;
            }

            if (mctx && !mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
                return handle_failure({&ubatch}, GGML_STATUS_FAILED);
            }

            // locate or allocate/evict LRU slot for (n_tokens, n_outputs)
            size_t slot_idx = dec_cache.size();
            for (size_t si = 0; si < dec_cache.size(); ++si) {
                if (dec_cache[si].n_tokens == ubatch.n_tokens && dec_cache[si].n_outputs == (uint32_t) n_outputs_a) {
                    slot_idx = si;
                    break;
                }
            }
            bool slot_new = false;
            if (slot_idx == dec_cache.size()) {
                if (dec_cache.size() < dec_cache_slots) {
                    dec_cache_entry ne;
                    ne.n_tokens  = ubatch.n_tokens;
                    ne.n_outputs = (uint32_t) n_outputs_a;
                    ne.res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
                    ne.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                            gf_res_reserve->get_max_nodes(), false, cparams.op_offload));
                    ggml_backend_sched_set_copy_callback(ne.sched.get(), sched_copy_experts, this);
                    if (async_inputs) {
                        ggml_backend_sched_set_async_inputs(ne.sched.get(), true);
                    }
                    dec_cache.push_back(std::move(ne));
                    slot_idx = dec_cache.size() - 1;
                    slot_new = true;
                } else {
                    size_t lru = 0;
                    for (size_t si = 1; si < dec_cache.size(); ++si) {
                        if (dec_cache[si].last_use < dec_cache[lru].last_use) {
                            lru = si;
                        }
                    }
                    slot_idx = lru;
                    if (dec_cache[slot_idx].dirty && dec_cache[slot_idx].sched) {
                        ggml_backend_sched_synchronize(dec_cache[slot_idx].sched.get());
                        dec_cache[slot_idx].dirty = false;
                    }
                    dec_cache[slot_idx].n_tokens  = ubatch.n_tokens;
                    dec_cache[slot_idx].n_outputs = (uint32_t) n_outputs_a;
                }
            }

            auto & entry = dec_cache[slot_idx];
            entry.last_use = ++dec_cache_tick;

            ggml_backend_sched_t dsched = entry.sched.get();
            llm_graph_result   * dres   = entry.res.get();
            if (use_lanes) {
                const bool small_eager = ggml_env_flag("LLAMA_LANES_SMALL_EAGER", !has_remote_backend);
                ggml_backend_sched_set_eager_copies(dsched, small_eager);
                ggml_backend_sched_set_remote_fetch(dsched, prefill_pipeline && small_eager && remote_fetch_enabled);
            }
            ggml_backend_sched_set_local_sync(dsched, false);

            auto gparams = graph_params(dres, ubatch, mctx.get(), gtype, 0);
            gparams.sched = dsched;

            static const int prep_debug_lvl = (int) ggml_env_int("LLAMA_LANES_DEBUG", 0);
            const int64_t tp1 = prep_debug_lvl >= 2 ? ggml_time_us() : 0;
            int64_t tp2 = tp1, tp3 = tp1, tp4 = tp1;
            bool reused = false;
            bool fallback_main = false;

            if (dres->can_reuse(gparams)) {
                n_reused++;
                reused = true;
            } else {
                dres->reset();
                ggml_backend_sched_reset(dsched);
                ggml_backend_sched_set_eval_callback(dsched, cparams.cb_eval, cparams.cb_eval_user_data);

                sched_build = dsched;
                auto * gf = model.build_graph(gparams);
                sched_build = nullptr;
                tp2 = prep_debug_lvl >= 2 ? ggml_time_us() : 0;

                if (!gf) {
                    LLAMA_LOG_ERROR("%s: failed to initialize decode-cache graph\n", __func__);
                    return handle_failure({&ubatch}, GGML_STATUS_FAILED);
                }

                ggml_backend_sched_set_overlap_cut(dsched, true);
                if (!ggml_backend_sched_alloc_graph(dsched, gf)) {
                    // tight VRAM: drop this decode-cache slot and fall back cleanly to the main scheduler
                    LLAMA_LOG_WARN("%s: decode-cache alloc failed for n_tokens=%u; falling back to main scheduler\n",
                            __func__, ubatch.n_tokens);
                    dec_cache.erase(dec_cache.begin() + (ptrdiff_t) slot_idx);
                    dec_cache_slots = (uint32_t) dec_cache.size();
                    fallback_main = true;
                } else {
                    tp3 = prep_debug_lvl >= 2 ? ggml_time_us() : 0;
                    if (slot_new && prep_debug_lvl >= 1) {
                        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
                            const size_t sz = ggml_backend_sched_get_buffer_size(dsched, backend_ptrs[bi]);
                            if (sz > 1) {
                                LLAMA_LOG_INFO("%s: dec-cache[%u/%d] %10s compute buffer = %6.2f MiB\n",
                                        __func__, ubatch.n_tokens, n_outputs_a,
                                        ggml_backend_buft_name(backend_buft[bi]), sz / 1024.0 / 1024.0);
                            }
                        }
                    }
                }
            }

            if (fallback_main) {
                // mctx->apply() already ran above; build directly on lane 0's main scheduler
                auto * mres = lane_res(0).get();
                ggml_backend_sched_t msched = sched.get();
                gf_res_prev_active = nullptr;
                mres->reset();
                ggml_backend_sched_reset(msched);
                ggml_backend_sched_set_eval_callback(msched, cparams.cb_eval, cparams.cb_eval_user_data);
                auto mgparams = graph_params(mres, ubatch, mctx.get(), gtype, 0);
                sched_build = msched;
                auto * mgf = model.build_graph(mgparams);
                sched_build = nullptr;
                if (!mgf) {
                    return handle_failure({&ubatch}, GGML_STATUS_FAILED);
                }
                ggml_backend_sched_set_overlap_cut(msched, true);
                if (!ggml_backend_sched_alloc_graph(msched, mgf)) {
                    return handle_failure({&ubatch}, GGML_STATUS_ALLOC_FAILED);
                }
                gf_res_prev_active = mres;
                if (async_inputs) {
                    ggml_backend_sched_synchronize(msched);
                }
                mres->set_inputs(&ubatch);
                status = graph_compute(mgf, ubatch.n_tokens > 1);
                if (status != GGML_STATUS_SUCCESS) {
                    return handle_failure({&ubatch}, status);
                }
                ingest_flush(true);
                extract_outputs(mres, ubatch, n_outputs_a, msched);
                more = mctx->next();
                continue;
            }

            if (async_inputs) {
                ggml_backend_sched_synchronize(dsched);
            }
            tp4 = prep_debug_lvl >= 2 ? ggml_time_us() : 0;
            dres->set_inputs(&ubatch);

            if (prep_debug_lvl >= 2) {
                const int64_t tp5 = ggml_time_us();
                LLAMA_LOG_INFO("prep-debug-us: %u tokens (dec-cache): %s build %lld, alloc %lld, sync %lld, set_inputs %lld\n",
                        ubatch.n_tokens, reused ? "reused," : "new,",
                        (long long) (tp2 - tp1), (long long) (tp3 - tp2), (long long) (tp4 - tp3), (long long) (tp5 - tp4));
            }

            graph_compute_set_threads(ubatch.n_tokens > 1);
            copy_experts.reset();
            status = ggml_backend_sched_graph_compute_async(dsched, dres->get_gf());
            if (status != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: dec-cache graph_compute_async failed with error %d\n", __func__, status);
                return handle_failure({&ubatch}, status);
            }
            entry.dirty      = true;
            dec_sync_pending = true;

            ingest_flush(true);
            extract_outputs(dres, ubatch, n_outputs_a, dsched);

            more = mctx->next();
            continue;
        }

        if (use_lanes && ubatch.n_tokens > 1) {
            auto * res_a = prepare_ubatch(ubatch, gtype, mctx.get(), status, 0);
            if (!res_a) {
                return handle_failure({&ubatch}, status);
            }

            more = mctx->next();

            if (more && mctx->get_ubatch().n_tokens > 1) {
                const llama_ubatch ubatch_b = mctx->get_ubatch();

                const int32_t n_outputs_b = count_outputs(ubatch_b);
                n_outputs = n_outputs_b;

                auto * res_b = prepare_ubatch(ubatch_b, gtype, mctx.get(), status, 1);
                if (!res_b) {
                    return handle_failure({&ubatch, &ubatch_b}, status);
                }

                // LLAMA_LANES_DEBUG=4: the per-lane prep timings without this pair-end wait, which hides cross-call overlap
                static const bool lanes_debug = ggml_env_int("LLAMA_LANES_DEBUG", 0) >= 1 && ggml_env_int("LLAMA_LANES_DEBUG", 0) < 4;
                const int64_t t_pair_us = lanes_debug ? ggml_time_us() : 0;

                status = graph_compute_pair(true);
                if (status != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: failed to compute graph pair, compute status: %d\n", __func__, status);
                    return handle_failure({&ubatch, &ubatch_b}, status);
                }
                ingest_flush(true);   // the previous pair's deferred draft ingest, now overlapping this pair

                if (lanes_debug) {
                    ggml_backend_sched_synchronize(sched.get());
                    ggml_backend_sched_synchronize(sched_lane.get());
                    const double ms = (ggml_time_us() - t_pair_us) / 1000.0;
                    LLAMA_LOG_INFO("lanes-debug: pair a=%u b=%u tokens, outputs a=%d b=%d, splits %d/%d, %.0f ms -> %.0f tok/s\n",
                        ubatch.n_tokens, ubatch_b.n_tokens, n_outputs_a, n_outputs_b,
                        ggml_backend_sched_get_n_splits(sched.get()), ggml_backend_sched_get_n_splits(sched_lane.get()),
                        ms, (ubatch.n_tokens + ubatch_b.n_tokens) / ms * 1000.0);
                }

                extract_outputs(res_a, ubatch,   n_outputs_a, sched.get());
                extract_outputs(res_b, ubatch_b, n_outputs_b, sched_lane.get());

                more = mctx->next();
                continue;
            }

            // no partner (last ubatch, or the next one is a single token): compute this one alone
            status = graph_compute(res_a->get_gf(), true);
            if (status != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
                return handle_failure({&ubatch}, status);
            }
            ingest_flush(true);

            extract_outputs(res_a, ubatch, n_outputs_a, sched.get());
            continue;
        }

        const auto * res = process_ubatch(ubatch, gtype, mctx.get(), status);

        if (!res) {
            return handle_failure({&ubatch}, status);
        }
        ingest_flush(true);

        extract_outputs(res, ubatch, n_outputs_a, sched.get());

        more = mctx->next();
    }

    ingest_flush(true);   // the last pair's deferred draft ingest

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.get_vocab();

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    // LFM2 builds logits only when embeddings are off, and set_embeddings() does not re-reserve
    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;
    size_t dfly2_bytes = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // the DFly2 taps: the last rows' normed state and, per tapped layer, their picks with the mask over them
    if (cparams.dfly2_taps) {
        dfly2_bytes = LLAMA_DFLY2_TAP_ROWS * ((size_t) n_embd * sizeof(float) +
            cparams.dfly2_n_tap_layers * get_dfly2_n_picks() * (sizeof(int32_t) + sizeof(float)));
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    dfly2_hidden.size = cparams.dfly2_taps ? (size_t) n_embd * LLAMA_DFLY2_TAP_ROWS : 0;
    dfly2_conf.size = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DFLY2_HEAD ? n_batch : 0;

    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count +
         dfly2_conf.size + backend_float_count) * sizeof(float) +
        dfly2_bytes +
        (                                                   backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            dfly2_hidden.data = nullptr;
            dfly2_conf.data = nullptr;
            dfly2_picks.clear();
            dfly2_masks.clear();
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    dfly2_hidden = cparams.dfly2_taps
        ? buffer_view<float>{(float *) (base + offset), dfly2_hidden.size}
        : buffer_view<float>{nullptr, 0};
    offset += dfly2_hidden.size * sizeof(float);

    dfly2_conf = dfly2_conf.size > 0
        ? buffer_view<float>{(float *) (base + offset), dfly2_conf.size}
        : buffer_view<float>{nullptr, 0};
    offset += dfly2_conf.size * sizeof(float);

    dfly2_picks.clear();
    dfly2_masks.clear();
    for (uint32_t il = 0; il < cparams.dfly2_n_tap_layers; ++il) {
        const size_t rows = get_dfly2_n_picks() * LLAMA_DFLY2_TAP_ROWS;
        dfly2_picks.push_back({(int32_t *) (base + offset), rows});
        offset += rows * sizeof(int32_t);
        dfly2_masks.push_back({(float *) (base + offset), rows});
        offset += rows * sizeof(float);
    }

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    if (n_outputs_max > cparams.n_outputs_max) {
        LLAMA_LOG_ERROR("%s: n_outputs %d (seqs %u) exceeds n_outputs_max %u\n", __func__, n_outputs,
                cparams.n_seq_max, cparams.n_outputs_max);
    }
    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens, ggml_backend_sched_t sched) {
    if (!sched) {
        sched = this->sched.get();
    }
    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.get_vocab().n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5NEXT || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below runs out by ubatch 3840: KDA costs 182 nodes + ~16/token
        // per layer, so 34 KDA layers alone need 6.2k + 31.9*n_tokens before DSA or the MoE
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_HY_V4_FLASH_DFLY2 ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    uint32_t n_sampling_nodes = 0;
    uint32_t n_sampling_nodes_max = 0;
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        const uint32_t n_nodes = llama_sampler_backend_n_nodes(sampler);
        n_sampling_nodes += n_nodes;
        if (cparams.n_outputs_max_per_seq > 1) {
            n_sampling_nodes_max = std::max(n_sampling_nodes_max, n_nodes);
        }
    }

    const uint32_t n_sampling_outputs_max = std::min<uint64_t>(
            std::min(n_tokens, cparams.n_outputs_max),
            (uint64_t) cparams.n_seq_max * cparams.n_outputs_max_per_seq);

    res += n_sampling_nodes;
    if (n_sampling_outputs_max > 1) {
        res += (n_sampling_outputs_max - 1) * n_sampling_nodes_max;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    auto & res = gf_res_prev[n_outputs > 0];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes, int lane) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);
    GGML_ASSERT(lane_sched(lane) != nullptr);

    ggml_backend_sched_t sched = lane_sched(lane);   // halo-hybrid: shadows the member (UPSTREAM.md, checklist 5)

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched);

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    if (lane == 0) {
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;
        reset_dec_cache(false);
    } else {
        lane_res(lane)->reset();
    }

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type), lane);

    res->reset();

    sched_build = sched;
    auto * gf = model.build_graph(gparams);
    sched_build = nullptr;

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;


    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched, gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched, gf);
        }
    } else if (!ggml_backend_sched_reserve(sched, gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        // a failed reserve can free the compute buffer, and a new one at the same address does not hold the MoE cache banks
        if (moe_cache) {
            moe_cache->borrow_invalidate();
        }
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                                     int   lane) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ lane_sched(lane),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.prec_policy =*/ &model.prec_policy,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.dfly2_ac_kv =*/ dfly2_ac_kv.empty() ? nullptr : dfly2_ac_kv.data(),
        /*.dfly2_ac_slot =*/ &dfly2_ac_slot,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    // the graph has the wiring of the plan before it but outgrew it: no reserved widest graph covers its class (one
    // that was never reserved for, or a cache state that changed shape). Forget the reservations, so the next ubatch
    // of every class reserves its widest graph again for the cache state at hand instead of growing a narrow one.
    if (!backend_ids_changed) {
        lctx->plans_reserved.clear();
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d, splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

void llama_context::graph_compute_set_threads(bool batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    graph_compute_set_threads(batched);
    sync_dec_cache();

    // eager copies and async inputs (two-lane prefill) require that the previous graph is done before the
    // next one is submitted on the same scheduler; process_ubatch already synchronizes before set_inputs,
    // so this only has to cover a graph that follows a pair without going through it (memory updates).
    // Synchronizing before every graph cost half the decode rate on the two-host layout, where a
    // synchronize is a round trip to the remote device.
    if (cparams.prefill_lanes >= 2 && lanes_sync_pending) {
        ggml_backend_sched_synchronize(sched.get());
        ggml_backend_sched_synchronize(sched_lane.get());
        for (int x = 0; x < 2; ++x) {
            if (sched_lane_x[x]) {
                ggml_backend_sched_synchronize(sched_lane_x[x].get());
            }
        }
        lanes_sync_pending = false;
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

ggml_status llama_context::graph_compute_pair(bool batched) {
    GGML_ASSERT(sched_lane);

    graph_compute_set_threads(batched);
    sync_dec_cache();
    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async_pair(sched.get(), sched_lane.get());
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async_pair failed with error %d\n", __func__, status);
    }
    lanes_sync_pending = true;

    return status;
}

ggml_status llama_context::graph_compute_lane(ggml_cgraph * gf, int lane) {
    if (lane == 0) {
        return graph_compute(gf, true);
    }
    GGML_ASSERT(lane_sched(lane));
    graph_compute_set_threads(true);
    copy_experts.reset();
    auto status = ggml_backend_sched_graph_compute_async(lane_sched(lane), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }
    lanes_sync_pending = true;
    return status;
}

ggml_status llama_context::graph_compute_head_pair(int lane_a, int lane_b) {
    GGML_ASSERT(lane_sched(lane_a) && lane_sched(lane_b));
    graph_compute_set_threads(true);
    sync_dec_cache();
    copy_experts.reset();
    auto status = ggml_backend_sched_graph_compute_async_head_pair(lane_sched(lane_a), lane_sched(lane_b));
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async_head_pair failed with error %d\n", __func__, status);
    }
    lanes_sync_pending = true;
    return status;
}

ggml_status llama_context::graph_compute_head(int lane) {
    GGML_ASSERT(lane_sched(lane));
    graph_compute_set_threads(true);
    sync_dec_cache();
    copy_experts.reset();
    auto status = ggml_backend_sched_graph_compute_async_head(lane_sched(lane));
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async_head failed with error %d\n", __func__, status);
    }
    lanes_sync_pending = true;
    return status;
}

ggml_status llama_context::graph_compute_tail(int lane) {
    GGML_ASSERT(lane_sched(lane));
    auto status = ggml_backend_sched_graph_compute_async_tail(lane_sched(lane));
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async_tail failed with error %d\n", __func__, status);
    }
    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e && !lctx->moe_cache->upload_experts(src, dst, next*expert_size, (e - next)*expert_size)) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0 && !(lctx->moe_cache && lctx->moe_cache->upload_experts(src, dst, offset, size))) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    if (lctx->moe_cache) {
        lctx->moe_cache->flush_uploads(backend);
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        // halo-hybrid: the scheduler of the graph being built; shadows the member so a merged-in sched.get() fails to compile
        ggml_backend_sched_t sched = sched_build ? sched_build : this->sched.get();
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        // halo-hybrid: a device-built mask instance belongs to the device of its consumer layer, always
        // (the same for the hyper-connection flat norm: it has no weights, so the scheduler runs it where its input
        // was produced and ships the [n_embd*hc, n] result across the host link on top of the residual that crosses
        // anyway; on the layer's device it reads the routed view of that residual instead: -64 MiB per 1024 tokens)
        // halo-hybrid (P4): the f16 -> f32 cast of the MoE input runs on the experts' device (the f16 cast stays on the
        // layer's device with the mask-device rule below), so only the f16 copy crosses the host link
        if (il != -1 && strcmp(name, LLM_PLACE_MOE_IN_F32) == 0) {
            const ggml_tensor * we = model.layers[il].ffn_gate_exps ? model.layers[il].ffn_gate_exps : model.layers[il].ffn_gate_up_exps;
            if (we && we->buffer) {
                ggml_backend_dev_t dev_exp = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(we->buffer));
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_exp && ggml_backend_supports_op(backend.get(), cur)) {
                        ggml_backend_sched_set_tensor_backend(sched, cur, backend.get());
                    }
                }
            }
            return;
        }
        const bool mask_dev = il != -1 && (strncmp(name, LLM_PLACE_KQ_MASK_DEV, strlen(LLM_PLACE_KQ_MASK_DEV)) == 0 ||
                                           strcmp(name, LLM_PLACE_HC_FLAT_NORM) == 0 || strcmp(name, LLM_PLACE_MOE_IN_F16) == 0);
        if (ubatch.n_tokens < 32 || full_offload || mask_dev) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0 || mask_dev)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = winfo.size/ggml_element_size(winfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = rinfo.size/ggml_element_size(rinfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                const size_t   el   = ggml_element_size(src_t);
                const int64_t n_el = (int64_t) (n_copy / el);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else if (!sched_child) {
        // the compute buffers shared with the parent context are counted by the parent
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (sched_lane) {
                ret[buft].compute += ggml_backend_sched_get_buffer_size(sched_lane.get(), backend);
            }
            for (int x = 0; x < 2; ++x) {
                if (sched_lane_x[x]) {
                    ret[buft].compute += ggml_backend_sched_get_buffer_size(sched_lane_x[x].get(), backend);
                }
            }
        }
    }
    return ret;
}

llama_test_moe_cache_borrow_info llama_context::moe_cache_borrow_info(ggml_backend_dev_t dev) const {
    return moe_cache ? moe_cache->borrow_info(dev) : llama_test_moe_cache_borrow_info{};
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        // (halo-hybrid: compat lives as long as balloc is used below - balloc borrows its embeddings)
        llama_batch_compat compat(this, batch);
        if (!balloc->init(*compat.batch_ext, model.get_vocab(), true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.dfly2_taps                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4) && params.type_k != params.type_v &&
            model->arch != LLM_ARCH_HY_V4_FLASH && model->arch != LLM_ARCH_HY_V4_FLASH_DFLY2) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (model->arch == LLM_ARCH_HY_V4_FLASH && ggml_is_quantized(params.type_k) &&
            params.type_k != GGML_TYPE_Q8_0) {
        LLAMA_LOG_ERROR("%s: hy_v4_flash supports an f16 or q8_0 MLA K cache, got %s\n", __func__, ggml_type_name(params.type_k));
        return nullptr;
    }
    if (model->arch == LLM_ARCH_HY_V4_FLASH && ggml_is_quantized(params.type_k) &&
            params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: the hy_v4_flash quantized MLA cache requires flash attention (-fa on)\n", __func__);
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

uint32_t llama_n_prefill_lanes(const llama_context * ctx) {
    return ctx->n_prefill_lanes();
}

void llama_prefetch_hint(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, int32_t n_lead, llama_pos pos0, llama_seq_id seq_id) {
    ctx->prefetch_hint(tokens, n_tokens, n_lead, pos0, seq_id);
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_dfly2_taps(llama_context * ctx, bool value) {
    ctx->set_dfly2_taps(value);
}

void llama_set_dfly2_tap_layers(llama_context * ctx, const int32_t * layers, uint32_t n) {
    ctx->set_dfly2_tap_layers(layers, n);
}

void llama_set_dfly2_device_taps(llama_context * ctx, bool value) {
    ctx->set_dfly2_device_taps(value);
}

void llama_set_dfly2_causal(llama_context * ctx, bool value) {
    ctx->set_dfly2_causal(value);
}

ggml_tensor * llama_dfly2_hidden_tensor(llama_context * ctx) {
    return ctx->get_dfly2_hidden_tensor();
}

ggml_tensor * llama_dfly2_pick_tensor(llama_context * ctx, int32_t i) {
    return i >= 0 ? ctx->get_dfly2_pick_tensor((uint32_t) i) : nullptr;
}

ggml_tensor * llama_dfly2_mask_tensor(llama_context * ctx, int32_t i) {
    return i >= 0 ? ctx->get_dfly2_mask_tensor((uint32_t) i) : nullptr;
}

ggml_backend_t llama_dfly2_hidden_backend(llama_context * ctx) {
    return ctx->get_dfly2_hidden_backend();
}

ggml_backend_t llama_dfly2_pick_backend(llama_context * ctx, int32_t i) {
    return i >= 0 ? ctx->get_dfly2_pick_backend((uint32_t) i) : nullptr;
}

ggml_backend_t llama_dfly2_mask_backend(llama_context * ctx, int32_t i) {
    return i >= 0 ? ctx->get_dfly2_mask_backend((uint32_t) i) : nullptr;
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

void llama_set_draft_vocab(llama_context * ctx, int32_t prefix, int32_t tail) {
    ctx->set_draft_vocab(prefix, tail);
}

void llama_set_seq_keep_whole(llama_context * ctx, uint32_t n) {
    ctx->set_seq_keep_whole(n);
}

void llama_set_ubatch_done_callback(llama_context * ctx, llama_ubatch_done_callback cb, void * user_data) {
    ctx->set_ubatch_done_callback(cb, user_data);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_dfly2_hidden(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_dfly2_hidden();
}

int32_t * llama_get_dfly2_picks_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_dfly2_picks_ith(i);
}

float * llama_get_dfly2_masks_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_dfly2_masks_ith(i);
}

uint32_t llama_get_dfly2_rows(const llama_context * ctx) {
    return ctx->get_dfly2_n_rows();
}

float * llama_get_dfly2_conf(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_dfly2_conf();
}

uint32_t llama_get_dfly2_n_tap_layers(const llama_context * ctx) {
    return ctx->get_dfly2_keys_n();
}

size_t llama_dfly2_n_picks(const llama_context * ctx) {
    return ctx->get_dfly2_n_picks();
}

void llama_set_dfly2_tap_row(llama_context * ctx, int32_t row) {
    ctx->set_dfly2_tap_row(row);
}

void llama_context::set_dfly2_ac(const float * kv, int32_t slot) {
    if (dfly2_ac_kv.empty()) {
        return;
    }
    std::copy_n(kv, dfly2_ac_kv.size(), dfly2_ac_kv.data());
    dfly2_ac_slot = slot;
    dfly2_ac_ready = false;
}

void llama_set_dfly2_ac(llama_context * ctx, const float * kv, int32_t slot) {
    ctx->set_dfly2_ac(kv, slot);
}

const float * llama_get_dfly2_ac_key(llama_context * ctx) {
    ctx->synchronize();
    return ctx->get_dfly2_ac_key();
}

// the tapped sparse layer's K storage in the target's attention cache, [n_embd_k_mla, n_cells] f16:
// the drafter's block graph gathers its picks from it on the device, as it would from its own cache
ggml_tensor * llama_dfly2_target_k(llama_context * ctx, ggml_context * gctx, int32_t il) {
    auto * mem = llama_get_memory(ctx);
    auto * iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem);
    auto * dsa = iswa ? iswa->get_dsa() : nullptr;
    if (!dsa || !dsa->get_mla()) {
        LLAMA_LOG_ERROR("%s: the target has no sparse MLA cache for layer %d\n", __func__, il);
        return nullptr;
    }
    ggml_tensor * k = dsa->get_mla()->get_k_all_cells(gctx, il);
    if (!k) {
        LLAMA_LOG_ERROR("%s: layer %d is not in the target's attention cache\n", __func__, il);
    }
    return k;
}

const void * llama_dfly2_target_k_host(llama_context * ctx, int32_t il) {
    auto * mem = llama_get_memory(ctx);
    auto * iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem);
    auto * dsa = iswa ? iswa->get_dsa() : nullptr;
    return dsa && dsa->get_mla() ? dsa->get_mla()->get_stream_host(il) : nullptr;
}

ggml_backend_buffer_type_t llama_dfly2_target_k_buft(llama_context * ctx, int32_t il) {
    auto * mem = llama_get_memory(ctx);
    auto * iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem);
    auto * dsa = iswa ? iswa->get_dsa() : nullptr;
    if (!dsa || !dsa->get_mla()) {
        return nullptr;
    }
    ggml_tensor * k = dsa->get_mla()->get_k_storage(il);
    return k && k->buffer ? ggml_backend_buffer_get_type(k->buffer) : nullptr;
}

size_t llama_dfly2_target_k_stride(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    auto * iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem);
    auto * dsa = iswa ? iswa->get_dsa() : nullptr;
    return dsa && dsa->get_mla() ? dsa->get_mla()->get_stream_stride() : 0;
}

ggml_type llama_dfly2_target_k_type(llama_context * ctx, int32_t il) {
    auto * mem = llama_get_memory(ctx);
    auto * iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem);
    auto * dsa = iswa ? iswa->get_dsa() : nullptr;
    ggml_tensor * k = dsa && dsa->get_mla() ? dsa->get_mla()->get_k_storage(il) : nullptr;
    return k ? k->type : GGML_TYPE_F16;
}

bool llama_dfly2_target_streamed(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    auto * iswa = dynamic_cast<llama_kv_cache_dsa_iswa *>(mem);
    auto * dsa = iswa ? iswa->get_dsa() : nullptr;
    return dsa && dsa->get_mla() && dsa->get_mla()->get_stream();
}

uint32_t llama_model_dfly2_n_target_layers(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 ? model->hparams.dfly2_n_target_layers : 0;
}

int32_t llama_model_dfly2_target_layer(const llama_model * model, uint32_t i) {
    if (model->arch != LLM_ARCH_HY_V4_FLASH_DFLY2 || i >= model->hparams.dfly2_n_target_layers) {
        return -1;
    }
    return model->hparams.dfly2_target_layers[i];
}

uint32_t llama_model_dfly2_topk(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 ? model->hparams.dfly2_topk() : 0;
}

llama_token llama_model_dfly2_mask_token(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 ? (llama_token) model->hparams.dfly2_mask_token : LLAMA_TOKEN_NULL;
}

uint32_t llama_model_dfly2_n_speculative(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 ? model->hparams.dfly2_n_speculative : 0;
}

uint32_t llama_model_dfly2_block_size(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 ? model->hparams.dfly2_block_size : 0;
}

bool llama_model_dfly2_has_confidence(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 && model->hparams.dfly2_has_confidence;
}

bool llama_model_dfly2_has_ac(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2 && model->hparams.dfly2_has_ac;
}

uint32_t llama_model_dfly2_n_latent(const llama_model * model) {
    return model->arch == LLM_ARCH_HY_V4_FLASH_DFLY2
        ? model->hparams.n_lora_kv + model->hparams.n_rot() : 0;
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev) {
    return ctx->moe_cache_borrow_info(dev);
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
