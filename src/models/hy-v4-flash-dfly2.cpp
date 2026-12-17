#include "models.h"

#include "llama-cparams.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-model-loader.h"
#include "hy-v4-flash-rope.h"
#include "ggml-env.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

void llama_model_hy_v4_flash_dfly2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
    // the checkpoint is trained with interleaved mrope_section [12,10,10]; the published draft conversion dropped
    // the key. Match the target's reference fallback.
    if (!hparams.use_mrope()) {
        hparams.rope_sections = {12, 10, 10, 0};
    }
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);

    ml.get_key(LLM_KV_DFLY2_MASK_TOKEN,             hparams.dfly2_mask_token);
    ml.get_key(LLM_KV_DFLY2_NUM_SPECULATIVE_TOKENS, hparams.dfly2_n_speculative, false);
    ml.get_key(LLM_KV_DFLY2_HIDDEN_CORRECTION,      hparams.dfly2_hidden_correction, false);
    ml.get_key(LLM_KV_DFLY2_TARGET_INDEX_TOPK,      hparams.dfly2_target_topk);
    ml.get_key(LLM_KV_DFLY2_BLOCK_SIZE,             hparams.dfly2_block_size, false);
    ml.get_key(LLM_KV_DFLY2_IS_MOE,                 hparams.dfly2_is_moe, false);
    ml.get_key(LLM_KV_DFLY2_HAS_AC,                 hparams.dfly2_has_ac, false);
    ml.get_key(LLM_KV_DFLY2_HAS_CONFIDENCE,         hparams.dfly2_has_confidence, false);
    if (hparams.dfly2_is_moe) {
        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
        ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,     hparams.n_expert_shared);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,    hparams.expert_weights_scale, false);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,     hparams.expert_weights_norm,  false);
        ml.get_key(LLM_KV_EXPERT_GATING_FUNC,      hparams.expert_gating_func,   false);
        ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,    hparams.n_expert_latent,      false);
        // the routed experts clamp their SwiGLU as the trunk's do; the exporter records the checkpoint's limit
        ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_clamp_exp, hparams.n_layer_all, false);
        if (hparams.swiglu_clamp_exp[0] <= 0.0f) {
            throw std::runtime_error("hy_v4_flash_dfly2: a MoE drafter needs swiglu_clamp_exp; re-export it with export_dfly2_b6.py");
        }
    }
    std::vector<uint32_t> target_layers;
    ml.get_arr(LLM_KV_DFLY2_TARGET_INDEX_LAYERS, target_layers);
    ml.get_arr_n(LLM_KV_DFLY2_TARGET_INDEX_LAYERS, hparams.dfly2_n_target_layers);
    if (hparams.dfly2_n_target_layers == 0 ||
            hparams.dfly2_n_target_layers > hparams.dfly2_target_layers.size() ||
            hparams.dfly2_n_target_layers > target_layers.size()) {
        throw std::runtime_error("hy_v4_flash_dfly2: target_index_layers is empty");
    }
    std::copy_n(target_layers.begin(), hparams.dfly2_n_target_layers, hparams.dfly2_target_layers.begin());
    if (hparams.dfly2_topk() == 0) {
        throw std::runtime_error("hy_v4_flash_dfly2: target_index_topk must be positive");
    }
    if (hparams.dfly2_n_target_layers != hparams.n_layer()) {
        throw std::runtime_error("hy_v4_flash_dfly2: one target layer per draft layer");
    }
    if (hparams.dfly2_block_size < 2 || hparams.dfly2_block_size > 16) {
        throw std::runtime_error("hy_v4_flash_dfly2: block_size out of range");
    }
    if (hparams.dfly2_is_moe &&
            (hparams.n_expert == 0 || hparams.n_expert_used(0) == 0 ||
             hparams.n_expert_latent == 0 || hparams.n_ff_exp(0) == 0)) {
        throw std::runtime_error("hy_v4_flash_dfly2: MoE drafter has no expert geometry");
    }
}

void llama_model_hy_v4_flash_dfly2::load_arch_tensors(llama_model_loader & ml) {
    const auto tn = LLM_TN(LLM_ARCH_HY_V4_FLASH_DFLY2);

    const int64_t n_embd    = hparams.n_embd;
    uint32_t n_vocab = 0;
    ml.get_key(LLM_KV_VOCAB_SIZE, n_vocab);
    const int64_t n_head    = hparams.n_head();
    const int64_t n_ff      = hparams.n_ff();
    const int64_t n_lora_q  = hparams.n_lora_q;
    const int64_t n_lora_kv = hparams.n_lora_kv;
    const int64_t n_rot     = hparams.n_rot();
    const int64_t head_k    = hparams.n_embd_head_k_mla();
    const int64_t head_v    = hparams.n_embd_head_v_mla();
    const int64_t n_nope    = head_k - n_rot;

    const int shared_flags = TENSOR_NOT_REQUIRED;
    const int flags = 0;

    tok_embd    = create_tensor(ml, tn(LLM_TENSOR_TOKEN_EMBD, "weight"),   { n_embd, n_vocab }, shared_flags);
    output_norm = create_tensor(ml, tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd },          shared_flags);
    output      = create_tensor(ml, tn(LLM_TENSOR_OUTPUT, "weight"),      { n_embd, n_vocab }, shared_flags);

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        auto & layer = layers[il];
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.wq_a           = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_Q_A,       "weight", il), { n_embd, n_lora_q }, flags);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_Q_A_NORM,  "weight", il), { n_lora_q }, flags);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_Q_B,       "weight", il), { n_lora_q, n_head * head_k }, flags);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_KV_A_MQA,  "weight", il), { n_embd, n_lora_kv + n_rot }, flags);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_KV_A_NORM, "weight", il), { n_lora_kv }, flags);
        layer.wkv_b          = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_KV_B,      "weight", il), { n_lora_kv, n_head * (n_nope + head_v) }, flags);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_GATE,      "weight", il), { n_embd, n_head * head_v }, flags);
        layer.wo             = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_OUT,       "weight", il), { n_head * head_v, n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_POST_NORM, "weight", il), { n_embd }, flags);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_DFLY2_ATTN_SINKS,      nullptr,  il), { n_head }, flags);
        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_NORM,       "weight", il), { n_embd }, flags);
        if (hparams.dfly2_is_moe) {
            const int64_t n_expert       = hparams.n_expert;
            const int64_t n_embd_latent  = hparams.n_expert_latent;
            const int64_t n_ff_exp       = hparams.n_ff_exp(il);
            const int64_t n_shared       = std::max<int64_t>(1, hparams.n_expert_shared);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_GATE_INP,    "weight", il), { n_embd, n_expert }, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_EXP_PROBS_B, nullptr,  il), { n_expert }, flags);
            layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_ROUTED_DOWN, "weight", il), { n_embd, n_embd_latent }, flags);
            layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_ROUTED_UP,   "weight", il), { n_embd_latent, n_embd }, flags);
            layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_GATE_EXPS,   "weight", il), { n_embd_latent, n_ff_exp, n_expert }, flags);
            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_UP_EXPS,     "weight", il), { n_embd_latent, n_ff_exp, n_expert }, flags);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_DOWN_EXPS,   "weight", il), { n_ff_exp, n_embd_latent, n_expert }, flags);
            layer.ffn_gate_shexp  = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_GATE_SHEXP,  "weight", il), { n_embd, n_ff_exp * n_shared }, flags);
            layer.ffn_up_shexp    = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_UP_SHEXP,    "weight", il), { n_embd, n_ff_exp * n_shared }, flags);
            layer.ffn_down_shexp  = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_DOWN_SHEXP,  "weight", il), { n_ff_exp * n_shared, n_embd }, flags);
            layer.ffn_post_norm   = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_COMBINE_NORM, "weight", il), { n_embd }, flags);
        } else {
            layer.ffn_gate       = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_GATE,       "weight", il), { n_embd, n_ff }, flags);
            layer.ffn_up         = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_UP,         "weight", il), { n_embd, n_ff }, flags);
            layer.ffn_down       = create_tensor(tn(LLM_TENSOR_DFLY2_FFN_DOWN,       "weight", il), { n_ff, n_embd }, flags);
        }
    }

    dfly2_fuse_enorm = create_tensor(tn(LLM_TENSOR_DFLY2_FUSE_ENORM, "weight"), { n_embd }, 0);
    dfly2_fuse_hnorm = create_tensor(tn(LLM_TENSOR_DFLY2_FUSE_HNORM, "weight"), { n_embd }, 0);
    dfly2_fuse_eh   = create_tensor(tn(LLM_TENSOR_DFLY2_FUSE_EH_PROJ, "weight"), { 2 * n_embd, n_embd }, 0);
    dfly2_fuse_gate = create_tensor(tn(LLM_TENSOR_DFLY2_FUSE_GATE, nullptr), { n_embd }, 0);

    dfly2_corr_hnorm = create_tensor(tn(LLM_TENSOR_DFLY2_CORR_HIDDEN_NORM, "weight"), { n_embd }, 0);
    dfly2_corr_enorm = create_tensor(tn(LLM_TENSOR_DFLY2_CORR_EMBED_NORM,  "weight"), { n_embd }, 0);
    dfly2_corr_gate = create_tensor(tn(LLM_TENSOR_DFLY2_CORR_GATE, "weight"), { 2 * n_embd, n_embd }, 0);
    dfly2_corr_up   = create_tensor(tn(LLM_TENSOR_DFLY2_CORR_UP,   "weight"), { 2 * n_embd, n_embd }, 0);
    dfly2_corr_down = create_tensor(tn(LLM_TENSOR_DFLY2_CORR_DOWN, "weight"), { n_embd, n_embd }, 0);

    dfly2_final_norm = create_tensor(tn(LLM_TENSOR_DFLY2_FINAL_NORM, "weight"), { n_embd }, 0);
    if (hparams.dfly2_has_confidence) {
        dfly2_conf_w = create_tensor(tn(LLM_TENSOR_DFLY2_CONF_W, "weight"), { n_embd, 1 }, 0);
        dfly2_conf_b = create_tensor(tn(LLM_TENSOR_DFLY2_CONF_B, nullptr), { 1 }, 0);
    }
    if (hparams.dfly2_has_ac) {
        dfly2_ac_q_in         = create_tensor(tn(LLM_TENSOR_DFLY2_AC_Q_IN, "weight"), { 2 * n_embd, n_lora_q }, 0);
        dfly2_ac_q_a_norm     = create_tensor(tn(LLM_TENSOR_DFLY2_AC_Q_A_NORM, "weight"), { n_lora_q }, 0);
        dfly2_ac_q_b          = create_tensor(tn(LLM_TENSOR_DFLY2_AC_Q_B, "weight"), { n_lora_q, n_head * head_k }, 0);
        dfly2_ac_kv_in        = create_tensor(tn(LLM_TENSOR_DFLY2_AC_KV_IN, "weight"), { 2 * n_embd, n_lora_kv + n_rot }, 0);
        dfly2_ac_kv_a_norm    = create_tensor(tn(LLM_TENSOR_DFLY2_AC_KV_A_NORM, "weight"), { n_lora_kv }, 0);
        dfly2_ac_kv_b         = create_tensor(tn(LLM_TENSOR_DFLY2_AC_KV_B, "weight"), { n_lora_kv, n_head * (n_nope + head_v) }, 0);
        dfly2_ac_o            = create_tensor(tn(LLM_TENSOR_DFLY2_AC_O, "weight"), { n_head * head_v, n_embd }, 0);
        dfly2_ac_sinks        = create_tensor(tn(LLM_TENSOR_DFLY2_AC_SINKS, nullptr), { n_head }, 0);
        dfly2_ac_block_gate   = create_tensor(tn(LLM_TENSOR_DFLY2_AC_BLOCK_GATE, "weight"), { 2 * n_embd, n_head }, 0);
        dfly2_ac_block_gate_bias = create_tensor(tn(LLM_TENSOR_DFLY2_AC_BLOCK_GATE_BIAS, nullptr), { 16, n_head }, 0);
        dfly2_ac_block_rel_bias  = create_tensor(tn(LLM_TENSOR_DFLY2_AC_BLOCK_REL_BIAS, nullptr), { 16, n_head }, 0);
        dfly2_ac_block_sink      = create_tensor(tn(LLM_TENSOR_DFLY2_AC_BLOCK_SINK, nullptr), { n_head }, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_hy_v4_flash_dfly2::build_arch_graph(const llm_graph_params & params) const {
    // llama_encode() builds ENCODER graphs, so the phase comes from the context type
    switch (params.cparams.ctx_type) {
        case LLAMA_CONTEXT_TYPE_DFLY2_BLOCK:
            return std::make_unique<graph_block>(*this, params);
        default:
            return std::make_unique<graph_head>(*this, params);
    }
}

// The kv_b matrix is stored as [kv_lora, heads * (nope + head_v)]. Split it into
// the two absorbers the MLA attention uses, without copying any weights.
struct dfly2_absorbers {
    ggml_tensor * wk;
    ggml_tensor * wv;
};

// base is [kv_lora, heads * (nope + head_v)] in GGUF order; element [c, row] is the file's [row][c].
// View it directly so the two absorbers are unambiguous:
//   wk[i, c, h] = base[c, h * (nope + head_v) + i]
//   wv[v, c, h] = base[c, h * (nope + head_v) + nope + v]
static dfly2_absorbers dfly2_build_absorbers(ggml_context * ctx0, ggml_tensor * wkv_b,
        int64_t n_head, int64_t kv_lora, int64_t n_nope, int64_t head_v) {
    ggml_tensor * base = ggml_cast(ctx0, wkv_b, GGML_TYPE_F32);
    const int64_t row = n_nope + head_v;

    ggml_tensor * wk = ggml_view_3d(ctx0, base, kv_lora, n_nope, n_head,
            base->nb[1], base->nb[1] * row, 0);
    wk = ggml_cont(ctx0, ggml_permute(ctx0, wk, 1, 0, 2, 3)); // [nope, kv_lora, head]

    ggml_tensor * wv = ggml_view_3d(ctx0, base, kv_lora, head_v, n_head,
            base->nb[1], base->nb[1] * row, base->nb[1] * n_nope); // [kv_lora, head_v, head]

    return { wk, wv };
}

// The block's view of the target, read at set_input from the target's taps (the draft context's ctx_other):
// the normed state of the addressed row and, per draft layer, that row's cell picks with the mask over them.
// The picked rows themselves stay on the device: the block gathers them from the tapped layer's cache.
// Row r of every tap buffer is the batch's row (n_tokens - rows + r), r = the drafter's frontier among them.
static ggml_backend_t dfly2_backend_for_buft(ggml_backend_sched_t sched, ggml_backend_buffer_type_t buft) {
    const int n = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n; ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_sched_get_buffer_type(sched, backend) == buft) {
            return backend;
        }
    }
    return nullptr;
}

static ggml_backend_buffer_type_t dfly2_tensor_buft(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer ? ggml_backend_buffer_get_type(base->buffer) : nullptr;
}

class dfly2_block_input : public llm_graph_input_i {
public:
    dfly2_block_input(ggml_context * ctx, const llm_graph_params & params, const uint32_t * target_layers,
            int64_t n_embd, int64_t n_sel, int64_t n_layer, int64_t n_tokens, bool causal_block) :
        ctx(ctx), cparams(&params.cparams), ctx_tgt(params.cparams.ctx_other),
        device_taps(ggml_env_flag("LLAMA_DFLY2_DEVICE_TAPS", false)),
        n_sel(n_sel), n_layer(n_layer), n_tokens(n_tokens), causal_block(causal_block) {
        GGML_ASSERT(ctx_tgt != nullptr && "the DFly2 block reads the target's taps through ctx_other");
        hidden = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        picks  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, n_layer);
        // only the target's picked-key row is transferred; the block's own columns are built in the graph
        // or by the fused kernel's block mode
        masks  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_sel, n_layer);
        causal = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        ggml_set_input(hidden);
        ggml_set_input(picks);
        ggml_set_input(masks);
        ggml_set_input(causal);
        const bool streamed = llama_dfly2_target_streamed(ctx_tgt);
        k_host.assign(n_layer, nullptr);
        if (streamed) {
            k_stride = llama_dfly2_target_k_stride(ctx_tgt);
            for (int64_t il = 0; il < n_layer; ++il) {
                k_host[il] = llama_dfly2_target_k_host(ctx_tgt, (int32_t) target_layers[il]);
                GGML_ASSERT(k_host[il] != nullptr && k_stride > 0);
                k_cache.push_back(nullptr);
            }
        } else {
            for (int64_t il = 0; il < n_layer; ++il) {
                ggml_tensor * k = llama_dfly2_target_k(ctx_tgt, ctx, (int32_t) target_layers[il]);
                GGML_ASSERT(k != nullptr);
                k_cache.push_back(k);
            }
        }
        if (device_taps && tap_backend == nullptr) {
            // the tap tensors live in the target's compute buffer next to the card-resident K rows
            tap_backend = dfly2_backend_for_buft(params.sched,
                    llama_dfly2_target_k_buft(ctx_tgt, (int32_t) target_layers[0]));
            GGML_ASSERT(tap_backend != nullptr && "the tap backend is not in the draft scheduler");
            ggml_backend_sched_set_input_backend(params.sched, hidden, tap_backend);
            ggml_backend_sched_set_input_backend(params.sched, picks,  tap_backend);
            ggml_backend_sched_set_input_backend(params.sched, masks,  tap_backend);
        }
        causal_host.resize((size_t) n_tokens * n_tokens);
        for (int64_t q = 0; q < n_tokens; ++q) {
            for (int64_t j = 0; j < n_tokens; ++j) {
                causal_host[(size_t) q * n_tokens + j] = (!causal_block || j <= q) ? 0.0f : -INFINITY;
            }
        }
    }

    void set_input(const llama_ubatch *) override {
        const int32_t row = std::min<int32_t>(cparams->dfly2_tap_row, (int32_t) llama_get_dfly2_rows(ctx_tgt) - 1);
        const size_t n_embd = hidden->ne[0];
        GGML_ASSERT(row >= 0 && "the target exported no taps");
        GGML_ASSERT(llama_dfly2_n_picks(ctx_tgt) == (size_t) n_sel && llama_get_dfly2_n_tap_layers(ctx_tgt) == (uint32_t) n_layer);
        ggml_backend_tensor_set(causal, causal_host.data(), 0, causal_host.size() * sizeof(float));

        if (device_taps) {
            copy_device_taps(row, n_embd);
            return;
        }

        const float * tap_h = llama_get_dfly2_hidden(ctx_tgt);
        GGML_ASSERT(tap_h != nullptr && "the target exported no taps");
        ggml_backend_tensor_set(hidden, tap_h + (size_t) row * n_embd, 0, n_embd * sizeof(float));
        for (int64_t il = 0; il < n_layer; ++il) {
            const int32_t * pk = llama_get_dfly2_picks_ith(ctx_tgt, il);
            const float * mk   = llama_get_dfly2_masks_ith(ctx_tgt, il);
            GGML_ASSERT(pk && mk);
            ggml_backend_tensor_set(picks, pk + (size_t) row * n_sel, (size_t) il * picks->nb[1], n_sel * sizeof(int32_t));
            ggml_backend_tensor_set(masks, mk + (size_t) row * n_sel, (size_t) il * masks->nb[1], n_sel * sizeof(float));
        }
    }

    // The target's tap tensors live in its ROCm0 compute buffer. Copy the addressed row straight into this
    // graph's device inputs. Every source and destination row here has the same contiguous n_sel stride;
    // the old attempt copied into a wider full-mask input, whose row stride shifted the picked keys.
    // The row views live for one set_input: they are built in a scratch context, because the graph's own
    // context is sized for its tensors and the views of every compute would exhaust it (GGML_ASSERT(obj_new)).
    void copy_device_taps(int32_t row, size_t n_embd) {
        std::array<uint8_t, 16 * 1024> scratch;
        const ggml_init_params ip = { scratch.size(), scratch.data(), true };
        ggml_context_ptr vctx(ggml_init(ip));
        GGML_ASSERT(vctx);
        ggml_tensor * th = llama_dfly2_hidden_tensor(ctx_tgt);
        GGML_ASSERT(th && th->type == GGML_TYPE_F32 && (size_t) th->ne[0] == n_embd && row < th->ne[1]);
        ggml_tensor * hrow = ggml_view_1d(vctx.get(), th, n_embd, (size_t) row * n_embd * sizeof(float));
        ggml_backend_t hbe = llama_dfly2_hidden_backend(ctx_tgt);
        GGML_ASSERT(hbe != nullptr);
        ggml_backend_tensor_copy_async(hbe, tap_backend, hrow, hidden);

        for (int64_t il = 0; il < n_layer; ++il) {
            ggml_tensor * tp = llama_dfly2_pick_tensor(ctx_tgt, il);
            ggml_tensor * tm = llama_dfly2_mask_tensor(ctx_tgt, il);
            GGML_ASSERT(tp && tm && tp->type == GGML_TYPE_I32 && tm->type == GGML_TYPE_F32);
            GGML_ASSERT(tp->ne[0] == n_sel && tm->ne[0] == n_sel && row < tp->ne[1] && row < tm->ne[1]);

            ggml_tensor * prow = ggml_view_2d(vctx.get(), tp, n_sel, 1, tp->nb[1], (size_t) row * tp->nb[1]);
            ggml_tensor * pdst = ggml_view_2d(vctx.get(), picks, n_sel, 1, picks->nb[1], (size_t) il * picks->nb[1]);
            ggml_backend_t pbe = llama_dfly2_pick_backend(ctx_tgt, il);
            ggml_backend_t mbe = llama_dfly2_mask_backend(ctx_tgt, il);
            GGML_ASSERT(pbe != nullptr && mbe != nullptr);
            ggml_backend_tensor_copy_async(pbe, tap_backend, prow, pdst);

            ggml_tensor * mrow = ggml_view_2d(vctx.get(), tm, n_sel, 1, tm->nb[1], (size_t) row * tm->nb[1]);
            ggml_tensor * mdst = ggml_view_2d(vctx.get(), masks, n_sel, 1, masks->nb[1], (size_t) il * masks->nb[1]);
            ggml_backend_tensor_copy_async(mbe, tap_backend, mrow, mdst);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.cparams.dfly2_tap_row >= 0 && llama_get_dfly2_rows(ctx_tgt) > 0;
    }

    ggml_context * ctx;
    const llama_cparams * cparams;
    llama_context * ctx_tgt;
    ggml_backend_t tap_backend = nullptr;
    bool device_taps;
    const int64_t n_sel;
    const int64_t n_layer;
    const int64_t n_tokens;
    const bool causal_block;
    ggml_tensor * hidden;   // [n_embd]
    ggml_tensor * picks;    // [n_sel, n_layer] i32, absolute cells of the tapped layers' caches
    ggml_tensor * masks;    // [n_sel, n_layer] f32, live/dead flags for the picked keys
    ggml_tensor * causal;   // [n_tokens, n_tokens] f32, 0 on and below the diagonal, -inf above
    std::vector<float> causal_host;
    std::vector<ggml_tensor *> k_cache; // [n_embd_k, cells] f16 per tapped layer
    std::vector<const void *>   k_host;  // KV streaming: the pinned host rows, gathered with the picks instead
    size_t                      k_stride = 0;
};


// Inputs for the B6 attentive correction in the head pass: the target's picks and mask for the
// last tapped layer, the block keys of the slots already drafted (host memory), and the current
// slot index. The head pass is one row; the graph appends its own key and returns it for the next
// pass, so the keys after the current slot are not drafted yet and stay masked.
class dfly2_ac_input : public llm_graph_input_i {
public:
    dfly2_ac_input(ggml_context * ctx, const llm_graph_params & params, int32_t target_layer,
            int32_t tap_index, int64_t n_sel, int64_t n_head, int64_t block_size, int64_t n_latent,
            const float * ac_kv, const int32_t * ac_slot) :
        ctx_tgt(params.cparams.ctx_other), cparams(&params.cparams), target_layer(target_layer),
        tap_index(tap_index), n_sel(n_sel), n_head(n_head), block_size(block_size), n_latent(n_latent),
        ac_kv(ac_kv), ac_slot(ac_slot) {
        GGML_ASSERT(ctx_tgt != nullptr && ac_kv != nullptr && ac_slot != nullptr);
        picks = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_sel);
        masks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_sel);
        ac_prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_latent, block_size);
        rel_idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, block_size + 1, n_head);
        gate_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_head);
        causal = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, block_size + 1);
        ggml_set_input(picks);
        ggml_set_input(masks);
        ggml_set_input(ac_prev);
        ggml_set_input(rel_idx);
        ggml_set_input(gate_idx);
        ggml_set_input(causal);

        rel_host.resize((size_t) (block_size + 1) * n_head);
        gate_host.resize((size_t) n_head);
        causal_host.resize((size_t) block_size + 1);

        const bool streamed = llama_dfly2_target_streamed(ctx_tgt);
        if (streamed) {
            k_host = llama_dfly2_target_k_host(ctx_tgt, target_layer);
            k_stride = llama_dfly2_target_k_stride(ctx_tgt);
            GGML_ASSERT(k_host != nullptr && k_stride > 0);
        } else {
            k_cache = llama_dfly2_target_k(ctx_tgt, ctx, target_layer);
            GGML_ASSERT(k_cache != nullptr);
        }
    }

    void set_input(const llama_ubatch *) override {
        const int32_t row = std::min<int32_t>(cparams->dfly2_tap_row, (int32_t) llama_get_dfly2_rows(ctx_tgt) - 1);
        GGML_ASSERT(row >= 0);
        const int32_t * pk = llama_get_dfly2_picks_ith(ctx_tgt, tap_index);
        const float * mk = llama_get_dfly2_masks_ith(ctx_tgt, tap_index);
        GGML_ASSERT(pk && mk);
        ggml_backend_tensor_set(picks, pk + (size_t) row * n_sel, 0, n_sel * sizeof(int32_t));
        ggml_backend_tensor_set(masks, mk + (size_t) row * n_sel, 0, n_sel * sizeof(float));
        ggml_backend_tensor_set(ac_prev, ac_kv, 0, (size_t) n_latent * block_size * sizeof(float));

        const int32_t slot = *ac_slot;
        GGML_ASSERT(slot >= 0 && slot < block_size);
        for (int64_t h = 0; h < n_head; ++h) {
            gate_host[(size_t) h] = (int32_t) (h * 16 + slot);
            for (int64_t t = 0; t <= block_size; ++t) {
                // keys 0..slot-1 carry the slots drafted so far, the last one is the current pass's own key
                const bool is_current = t == block_size;
                const int64_t d = is_current ? 0 : std::max<int64_t>(0, slot - t);
                rel_host[(size_t) t + h * (block_size + 1)] = (int32_t) (h * 16 + d);
            }
        }
        for (int64_t t = 0; t <= block_size; ++t) {
            causal_host[(size_t) t] = (t == block_size || t < slot) ? 0.0f : -INFINITY;
        }
        ggml_backend_tensor_set(rel_idx, rel_host.data(), 0, rel_host.size() * sizeof(int32_t));
        ggml_backend_tensor_set(gate_idx, gate_host.data(), 0, gate_host.size() * sizeof(int32_t));
        ggml_backend_tensor_set(causal, causal_host.data(), 0, causal_host.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.cparams.dfly2_tap_row >= 0 && llama_get_dfly2_rows(ctx_tgt) > 0;
    }

    llama_context * ctx_tgt;
    const llama_cparams * cparams;
    int32_t target_layer;
    int32_t tap_index;
    int64_t n_sel;
    int64_t n_head;
    int64_t block_size;
    int64_t n_latent;
    const float * ac_kv;
    const int32_t * ac_slot;
    ggml_tensor * picks;
    ggml_tensor * masks;
    ggml_tensor * ac_prev;
    ggml_tensor * rel_idx;
    ggml_tensor * gate_idx;
    ggml_tensor * causal;
    ggml_tensor * k_cache = nullptr;
    const void * k_host = nullptr;
    size_t k_stride = 0;
    std::vector<int32_t> rel_host;
    std::vector<int32_t> gate_host;
    std::vector<float> causal_host;
};

// One pass drafts a block of n_tokens slots at positions a .. a + n_tokens - 1: the anchor
// (the token after the target's frontier a - 1) and mask tokens. Every layer's slot attends to the
// tapped rows the target picked for the frontier and to every row of the block, with the layer's
// sink as an extra denominator term; the anchor's embedding is fused with the target's normed
// state at the frontier. The slots' normed states feed the head graph.
//
// The block is bidirectional (gufo's reading of AngelSpec's dfly2): every slot sees the mask rows
// after it too. A causal block (maya's layout) drafts the same first position but loses the deeper ones:
// on the Maya-L gates acceptance falls from 0.99 to 0.88 (no-think) and from 0.995 to 0.91 (predict-table).
llama_model_hy_v4_flash_dfly2::graph_block::graph_block(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    GGML_ASSERT(arch == LLM_ARCH_HY_V4_FLASH_DFLY2);
    GGML_ASSERT(n_tokens > 0);

    const auto & hp = model.hparams;
    const auto & dmodel = static_cast<const llama_model_hy_v4_flash_dfly2 &>(model);

    const int64_t n_embd    = hp.n_embd;
    const int64_t n_head    = hp.n_head();
    const int64_t n_rot     = hp.n_rot();
    const int64_t kv_lora   = hp.n_lora_kv;
    const int64_t head_k    = hp.n_embd_head_k_mla();
    const int64_t head_v    = hp.n_embd_head_v_mla();
    const int64_t n_nope    = head_k - n_rot;
    const int64_t n_latent  = kv_lora + n_rot;
    const int64_t n_layer   = hp.n_layer();
    // the target's selection width (the fork's pooled selection with its tail), not the draft's
    // nominal top_k: the taps are laid out at that width
    GGML_ASSERT(cparams.ctx_other && llama_dfly2_n_picks(cparams.ctx_other) > 0);
    const int64_t n_sel     = (int64_t) llama_dfly2_n_picks(cparams.ctx_other);
    const int64_t n_keys    = n_sel + n_tokens;

    auto inp_tokens = std::make_unique<llm_graph_input_embd>(n_embd);
    inp_tokens->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens->tokens);
    ggml_tensor * tokens = inp_tokens->tokens;
    res->add_input(std::move(inp_tokens));

    auto inp = std::make_unique<dfly2_block_input>(ctx0, params, hp.dfly2_target_layers.data(), n_embd, n_sel, n_layer, n_tokens,
            cparams.dfly2_causal);
    ggml_tensor * h_tap  = inp->hidden;
    ggml_tensor * picks  = inp->picks;
    ggml_tensor * masks  = inp->masks;
    ggml_tensor * causal = inp->causal;
    const auto & k_cache = inp->k_cache;
    // KV streaming: the host rows, gathered with the picks (the input object moves into res below)
    const std::vector<const void *> k_host   = inp->k_host;
    const size_t                    k_stride = inp->k_stride;
    res->add_input(std::move(inp));

    ggml_tensor * inp_pos = build_inp_pos();
    const bool mrope = hp.use_mrope();
    if (mrope) {
        // the target uses the reference's t for the 4th M-RoPE plane; build_inp_pos expands text to (t,t,t,0)
        inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
    }

    ggml_tensor * tok = ggml_get_rows(ctx0, model.tok_embd, tokens);
    cb(tok, "dfly2_tok_embd", -1);

    // slot 0 folds the target's normed state at the frontier into the anchor embedding
    ggml_set_name(h_tap, "dfly2_h_tap");
    ggml_tensor * cat = ggml_concat(ctx0,
            build_norm(ggml_cont(ctx0, ggml_view_2d(ctx0, tok, n_embd, 1, tok->nb[1], 0)), dmodel.dfly2_fuse_enorm, nullptr, LLM_NORM_RMS, -1),
            build_norm(h_tap, dmodel.dfly2_fuse_hnorm, nullptr, LLM_NORM_RMS, -1), 0);
    ggml_set_name(cat, "dfly2_cat");
    ggml_tensor * fused = build_lora_mm(dmodel.dfly2_fuse_eh, cat);
    fused = ggml_pad(ctx0, fused, 0, n_tokens - 1, 0, 0);
    fused = ggml_mul(ctx0, fused, dmodel.dfly2_fuse_gate);
    ggml_tensor * x = ggml_add(ctx0, tok, fused);
    cb(x, "dfly2_fused", -1);

    const float kq_scale = 1.0f / sqrtf((float) head_k);

    // the shape of a sink score column: one per head over every slot (the values are the layer's own)
    ggml_tensor * sink_shape = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_tokens, n_head);

    for (int32_t il = 0; il < (int32_t) n_layer; ++il) {
        const auto & layer = model.layers[il];
        const float freq_base = model.get_rope_freq_base(cparams, il);

        ggml_tensor * xn = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(xn, "dfly2_xn", il);

        ggml_tensor * qr = build_lora_mm(layer.wq_a, xn);
        qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
        // q is [heads * head_k, token]: head stride is one head's row, token stride the whole row
        const size_t q_head = ggml_row_size(q->type, head_k);
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_nope, n_head, n_tokens,
                q_head, q->nb[1], 0);
        ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                q_head, q->nb[1], n_nope * q->nb[0]);
        if (mrope) {
            q_pe = hy_v4_flash_rope_to_neox(ctx0, q_pe);
        }
        auto apply_rope = [&](ggml_tensor * x) {
            if (mrope) {
                int sections[GGML_MROPE_SECTIONS];
                std::copy(hp.rope_sections.begin(), hp.rope_sections.end(), sections);
                return ggml_rope_multi(ctx0, x, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            }
            return ggml_rope_ext(ctx0, x, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        };
        q_pe = apply_rope(q_pe);
        q_pe = ggml_cont(ctx0, q_pe);

        ggml_tensor * kva = build_lora_mm(layer.wkv_a_mqa, xn);
        ggml_tensor * kva_c = ggml_view_2d(ctx0, kva, kv_lora, n_tokens, kva->nb[1], 0);
        kva_c = build_norm(kva_c, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * k_pe = ggml_view_3d(ctx0, kva, n_rot, 1, n_tokens,
                kva->nb[1], kva->nb[1], kv_lora * kva->nb[0]);
        if (mrope) {
            k_pe = hy_v4_flash_rope_to_neox(ctx0, k_pe);
        }
        k_pe = apply_rope(k_pe);
        k_pe = ggml_cont(ctx0, ggml_reshape_2d(ctx0, k_pe, n_rot, n_tokens));

        const auto ab = dfly2_build_absorbers(ctx0, layer.wkv_b, n_head, kv_lora, n_nope, head_v);

        q_nope = ggml_cont(ctx0, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        ggml_tensor * q_abs = ggml_mul_mat(ctx0, ab.wk, q_nope);
        q_abs = ggml_cont(ctx0, ggml_permute(ctx0, q_abs, 0, 2, 1, 3));

        ggml_tensor * Qcur = ggml_concat(ctx0, q_abs, q_pe, 0);
        cb(Qcur, "dfly2_q", il);
        ggml_tensor * kcur = ggml_reshape_3d(ctx0,
                ggml_concat(ctx0, kva_c, k_pe, 0), n_latent, 1, n_tokens);
        cb(kcur, "dfly2_kcur", il);

        // the frontier's picks, gathered from the tapped layer's cache on the device, then the block's
        // rows on the same key axis
        ggml_tensor * idx = ggml_view_1d(ctx0, picks, n_sel, il * picks->nb[1]);
        ggml_tensor * ktgt;
        if (k_host[il] != nullptr) {
            // KV streaming: gather the picks' rows straight out of the pinned host mirror; the whole cache is
            // a graph input otherwise, and a host tensor as an op input is copied in full
            ktgt = ggml_reshape_3d(ctx0,
                    ggml_cast(ctx0, ggml_hy4_kv_gather(ctx0, idx, k_host[il], k_stride, n_latent, n_sel,
                                                       llama_dfly2_target_k_type(cparams.ctx_other, (int32_t) hp.dfly2_target_layers[il])),
                              GGML_TYPE_F32), n_latent, 1, n_sel);
        } else {
            ktgt = ggml_reshape_3d(ctx0,
                    ggml_cast(ctx0, ggml_get_rows(ctx0, k_cache[il], idx), GGML_TYPE_F32), n_latent, 1, n_sel);
        }
        ggml_tensor * k = ggml_concat(ctx0, ktgt, kcur, 2);

        // explicit F32 attention over the gathered rows: q [latent, head, token] against k [latent, key]
        // Qcur's columns are already head-major ([head, token]); permuting to token-major here would
        // transpose heads and tokens against the reshape_3d(kq, keys, heads, tokens) below
        ggml_tensor * q_flat = ggml_reshape_2d(ctx0, Qcur, n_latent, n_head * n_tokens);
        ggml_tensor * k_flat = ggml_view_2d(ctx0, k, n_latent, n_keys, k->nb[2], 0);
        ggml_tensor * kq = ggml_mul_mat(ctx0, k_flat, q_flat);
        kq = ggml_scale(ctx0, ggml_reshape_3d(ctx0, kq, n_keys, n_head, n_tokens), kq_scale);
        kq = ggml_permute(ctx0, kq, 0, 2, 1, 3); // [key, token, head]
        // the compact tap row is shared by every query; append the block's columns in the graph
        ggml_tensor * m_tap = ggml_view_2d(ctx0, masks, n_sel, 1, masks->nb[1], il * masks->nb[1]);
        ggml_tensor * m_rep = ggml_repeat_4d(ctx0, m_tap, n_sel, n_tokens, 1, 1);
        ggml_tensor * m_full = ggml_concat(ctx0, m_rep, causal, 0);
        kq = ggml_add(ctx0, kq, ggml_reshape_3d(ctx0, m_full, n_keys, n_tokens, 1));

        // the sink: one more score per head whose probability only enters the denominator
        ggml_tensor * sink = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, layer.attn_sinks, 1, 1, n_head), sink_shape);
        kq = ggml_soft_max(ctx0, ggml_concat(ctx0, kq, sink, 0));

        kq = ggml_view_3d(ctx0, kq, n_keys, n_tokens, n_head, kq->nb[1], kq->nb[2], 0);
        ggml_tensor * p_flat = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, kq, 0, 2, 1, 3)), n_keys, n_tokens * n_head);
        ggml_tensor * v_flat = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_view_2d(ctx0, k, kv_lora, n_keys, k->nb[2], 0), 1, 0, 2, 3));
        ggml_tensor * attn = ggml_mul_mat(ctx0, v_flat, p_flat);
        // p_flat's columns are head-major (h + t*n_head), so the result is already [latent, head, token]
        attn = ggml_cont(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, attn), kv_lora, n_head, n_tokens));
        cb(attn, "dfly2_att", il);

        // wv_b maps the latent value back to the per-head value width
        ggml_tensor * attn_latent = ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3));
        attn = ggml_mul_mat(ctx0, ab.wv, attn_latent);
        attn = ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3));
        attn = ggml_reshape_2d(ctx0, attn, n_head * head_v, n_tokens);
        cb(attn, "dfly2_attn_val", il);

        ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, xn);
        gate = ggml_sigmoid(ctx0, gate);
        cb(gate, "dfly2_gate", il);
        attn = ggml_mul(ctx0, attn, gate);

        ggml_tensor * out = build_lora_mm(layer.wo, attn);
        cb(out, "dfly2_wo", il);
        out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        x = ggml_add(ctx0, x, out);
        cb(x, "dfly2_x_attn", il);

        ggml_tensor * ffn = build_norm(x, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(ffn, "dfly2_ffn_xn", il);
        if (hp.dfly2_is_moe) {
            const int64_t n_expert      = hp.n_expert;
            const int64_t n_expert_used = hp.n_expert_used(il);

            ggml_tensor * routed_in = build_lora_mm(layer.ffn_routed_down, ffn);
            ggml_tensor * logits    = build_lora_mm(layer.ffn_gate_inp, ffn);
            cb(logits, "dfly2_moe_logits", il);
            ggml_tensor * moe = build_moe_ffn(routed_in,
                    nullptr,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hp.expert_weights_norm, hp.expert_weights_scale,
                    (llama_expert_gating_func_type) hp.expert_gating_func,
                    il, logits);
            cb(moe, "dfly2_moe_out", il);
            moe = build_lora_mm(layer.ffn_routed_up, moe);
            cb(moe, "dfly2_moe_up", il);

            ggml_tensor * shexp_gate = build_lora_mm(layer.ffn_gate_shexp, ffn);
            ggml_tensor * shexp_up   = build_lora_mm(layer.ffn_up_shexp, ffn);
            ggml_tensor * shexp      = ggml_swiglu_split(ctx0, shexp_gate, shexp_up);
            shexp = build_lora_mm(layer.ffn_down_shexp, shexp);
            cb(shexp, "dfly2_shexp", il);

            // the trunk's post-FFN norm: applied to the MoE output before the residual add; norming the
            // residual inside it instead drafts nothing (0 of 52 on the AngelSlim code prompt)
            ffn = ggml_add(ctx0, moe, shexp);
            ffn = build_norm(ffn, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(ffn, "dfly2_ffn_out", il);
            x = ggml_add(ctx0, x, ffn);
            cb(x, "dfly2_x", il);
        } else {
            ggml_tensor * fga = build_lora_mm(layer.ffn_gate, ffn);
            ggml_tensor * fup = build_lora_mm(layer.ffn_up, ffn);
            ffn = ggml_mul(ctx0, ggml_silu(ctx0, fga), fup);
            ffn = build_lora_mm(layer.ffn_down, ffn);
            cb(ffn, "dfly2_ffn_out", il);
            x = ggml_add(ctx0, x, ffn);
            cb(x, "dfly2_x", il);
        }
    }

    ggml_tensor * cur = build_norm(x, dmodel.dfly2_final_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = cur;

    ggml_build_forward_expand(gf, cur);
}

llama_model_hy_v4_flash_dfly2::graph_head::graph_head(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    GGML_ASSERT(arch == LLM_ARCH_HY_V4_FLASH_DFLY2);

    const auto & hp = model.hparams;
    const auto & dmodel = static_cast<const llama_model_hy_v4_flash_dfly2 &>(model);
    const int64_t n_embd = hp.n_embd;
    const int64_t n_head = hp.n_head();
    const int64_t n_rot  = hp.n_rot();
    const int64_t kv_lora = hp.n_lora_kv;
    const int64_t head_k  = hp.n_embd_head_k_mla();
    const int64_t head_v  = hp.n_embd_head_v_mla();
    const int64_t n_nope  = head_k - n_rot;
    const int64_t n_latent = kv_lora + n_rot;
    const int64_t n_layer  = hp.n_layer();

    GGML_ASSERT(model.tok_embd && model.output && dmodel.dfly2_corr_hnorm &&
            dmodel.dfly2_corr_enorm && dmodel.dfly2_corr_gate && dmodel.dfly2_corr_up &&
            dmodel.dfly2_corr_down && dmodel.dfly2_final_norm && "dfly2 head tensors missing");
    if (hp.dfly2_has_confidence) {
        GGML_ASSERT(dmodel.dfly2_conf_w && dmodel.dfly2_conf_b && "dfly2 confidence tensors missing");
    }
    const bool use_ac = hp.dfly2_has_ac;
    if (use_ac) {
        GGML_ASSERT(dmodel.dfly2_ac_q_in && dmodel.dfly2_ac_q_a_norm && dmodel.dfly2_ac_q_b &&
                dmodel.dfly2_ac_kv_in && dmodel.dfly2_ac_kv_a_norm && dmodel.dfly2_ac_kv_b &&
                dmodel.dfly2_ac_o && dmodel.dfly2_ac_sinks && dmodel.dfly2_ac_block_gate &&
                dmodel.dfly2_ac_block_gate_bias && dmodel.dfly2_ac_block_rel_bias &&
                dmodel.dfly2_ac_block_sink && "dfly2 attentive-correction tensors missing");
    }

    auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd);
    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp->embd);
    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_tensor * tokens = inp->tokens;
    ggml_tensor * h      = inp->h;
    res->add_input(std::move(inp));

    ggml_tensor * tok = ggml_get_rows(ctx0, model.tok_embd, tokens);
    ggml_tensor * hn = build_norm(h, dmodel.dfly2_corr_hnorm, nullptr, LLM_NORM_RMS, -1);
    ggml_tensor * en = build_norm(tok, dmodel.dfly2_corr_enorm, nullptr, LLM_NORM_RMS, -1);
    ggml_tensor * cat = ggml_concat(ctx0, hn, en, 0);

    ggml_tensor * gate = build_lora_mm(dmodel.dfly2_corr_gate, cat);
    ggml_tensor * up   = build_lora_mm(dmodel.dfly2_corr_up, cat);
    ggml_tensor * corr = build_lora_mm(dmodel.dfly2_corr_down, ggml_mul(ctx0, ggml_silu(ctx0, gate), up));
    ggml_tensor * hk = ggml_add(ctx0, h, corr);
    cb(hk, "dfly2_hcorr", -1);

    if (use_ac) {
        GGML_ASSERT(n_tokens == 1);
        const int64_t n_sel = (int64_t) llama_dfly2_n_picks(params.cparams.ctx_other);
        const int32_t ac_layer = (int32_t) hp.dfly2_target_layers[n_layer - 1];
        const int32_t ac_tap   = (int32_t) n_layer - 1;
        const int64_t block_size = hp.dfly2_block_size;
        auto ac = std::make_unique<dfly2_ac_input>(ctx0, params, ac_layer, ac_tap, n_sel, n_head,
                block_size, n_latent, params.dfly2_ac_kv, params.dfly2_ac_slot);
        ggml_tensor * picks  = ac->picks;
        ggml_tensor * masks  = ac->masks;
        ggml_tensor * ackv   = ac->ac_prev;
        ggml_tensor * relidx = ac->rel_idx;
        ggml_tensor * gateidx = ac->gate_idx;
        ggml_tensor * causal = ac->causal;
        ggml_tensor * k_cache = ac->k_cache;
        const void * k_host = ac->k_host;
        const size_t k_stride = ac->k_stride;
        res->add_input(std::move(ac));

        ggml_tensor * inp_pos = build_inp_pos();
        const bool mrope = hp.use_mrope();
        if (mrope) {
            inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
        }
        const float freq_base = model.get_rope_freq_base(cparams, n_layer - 1);
        auto apply_rope = [&](ggml_tensor * x) {
            if (mrope) {
                int sections[GGML_MROPE_SECTIONS];
                std::copy(hp.rope_sections.begin(), hp.rope_sections.end(), sections);
                return ggml_rope_multi(ctx0, x, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
            }
            return ggml_rope_ext(ctx0, x, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig,
                    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        };

        ggml_tensor * qr = build_lora_mm(dmodel.dfly2_ac_q_in, cat);
        qr = build_norm(qr, dmodel.dfly2_ac_q_a_norm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * q = build_lora_mm(dmodel.dfly2_ac_q_b, qr);
        const size_t q_head = ggml_row_size(q->type, head_k);
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_nope, n_head, 1, q_head, q->nb[1], 0);
        ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, 1, q_head, q->nb[1], n_nope * q->nb[0]);
        if (mrope) {
            q_pe = hy_v4_flash_rope_to_neox(ctx0, q_pe);
        }
        q_pe = apply_rope(q_pe);
        q_pe = ggml_cont(ctx0, q_pe);

        ggml_tensor * kva = build_lora_mm(dmodel.dfly2_ac_kv_in, cat);
        ggml_tensor * kva_c = ggml_view_2d(ctx0, kva, kv_lora, 1, kva->nb[1], 0);
        kva_c = build_norm(kva_c, dmodel.dfly2_ac_kv_a_norm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * k_pe = ggml_view_3d(ctx0, kva, n_rot, 1, 1, kva->nb[1], kva->nb[1], kv_lora * kva->nb[0]);
        if (mrope) {
            k_pe = hy_v4_flash_rope_to_neox(ctx0, k_pe);
        }
        k_pe = apply_rope(k_pe);
        k_pe = ggml_cont(ctx0, ggml_reshape_2d(ctx0, k_pe, n_rot, 1));

        const auto ab = dfly2_build_absorbers(ctx0, dmodel.dfly2_ac_kv_b, n_head, kv_lora, n_nope, head_v);

        q_nope = ggml_cont(ctx0, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        ggml_tensor * q_abs = ggml_mul_mat(ctx0, ab.wk, q_nope);
        q_abs = ggml_cont(ctx0, ggml_permute(ctx0, q_abs, 0, 2, 1, 3));
        ggml_tensor * Qcur = ggml_concat(ctx0, q_abs, q_pe, 0);
        ggml_tensor * kcur = ggml_reshape_3d(ctx0,
                ggml_concat(ctx0, kva_c, k_pe, 0), n_latent, 1, 1);
        ggml_set_name(kcur, "dfly2_ac_key");
        res->t_dfly2_ac_key = kcur;

        ggml_tensor * q_flat = ggml_reshape_2d(ctx0, Qcur, n_latent, n_head);

        // target attention over the last tapped layer's picked rows
        ggml_tensor * idx = picks;
        ggml_tensor * ktgt;
        if (k_host != nullptr) {
            ktgt = ggml_reshape_3d(ctx0,
                    ggml_cast(ctx0, ggml_hy4_kv_gather(ctx0, idx, k_host, k_stride, n_latent, n_sel,
                                                       llama_dfly2_target_k_type(params.cparams.ctx_other, ac_layer)),
                              GGML_TYPE_F32), n_latent, 1, n_sel);
        } else {
            ktgt = ggml_reshape_3d(ctx0,
                    ggml_cast(ctx0, ggml_get_rows(ctx0, k_cache, idx), GGML_TYPE_F32), n_latent, 1, n_sel);
        }
        ggml_tensor * k_flat = ggml_view_2d(ctx0, ktgt, n_latent, n_sel, ktgt->nb[2], 0);
        const float kq_scale = 1.0f / sqrtf((float) head_k);
        ggml_tensor * kq = ggml_mul_mat(ctx0, k_flat, q_flat);
        kq = ggml_scale(ctx0, ggml_reshape_3d(ctx0, kq, n_sel, n_head, 1), kq_scale);
        kq = ggml_permute(ctx0, kq, 0, 2, 1, 3); // [sel, 1, head]
        kq = ggml_add(ctx0, kq, ggml_reshape_3d(ctx0, masks, n_sel, 1, 1));
        ggml_tensor * sink = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, dmodel.dfly2_ac_sinks, 1, 1, n_head),
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_head));
        kq = ggml_soft_max(ctx0, ggml_concat(ctx0, kq, sink, 0));
        kq = ggml_view_3d(ctx0, kq, n_sel, 1, n_head, kq->nb[1], kq->nb[2], 0);
        ggml_tensor * p_tgt = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, kq, 0, 2, 1, 3)), n_sel, n_head);
        ggml_tensor * v_tgt = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_view_2d(ctx0, ktgt, kv_lora, n_sel, ktgt->nb[2], 0), 1, 0, 2, 3));
        ggml_tensor * att_tgt = ggml_mul_mat(ctx0, v_tgt, p_tgt);
        att_tgt = ggml_cont(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, att_tgt), kv_lora, n_head, 1));

        // block attention over slots 0..slot (the host keys) and the current key; rel bias and gate are per slot
        ggml_tensor * block3 = ggml_concat(ctx0, ggml_reshape_3d(ctx0, ackv, n_latent, block_size, 1), kcur, 1);
        ggml_tensor * block_kv = ggml_reshape_2d(ctx0, block3, n_latent, block_size + 1);
        ggml_tensor * kq_b = ggml_mul_mat(ctx0, block_kv, q_flat);
        kq_b = ggml_scale(ctx0, ggml_reshape_3d(ctx0, kq_b, block_size + 1, n_head, 1), kq_scale);
        kq_b = ggml_permute(ctx0, kq_b, 0, 2, 1, 3); // [key, 1, head]

        ggml_tensor * rel_flat = ggml_reshape_2d(ctx0, dmodel.dfly2_ac_block_rel_bias, 1, n_head * 16);
        ggml_tensor * rel_idx_flat = ggml_reshape_1d(ctx0, relidx, (block_size + 1) * n_head);
        ggml_tensor * rel = ggml_get_rows(ctx0, rel_flat, rel_idx_flat);
        rel = ggml_reshape_3d(ctx0, rel, block_size + 1, n_head, 1);
        rel = ggml_permute(ctx0, rel, 0, 2, 1, 3);
        kq_b = ggml_add(ctx0, kq_b, rel);
        kq_b = ggml_add(ctx0, kq_b, ggml_reshape_3d(ctx0, causal, block_size + 1, 1, 1));

        ggml_tensor * bsink = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, dmodel.dfly2_ac_block_sink, 1, 1, n_head),
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_head));
        kq_b = ggml_soft_max(ctx0, ggml_concat(ctx0, kq_b, bsink, 0));
        kq_b = ggml_view_3d(ctx0, kq_b, block_size + 1, 1, n_head, kq_b->nb[1], kq_b->nb[2], 0);

        ggml_tensor * gate_bias_flat = ggml_reshape_2d(ctx0, dmodel.dfly2_ac_block_gate_bias, 1, n_head * 16);
        ggml_tensor * gate_bias = ggml_get_rows(ctx0, gate_bias_flat, gateidx);
        gate_bias = ggml_reshape_2d(ctx0, gate_bias, n_head, 1);
        ggml_tensor * gate_raw = build_lora_mm(dmodel.dfly2_ac_block_gate, cat);
        ggml_tensor * block_gate = ggml_tanh(ctx0, ggml_add(ctx0, gate_raw, gate_bias));
        kq_b = ggml_mul(ctx0, kq_b, ggml_reshape_3d(ctx0, block_gate, 1, 1, n_head));

        ggml_tensor * p_blk = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 0, 2, 1, 3)), block_size + 1, n_head);
        ggml_tensor * v_blk = ggml_cont(ctx0, ggml_permute(ctx0,
                ggml_view_2d(ctx0, block_kv, kv_lora, block_size + 1, block_kv->nb[1], 0), 1, 0, 2, 3));
        ggml_tensor * att_blk = ggml_mul_mat(ctx0, v_blk, p_blk);
        att_blk = ggml_cont(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, att_blk), kv_lora, n_head, 1));

        ggml_tensor * att = ggml_add(ctx0, att_tgt, att_blk);
        ggml_tensor * att_latent = ggml_cont(ctx0, ggml_permute(ctx0, att, 0, 2, 1, 3));
        ggml_tensor * attv = ggml_mul_mat(ctx0, ab.wv, att_latent);
        attv = ggml_cont(ctx0, ggml_permute(ctx0, attv, 0, 2, 1, 3));
        attv = ggml_reshape_2d(ctx0, attv, n_head * head_v, 1);
        ggml_tensor * ac_out = build_lora_mm(dmodel.dfly2_ac_o, attv);
        hk = ggml_add(ctx0, hk, ac_out);
        cb(hk, "dfly2_corrected", -1);
    }

    if (hp.dfly2_has_confidence) {
        ggml_tensor * conf = ggml_add(ctx0, build_lora_mm(dmodel.dfly2_conf_w, hk), dmodel.dfly2_conf_b);
        ggml_set_name(conf, "dfly2_conf");
        res->t_dfly2_conf = conf;
        ggml_build_forward_expand(gf, conf);
    }

    // the head reads the corrected state itself: its row was normed once, by the block's final norm
    // (the reference applies no second norm here)
    ggml_tensor * logits = build_lora_mm(model.output, hk);
    res->t_embd = hk;
    cb(logits, "dfly2_logits", -1);
    res->t_logits = logits;

    ggml_build_forward_expand(gf, logits);
}
