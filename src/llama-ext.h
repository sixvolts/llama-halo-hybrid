#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// halo-hybrid: the MTP draft head scores only rows [0, prefix) and [tail, n_vocab) and gives the others -inf logits
// (prefix 0: every row). Takes effect at the next decode; the draft driver decides per draft step
LLAMA_API void llama_set_draft_vocab(struct llama_context * ctx, int32_t prefix, int32_t tail);

// halo-hybrid: a recurrent context with rollback slots keeps a sequence of at most n tokens of a batch in one ubatch
// (the longest speculative verify batch, so sequences of unequal draft lengths split one ubatch per sequence)
LLAMA_API void llama_set_seq_keep_whole(struct llama_context * ctx, uint32_t n);

// halo-hybrid: called from inside llama_decode, on the decoding thread, once the nextn rows of a ubatch are in host
// memory. h_nextn is the batch's row buffer (row i = batch token i; the context must output unmasked nextn
// embeddings, see llama_set_embeddings_nextn) and rows [0, i_first + n_tokens) are complete; i_first/n_tokens is
// the ubatch's token range, in batch order when the batch holds one sequence. Not called for a ubatch whose rows come
// from a remote backend (reading them would drain the remote's queue, which may hold the next pipelined graph).
// The callback may llama_decode ANOTHER context; it must not touch this one. nullptr unregisters.
typedef void (*llama_ubatch_done_callback)(void * user_data, const float * h_nextn, int32_t i_first, int32_t n_tokens);
LLAMA_API void llama_set_ubatch_done_callback(struct llama_context * ctx, llama_ubatch_done_callback cb, void * user_data);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// the DFly2 taps. The target (llama_set_dfly2_taps) exports the normed final state and, per tapped
// sparse layer, the cell picks with their mask, for the last rows of every decode (llama_get_dfly2_rows of them);
// the drafter addresses the row of its frontier, the last accepted position. It reads the tapped layers' cache
// rows itself through llama_dfly2_target_k, and tells its block context which tap row to read with
// llama_set_dfly2_tap_row before the block pass.
LLAMA_API void llama_set_dfly2_taps(struct llama_context * ctx, bool value);
LLAMA_API void llama_set_dfly2_tap_layers(struct llama_context * ctx, const int32_t * layers, uint32_t n);
LLAMA_API void llama_set_dfly2_device_taps(struct llama_context * ctx, bool value);
LLAMA_API void llama_set_dfly2_causal(struct llama_context * ctx, bool value);
LLAMA_API struct ggml_tensor * llama_dfly2_hidden_tensor(struct llama_context * ctx);
LLAMA_API struct ggml_tensor * llama_dfly2_pick_tensor(struct llama_context * ctx, int32_t i);
LLAMA_API struct ggml_tensor * llama_dfly2_mask_tensor(struct llama_context * ctx, int32_t i);
LLAMA_API ggml_backend_t   llama_dfly2_hidden_backend(struct llama_context * ctx);
LLAMA_API ggml_backend_t   llama_dfly2_pick_backend(struct llama_context * ctx, int32_t i);
LLAMA_API ggml_backend_t   llama_dfly2_mask_backend(struct llama_context * ctx, int32_t i);
LLAMA_API float *   llama_get_dfly2_hidden(struct llama_context * ctx);           // [n_embd] per row
LLAMA_API int32_t * llama_get_dfly2_picks_ith(struct llama_context * ctx, int32_t i); // [n_picks] per row
LLAMA_API float *   llama_get_dfly2_masks_ith(struct llama_context * ctx, int32_t i); // [n_picks] per row
LLAMA_API uint32_t  llama_get_dfly2_rows(const struct llama_context * ctx);        // rows the last decode kept
LLAMA_API uint32_t  llama_get_dfly2_n_tap_layers(const struct llama_context * ctx);
LLAMA_API size_t    llama_dfly2_n_picks(const struct llama_context * ctx);
LLAMA_API float *   llama_get_dfly2_conf(struct llama_context * ctx);
LLAMA_API void      llama_set_dfly2_tap_row(struct llama_context * ctx, int32_t row);
LLAMA_API void      llama_set_dfly2_ac(struct llama_context * ctx, const float * kv, int32_t slot);
LLAMA_API const float * llama_get_dfly2_ac_key(struct llama_context * ctx);
LLAMA_API struct ggml_tensor * llama_dfly2_target_k(struct llama_context * ctx, struct ggml_context * gctx, int32_t il);

// true when the target streams its MLA cache (LLAMA_HY4_KV_STREAM): the block graph then reads the pinned host
// mirror and cannot take the fused attention kernel
LLAMA_API bool llama_dfly2_target_streamed(struct llama_context * ctx);

// the tapped layer's pinned host rows and their row stride: the block gathers its picks through these instead of
// copying the whole host cache into its graph
LLAMA_API const void * llama_dfly2_target_k_host(struct llama_context * ctx, int32_t il);
LLAMA_API size_t       llama_dfly2_target_k_stride(struct llama_context * ctx);
LLAMA_API enum ggml_type llama_dfly2_target_k_type(struct llama_context * ctx, int32_t il);
// the tapped layer's card-resident K buffer type (the tap tensors share its device)
LLAMA_API ggml_backend_buffer_type_t llama_dfly2_target_k_buft(struct llama_context * ctx, int32_t il);

// geometry from a DFly2 draft GGUF
LLAMA_API uint32_t llama_model_dfly2_n_target_layers(const struct llama_model * model);
LLAMA_API int32_t  llama_model_dfly2_target_layer(const struct llama_model * model, uint32_t i);
LLAMA_API uint32_t llama_model_dfly2_topk(const struct llama_model * model);
LLAMA_API llama_token llama_model_dfly2_mask_token(const struct llama_model * model);
LLAMA_API uint32_t llama_model_dfly2_n_speculative(const struct llama_model * model);
LLAMA_API uint32_t llama_model_dfly2_block_size(const struct llama_model * model);
LLAMA_API bool     llama_model_dfly2_has_confidence(const struct llama_model * model);
LLAMA_API bool     llama_model_dfly2_has_ac(const struct llama_model * model);
LLAMA_API uint32_t llama_model_dfly2_n_latent(const struct llama_model * model);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);
