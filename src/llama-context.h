#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <functional>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_prefill_lanes() const; // halo-hybrid
    void     prefetch_hint(const llama_token * tokens, int32_t n_tokens, int32_t n_lead, llama_pos pos0, llama_seq_id seq_id); // halo-hybrid
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);
    // the taps of the last decode's last rows (at most LLAMA_DFLY2_TAP_ROWS): row r of every buffer is
    // r elements of its row width in; the drafter addresses the row of its frontier
    float * get_dfly2_hidden();              // [n_embd] normed final state per row
    int32_t * get_dfly2_picks_ith(int32_t i); // [n_picks] the row's cell picks of tapped layer i
    float * get_dfly2_masks_ith(int32_t i);   // [n_picks] 0 for a pick the row attends to, -inf otherwise
    float * get_dfly2_conf() { return dfly2_conf.data; }
    uint32_t get_dfly2_keys_n() const { return cparams.dfly2_n_tap_layers; }
    uint32_t get_dfly2_n_rows() const { return dfly2_n_rows; }
    float * get_dfly2_ac_key() { return dfly2_ac_key.data(); }
    bool    get_dfly2_ac_ready() const { return dfly2_ac_ready; }
    void    set_dfly2_ac(const float * kv, int32_t slot);
    size_t get_dfly2_n_picks() const;         // picks per row, from the model's geometry
    ggml_tensor * get_dfly2_hidden_tensor() const { return dfly2_hidden_tensor; }
    ggml_tensor * get_dfly2_pick_tensor(uint32_t i) const;
    ggml_tensor * get_dfly2_mask_tensor(uint32_t i) const;
    ggml_backend_t get_dfly2_hidden_backend() const { return dfly2_hidden_backend; }
    ggml_backend_t get_dfly2_pick_backend(uint32_t i) const;
    ggml_backend_t get_dfly2_mask_backend(uint32_t i) const;
    void set_dfly2_device_taps(bool value) { cparams.dfly2_device_taps = value; }
    void set_dfly2_causal(bool value) {
        if (cparams.dfly2_causal != value) {
            cparams.dfly2_causal = value;
            sched_need_reserve = true;
        }
    }

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_dfly2_taps(bool value);
    void set_dfly2_tap_layers(const int32_t * layers, uint32_t n);
    void set_dfly2_tap_row(int32_t row);
    void set_nextn_layer_offset(int32_t offset);
    void set_draft_vocab(int32_t prefix, int32_t tail);
    void set_seq_keep_whole(uint32_t n);
    void set_ubatch_done_callback(llama_ubatch_done_callback cb, void * user_data);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    // halo-hybrid: the first half of process_ubatch (apply memory, build or reuse the graph, allocate it on
    // the lane's scheduler, set the inputs) without computing it. lane 0 is the main scheduler, lane 1 the
    // second prefill lane. Compute with graph_compute (lane 0) or graph_compute_pair (both).
    llm_graph_result * prepare_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret,
                               int   lane);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens, ggml_backend_sched_t sched = nullptr);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // halo-hybrid: compute the graphs prepared on both lanes with their splits interleaved
    ggml_status graph_compute_pair(bool batched);
    // halo-hybrid: rolling prefill pipeline across a remote device (see decode)
    ggml_status graph_compute_lane(ggml_cgraph * gf, int lane);
    ggml_status graph_compute_head(int lane);
    ggml_status graph_compute_head_pair(int lane_a, int lane_b);
    ggml_backend_sched_t   lane_sched(int lane) const;

    // reserve the widest graph of the ubatch's class on a lane that has no reservation for the cache
    // state it meets (see plans_reserved). `flush` lets decode() finish whatever it still has in flight on the
    // lanes first, because the reservation drops the cached graphs; `like` is the ubatch's own memory context.
    // Fails only through ret.
    bool ensure_lane_plan(int lane, const llama_ubatch & ubatch, const llama_memory_context_i * like,
            const std::function<ggml_status()> & flush, ggml_status & ret);
    ggml_cgraph * reserve_prompt_plan(const llama_memory_context_i * like, int lane);
    ggml_cgraph * reserve_decode_plan(const llama_memory_context_i * like, uint32_t rows);
    ggml_cgraph * reserve_tail_plan(const llama_memory_context_i * like, uint32_t rows);
    // rows of the widest decode step: the verify batch with a drafter, else one token per sequence (the tg graph)
    uint32_t n_decode_widest() const;
    bool spec_decode_batching() const;
    bool plan_reserve_enabled() const;
    llm_graph_result_ptr & lane_res(int lane);
    ggml_status graph_compute_tail(int lane);

    // halo-hybrid: per-(n_tokens, n_outputs) decode graph+scheduler cache (LLAMA_DEC_GRAPH_CACHE)
    void sync_dec_cache();
    void reset_dec_cache(bool free_slots);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr, int lane = 0);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                                     int   lane = 0) const;

    // set the thread counts of the backends for the next graph compute
    void graph_compute_set_threads(bool batched);

    llm_graph_cb graph_get_cb() const;
    // halo-hybrid: the scheduler of the graph being built (a prefill lane's, or the main one); graph_get_cb pins into it
    mutable ggml_backend_sched_t sched_build = nullptr;

    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // DFly2 taps: the last rows' normed state and, per tapped sparse layer, their cell picks with the mask over them
    buffer_view<float> dfly2_hidden = {nullptr, 0};
    buffer_view<float> dfly2_conf = {nullptr, 0};
    std::vector<buffer_view<int32_t>> dfly2_picks;
    std::vector<buffer_view<float>> dfly2_masks;
    ggml_tensor * dfly2_hidden_tensor = nullptr;
    std::vector<ggml_tensor *> dfly2_pick_tensors;
    std::vector<ggml_tensor *> dfly2_mask_tensors;
    ggml_backend_t dfly2_hidden_backend = nullptr;
    std::vector<ggml_backend_t> dfly2_pick_backends;
    std::vector<ggml_backend_t> dfly2_mask_backends;
    uint32_t dfly2_n_rows = 0;      // rows the last decode kept
    size_t dfly2_n_picks = 0;
    // DFly2-B6 attentive correction: the head pass reads the block keys from host memory and writes the
    // current slot's key back, so each pass is one row instead of re-running slots 0..k.
    std::vector<float> dfly2_ac_kv;
    std::vector<float> dfly2_ac_key;
    int32_t dfly2_ac_slot = 0;
    bool    dfly2_ac_ready = false;

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;
    ggml_backend_sched_ptr sched_lane; // halo-hybrid: second scheduler (own compute buffers) for two-lane prefill
    ggml_backend_sched_ptr sched_lane_x[2]; // halo-hybrid: lanes 2 and 3 of the paired pipeline (LLAMA_PREFILL_LANES=4)

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;
    // the compute buffers of each lane hold one reservation per graph shape (ggml_gallocr_set_max_plans).
    // These are the widest graphs already reserved, as keys of lane, class (prompt ubatch, prompt tail or decode
    // step), its widest row count and the cache fill it covers (0: the whole cache). A key is added when a
    // batch of that class first meets that fill, so every later one fits a reserved plan instead of re-reserving
    // with its own shape and losing the wider ones.
    // Cleared when the graph shapes change without a new reservation (set_embeddings_nextn) and when a graph
    // outgrows the plan it was matched to, i.e. no widest graph covers its class (sched_graph_realloc).
    std::vector<uint64_t> plans_reserved;
    std::function<ggml_status()> flush_before_reserve;   // set by decode() while ubatches are in flight

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;
    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys (lane 0; upstream #28549).
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_prev_lane;
    llm_graph_result_ptr gf_res_prev_lane_x[2];
    // stream-ordered copies of the host graph inputs (ggml_backend_sched_set_async_inputs): on with two-lane
    // prefill, or LLAMA_ASYNC_INPUTS=1 for layouts whose splits re-copy many small host inputs (RPC)
    bool async_inputs = false;
    // a two-lane pair was submitted and no synchronize has happened since: the next single graph on the
    // main scheduler must wait for it (the per-ubatch path already synchronizes before set_inputs)
    bool lanes_sync_pending = false;
    // halo-hybrid: a remote (RPC) device is present; with two lanes the prefill runs as a rolling pipeline
    bool has_remote_backend = false;
    bool prefill_pipeline   = false;
    bool remote_fetch_enabled = false;
    bool pipeline_active    = false; // a pipelined graph is in flight: prepare_ubatch synchronizes local backends only
    // halo-hybrid: paired pipeline (LLAMA_PREFILL_LANES=4 with a remote device): ubatches go in pairs whose local heads
    // run interleaved on lanes {0,1} or {2,3} while the previous pair is on the remote
    bool pair_pipeline      = false;
    uint32_t pipe_min_tokens = 32;   // smaller ubatches (decode, verify batches) bypass the pipeline

    // halo-hybrid: per-ubatch completion hook (llama_set_ubatch_done_callback)
    llama_ubatch_done_callback ubatch_done_cb = nullptr;
    void *                     ubatch_done_ud = nullptr;

    // halo-hybrid: deferred early ingest - the hook runs after the NEXT ubatch (pair) is submitted, ordered on an event
    // recorded behind this ubatch's h_nextn copy instead of a full device synchronize (see decode)
    struct ingest_pending_t { ggml_backend_event_t ev; int32_t i0; int32_t n; };
    std::vector<ingest_pending_t>     ingest_pending;
    std::vector<ggml_backend_event_t> ingest_ev_free;
    std::vector<ggml_backend_event_t> ingest_ev_all;
    void ingest_flush(bool run);
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // halo-hybrid: LRU cache of small-batch (decode / speculative verify) graphs + dedicated lightweight schedulers
    // so alternating verify widths (e.g. dynamic MTP p_cum or DFlash2 p_min) keep graph reuse and HIP/CUDA graph replay.
    static constexpr uint32_t DEC_CACHE_MAX_TOKENS = 16;
    struct dec_cache_entry {
        uint32_t               n_tokens  = 0;
        uint32_t               n_outputs = 0;
        uint64_t               last_use  = 0;
        bool                   dirty     = false;
        llm_graph_result_ptr   res;
        ggml_backend_sched_ptr sched;
    };
    std::vector<dec_cache_entry> dec_cache;
    uint64_t dec_cache_tick   = 0;
    uint32_t dec_cache_slots  = 0;
    bool     dec_sync_pending = false;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
