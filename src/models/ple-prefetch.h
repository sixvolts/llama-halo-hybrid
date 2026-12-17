#pragma once

#include <cstdint>
#include <memory>
#include <vector>

struct ggml_tensor;
struct llama_model;

// Host-side gather + lookahead of lazy n-gram embedding tables (Qwen3.8 PLE, Hy4 Flash Engram).
namespace llama_ple {

using rows_t = std::vector<int32_t>;
using out_t  = std::vector<float>;

bool enabled();
bool debug_trace();
bool host_gather(const llama_model & model);

// Decode table.rows[idx] into F32, head_dim floats per row.
void gather(const ggml_tensor * table, int64_t head_dim, const rows_t & idx, out_t & out);

// Start a gather in the background; take() waits for the one it uses.
void start(const llama_model * model, const ggml_tensor * table, int64_t head_dim, const rows_t & idx);
std::shared_ptr<out_t> take(const llama_model * model, const rows_t & idx, int64_t n_heads,
        int64_t head_dim, std::vector<int32_t> * missing, int * n_stale);
void drop(const llama_model * model);

} // namespace llama_ple
