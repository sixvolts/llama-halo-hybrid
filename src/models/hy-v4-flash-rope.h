#pragma once

#include "ggml.h"

// The Hy4 Flash weights keep the reference's interleaved rope pairs, while the M-RoPE kernels want NeoX halves.
// q and k get the same reorder, so their dot product does not change.
static inline ggml_tensor * hy_v4_flash_rope_to_neox(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0];
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot/2, x->ne[1], x->ne[2]);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, x->ne[2], x->ne[3]);
}

// IMROPE rotates the last pairs with the 4th position, the reference uses t there.
static inline ggml_tensor * hy_v4_flash_pos(ggml_context * ctx, ggml_tensor * pos, int64_t n_tokens) {
    return ggml_concat(ctx, ggml_view_1d(ctx, pos, 3*n_tokens, 0), ggml_view_1d(ctx, pos, n_tokens, 0), 0);
}
