#pragma once

// halo-hybrid custom graph-fusion matchers and dispatchers.
// Included directly into ggml-cuda.cu right before ggml_cuda_try_fuse.

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_q     = gdn->src[0];
    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_k       = src_q->ne[0];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_k * S_v * H;
    const int64_t       K           = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       step_stride = std::max<int64_t>(1, ggml_get_op_params_i32(gdn, 1));
    const int64_t       n_written   = std::min<int64_t>(n_tokens / step_stride, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// halo-hybrid: a MoE layer's output feeding the hc boundary (qwen4exp at prefill widths):
//     MUL(experts, weights) .. ADD chain (moe_weighted_reduction) ; SIGMOID(g) -> MUL(shexp, sig) -> ADD(moe, gated)
//     -> [RESHAPE] -> REPEAT, the boundary's b. adjacent: the SIGMOID directly follows the reduction (the order
//     graph_optimize makes); otherwise (graph_optimize itself) up to 16 nodes may sit between, none reading the
//     reduction. Structure and use counts only, safe before allocation.
struct ggml_cuda_hc_moe_match {
    ggml_cuda_moe_weighted_reduction_match red;
    int red_last = -1, i_sig = -1, i_rep = -1;
    const ggml_tensor * shexp = nullptr;
    const ggml_tensor * g     = nullptr;
    const ggml_tensor * add   = nullptr;
};

static bool ggml_cuda_hc_moe_find(const ggml_cgraph * cgraph, int i, ggml_cuda_hc_moe_match & m, bool adjacent) {
    const int n = cgraph->n_nodes;
    if (cgraph->nodes[i]->op != GGML_OP_MUL || !ggml_cuda_match_moe_weighted_reduction(cgraph, i, m.red)) { return false; }
    m.red_last = i + m.red.node_count - 1;
    const ggml_tensor * moe = m.red.dst;
    if (moe->ne[1] <= 8 || !ggml_cuda_fuse_uses1(cgraph, m.red_last) || (moe->flags & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
    auto reads_red = [&](const ggml_tensor * t) {
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
            for (int q = i; q <= m.red_last; ++q) {
                if (t->src[s] == cgraph->nodes[q] || ggml_cuda_fuse_root(t->src[s]) == cgraph->nodes[q]) { return true; }
            }
        }
        return false;
    };
    int s = ggml_cuda_fuse_next(cgraph, m.red_last + 1);
    if (!adjacent) {
        for (int lim = 0; s < n && lim < 16 && !ggml_cuda_fuse_unary(cgraph->nodes[s], GGML_UNARY_OP_SIGMOID); ++lim) {
            if (reads_red(cgraph->nodes[s])) { return false; }
            s = ggml_cuda_fuse_next(cgraph, s + 1);
        }
    }
    if (s >= n || !ggml_cuda_fuse_unary(cgraph->nodes[s], GGML_UNARY_OP_SIGMOID) || !ggml_cuda_fuse_uses1(cgraph, s)) { return false; }
    const ggml_tensor * sig = cgraph->nodes[s];
    const ggml_tensor * g   = sig->src[0];
    const int64_t nt     = moe->ne[1];
    if (g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) || g->ne[0] != 1 || g->ne[1] != nt || g->ne[2] != 1 || g->ne[3] != 1) { return false; }
    const int u = ggml_cuda_fuse_next(cgraph, s + 1);
    if (u >= n || cgraph->nodes[u]->op != GGML_OP_MUL || !ggml_cuda_fuse_uses1(cgraph, u)) { return false; }
    const ggml_tensor * mul   = cgraph->nodes[u];
    const ggml_tensor * shexp = mul->src[1] == sig ? mul->src[0] : nullptr;   // k_mul_sigmoid's operand order
    if (!shexp || shexp->type != GGML_TYPE_F32 || !ggml_is_contiguous(shexp) || !ggml_are_same_shape(shexp, moe) ||
            !ggml_are_same_shape(mul, moe)) { return false; }
    const int a = ggml_cuda_fuse_next(cgraph, u + 1);
    if (a >= n || cgraph->nodes[a]->op != GGML_OP_ADD || !ggml_cuda_fuse_uses1(cgraph, a)) { return false; }
    const ggml_tensor * add = cgraph->nodes[a];
    if (!((add->src[0] == moe && add->src[1] == mul) || (add->src[0] == mul && add->src[1] == moe)) ||
            add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, moe) ||
            ((sig->flags | mul->flags | add->flags) & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
    const int r = ggml_cuda_fuse_next(cgraph, a + 1);
    if (r >= n || cgraph->nodes[r]->op != GGML_OP_REPEAT || ggml_cuda_fuse_root(cgraph->nodes[r]->src[0]) != add) { return false; }
    // views after the reduction: of the block output (b), or of a weight (no kernel either way)
    for (int q = m.red_last + 1; q < r; ++q) {
        const ggml_tensor * t = cgraph->nodes[q];
        if (ggml_cuda_fuse_is_view(t) && ggml_cuda_fuse_root(t) != add && ggml_cuda_fuse_root(t)->op != GGML_OP_NONE) { return false; }
    }
    m.i_sig = s;
    m.i_rep = r;
    m.shexp = shexp;
    m.g     = g;
    m.add   = add;
    return true;
}

// ---- hyper-connection fusions (qwen4exp-style multi-stream residuals) ----------------------------
// Three chains of tiny element-wise ops on [hc*n_embd, n_tokens] activations become one kernel each.
// Every matcher checks data flow and use counts so an elided intermediate can never be read elsewhere.
// GGML_CUDA_NO_HC_FUSE=1 disables.
// (the shared matcher helpers, ggml_cuda_fuse_*, are in fuse-util.cuh)

struct ggml_cuda_hc_boundary_match {
    int level = 0;   // 1: the combine (ends at j5), 2: + the next mix's RMS_NORM -> MUL (j7), 3: + its inject projection (j8)
    int j5 = -1, j7 = -1, j8 = -1;
    int64_t n_embd = 0, hc = 0, nt = 0;
    const ggml_tensor * x = nullptr, * b = nullptr, * inj = nullptr, * gamma = nullptr, * wi = nullptr;
    const ggml_tensor * sc1 = nullptr, * sc2 = nullptr, * rms = nullptr;
    ggml_tensor * add = nullptr, * xn = nullptr, * mm = nullptr;
};

// the hc boundary at node i (a REPEAT): structure, use counts and the alias checks of the allocated tensors. Level 3
// only says the inject GEMM matches; ggml_cuda_op_hc_combine_norm_inject may still decline the shape (then level 2 runs)
static bool ggml_cuda_hc_boundary_find(const ggml_cgraph * cgraph, int i, ggml_cuda_hc_boundary_match & m) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * rep = cgraph->nodes[i];
    if (rep->op != GGML_OP_REPEAT || rep->type != GGML_TYPE_F32) { return false; }
    const ggml_tensor * b = rep->src[0];
    if (rep->ne[3] != 1 || b->type != GGML_TYPE_F32 || b->ne[1] != 1 || b->ne[3] != 1 ||
            b->ne[0] != rep->ne[0] || b->ne[2] != rep->ne[2] || !ggml_is_contiguous(b) || !ggml_cuda_fuse_uses1(cgraph, i)) { return false; }
    const int64_t n_embd = rep->ne[0];
    const int64_t hc     = rep->ne[1];
    const int64_t nt     = rep->ne[2];
    const int j1 = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j1 >= n || cgraph->nodes[j1]->op != GGML_OP_SCALE) { return false; }
    const ggml_tensor * sc1 = cgraph->nodes[j1];
    const ggml_tensor * inj = sc1->src[0];
    if (inj->type != GGML_TYPE_F32 || !ggml_is_contiguous(inj) || inj->ne[0] != hc || inj->ne[1] != nt ||
            inj->ne[2] != 1 || inj->ne[3] != 1 || !ggml_cuda_fuse_uses1(cgraph, j1)) { return false; }
    const int j2 = ggml_cuda_fuse_next(cgraph, j1 + 1);
    if (j2 >= n || !ggml_cuda_fuse_unary(cgraph->nodes[j2], GGML_UNARY_OP_SIGMOID) || cgraph->nodes[j2]->src[0] != sc1 || !ggml_cuda_fuse_uses1(cgraph, j2)) { return false; }
    const int j3 = ggml_cuda_fuse_next(cgraph, j2 + 1);
    if (j3 >= n || cgraph->nodes[j3]->op != GGML_OP_SCALE || cgraph->nodes[j3]->src[0] != cgraph->nodes[j2] || !ggml_cuda_fuse_uses1(cgraph, j3)) { return false; }
    const ggml_tensor * sc2 = cgraph->nodes[j3];
    const int j4 = ggml_cuda_fuse_next(cgraph, j3 + 1);
    if (j4 >= n || cgraph->nodes[j4]->op != GGML_OP_MUL || !ggml_cuda_fuse_uses1(cgraph, j4)) { return false; }
    const ggml_tensor * mul = cgraph->nodes[j4];
    const ggml_tensor * w   = mul->src[0] == rep ? mul->src[1] : (mul->src[1] == rep ? mul->src[0] : nullptr);
    if (!w || ggml_cuda_fuse_root(w) != sc2 || w->ne[0] != 1 || w->ne[1] != hc || w->ne[2] != nt || w->ne[3] != 1) { return false; }
    const int j5 = ggml_cuda_fuse_next(cgraph, j4 + 1);
    if (j5 >= n || cgraph->nodes[j5]->op != GGML_OP_ADD) { return false; }
    ggml_tensor * add = cgraph->nodes[j5];
    const ggml_tensor * x = add->src[0] == mul ? add->src[1] : (add->src[1] == mul ? add->src[0] : nullptr);
    if (!x || x->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, add) || !ggml_is_contiguous(x) || !ggml_is_contiguous(add) ||
            add->ne[0] != n_embd || add->ne[1] != hc || add->ne[2] != nt || add->ne[3] != 1 ||
            !ggml_cuda_fuse_views_belong(cgraph, i, j5, { sc2 }) || !ggml_cuda_fuse_disjoint(add, b) || !ggml_cuda_fuse_disjoint(add, inj)) { return false; }
    m = {};
    m.level = 1;
    m.j5 = j5;
    m.n_embd = n_embd; m.hc = hc; m.nt = nt;
    m.x = x; m.b = b; m.inj = inj; m.sc1 = sc1; m.sc2 = sc2; m.add = add;
    // halo-hybrid: qwen4exp hc boundary -- the next mix's RMS_NORM(add) -> MUL(gamma [n_embd, 1|hc]) joins the
    // combine as one launch that also writes the q8_1 copy of the normed rows (GGML_CUDA_NO_HC_BOUNDARY=2 disables)
    if (ggml_cuda_hc_boundary_disabled(2) || n_embd % QK8_1 != 0) { return true; }
    const int j6 = ggml_cuda_fuse_next(cgraph, j5 + 1);
    const int j7 = j6 < n ? ggml_cuda_fuse_next(cgraph, j6 + 1) : n;
    if (!(j7 < n && cgraph->nodes[j6]->op == GGML_OP_RMS_NORM && cgraph->nodes[j6]->src[0] == add && ggml_cuda_fuse_uses1(cgraph, j6) &&
            cgraph->nodes[j7]->op == GGML_OP_MUL && cgraph->nodes[j7]->src[0] == cgraph->nodes[j6])) { return true; }
    const ggml_tensor * rms   = cgraph->nodes[j6];
    ggml_tensor *       xn    = cgraph->nodes[j7];
    const ggml_tensor * gamma = xn->src[1];
    auto same_or_disjoint = [](const ggml_tensor * o, const ggml_tensor * in) { return o->data == in->data || ggml_cuda_fuse_disjoint(o, in); };
    if (!(gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma) && gamma->ne[0] == n_embd &&
            (gamma->ne[1] == 1 || gamma->ne[1] == hc) && gamma->ne[2] == 1 && gamma->ne[3] == 1 &&
            xn->type == GGML_TYPE_F32 && ggml_is_contiguous(xn) && ggml_are_same_shape(xn, add) &&
            ggml_cuda_fuse_views_belong(cgraph, i, j7, { sc2, add, rms, ggml_cuda_fuse_root(gamma) }) &&
            same_or_disjoint(add, x) && same_or_disjoint(xn, x) && ggml_cuda_fuse_disjoint(xn, add) &&
            ggml_cuda_fuse_disjoint(xn, b) && ggml_cuda_fuse_disjoint(xn, inj) && ggml_cuda_fuse_disjoint(xn, gamma))) { return true; }
    m.level = 2;
    m.j7 = j7;
    m.rms = rms; m.xn = xn; m.gamma = gamma;
    // prefill: the next mix's inject projection, moved right behind xn by graph_optimize (hc inject reorder), is
    // computed by the boundary kernel from the rows it holds (hc.cu, k_hc_combine_norm_inject)
    const int j8 = ggml_cuda_fuse_next(cgraph, j7 + 1);
    if (j8 >= n || cgraph->nodes[j8]->op != GGML_OP_MUL_MAT) { return true; }
    ggml_tensor *       mm = cgraph->nodes[j8];
    const ggml_tensor * wi = mm->src[0];
    const ggml_tensor * xs = mm->src[1];
    if (wi->type == GGML_TYPE_F32 && ggml_is_contiguous(wi) && wi->ne[0] == hc*n_embd && wi->ne[1] == hc &&
            wi->ne[2] == 1 && wi->ne[3] == 1 && ggml_cuda_fuse_root(xs) == xn && xs->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(xs) && xs->data == xn->data && xs->ne[0] == hc*n_embd && xs->ne[1] == nt &&
            xs->ne[2] == 1 && xs->ne[3] == 1 && mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
            mm->ne[0] == hc && mm->ne[1] == nt && mm->ne[2] == 1 && mm->ne[3] == 1 &&
            ggml_cuda_fuse_views_belong(cgraph, i, j8, { sc2, add, rms, ggml_cuda_fuse_root(gamma), xn }) &&
            ggml_cuda_fuse_disjoint(mm, x) && ggml_cuda_fuse_disjoint(mm, b) && same_or_disjoint(mm, inj) &&
            ggml_cuda_fuse_disjoint(mm, add) && ggml_cuda_fuse_disjoint(mm, xn) && ggml_cuda_fuse_disjoint(mm, gamma) &&
            ggml_cuda_fuse_disjoint(mm, wi)) {
        m.level = 3;
        m.j8 = j8;
        m.mm = mm; m.wi = wi;
    }
    return true;
}

// the f16 copy of a level-3 boundary's xn for the next mix's hc down GEMM (the MUL_MAT behind the inject projection, its
// index in *k), written by the boundary kernel in place of the GEMM's own f32 -> f16 conversion; nullptr when that GEMM
// would not read it. GGML_CUDA_NO_HC_XN16=1 disables (and with it the unwritten xn below)
static half * ggml_cuda_hc_xn16_reserve(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
        const ggml_cuda_hc_boundary_match & m, int * k) {
    static const bool off = ggml_env_flag("GGML_CUDA_NO_HC_XN16", false);
    *k = m.level == 3 ? ggml_cuda_fuse_next(cgraph, m.j8 + 1) : cgraph->n_nodes;
    if (off || *k >= cgraph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * mm = cgraph->nodes[*k];
    if (mm->op != GGML_OP_MUL_MAT || ggml_cuda_fuse_root(mm->src[1]) != m.xn || mm->src[1]->data != m.xn->data ||
            !ggml_cuda_mul_mat_q_wmma_f16_input(*cuda_ctx, mm->src[0], mm->src[1])) {
        return nullptr;
    }
    return ggml_cuda_f16_side_reserve(*cuda_ctx, m.xn);
}

// RDNA4 counterpart of ggml_cuda_hc_xn16_reserve: MMQ q8_1<D4> side copy of a level-3 boundary's xn for the next
// mix's hc down GEMM (the MUL_MAT behind the inject projection, its index in *k).
static block_q8_1_mmq * ggml_cuda_hc_mmq_reserve(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
        const ggml_cuda_hc_boundary_match & m, int * k) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    *k = m.level == 3 ? ggml_cuda_fuse_next(cgraph, m.j8 + 1) : cgraph->n_nodes;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || *k >= cgraph->n_nodes || m.n_embd % QK8_1_MMQ != 0) {
        return nullptr;
    }
    const ggml_tensor * mm = cgraph->nodes[*k];
    if (mm->op != GGML_OP_MUL_MAT || ggml_cuda_fuse_root(mm->src[1]) != m.xn || mm->src[1]->data != m.xn->data ||
            mm->src[1]->ne[0] != m.hc*m.n_embd || mm->src[1]->ne[1] != m.nt || mm->src[1]->ne[2] != 1 || mm->src[1]->ne[3] != 1 ||
            mmq_get_q8_1_ds_layout(mm->src[0]->type) != MMQ_Q8_1_DS_LAYOUT_D4 ||
            !ggml_cuda_should_use_mmq(mm->src[0]->type, cc, m.nt, 0)) {
        return nullptr;
    }
    return ggml_cuda_mmq_side_reserve(*cuda_ctx, m.xn, m.hc*m.n_embd, m.nt);
}

// halo-hybrid: with the f16 (RDNA3) or MMQ (RDNA4) copy in place, the boundary need not write xn at all (Qwen3.8: 168 MB
// per boundary at 4096 tokens): its readers are the inject projection (inside the boundary), the hc down GEMM (the side
// copy) and the mix MUL (mmq-wmma.cu epilogue on RDNA3, k_hc_mix on RDNA4), which rebuilds xn from res and the per-stream
// rms scales the kernel stores instead. Planned only when xn's use counts show exactly those readers; the evaluator then
// runs the down GEMM itself (ggml_cuda_hc_xn_lazy_node) and materialises xn first for anything else. Returns the scale
// buffer the kernel writes, nullptr to write xn. GGML_CUDA_NO_HC_XN_LAZY=1 disables
static float * ggml_cuda_hc_xn_lazy_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
        const ggml_cuda_hc_boundary_match & m, int k) {
    static const bool off = ggml_env_flag("GGML_CUDA_NO_HC_XN_LAZY", false);
    const int n = cgraph->n_nodes;
    if (off || m.level != 3 || k >= n || !cuda_ctx->stream_context().concurrent_events.empty() || m.hc != 4) {
        return nullptr;
    }
    const ggml_tensor * xs = cgraph->nodes[k]->src[1];
    if (xs->op != GGML_OP_RESHAPE || xs->src[0] != m.xn || cgraph->nodes[m.j8]->src[1] != xs) {
        return nullptr;
    }
    int i_xs = -1;
    for (int q = m.j7 + 1; q < m.j8; ++q) {
        if (cgraph->nodes[q] == xs) { i_xs = q; break; }
    }
    if (i_xs < 0 || ggml_node_get_use_count(cgraph, m.j7) != 1 || ggml_node_get_use_count(cgraph, i_xs) != 3) {
        return nullptr;
    }
    int i_up = -1, i_sig = -1, i_mul = -1;
    for (int q = k + 1; q < n && q <= k + 16; ++q) {
        const ggml_tensor * t = cgraph->nodes[q];
        if (i_up < 0 && t->op == GGML_OP_MUL_MAT) {
            i_up = q;
        } else if (i_up >= 0 && i_sig < 0 && ggml_cuda_fuse_unary(t, GGML_UNARY_OP_SIGMOID) && t->src[0] == cgraph->nodes[i_up]) {
            i_sig = q;
        } else if (i_up >= 0 && t->op == GGML_OP_MUL && (t->src[0] == xs || t->src[1] == xs)) {
            i_mul = q;
            break;
        }
    }
    if (i_mul < 0) {
        return nullptr;
    }
    const size_t need = (size_t) (m.nt * m.hc);
    if (need > cuda_ctx->hc_rstd_cap) {
        ggml_cuda_set_device(cuda_ctx->device);
        if (cuda_ctx->hc_rstd_buf != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));   // the previous scales may still be read
            CUDA_CHECK(cudaFree(cuda_ctx->hc_rstd_buf));
            cuda_ctx->hc_rstd_buf = nullptr; cuda_ctx->hc_rstd_cap = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        cuda_ctx->hc_rstd_buf = (float *) p; cuda_ctx->hc_rstd_cap = need;
    }
    auto & L = cuda_ctx->hc_xn_lazy;
    L.xn = nullptr;   // armed by the caller once the boundary kernel has run
    L.i_down = k; L.i_up = i_up; L.i_sig = i_sig;
    L.res = m.add; L.gamma = (const float *) m.gamma->data; L.gamma_rows = (int) m.gamma->ne[1];
    L.n_embd = m.n_embd; L.hc = m.hc; L.nt = m.nt;
    return cuda_ctx->hc_rstd_buf;
}

static void ggml_cuda_hc_xn_materialize(ggml_backend_cuda_context * cuda_ctx) {
    auto & L = cuda_ctx->hc_xn_lazy;
    ggml_cuda_op_hc_xn_materialize(*cuda_ctx, (const float *) L.res->data, cuda_ctx->hc_rstd_buf, L.gamma, L.gamma_rows,
            L.n_embd, L.hc, L.nt, (float *) L.xn->data);
    L.xn = nullptr;
}

static int ggml_cuda_try_fuse_hc(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// the evaluator's step for node i while a boundary's xn is unwritten: -1 = not handled here (go on as usual), else
// the nodes to skip after node i was computed here
static int ggml_cuda_hc_xn_lazy_node(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    auto & L = cuda_ctx->hc_xn_lazy;
    ggml_tensor * node = cgraph->nodes[i];
    if (i == L.i_down) {
        // the same GEMM the MUL_MAT dispatch reaches for this shape, on the f16 (RDNA3) or MMQ (RDNA4) side copy
        if (ggml_cuda_f16_side_find(*cuda_ctx, node->src[1]) != nullptr &&
                ggml_cuda_mul_mat_q_wmma(*cuda_ctx, node->src[0], node->src[1], node)) {
            return 0;
        }
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_mmq_side_find(*cuda_ctx, node->src[1], node->src[0]->type) != nullptr &&
                ggml_cuda_should_use_mmq(node->src[0]->type, cc, node->src[1]->ne[1], 0)) {
            ggml_cuda_mul_mat_q(*cuda_ctx, node->src[0], node->src[1], nullptr, node);
            return 0;
        }
        ggml_cuda_hc_xn_materialize(cuda_ctx);
        return -1;
    }
    if (i == L.i_up) {
        const int skip = ggml_cuda_try_fuse_hc(cuda_ctx, cgraph, i);
        if (L.xn == nullptr) {
            return skip;   // the mix epilogue took it (RDNA3)
        }
        if (skip == 0 && L.i_sig > L.i_up) {
            // RDNA4: hc_up runs via MMQ (does not touch L.xn); k_hc_mix at L.i_sig will rebuild xn from res + rstd
            bool reads = false;
            for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr && !reads; ++s) {
                const ggml_tensor * t = node->src[s];
                reads = t == L.xn || ggml_cuda_fuse_root(t) == ggml_cuda_fuse_root(L.xn) || !ggml_cuda_fuse_disjoint(L.xn, t);
            }
            if (!reads) {
                return -1;
            }
        }
        ggml_cuda_hc_xn_materialize(cuda_ctx);
        return skip > 0 ? skip : -1;
    }
    if (i == L.i_sig) {
        const int skip = ggml_cuda_try_fuse_hc(cuda_ctx, cgraph, i);
        if (L.xn == nullptr) {
            return skip;   // k_hc_mix took it (RDNA4)
        }
        ggml_cuda_hc_xn_materialize(cuda_ctx);
        return skip > 0 ? skip : -1;
    }
    bool reads = i > (L.i_sig >= 0 ? L.i_sig : L.i_up);
    for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr && !reads; ++s) {
        const ggml_tensor * t = node->src[s];
        reads = t == L.xn || ggml_cuda_fuse_root(t) == ggml_cuda_fuse_root(L.xn) || !ggml_cuda_fuse_disjoint(L.xn, t);
    }
    if (reads) {
        ggml_cuda_hc_xn_materialize(cuda_ctx);
    }
    return -1;
}

// halo-hybrid: match MUL(e[ne0, m, nt], w[1, m, nt]) -> VIEW(0..m-1) -> ADD x (m-1) -> out[ne0, nt].
// Shared by ggml_cuda_try_fuse_hc (D) (standalone weighted_sum) and ggml_cuda_try_fuse (fused mmid-f16 MoE tail).
struct ggml_cuda_weighted_sum_match {
    const ggml_tensor * e        = nullptr;
    const ggml_tensor * w        = nullptr;
    ggml_tensor *       out      = nullptr;
    int                 last_idx = -1;
    int64_t             ne0      = 0;
    int64_t             m        = 0;
    int64_t             nt       = 0;
};

static bool ggml_cuda_weighted_sum_find(const ggml_cgraph * cgraph, int i_mul, ggml_cuda_weighted_sum_match & res, bool check_disjoint = true) {
    const int n = cgraph->n_nodes;
    if (i_mul < 0 || i_mul >= n) { return false; }
    const ggml_tensor * mul = cgraph->nodes[i_mul];
    if (mul->op != GGML_OP_MUL) { return false; }
    const ggml_tensor * e = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    if (e->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(e) || !ggml_is_contiguous(w) ||
            !ggml_are_same_shape(e, mul) || w->ne[0] != 1 || w->ne[1] != e->ne[1] || w->ne[2] != e->ne[2] ||
            w->ne[3] != 1 || e->ne[3] != 1) { return false; }
    const int64_t ne0 = e->ne[0];
    const int64_t m   = e->ne[1];
    const int64_t nt  = e->ne[2];
    if (m < 2 || m > 64 || ggml_node_get_use_count(cgraph, i_mul) != (int32_t) m) { return false; }
    const size_t ts = sizeof(float);
    auto view_ok = [&](const ggml_tensor * v, int64_t c) {
        return v->op == GGML_OP_VIEW && ggml_cuda_fuse_root(v) == mul && v->type == GGML_TYPE_F32 &&
               v->ne[0] == ne0 && v->ne[1] == nt && v->ne[2] == 1 && v->ne[3] == 1 &&
               v->nb[0] == ts && v->nb[1] == (size_t) m * ne0 * ts && v->view_offs == (size_t) c * ne0 * ts;
    };
    const int k = ggml_cuda_fuse_next(cgraph, i_mul + 1);
    if (k >= n || cgraph->nodes[k]->op != GGML_OP_ADD || !view_ok(cgraph->nodes[k]->src[0], 0) || !view_ok(cgraph->nodes[k]->src[1], 1)) { return false; }
    int last_idx = k;
    for (int64_t c = 2; c < m; ++c) {
        if (!ggml_cuda_fuse_uses1(cgraph, last_idx)) { return false; }
        const int q = ggml_cuda_fuse_next(cgraph, last_idx + 1);
        if (q >= n || cgraph->nodes[q]->op != GGML_OP_ADD || cgraph->nodes[q]->src[0] != cgraph->nodes[last_idx] ||
                !view_ok(cgraph->nodes[q]->src[1], c)) { return false; }
        last_idx = q;
    }
    ggml_tensor * out = cgraph->nodes[last_idx];
    if (!ggml_is_contiguous(out) || out->type != GGML_TYPE_F32 || out->ne[0] != ne0 || out->ne[1] != nt ||
            (check_disjoint && !ggml_cuda_fuse_disjoint(out, w))) { return false; }
    res = { e, w, out, last_idx, ne0, m, nt };
    return true;
}

static int ggml_cuda_try_fuse_hc(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    ggml_tensor * node = cgraph->nodes[i];
    if (node->type != GGML_TYPE_F32) {
        return 0;
    }

    // (F) RMS_NORM(x, 128-wide rows) -> MUL(w) ; SIGMOID(z) -> MUL(normed, sig)      => gdn_out_norm_gate
    //     (qwen4exp build_norm_gated at prefill) with the f16 copy the next WMMA GEMM (ssm_out) would convert to.
    //     GGML_CUDA_NO_GDN_OUT_FUSE=1 disables.
    if (node->op == GGML_OP_RMS_NORM) {
        static const bool off = ggml_env_flag("GGML_CUDA_NO_GDN_OUT_FUSE", false);
        const ggml_tensor * x = node->src[0];
        if (off || x->type != GGML_TYPE_F32 || x->ne[0] != 128 || x->nb[0] != sizeof(float) || x->nb[1] % 16 || x->nb[2] % 16 ||
                x->nb[3] % 16 || (uintptr_t) x->data % 16 || !ggml_cuda_fuse_uses1(cgraph, i) ||
                x->ne[1] > 65535 || x->ne[2] > 65535 || x->ne[3] > 65535 || ggml_nrows(x) < 64) { return 0; }
        const int j = ggml_cuda_fuse_next(cgraph, i + 1);
        if (j >= n || cgraph->nodes[j]->op != GGML_OP_MUL || cgraph->nodes[j]->src[0] != node || !ggml_cuda_fuse_uses1(cgraph, j)) { return 0; }
        const ggml_tensor * w = cgraph->nodes[j]->src[1];
        if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != 128 || ggml_nelements(w) != 128 || (uintptr_t) w->data % 16) { return 0; }
        const int k = ggml_cuda_fuse_next(cgraph, j + 1);
        if (k >= n || !ggml_cuda_fuse_unary(cgraph->nodes[k], GGML_UNARY_OP_SIGMOID) || !ggml_cuda_fuse_uses1(cgraph, k)) { return 0; }
        const ggml_tensor * z = cgraph->nodes[k]->src[0];
        if (z->type != GGML_TYPE_F32 || !ggml_are_same_shape(z, x) || z->nb[0] != sizeof(float) || z->nb[1] % 16 || z->nb[2] % 16 ||
                z->nb[3] % 16 || (uintptr_t) z->data % 16) { return 0; }
        const int l = ggml_cuda_fuse_next(cgraph, k + 1);
        if (l >= n || cgraph->nodes[l]->op != GGML_OP_MUL) { return 0; }
        ggml_tensor * out = cgraph->nodes[l];
        if (!((out->src[0] == cgraph->nodes[j] && out->src[1] == cgraph->nodes[k]) || (out->src[1] == cgraph->nodes[j] && out->src[0] == cgraph->nodes[k])) ||
                out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || !ggml_are_same_shape(out, x) || (uintptr_t) out->data % 16 ||
                !ggml_cuda_fuse_views_belong(cgraph, i, l, { node, cgraph->nodes[j], cgraph->nodes[k], ggml_cuda_fuse_root(z), ggml_cuda_fuse_root(x) }) ||
                !ggml_cuda_fuse_disjoint(out, w)) { return 0; }
        // x or z may be out's own memory (in place): each float4 is read, then written, by one thread at the same offset
        auto same_or_disjoint = [&](const ggml_tensor * t) { return ggml_cuda_fuse_disjoint(out, t) || (out->data == t->data && ggml_is_contiguous(t)); };
        if (!same_or_disjoint(x) || !same_or_disjoint(z)) { return 0; }
        // the consumer: the next node, a WMMA GEMM (RDNA3) or MMQ GEMM (RDNA4) over a reshape of out
        half * d16 = nullptr;
        block_q8_1_mmq * mmq = nullptr;
        const int m = ggml_cuda_fuse_next(cgraph, l + 1);
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (m < n && cgraph->nodes[m]->op == GGML_OP_MUL_MAT && ggml_cuda_fuse_root(cgraph->nodes[m]->src[1]) == out &&
                cgraph->nodes[m]->src[1]->data == out->data && ggml_cuda_fuse_uses1(cgraph, l)) {
            const ggml_tensor * m_node = cgraph->nodes[m];
            const int64_t ne0f = x->ne[0]*x->ne[1];
            if (ggml_cuda_mul_mat_q_wmma_prepass(*cuda_ctx, m_node->src[0], m_node->src[1])) {
                d16 = ggml_cuda_f16_side_reserve(*cuda_ctx, out);
            } else if (GGML_CUDA_CC_IS_RDNA4(cc) && x->ne[3] == 1 && ne0f % QK8_1_MMQ == 0 && ne0f % MATRIX_ROW_PADDING == 0 &&
                    m_node->src[0]->ne[2] == 1 && m_node->src[0]->ne[3] == 1 &&
                    m_node->src[1]->ne[0] == ne0f && m_node->src[1]->ne[1] == x->ne[2] &&
                    m_node->src[1]->ne[2] == 1 && m_node->src[1]->ne[3] == 1 &&
                    mmq_get_q8_1_ds_layout(m_node->src[0]->type) == MMQ_Q8_1_DS_LAYOUT_D4 &&
                    !ggml_cuda_should_use_mmvq(m_node->src[0]->type, cc, m_node->src[1]->ne[1]) &&
                    ggml_cuda_should_use_mmq(m_node->src[0]->type, cc, m_node->src[1]->ne[1], 0)) {
                mmq = ggml_cuda_mmq_side_reserve(*cuda_ctx, out, ne0f, x->ne[2]);
            }
        }
        // halo-hybrid: the GEMM reads only the f16 (RDNA3) or mmq (RDNA4) copy, so with it in this fusion out is never
        // written in f32 (Qwen3.8: 100 MB per GDN layer at 4096 tokens). GGML_CUDA_NO_F16_ONLY=1 / GGML_CUDA_NO_MMQ_ONLY=1 disable
        static const bool f16_only_off = ggml_env_flag("GGML_CUDA_NO_F16_ONLY", false);
        static const bool mmq_only_off = ggml_env_flag("GGML_CUDA_NO_MMQ_ONLY", false);
        ggml_tensor * mm = (d16 || mmq) ? cgraph->nodes[m] : nullptr;
        const bool skip_dst = mm && ((d16 && !f16_only_off) || (mmq && !f16_only_off && !mmq_only_off)) &&
                mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                ggml_cuda_fuse_disjoint(mm, out) && ggml_cuda_fuse_views_belong(cgraph, i, m, { node, cgraph->nodes[j], cgraph->nodes[k], ggml_cuda_fuse_root(z), ggml_cuda_fuse_root(x), out });
        ggml_cuda_op_gdn_out_norm_gate(*cuda_ctx, x, w, z, ggml_get_op_params_f32(node, 0), out, d16, skip_dst, mmq);
        if (skip_dst) {
            if (d16) {
                const bool ok = ggml_cuda_mul_mat_q_wmma(*cuda_ctx, mm->src[0], mm->src[1], mm);
                GGML_ASSERT(ok && "the pre-pass predicate accepted this GEMM");
            } else {
                ggml_cuda_mul_mat_q(*cuda_ctx, mm->src[0], mm->src[1], nullptr, mm);
            }
            return m - i;
        }
        return l - i;
    }

    // (A) SCALE -> SILU
    if (node->op == GGML_OP_SCALE) {
        const int j = ggml_cuda_fuse_next(cgraph, i + 1);
        if (j < n && ggml_cuda_fuse_unary(cgraph->nodes[j], GGML_UNARY_OP_SILU) && cgraph->nodes[j]->src[0] == node &&
                ggml_cuda_fuse_uses1(cgraph, i) && node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0]) &&
                ggml_is_contiguous(cgraph->nodes[j]) && ggml_cuda_fuse_views_belong(cgraph, i, j, { node })) {
            ggml_cuda_op_scale_silu(*cuda_ctx, node, cgraph->nodes[j]);
            return j - i;
        }
        return 0;
    }

    // (B) SIGMOID(g) -> MUL(xn, sig) -> ADD over hc stream views -> SCALE      => hc_mix
    //     otherwise SIGMOID(g) -> MUL(x, sig)                                   => mul_sigmoid
    if (ggml_cuda_fuse_unary(node, GGML_UNARY_OP_SIGMOID)) {
        const ggml_tensor * g = node->src[0];
        const int j = ggml_cuda_fuse_next(cgraph, i + 1);
        if (j >= n || cgraph->nodes[j]->op != GGML_OP_MUL || !ggml_cuda_fuse_uses1(cgraph, i)) { return 0; }
        const ggml_tensor * mul = cgraph->nodes[j];
        const ggml_tensor * xn  = mul->src[0] == node ? mul->src[1] : (mul->src[1] == node ? mul->src[0] : nullptr);
        if (!xn || xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) || !ggml_is_contiguous(g) || g->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(mul) || !ggml_are_same_shape(xn, mul) || !ggml_cuda_fuse_views_belong(cgraph, i, j, { node })) { return 0; }
        const bool same_shape = ggml_are_same_shape(xn, node);
        const bool per_col    = !same_shape && node->ne[0] == 1 && node->ne[1] == xn->ne[1] && node->ne[2] == xn->ne[2] && node->ne[3] == xn->ne[3];
        if (!same_shape && !per_col) { return 0; }
        const int k = ggml_cuda_fuse_next(cgraph, j + 1);
        const bool chain = same_shape && ggml_cuda_fuse_uses1(cgraph, j) && k < n && cgraph->nodes[k]->op == GGML_OP_ADD &&
                cgraph->nodes[k]->src[0]->op == GGML_OP_VIEW && ggml_cuda_fuse_root(cgraph->nodes[k]->src[0]) == mul;
        if (!chain) {
            if (per_col && !ggml_cuda_fuse_disjoint(cgraph->nodes[j], g)) { return 0; }
            // trailing same-shape ADD(y, mul) with no other consumer of mul: fold it in (the shared-expert residual)
            if (k < n && cgraph->nodes[k]->op == GGML_OP_ADD && ggml_cuda_fuse_uses1(cgraph, j) && ggml_cuda_fuse_views_belong(cgraph, j, k, { cgraph->nodes[j] })) {
                ggml_tensor * add = cgraph->nodes[k];
                const ggml_tensor * y = add->src[0] == mul ? add->src[1] : (add->src[1] == mul ? add->src[0] : nullptr);
                if (y && y->type == GGML_TYPE_F32 && ggml_is_contiguous(y) && ggml_are_same_shape(y, add) && ggml_are_same_shape(add, mul) &&
                        ggml_is_contiguous(add) && (per_col ? ggml_cuda_fuse_disjoint(add, g) : true)) {
                    ggml_cuda_op_mul_sigmoid(*cuda_ctx, xn, g, y, add);
                    return k - i;
                }
            }
            ggml_cuda_op_mul_sigmoid(*cuda_ctx, xn, g, nullptr, cgraph->nodes[j]);
            return j - i;
        }
        const ggml_tensor * add = cgraph->nodes[k];
        const ggml_tensor * v0 = add->src[0];
        const ggml_tensor * v1 = add->src[1];
        if (v0->op != GGML_OP_VIEW || v1->op != GGML_OP_VIEW || ggml_cuda_fuse_root(v0) != mul || ggml_cuda_fuse_root(v1) != mul) { return 0; }
        const int64_t n_embd = v0->ne[0];
        const int64_t nt     = v0->ne[1];
        if (n_embd <= 0 || mul->ne[0] % n_embd != 0 || mul->ne[1] != nt || mul->ne[2] != 1 || mul->ne[3] != 1) { return 0; }
        const int64_t hc = mul->ne[0] / n_embd;
        if (hc < 2 || hc > 16) { return 0; }
        const size_t ts = sizeof(float);
        auto view_ok = [&](const ggml_tensor * v, int64_t c) {
            return v->op == GGML_OP_VIEW && ggml_cuda_fuse_root(v) == mul && v->type == GGML_TYPE_F32 &&
                   v->ne[0] == n_embd && v->ne[1] == nt && v->ne[2] == 1 && v->ne[3] == 1 &&
                   v->nb[0] == ts && v->nb[1] == (size_t) hc * n_embd * ts && v->view_offs == (size_t) c * n_embd * ts;
        };
        if (!view_ok(v0, 0) || !view_ok(v1, 1)) { return 0; }
        int last_idx = k;
        for (int64_t c = 2; c < hc; ++c) {
            if (!ggml_cuda_fuse_uses1(cgraph, last_idx)) { return 0; }
            const int m = ggml_cuda_fuse_next(cgraph, last_idx + 1);
            if (m >= n || cgraph->nodes[m]->op != GGML_OP_ADD || cgraph->nodes[m]->src[0] != cgraph->nodes[last_idx] ||
                    !view_ok(cgraph->nodes[m]->src[1], c)) { return 0; }
            last_idx = m;
        }
        if (!ggml_cuda_fuse_uses1(cgraph, last_idx)) { return 0; }
        const int sidx = ggml_cuda_fuse_next(cgraph, last_idx + 1);
        if (sidx >= n || cgraph->nodes[sidx]->op != GGML_OP_SCALE || cgraph->nodes[sidx]->src[0] != cgraph->nodes[last_idx]) { return 0; }
        ggml_tensor * scale_node = cgraph->nodes[sidx];
        if (!ggml_is_contiguous(scale_node) || scale_node->ne[0] != n_embd || scale_node->ne[1] != nt ||
                !ggml_cuda_fuse_views_belong(cgraph, i, sidx, { mul })) { return 0; }
        // ggml-alloc usually places the output in the slot freed by g (or xn) at the same base. With a single
        // token every thread reads only its own stream-0 element of that region before writing it, and the
        // grid covers n_embd in one pass, so a base-aligned alias is race-free; any other overlap is not.
        auto alias_ok = [&](const ggml_tensor * in) { return ggml_cuda_fuse_disjoint(scale_node, in) || (nt == 1 && scale_node->data == in->data); };
        auto & lazy = cuda_ctx->hc_xn_lazy;
        if (lazy.xn != nullptr && xn == lazy.xn) {
            if (!ggml_cuda_fuse_disjoint(scale_node, lazy.res) || !alias_ok(g)) { return 0; }
            ggml_cuda_op_hc_mix(*cuda_ctx, xn, g, n_embd, hc, nt, ggml_cuda_fuse_param_f32(scale_node, 0),
                    ggml_cuda_fuse_param_f32(scale_node, 1), scale_node,
                    (const float *) lazy.res->data, cuda_ctx->hc_rstd_buf, lazy.gamma, lazy.gamma_rows);
            lazy.xn = nullptr;
            return sidx - i;
        }
        if (!alias_ok(xn) || !alias_ok(g)) { return 0; }
        ggml_cuda_op_hc_mix(*cuda_ctx, xn, g, n_embd, hc, nt, ggml_cuda_fuse_param_f32(scale_node, 0), ggml_cuda_fuse_param_f32(scale_node, 1), scale_node);
        return sidx - i;
    }

    // (E) MUL_MAT(q8_0 hc up, lo) -> (B)'s chain                                  => the up GEMM with the mix as its epilogue
    //     (prefill widths on RDNA3, mmq-wmma.cu): the 4x wider gate g is never stored or read back
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_Q8_0 && node->ne[1] > 8 && ggml_cuda_fuse_uses1(cgraph, i)) {
        static const bool mix_dbg = ggml_env_flag("GGML_CUDA_HC_MIX_GEMM_DEBUG", false);
#define HCMIX_NO(why) do { if (mix_dbg) { GGML_LOG_WARN("hc-mix-gemm: no fuse at %s: %s\n", node->name, why); } return 0; } while (0)
        const int is = ggml_cuda_fuse_next(cgraph, i + 1);
        if (is >= n || !ggml_cuda_fuse_unary(cgraph->nodes[is], GGML_UNARY_OP_SIGMOID) || cgraph->nodes[is]->src[0] != node ||
                !ggml_cuda_fuse_uses1(cgraph, is)) { HCMIX_NO("check 1"); }
        const ggml_tensor * sig = cgraph->nodes[is];
        const int j = ggml_cuda_fuse_next(cgraph, is + 1);
        if (j >= n || cgraph->nodes[j]->op != GGML_OP_MUL || !ggml_cuda_fuse_uses1(cgraph, j)) { HCMIX_NO("check 2"); }
        const ggml_tensor * mul = cgraph->nodes[j];
        const ggml_tensor * xn  = mul->src[0] == sig ? mul->src[1] : (mul->src[1] == sig ? mul->src[0] : nullptr);
        if (!xn || xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) || !ggml_are_same_shape(xn, mul) ||
                !ggml_are_same_shape(xn, node) || !ggml_is_contiguous(mul) || !ggml_cuda_fuse_views_belong(cgraph, i, j, { node, sig })) { HCMIX_NO("check 3"); }
        const int k = ggml_cuda_fuse_next(cgraph, j + 1);
        if (k >= n || cgraph->nodes[k]->op != GGML_OP_ADD) { HCMIX_NO("check 4"); }
        const ggml_tensor * add = cgraph->nodes[k];
        const ggml_tensor * v0 = add->src[0];
        const ggml_tensor * v1 = add->src[1];
        if (v0->op != GGML_OP_VIEW || v1->op != GGML_OP_VIEW || ggml_cuda_fuse_root(v0) != mul || ggml_cuda_fuse_root(v1) != mul) { HCMIX_NO("check 5"); }
        const int64_t n_embd = v0->ne[0];
        const int64_t nt     = v0->ne[1];
        if (n_embd <= 0 || mul->ne[0] % n_embd != 0 || mul->ne[1] != nt || mul->ne[2] != 1 || mul->ne[3] != 1) { HCMIX_NO("check 6"); }
        const int64_t hc = mul->ne[0] / n_embd;
        const size_t ts = sizeof(float);
        auto view_ok = [&](const ggml_tensor * v, int64_t c) {
            return v->op == GGML_OP_VIEW && ggml_cuda_fuse_root(v) == mul && v->type == GGML_TYPE_F32 &&
                   v->ne[0] == n_embd && v->ne[1] == nt && v->ne[2] == 1 && v->ne[3] == 1 &&
                   v->nb[0] == ts && v->nb[1] == (size_t) hc * n_embd * ts && v->view_offs == (size_t) c * n_embd * ts;
        };
        if (hc != 4 || !view_ok(v0, 0) || !view_ok(v1, 1)) { HCMIX_NO("check 7"); }
        int last_idx = k;
        for (int64_t c = 2; c < hc; ++c) {
            if (!ggml_cuda_fuse_uses1(cgraph, last_idx)) { HCMIX_NO("check 8"); }
            const int m = ggml_cuda_fuse_next(cgraph, last_idx + 1);
            if (m >= n || cgraph->nodes[m]->op != GGML_OP_ADD || cgraph->nodes[m]->src[0] != cgraph->nodes[last_idx] ||
                    !view_ok(cgraph->nodes[m]->src[1], c)) { HCMIX_NO("check 9"); }
            last_idx = m;
        }
        if (!ggml_cuda_fuse_uses1(cgraph, last_idx)) { HCMIX_NO("check 10"); }
        const int sidx = ggml_cuda_fuse_next(cgraph, last_idx + 1);
        if (sidx >= n || cgraph->nodes[sidx]->op != GGML_OP_SCALE || cgraph->nodes[sidx]->src[0] != cgraph->nodes[last_idx]) { HCMIX_NO("check 11"); }
        ggml_tensor * scale_node = cgraph->nodes[sidx];
        if (!ggml_is_contiguous(scale_node) || scale_node->ne[0] != n_embd || scale_node->ne[1] != nt ||
                !ggml_cuda_fuse_views_belong(cgraph, i, sidx, { node, sig, mul })) { HCMIX_NO("check 12"); }
        // every block reads xn and the GEMM input while others write the output: both must be disjoint from it
        if (!ggml_cuda_fuse_disjoint(scale_node, xn) || !ggml_cuda_fuse_disjoint(scale_node, node->src[1])) { HCMIX_NO("check 13"); }
        // xn left unwritten by its boundary (ggml_cuda_hc_xn_lazy_plan): the epilogue rebuilds it from res
        auto & lazy = cuda_ctx->hc_xn_lazy;
        ggml_cuda_hc_xn_src xsrc = {};
        const bool use_lazy = lazy.xn != nullptr && xn == lazy.xn;
        if (use_lazy) {
            if (!ggml_cuda_fuse_disjoint(scale_node, lazy.res)) { HCMIX_NO("check 17"); }
            xsrc = { (const float *) lazy.res->data, cuda_ctx->hc_rstd_buf, lazy.gamma, lazy.gamma_rows };
        }
        // the f16 copy of the mixed rows for the next GEMMs that read them (the attention / GDN projections' pre-pass,
        // the narrow shared-expert tiles, the routed experts' input), written by the epilogue in place of their own
        // f32 -> f16 conversions. GGML_CUDA_NO_HC_MIX_F16=1 disables
        half * out16 = nullptr;
        {
            static const bool f16_off = ggml_env_flag("GGML_CUDA_NO_HC_MIX_F16", false);
            for (int q = sidx + 1; !f16_off && q < n && q <= sidx + 24 && out16 == nullptr; ++q) {
                const ggml_tensor * t = cgraph->nodes[q];
                const bool reads = (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) &&
                        ggml_cuda_fuse_root(t->src[1]) == scale_node && t->src[1]->data == scale_node->data;
                if (reads && ((t->op == GGML_OP_MUL_MAT && ggml_cuda_mul_mat_q_wmma_f16_input(*cuda_ctx, t->src[0], t->src[1])) ||
                              (t->op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmid_f16_takes(*cuda_ctx, t)))) {
                    out16 = ggml_cuda_f16_side_reserve(*cuda_ctx, scale_node);
                }
            }
        }
        if (!ggml_cuda_mul_mat_q_wmma_hc_mix(*cuda_ctx, node->src[0], node->src[1], xn, n_embd, hc,
                ggml_cuda_fuse_param_f32(scale_node, 0), ggml_cuda_fuse_param_f32(scale_node, 1), scale_node,
                use_lazy ? &xsrc : nullptr, out16)) {
            if (out16) {
                cuda_ctx->f16_side_prod = nullptr;   // reserved for nothing
            }
            HCMIX_NO("check 16");
        }
        if (use_lazy) {
            lazy.xn = nullptr;
        }
        return sidx - i;
#undef HCMIX_NO
    }

    // (D) MUL(e [ne0, m, nt], w [1, m, nt]) -> ADD over the m expert views      => weighted_sum
    if (node->op == GGML_OP_MUL) {
        ggml_cuda_weighted_sum_match wm;
        if (ggml_cuda_weighted_sum_find(cgraph, i, wm) &&
                ggml_cuda_fuse_views_belong(cgraph, i, wm.last_idx, { node }) &&
                ggml_cuda_fuse_disjoint(wm.out, wm.e)) {
            ggml_cuda_op_weighted_sum(*cuda_ctx, wm.e, wm.w, wm.ne0, wm.m, wm.nt, wm.out);
            return wm.last_idx - i;
        }
        return 0;
    }

    // (E) ADD(x, b[ne0]) -> SOFTPLUS -> MUL(., a[ne0])      => gdn_gate
    if (node->op == GGML_OP_ADD) {
        const ggml_tensor * x = node->src[0];
        const ggml_tensor * b = node->src[1];
        if (x->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(b) ||
                !ggml_are_same_shape(x, node) || b->ne[0] != x->ne[0] || b->ne[1] != 1 || b->ne[2] != 1 || b->ne[3] != 1 ||
                !ggml_cuda_fuse_uses1(cgraph, i)) { return 0; }
        const int j = ggml_cuda_fuse_next(cgraph, i + 1);
        if (j >= n || !ggml_cuda_fuse_unary(cgraph->nodes[j], GGML_UNARY_OP_SOFTPLUS) || cgraph->nodes[j]->src[0] != node || !ggml_cuda_fuse_uses1(cgraph, j)) { return 0; }
        const int k = ggml_cuda_fuse_next(cgraph, j + 1);
        if (k >= n || cgraph->nodes[k]->op != GGML_OP_MUL || cgraph->nodes[k]->src[0] != cgraph->nodes[j]) { return 0; }
        ggml_tensor * out = cgraph->nodes[k];
        const ggml_tensor * a = out->src[1];
        if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) || a->ne[0] != x->ne[0] || a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != 1 ||
                !ggml_are_same_shape(out, x) || !ggml_is_contiguous(out) || !ggml_cuda_fuse_views_belong(cgraph, i, k, { node, cgraph->nodes[j] })) { return 0; }
        // the beta sigmoid that follows (qwen4exp build_gdn): one launch for both, thread i doing element i of each. Its
        // output may take x's slot (x is dead after the add) at the same base: thread i reads x[i] before writing it
        const int s = ggml_cuda_fuse_next(cgraph, k + 1);
        ggml_tensor * sig = s < n ? cgraph->nodes[s] : nullptr;
        if (!sig || !ggml_cuda_fuse_unary(sig, GGML_UNARY_OP_SIGMOID) || sig->type != GGML_TYPE_F32 || sig->src[0]->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(sig) || !ggml_is_contiguous(sig->src[0]) || ggml_nelements(sig) != ggml_nelements(sig->src[0]) ||
                !ggml_cuda_fuse_disjoint(sig, out) ||
                !ggml_cuda_fuse_disjoint(sig, a) || !ggml_cuda_fuse_disjoint(sig, b) ||
                !(ggml_cuda_fuse_disjoint(sig, x) || (sig->data == x->data && ggml_nelements(sig) == ggml_nelements(x))) ||
                !ggml_cuda_fuse_disjoint(sig->src[0], out) ||
                (sig->data != sig->src[0]->data && !ggml_cuda_fuse_disjoint(sig, sig->src[0])) ||
                !ggml_cuda_fuse_views_belong(cgraph, i, s, { node, cgraph->nodes[j], out })) {
            sig = nullptr;
        }
        ggml_cuda_op_gdn_gate(*cuda_ctx, x, b, a, out, sig);
        return (sig ? s : k) - i;
    }

    // (C) REPEAT(b) ; SCALE(inj) -> SIGMOID -> SCALE ; MUL(rep, w) ; ADD(x, mul)      => hc_combine
    //     (+ the next mix's norm, + its inject projection: ggml_cuda_hc_boundary_find)
    if (node->op == GGML_OP_REPEAT) {
        ggml_cuda_hc_boundary_match m;
        if (!ggml_cuda_hc_boundary_find(cgraph, i, m)) { return 0; }
        const float s1 = ggml_cuda_fuse_param_f32(m.sc1, 0), b1 = ggml_cuda_fuse_param_f32(m.sc1, 1);
        const float s2 = ggml_cuda_fuse_param_f32(m.sc2, 0), b2 = ggml_cuda_fuse_param_f32(m.sc2, 1);
        if (m.level == 3) {
            int k = -1;
            half *           xn16 = ggml_cuda_hc_xn16_reserve(cuda_ctx, cgraph, m, &k);
            block_q8_1_mmq * mmq  = xn16 ? nullptr : ggml_cuda_hc_mmq_reserve(cuda_ctx, cgraph, m, &k);
            float *          rstd = (xn16 || mmq) ? ggml_cuda_hc_xn_lazy_plan(cuda_ctx, cgraph, m, k) : nullptr;
            if (ggml_cuda_op_hc_combine_norm_inject(*cuda_ctx, m.x, m.b, m.inj, m.gamma, m.wi, m.n_embd, m.hc, m.nt,
                        s1, b1, s2, b2, ggml_cuda_fuse_param_f32(m.rms, 0), m.add, m.xn, m.mm, xn16, rstd, mmq)) {
                if (rstd) {
                    cuda_ctx->hc_xn_lazy.xn = cgraph->nodes[k]->src[1];
                }
                return m.j8 - i;
            }
            if (xn16) {
                cuda_ctx->f16_side_prod = nullptr;   // reserved for nothing
            }
            if (mmq) {
                cuda_ctx->mmq_side_prod = nullptr;
            }
        }
        if (m.level >= 2) {
            ggml_cuda_op_hc_combine_norm(*cuda_ctx, m.x, m.b, m.inj, m.gamma, m.n_embd, m.hc, m.nt,
                    s1, b1, s2, b2, ggml_cuda_fuse_param_f32(m.rms, 0), m.add, m.xn);
            return m.j7 - i;
        }
        ggml_cuda_op_hc_combine(*cuda_ctx, m.x, m.b, m.inj, m.n_embd, m.hc, m.nt, s1, b1, s2, b2, m.add);
        return m.j5 - i;
    }

    return 0;
}


// ---- generic element-wise chain fusion (ewchain.cuh) ---------------------------------------------
static bool ew_unary_ok(const ggml_tensor * t) {
    switch (ggml_get_unary_op(t)) {
        case GGML_UNARY_OP_SIGMOID: case GGML_UNARY_OP_SILU: case GGML_UNARY_OP_EXP: case GGML_UNARY_OP_NEG:
        case GGML_UNARY_OP_RELU:    case GGML_UNARY_OP_TANH: case GGML_UNARY_OP_ABS:
            return true;
        default:
            return false;
    }
}
// a node the chain can absorb: f32, the chain input in src[0] (or src[1] for the commutative ops), a broadcastable
// f32 src1 for the binary ops
static bool ew_node_ok(const ggml_tensor * t, const ggml_tensor * prev, const ggml_tensor ** in, const ggml_tensor ** other) {
    if (t->type != GGML_TYPE_F32 || ggml_is_empty(t)) {
        return false;
    }
    *other = nullptr;
    switch (t->op) {
        case GGML_OP_MUL: case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_DIV: {
            const ggml_tensor * a = t->src[0];
            const ggml_tensor * b = t->src[1];
            if (prev && a != prev && b == prev && (t->op == GGML_OP_MUL || t->op == GGML_OP_ADD)) {
                std::swap(a, b);
            }
            if (prev && a != prev) {
                return false;
            }
            if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, t) || !ggml_can_repeat(b, t)) {
                return false;
            }
            *in = a; *other = b;
            return true;
        }
        case GGML_OP_SCALE: case GGML_OP_SQR: case GGML_OP_SQRT:
            if (prev && t->src[0] != prev) { return false; }
            if (t->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(t->src[0], t)) { return false; }
            *in = t->src[0];
            return true;
        case GGML_OP_UNARY:
            if (prev && t->src[0] != prev) { return false; }
            if (!ew_unary_ok(t) || t->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(t->src[0], t)) { return false; }
            *in = t->src[0];
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_ewchain_match(const ggml_cgraph * cgraph, int i, ggml_cuda_ew_match & m) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * in0 = nullptr;
    const ggml_tensor * other = nullptr;
    if (!ew_node_ok(cgraph->nodes[i], nullptr, &in0, &other)) {
        return false;
    }
    int idx[GGML_CUDA_EW_MAX_OPS];
    const ggml_tensor * others[GGML_CUDA_EW_MAX_OPS];
    idx[0] = i; others[0] = other;
    int cnt = 1;
    int last = i;
    while (cnt < GGML_CUDA_EW_MAX_OPS) {
        const ggml_tensor * prev = cgraph->nodes[last];
        if (!ggml_cuda_fuse_uses1(cgraph, last) || (prev->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            break;
        }
        const int j = ggml_cuda_fuse_next(cgraph, last + 1);
        if (j >= n) {
            break;
        }
        const ggml_tensor * in = nullptr;
        if (!ew_node_ok(cgraph->nodes[j], prev, &in, &other)) {
            break;
        }
        // view nodes between the two must not view an intermediate of the chain (which the fused kernel never writes)
        bool views_ok = true;
        for (int q = last + 1; q < j && views_ok; ++q) {
            const ggml_tensor * v = cgraph->nodes[q];
            if (!ggml_cuda_fuse_is_view(v)) { continue; }
            for (int c = 0; c < cnt; ++c) {
                if (ggml_cuda_fuse_root(v) == cgraph->nodes[idx[c]]) { views_ok = false; }
            }
        }
        if (!views_ok) {
            break;
        }
        idx[cnt] = j; others[cnt] = other; ++cnt;
        last = j;
    }
    if (cnt < 2) {
        return false;
    }
    ggml_tensor * out = cgraph->nodes[last];
    if (!ggml_is_contiguous(out)) {
        return false;
    }
    // the fused kernel writes `out` while reading in0 and every src1: they must not overlap, except an exact
    // in-place elementwise alias of in0 (same address, same strides, which ggml-alloc produces for in-place ops)
    const bool inplace = out->data == in0->data && ggml_is_contiguous(in0) && ggml_are_same_shape(in0, out);
    if (!inplace && !ggml_cuda_fuse_disjoint(out, in0)) {
        return false;
    }
    for (int c = 0; c < cnt; ++c) {
        if (others[c] && !ggml_cuda_fuse_disjoint(out, others[c])) {
            return false;
        }
    }

    m = {};
    ggml_cuda_ew_chain & ch = m.ch;
    ch.n    = cnt;
    ch.src0 = (const char *) in0->data;
    ch.dst  = (float *) out->data;
    for (int d = 0; d < 4; ++d) {
        ch.nb0[d] = in0->nb[d];
        ch.ne[d]  = out->ne[d];
    }
    for (int c = 0; c < cnt; ++c) {
        const ggml_tensor * t = cgraph->nodes[idx[c]];
        ggml_cuda_ew_op & o = ch.ops[c];
        o.op = t->op;
        if (t->op == GGML_OP_UNARY) {
            o.unary = ggml_get_unary_op(t);
        } else if (t->op == GGML_OP_SCALE) {
            o.s = ggml_cuda_fuse_param_f32(t, 0);
            o.b = ggml_cuda_fuse_param_f32(t, 1);
        } else if (others[c]) {
            o.src1 = (const char *) others[c]->data;
            for (int d = 0; d < 4; ++d) {
                o.ne1[d] = others[c]->ne[d];
                o.nb1[d] = others[c]->nb[d];
            }
        }
    }
    m.last = last;
    return true;
}

// halo-hybrid: the hyper-connection boundary in one launch (dsv4-hc.cu, dsv4_hc_mix_fused): an optional DSV4_HC_POST
//     whose dst is the next DSV4_HC_MIX's input, the HC_MIX, and the RMS_NORM -> MUL(w) of its pre-mix row (the view
//     at offset 0), which also registers the q8_1 copy of the MUL's dst for the GEMVs behind it. The hc_post dst and
//     the post/comb part of the mix are still written (other consumers read them); the un-normed row is skipped when
//     the norm is its only reader. GGML_CUDA_NO_HC_NORM_FUSE=1 disables; GGML_CUDA_NO_HC_POST_FUSE=1 keeps the
//     norm tail but leaves hc_post as its own launch.
static bool hc_f32_rows16(const ggml_tensor * t) {   // f32, contiguous dim 0, 16-byte aligned rows (float4 loads)
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && ((uintptr_t) t->data) % 16 == 0 &&
           t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
}
// halo-hybrid: the MoE reduction + gated shared expert + hc boundary + next inject as one launch (prefill, RDNA3;
// ggml_cuda_hc_moe_find, k_hc_combine_norm_inject<4, true>). GGML_CUDA_NO_HC_MOE_FUSE: see hc.cuh
static int ggml_cuda_try_fuse_hc_moe(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool no_hc_fuse = ggml_env_flag("GGML_CUDA_NO_HC_FUSE", false);
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (no_hc_fuse || ggml_cuda_hc_moe_fuse_disabled(2) || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return 0;
    }
    ggml_cuda_hc_moe_match m;
    ggml_cuda_hc_boundary_match bm;
    if (!ggml_cuda_hc_moe_find(cgraph, i, m, /*adjacent =*/ true) || !ggml_cuda_hc_boundary_find(cgraph, m.i_rep, bm) ||
            bm.level != 3 || ggml_cuda_fuse_root(bm.b) != m.add || bm.n_embd != m.add->ne[0] || bm.nt != m.add->ne[1]) {
        return 0;
    }
    // the kernel reads these while it writes res, xn and the inject output
    for (const ggml_tensor * in : { m.red.experts, m.red.expert_scale, m.red.weights, m.shexp, m.g }) {
        if (!ggml_cuda_fuse_disjoint(bm.add, in) || !ggml_cuda_fuse_disjoint(bm.xn, in) || !ggml_cuda_fuse_disjoint(bm.mm, in)) {
            return 0;
        }
    }
    int k = -1;
    half *           xn16 = ggml_cuda_hc_xn16_reserve(cuda_ctx, cgraph, bm, &k);
    block_q8_1_mmq * mmq  = xn16 ? nullptr : ggml_cuda_hc_mmq_reserve(cuda_ctx, cgraph, bm, &k);
    float *          rstd = (xn16 || mmq) ? ggml_cuda_hc_xn_lazy_plan(cuda_ctx, cgraph, bm, k) : nullptr;
    if (!ggml_cuda_op_hc_moe_combine_norm_inject(*cuda_ctx, m.red.experts, m.red.expert_scale, m.red.weights, m.shexp, m.g,
                bm.x, bm.inj, bm.gamma, bm.wi, bm.n_embd, bm.hc, bm.nt,
                ggml_cuda_fuse_param_f32(bm.sc1, 0), ggml_cuda_fuse_param_f32(bm.sc1, 1), ggml_cuda_fuse_param_f32(bm.sc2, 0),
                ggml_cuda_fuse_param_f32(bm.sc2, 1), ggml_cuda_fuse_param_f32(bm.rms, 0), bm.add, bm.xn, bm.mm, xn16, rstd, mmq)) {
        if (xn16) {
            cuda_ctx->f16_side_prod = nullptr;   // reserved for nothing
        }
        if (mmq) {
            cuda_ctx->mmq_side_prod = nullptr;
        }
        return 0;
    }
    if (rstd) {
        cuda_ctx->hc_xn_lazy.xn = cgraph->nodes[k]->src[1];
    }
    return bm.j8 - i;
}

static int ggml_cuda_try_fuse_hc_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_HC_NORM_FUSE", false);
    if (disabled) {
        return 0;
    }
    const int n = cgraph->n_nodes;
    ggml_tensor * node = cgraph->nodes[i];
    ggml_tensor * post_rms = nullptr;
    ggml_tensor * post_mul = nullptr;
    ggml_tensor * post = nullptr;
    int ip = i;
    int im = i;
    static const bool no_post      = ggml_env_flag("GGML_CUDA_NO_HC_POST_FUSE", false);
    if (node->op == GGML_OP_RMS_NORM) {
        if (no_post || !ggml_cuda_fuse_uses1(cgraph, i) || (node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        const int i_pmul = ggml_cuda_fuse_next(cgraph, i + 1);
        if (i_pmul >= n || cgraph->nodes[i_pmul]->op != GGML_OP_MUL ||
                !ggml_cuda_fuse_uses1(cgraph, i_pmul) || (cgraph->nodes[i_pmul]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        ggml_tensor * pm = cgraph->nodes[i_pmul];
        if (pm->src[0] != node && pm->src[1] != node) {
            return 0;
        }
        ip = ggml_cuda_fuse_next(cgraph, i_pmul + 1);
        if (ip >= n || cgraph->nodes[ip]->op != GGML_OP_DSV4_HC_POST || cgraph->nodes[ip]->src[0] != pm) {
            return 0;
        }
        im = ggml_cuda_fuse_next(cgraph, ip + 1);
        if (im >= n || cgraph->nodes[im]->op != GGML_OP_DSV4_HC_MIX || cgraph->nodes[im]->src[0] != cgraph->nodes[ip]) {
            return 0;
        }
        post_rms = node;
        post_mul = pm;
        post     = cgraph->nodes[ip];
    } else if (node->op == GGML_OP_DSV4_HC_POST) {
        if (no_post) {
            return 0;
        }
        im = ggml_cuda_fuse_next(cgraph, i + 1);
        if (im >= n || cgraph->nodes[im]->op != GGML_OP_DSV4_HC_MIX || cgraph->nodes[im]->src[0] != node) {
            return 0;
        }
        post = node;
    } else if (node->op != GGML_OP_DSV4_HC_MIX) {
        return 0;
    }
    ggml_tensor * mix = cgraph->nodes[im];
    const ggml_tensor * x = mix->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[2];
    if (x->type != GGML_TYPE_F32 || x->ne[1] != 4 || 4*n_embd > 16384 || n_embd % 16 != 0 || x->ne[3] != 1 ||
            mix->type != GGML_TYPE_F32 || (mix->src[1]->type != GGML_TYPE_Q8_0 && mix->src[1]->type != GGML_TYPE_F32) ||
            !hc_f32_rows16(x)) {
        return 0;
    }
    const ggml_tensor * post_px = nullptr;
    const ggml_tensor * post_nw = nullptr;
    if (post) {
        post_px = post_rms ? post_rms->src[0] : post->src[0];
        post_nw = post_mul ? (post_mul->src[0] == post_rms ? post_mul->src[1] : post_mul->src[0]) : nullptr;
        const ggml_tensor * pr = post->src[1], * pp = post->src[2], * pc = post->src[3];
        const bool ok = post->type == GGML_TYPE_F32 && ggml_are_same_shape(post, x) &&
            post_px->type == GGML_TYPE_F32 && post_px->ne[0] == n_embd && post_px->ne[1] == nt &&
            post_px->ne[2] == 1 && post_px->ne[3] == 1 && hc_f32_rows16(post_px) &&
            (!post_nw || (post_nw->type == GGML_TYPE_F32 && ggml_is_contiguous(post_nw) &&
                          post_nw->ne[0] == n_embd && ggml_nrows(post_nw) == 1 && ((uintptr_t) post_nw->data) % 16 == 0 &&
                          post_rms->type == GGML_TYPE_F32 && post_mul->type == GGML_TYPE_F32 &&
                          ggml_are_same_shape(post_mul, post_rms))) &&
            pr->ne[0] == n_embd && pr->ne[1] == 4 && pr->ne[2] == nt && pr->ne[3] == 1 && hc_f32_rows16(pr) &&
            pp->type == GGML_TYPE_F32 && pp->ne[0] == 4 && pp->ne[1] == nt && pp->ne[2] == 1 && pp->ne[3] == 1 &&
            (!pc || (pc->type == GGML_TYPE_F32 && pc->ne[0] == 4 && pc->ne[1] == 4 && pc->ne[2] == nt && pc->ne[3] == 1)) &&
            ggml_cuda_fuse_disjoint(post, post_px) && ggml_cuda_fuse_disjoint(post, pr) && ggml_cuda_fuse_disjoint(post, pp) &&
            (!post_nw || ggml_cuda_fuse_disjoint(post, post_nw)) && (!pc || ggml_cuda_fuse_disjoint(post, pc)) &&
            ggml_cuda_fuse_disjoint(mix, post_px) && ggml_cuda_fuse_disjoint(mix, pr) && ggml_cuda_fuse_disjoint(mix, pp) &&
            (!post_nw || ggml_cuda_fuse_disjoint(mix, post_nw)) && (!pc || ggml_cuda_fuse_disjoint(mix, pc));
        if (!ok) {
            return 0;
        }
    }
    // the norm tail: VIEW(mix, offset 0, n_embd x nt) -> RMS_NORM -> MUL(w [n_embd])
    ggml_tensor * rn  = nullptr;
    ggml_tensor * mul = nullptr;
    bool write_out = true;
    const int ir = ggml_cuda_fuse_next(cgraph, im + 1);
    if (ir + 1 < n && cgraph->nodes[ir]->op == GGML_OP_RMS_NORM && cgraph->nodes[ir + 1]->op == GGML_OP_MUL) {
        ggml_tensor * r = cgraph->nodes[ir];
        ggml_tensor * m = cgraph->nodes[ir + 1];
        const ggml_tensor * v  = r->src[0];
        const ggml_tensor * wv = m->src[0] == r ? m->src[1] : (m->src[1] == r ? m->src[0] : nullptr);
        const bool ok = v->view_src == mix && v->view_offs == 0 && v->ne[0] == n_embd && v->ne[1] == nt &&
            v->ne[2] == 1 && v->ne[3] == 1 && v->nb[0] == sizeof(float) && v->nb[1] == mix->nb[1] &&
            r->type == GGML_TYPE_F32 && ggml_cuda_fuse_uses1(cgraph, ir) &&
            wv && wv->type == GGML_TYPE_F32 && ggml_is_contiguous(wv) && wv->ne[0] == n_embd && ggml_nrows(wv) == 1 &&
            m->type == GGML_TYPE_F32 && ggml_are_same_shape(m, r) && m->nb[0] == sizeof(float) &&
            ggml_cuda_fuse_disjoint(m, x) && ggml_cuda_fuse_disjoint(m, mix) && ggml_cuda_fuse_disjoint(m, wv) &&
            (!post || (ggml_cuda_fuse_disjoint(m, post_px) && (!post_nw || ggml_cuda_fuse_disjoint(m, post_nw)) &&
                       ggml_cuda_fuse_disjoint(m, post->src[1]) && ggml_cuda_fuse_disjoint(m, post->src[2]) &&
                       (!post->src[3] || ggml_cuda_fuse_disjoint(m, post->src[3]))));
        if (ok) {
            rn = r; mul = m;
            for (int q = im + 1; q < ir; ++q) {
                if (cgraph->nodes[q] == v) { write_out = !ggml_cuda_fuse_uses1(cgraph, q); }
            }
        }
    }
    if (!post && !mul) {
        return 0;
    }
    half * out16 = nullptr;
    if (mul != nullptr) {
        for (int q = ir + 2; q < n && q <= ir + 32 && out16 == nullptr; ++q) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (t->op == GGML_OP_MUL_MAT && ggml_cuda_fuse_root(t->src[1]) == mul && t->src[1]->data == mul->data &&
                    ggml_cuda_mul_mat_q_wmma_prepass(*cuda_ctx, t->src[0], t->src[1])) {
                out16 = ggml_cuda_tail16_reserve(*cuda_ctx, mul);
            }
        }
    }
    ggml_cuda_op_dsv4_hc_mix_fused(*cuda_ctx, mix, post, rn, mul, write_out, post_rms, post_mul, out16);
    return (mul ? ir + 1 : im) - i;
}

static int ggml_cuda_try_fuse_ewchain(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_EWCHAIN", false);
    if (disabled) {
        return 0;
    }
    ggml_cuda_ew_match m;
    if (!ggml_cuda_ewchain_match(cgraph, i, m)) {
        return 0;
    }
    ggml_cuda_op_ew_chain(*cuda_ctx, m.ch);
    return m.last - i;
}

// halo-hybrid: KDA conv tail at decode (glm5next build_kda_layer): concat(concat(w_q, w_k, 1), w_v, 1) -> ssm_conv ->
// silu -> l2_norm(Q-head view), l2_norm(K-head view) becomes one launch that reads the three conv weights directly
// (the two concats only rebuild a constant) and normalises the Q and K heads in-block. The SiLU output is still
// written in full, V is read from it through a view. Decode widths only (n_t <= 8); prefill keeps the unfused path.
// GGML_CUDA_NO_KDA_CONV_L2=1 disables.
static int ggml_cuda_try_fuse_kda_conv_l2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_KDA_CONV_L2", false);
    if (disabled) {
        return 0;
    }
    const int n = cgraph->n_nodes;
    auto is_w = [](const ggml_tensor * w, const ggml_tensor * ref) {
        return w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_are_same_shape(w, ref);
    };
    auto concat_dim1 = [](const ggml_tensor * t) {
        return t->op == GGML_OP_CONCAT && t->type == GGML_TYPE_F32 && ggml_get_op_params_i32(t, 0) == 1;
    };

    ggml_tensor * c1 = cgraph->nodes[i];
    if (!concat_dim1(c1) || !ggml_cuda_fuse_uses1(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * w_q = c1->src[0];
    const ggml_tensor * w_k = c1->src[1];
    if (w_q->ne[2] != 1 || w_q->ne[3] != 1 || !is_w(w_q, w_q) || !is_w(w_k, w_q)) {
        return 0;
    }
    const int64_t d_conv  = w_q->ne[0];
    const int64_t d_inner = w_q->ne[1];

    const int j1 = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j1 >= n || !concat_dim1(cgraph->nodes[j1]) || cgraph->nodes[j1]->src[0] != c1 || !ggml_cuda_fuse_uses1(cgraph, j1)) {
        return 0;
    }
    ggml_tensor * c2 = cgraph->nodes[j1];
    const ggml_tensor * w_v = c2->src[1];
    if (!is_w(w_v, w_q)) {
        return 0;
    }

    const int j2 = ggml_cuda_fuse_next(cgraph, j1 + 1);
    if (j2 >= n || cgraph->nodes[j2]->op != GGML_OP_SSM_CONV || cgraph->nodes[j2]->src[1] != c2 || !ggml_cuda_fuse_uses1(cgraph, j2)) {
        return 0;
    }
    ggml_tensor * conv = cgraph->nodes[j2];
    const ggml_tensor * conv_in = conv->src[0];
    const int j3 = ggml_cuda_fuse_next(cgraph, j2 + 1);
    if (j3 >= n || !ggml_cuda_fuse_unary(cgraph->nodes[j3], GGML_UNARY_OP_SILU) || cgraph->nodes[j3]->src[0] != conv) {
        return 0;
    }
    ggml_tensor * silu = cgraph->nodes[j3];
    if (conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || conv_in->type != GGML_TYPE_F32 ||
        conv_in->nb[0] != sizeof(float) || conv_in->nb[1] != conv_in->ne[0]*sizeof(float) ||
        silu->nb[0] != sizeof(float) || silu->ne[0] != 3*d_inner ||
        !ggml_cuda_ssm_conv_kda_l2_supported(d_conv, d_inner, silu->ne[1])) {
        return 0;
    }

    // the two L2 norms: views of the SiLU output, one 128-wide head per row, at the Q and K channel offsets
    ggml_tensor * l2[2] = { nullptr, nullptr };
    int j = j3;
    for (int r = 0; r < 2; ++r) {
        j = ggml_cuda_fuse_next(cgraph, j + 1);
        if (j >= n || cgraph->nodes[j]->op != GGML_OP_L2_NORM) {
            return 0;
        }
        ggml_tensor * t = cgraph->nodes[j];
        const ggml_tensor * v = t->src[0];
        if (v->op != GGML_OP_VIEW || v->view_src != silu || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            v->ne[0] != 128 || v->ne[1] != d_inner/128 || v->ne[2] != silu->ne[1] || v->ne[3] != silu->ne[2] ||
            v->nb[0] != sizeof(float) || v->nb[1] != 128*sizeof(float) || v->nb[2] != silu->nb[1] || v->nb[3] != silu->nb[2]) {
            return 0;
        }
        const size_t k = v->view_offs == 0 ? 0 : v->view_offs == (size_t) d_inner*sizeof(float) ? 1 : 2;
        if (k > 1 || l2[k] != nullptr) {
            return 0;
        }
        l2[k] = t;
    }
    const float eps = ggml_get_op_params_f32(l2[0], 0);
    if (eps != ggml_get_op_params_f32(l2[1], 0) || !(eps >= 0.0f)) {
        return 0;
    }
    // the fused kernel reads conv_in while writing silu/q/k from other blocks: they must not alias
    if (!ggml_cuda_fuse_disjoint(silu, conv_in) || !ggml_cuda_fuse_disjoint(l2[0], conv_in) || !ggml_cuda_fuse_disjoint(l2[1], conv_in) ||
        !ggml_cuda_fuse_disjoint(l2[0], silu) || !ggml_cuda_fuse_disjoint(l2[1], silu) || !ggml_cuda_fuse_disjoint(l2[0], l2[1])) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s aliases its conv input or outputs, KDA conv-l2 fusion declined\n", __func__, silu->name);
        }
        return 0;
    }

    ggml_cuda_op_ssm_conv_kda_l2(*cuda_ctx, conv_in, w_q, w_k, w_v, silu, l2[0], l2[1], eps);
    return j - i;
}

// halo-hybrid: KDA conv-input assembly (build_conv_state of glm5next/kimi-linear at decode) as one launch:
//     c1 = CONCAT(q, k, 0), [one MUL_MAT producing v when the GEMV hoist did not run], c2 = CONCAT(c1, v, 0),
//     c3 = CONCAT(states, TRANSPOSE(RESHAPE(c2)), 0), then up to KDA_CONV_ROWS_MAX_DST CPY(VIEW(c3), slot view).
//     2 + 1 + K launches -> 1 (K = n_rs_seq + 1). Decode only (n_seqs == 1, nt <= 8); structure-only here so that
//     graph_optimize can call it before allocation; the aliasing checks are in ggml_cuda_kda_conv_rows_disjoint.
//     GGML_CUDA_NO_KDA_CONV_ROWS=1 disables.
struct ggml_cuda_kda_conv_rows_match {
    ggml_tensor * c1;
    ggml_tensor * c2;
    ggml_tensor * c3;
    ggml_tensor * mid;   // the v MUL_MAT between c1 and c2, or nullptr
    int           n_cpy;
    ggml_tensor * cpy[KDA_CONV_ROWS_MAX_DST];
    int           s_idx[KDA_CONV_ROWS_MAX_DST];
    int           last;  // index of the last fused node
};

static bool ggml_cuda_kda_conv_rows_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_KDA_CONV_ROWS", false);
    return disabled;
}

// use count of any tensor in the graph (views included), -1 when unknown
static int kda_use_count(const ggml_cgraph * g, const ggml_tensor * t) {
    if (!g->use_counts || !ggml_hash_contains(&g->visited_hash_set, (ggml_tensor *) t)) {
        return -1;
    }
    return g->use_counts[ggml_hash_find(&g->visited_hash_set, t)];
}

static bool kda_f32_cols(const ggml_tensor * t, int64_t nt) {
    return t->type == GGML_TYPE_F32 && t->ne[1] == nt && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float);
}

static bool ggml_cuda_kda_conv_rows_find(const ggml_cgraph * g, int i, ggml_cuda_kda_conv_rows_match & m) {
    const int n = g->n_nodes;
    ggml_tensor * c1 = g->nodes[i];
    auto concat0 = [](const ggml_tensor * t) {
        return t->op == GGML_OP_CONCAT && ggml_get_op_params_i32(t, 0) == 0 && t->type == GGML_TYPE_F32 &&
               !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    if (!concat0(c1)) {
        return false;
    }
    const ggml_tensor * q = c1->src[0];
    const ggml_tensor * k = c1->src[1];
    const int64_t nt = q->ne[1];
    if (nt < 1 || nt > 8 || !kda_f32_cols(q, nt) || !kda_f32_cols(k, nt) || kda_use_count(g, c1) != 1) {
        return false;
    }
    int j = ggml_cuda_fuse_next(g, i + 1);
    m.mid = nullptr;
    if (j < n && g->nodes[j]->op == GGML_OP_MUL_MAT) {
        m.mid = g->nodes[j];
        if (m.mid->src[0] == c1 || m.mid->src[1] == c1) {
            return false;
        }
        j = ggml_cuda_fuse_next(g, j + 1);
    }
    if (j >= n || !concat0(g->nodes[j])) {
        return false;
    }
    ggml_tensor * c2 = g->nodes[j];
    const ggml_tensor * v = c2->src[1];
    if (c2->src[0] != c1 || !kda_f32_cols(v, nt) || kda_use_count(g, c2) != 1 || (m.mid && v != m.mid)) {
        return false;
    }
    const int64_t C = c2->ne[0];
    if (C > INT_MAX / 2) {
        return false;
    }
    const int k3 = ggml_cuda_fuse_next(g, j + 1);
    if (k3 >= n || g->nodes[k3]->op != GGML_OP_CONCAT || ggml_get_op_params_i32(g->nodes[k3], 0) != 0 ||
            g->nodes[k3]->type != GGML_TYPE_F32) {
        return false;
    }
    ggml_tensor * c3 = g->nodes[k3];
    const ggml_tensor * st = c3->src[0];
    const ggml_tensor * xt = c3->src[1];
    const int64_t ns = st->ne[0];
    // x^T: element (t, c) at c2 + (t*C + c)*4, reached only through single-use view nodes
    if (xt->view_src != c2 || xt->view_offs != 0 || xt->ne[0] != nt || xt->ne[1] != C || xt->ne[2] != 1 || xt->ne[3] != 1 ||
            xt->nb[0] != (size_t) C*sizeof(float) || xt->nb[1] != sizeof(float)) {
        return false;
    }
    for (const ggml_tensor * t = xt; t != c2; t = t->src[0]) {
        if (!ggml_cuda_fuse_is_view(t) || !t->src[0] || kda_use_count(g, t) != 1) {
            return false;
        }
    }
    if (st->type != GGML_TYPE_F32 || ns < 1 || ns > KDA_CONV_ROWS_MAX_DST || st->ne[1] != C || st->ne[2] != 1 || st->ne[3] != 1 ||
            !ggml_is_contiguous(c3) || c3->ne[0] != ns + nt || c3->ne[1] != C) {
        return false;
    }
    m.c1 = c1; m.c2 = c2; m.c3 = c3;
    m.n_cpy = 0;
    m.last  = k3;
    for (int p = ggml_cuda_fuse_next(g, k3 + 1); p < n && m.n_cpy < KDA_CONV_ROWS_MAX_DST; p = ggml_cuda_fuse_next(g, p + 1)) {
        ggml_tensor * cp = g->nodes[p];
        if (cp->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * s = cp->src[0];
        const ggml_tensor * d = cp->src[1];
        if (s->view_src != c3 || s->type != GGML_TYPE_F32 || s->ne[0] != ns || s->ne[1] != C || s->ne[2] != 1 || s->ne[3] != 1 ||
                s->nb[0] != sizeof(float) || s->nb[1] != c3->nb[1] || s->view_offs % sizeof(float) != 0 ||
                (int64_t) (s->view_offs / sizeof(float)) + ns > ns + nt) {
            break;
        }
        if (d->type != GGML_TYPE_F32 || !ggml_is_contiguous(d) || ggml_nelements(d) != ns*C) {
            break;
        }
        m.cpy[m.n_cpy]   = cp;
        m.s_idx[m.n_cpy] = (int) (s->view_offs / sizeof(float));
        m.n_cpy++;
        m.last = p;
    }
    return true;
}

// the fused kernel reads q/k/v while it writes conv_input and the slots; the unfused graph let the allocator reuse
//     q/k/v memory for conv_input (and, without the hoist, v's for q/k). Decline on any overlap except the one the
//     kernel handles: a slot that IS the contiguous states memory (build_rs's single-slot view path).
static bool ggml_cuda_kda_conv_rows_disjoint(const ggml_cuda_kda_conv_rows_match & m) {
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        return !ggml_cuda_fuse_disjoint(a, b);
    };
    const ggml_tensor * q  = m.c1->src[0];
    const ggml_tensor * k  = m.c1->src[1];
    const ggml_tensor * v  = m.c2->src[1];
    const ggml_tensor * st = m.c3->src[0];
    const ggml_tensor * in[4] = { q, k, v, st };
    for (const ggml_tensor * t : in) {
        if (overlap(m.c3, t)) {
            return false;
        }
    }
    if (m.mid && (overlap(v, q) || overlap(v, k))) {
        return false;
    }
    for (int a = 0; a < m.n_cpy; ++a) {
        const ggml_tensor * d = m.cpy[a]->src[1];
        if (overlap(d, q) || overlap(d, k) || overlap(d, v) || overlap(d, m.c3)) {
            return false;
        }
        if (overlap(d, st) && !(d->data == st->data && ggml_is_contiguous(st))) {
            return false;
        }
        for (int b = 0; b < a; ++b) {
            if (overlap(d, m.cpy[b]->src[1])) {
                return false;
            }
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_kda_conv_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_kda_conv_rows_disabled()) {
        return 0;
    }
    ggml_cuda_kda_conv_rows_match m;
    if (!ggml_cuda_kda_conv_rows_find(cgraph, i, m)) {
        return 0;
    }
    if (!ggml_cuda_kda_conv_rows_disjoint(m)) {
        // expected only where graph_optimize's alloc deps did not run (an RPC server's graphs are allocated by the client)
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s: conv_input or a slot overlaps q/k/v, unfused path (logged once)\n", __func__, m.c3->name);
        }
        return 0;
    }
    // v's GEMV (no hoist: it sits between the two concats) runs first, as in the graph; the check above made sure
    // it does not land on q or k, which the unfused graph had already consumed at that point
    if (m.mid && !ggml_cuda_compute_forward(*cuda_ctx, m.mid)) {
        GGML_ABORT("%s: op not supported %s (%s)", __func__, m.mid->name, ggml_op_name(m.mid->op));
    }
    ggml_cuda_kda_conv_rows_args a = {};
    a.q = m.c1->src[0];
    a.k = m.c1->src[1];
    a.v = m.c2->src[1];
    a.states = m.c3->src[0];
    a.conv_input = m.c3;
    a.n_dst = m.n_cpy;
    for (int kk = 0; kk < m.n_cpy; ++kk) {
        a.dst[kk]   = (float *) m.cpy[kk]->src[1]->data;
        a.s_idx[kk] = m.s_idx[kk];
    }
    ggml_cuda_op_kda_conv_rows(*cuda_ctx, a);
    return m.last - i;
}

// halo-hybrid: the GDN conv front at decode (qwen4exp build_conv_state_at + ssm_conv + silu + l2_norm):
//     c3 = CONCAT(states, TRANSPOSE(x), 0), K x CPY(VIEW(c3), slot view), SSM_CONV(c3, w) -> SILU, L2_NORM(VIEW(silu))
//     4 + (K - 1) launches -> 1 (ggml_cuda_op_gdn_conv_front, ssm-conv.cu). The L2_NORM view must start at channel 0
//     and cover whole 128-wide heads (qwen4exp normalises Q and K, adjacent, in one node). conv_input is not written:
//     the copies and the conv must be its only readers. The builder puts the other layer's state gather between the
//     copies and the conv; graph_optimize moves the conv..l2 run up behind the copies (dependency-safe: its inputs are
//     conv_input and a weight) and keeps x and the states alive until the l2 output is allocated. One sequence
//     (n_seqs == 1), f32, a stored conv weight (glm5next's is a concat, so glm never matches); nt <= 8 is the decode
//     kernel, wider batches the token-chunked prefill kernel (prefill: the concat's 2 x 134 MB per layer at 4096 tokens).
//     GGML_CUDA_NO_GDN_CONV_FRONT=1 disables.
struct ggml_cuda_gdn_conv_front_match {
    ggml_tensor * c3;
    ggml_tensor * conv;
    ggml_tensor * silu;
    ggml_tensor * l2;
    int           n_cpy;
    ggml_tensor * cpy[GDN_CONV_FRONT_MAX_DST];
    int           s_idx[GDN_CONV_FRONT_MAX_DST];
    int           last_cpy;   // index of the last slot copy (i when there is none)
    int           i_conv;
    int           i_l2;
};

static bool ggml_cuda_gdn_conv_front_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_GDN_CONV_FRONT", false);
    return disabled;
}

// adjacent: the conv must follow the copies (view ops aside), as at dispatch; otherwise it may sit up to 64 nodes
// later, the order graph_optimize is handed
static bool ggml_cuda_gdn_conv_front_find(const ggml_cgraph * g, int i, ggml_cuda_gdn_conv_front_match & m, bool adjacent) {
    const int n = g->n_nodes;
    ggml_tensor * c3 = g->nodes[i];
    if (c3->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c3, 0) != 0 || c3->type != GGML_TYPE_F32 ||
            (c3->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * st = c3->src[0];
    const ggml_tensor * xt = c3->src[1];
    const int64_t ns = st->ne[0];
    const int64_t C  = st->ne[1];
    const int64_t nt = xt->ne[0];
    if (st->type != GGML_TYPE_F32 || st->ne[2] != 1 || st->ne[3] != 1 || ns < 2 || ns > 3 ||
            st->nb[0] % sizeof(float) != 0 || st->nb[1] % sizeof(float) != 0) {
        return false;
    }
    if (xt->type != GGML_TYPE_F32 || xt->ne[1] != C || xt->ne[2] != 1 || xt->ne[3] != 1 ||
            xt->nb[1] != sizeof(float) || xt->nb[0] % sizeof(float) != 0 || !ggml_cuda_gdn_conv_front_supported(ns + 1, C, nt)) {
        return false;
    }
    if (c3->ne[0] != ns + nt || c3->ne[1] != C || c3->ne[2] != 1 || c3->ne[3] != 1 || !ggml_is_contiguous(c3)) {
        return false;
    }

    m.c3 = c3;
    m.n_cpy = 0;
    m.last_cpy = i;
    for (int p = ggml_cuda_fuse_next(g, i + 1); p < n && m.n_cpy < GDN_CONV_FRONT_MAX_DST; p = ggml_cuda_fuse_next(g, p + 1)) {
        ggml_tensor * cp = g->nodes[p];
        if (cp->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * s = cp->src[0];
        const ggml_tensor * d = cp->src[1];
        if (s->op != GGML_OP_VIEW || s->src[0] != c3 || kda_use_count(g, s) != 1 || s->type != GGML_TYPE_F32 ||
                s->ne[0] != ns || s->ne[1] != C || s->ne[2] != 1 || s->ne[3] != 1 ||
                s->nb[0] != sizeof(float) || s->nb[1] != c3->nb[1] || s->view_offs % sizeof(float) != 0 ||
                (int64_t) (s->view_offs / sizeof(float)) + ns > ns + nt) {
            return false;
        }
        if (d->type != GGML_TYPE_F32 || !ggml_is_contiguous(d) || ggml_nelements(d) != ns*C) {
            return false;
        }
        m.cpy[m.n_cpy]   = cp;
        m.s_idx[m.n_cpy] = (int) (s->view_offs / sizeof(float));
        m.n_cpy++;
        m.last_cpy = p;
    }

    // the conv
    int jc = -1;
    if (adjacent) {
        jc = ggml_cuda_fuse_next(g, m.last_cpy + 1);
    } else {
        for (int p = m.last_cpy + 1; p < n && p <= m.last_cpy + 64; ++p) {
            if (g->nodes[p]->op == GGML_OP_SSM_CONV && g->nodes[p]->src[0] == c3) {
                jc = p;
                break;
            }
        }
    }
    if (jc < 0 || jc >= n || g->nodes[jc]->op != GGML_OP_SSM_CONV || g->nodes[jc]->src[0] != c3 || !ggml_cuda_fuse_uses1(g, jc)) {
        return false;
    }
    // conv_input is read by the copies' views and the conv, nothing else: it is never written
    if (kda_use_count(g, c3) != m.n_cpy + 1) {
        return false;
    }
    ggml_tensor * conv = g->nodes[jc];
    const ggml_tensor * w = conv->src[1];
    if (w->op != GGML_OP_NONE || w->view_src != nullptr || w->type != GGML_TYPE_F32 || w->ne[0] != ns + 1 || w->ne[1] != C ||
            w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != sizeof(float) || conv->type != GGML_TYPE_F32) {
        return false;
    }
    const int js = jc + 1;
    if (js >= n || !ggml_cuda_fuse_unary(g->nodes[js], GGML_UNARY_OP_SILU) || g->nodes[js]->src[0] != conv) {
        return false;
    }
    ggml_tensor * silu = g->nodes[js];
    if (silu->type != GGML_TYPE_F32 || silu->ne[0] != C || silu->ne[1] != nt || silu->ne[2] != 1 || silu->ne[3] != 1 ||
            silu->nb[0] != sizeof(float) || silu->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const int jl = ggml_cuda_fuse_next(g, js + 1);
    if (jl >= n || g->nodes[jl]->op != GGML_OP_L2_NORM || !ggml_cuda_fuse_views_belong(g, js, jl, { silu })) {
        return false;
    }
    ggml_tensor * l2 = g->nodes[jl];
    const ggml_tensor * v = l2->src[0];
    if (v->op != GGML_OP_VIEW || v->view_src != silu || v->view_offs != 0 || v->type != GGML_TYPE_F32 ||
            v->ne[0] != GDN_CONV_FRONT_HEAD || v->ne[1] < 1 || v->ne[1]*GDN_CONV_FRONT_HEAD > C || v->ne[2] != nt || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != GDN_CONV_FRONT_HEAD*sizeof(float) || v->nb[2] != silu->nb[1] ||
            l2->type != GGML_TYPE_F32 || !ggml_is_contiguous(l2) || !(ggml_get_op_params_f32(l2, 0) >= 0.0f)) {
        return false;
    }
    m.conv = conv;
    m.silu = silu;
    m.l2   = l2;
    m.i_conv = jc;
    m.i_l2   = jl;
    return true;
}

// the kernel reads x and the states while it writes the SiLU output, the l2 output and the slots from every block:
// decline on any overlap except a slot that IS the contiguous states memory (build_rs's single-slot view path, safe
// channel by channel)
static bool ggml_cuda_gdn_conv_front_disjoint(const ggml_cuda_gdn_conv_front_match & m) {
    const ggml_tensor * st = m.c3->src[0];
    const ggml_tensor * xt = m.c3->src[1];
    if (!ggml_cuda_fuse_disjoint(m.silu, xt) || !ggml_cuda_fuse_disjoint(m.l2, xt) || !ggml_cuda_fuse_disjoint(m.silu, st) || !ggml_cuda_fuse_disjoint(m.l2, st) ||
            !ggml_cuda_fuse_disjoint(m.l2, m.silu)) {
        return false;
    }
    const bool st_cont = st->nb[0] == sizeof(float) && st->nb[1] == st->ne[0]*sizeof(float);
    for (int a = 0; a < m.n_cpy; ++a) {
        const ggml_tensor * d = m.cpy[a]->src[1];
        if (!ggml_cuda_fuse_disjoint(d, xt) || !ggml_cuda_fuse_disjoint(d, m.silu) || !ggml_cuda_fuse_disjoint(d, m.l2)) {
            return false;
        }
        if (!ggml_cuda_fuse_disjoint(d, st) && !(d->data == st->data && st_cont)) {
            return false;
        }
        for (int b = 0; b < a; ++b) {
            if (!ggml_cuda_fuse_disjoint(d, m.cpy[b]->src[1])) {
                return false;
            }
        }
    }
    return true;
}

// the SiLU columns of the l2-normalised heads are read by the norm alone (qwen4exp's q/k views are replaced by views of
// the l2 output): then the kernel normalises them from LDS and never writes them (1/4 of its traffic for Qwen3.8).
// Every other reader of the SiLU output must be a view whose bytes, within a token row, lie past those heads.
static bool ggml_cuda_gdn_conv_front_qk_unread(const ggml_cgraph * g, const ggml_cuda_gdn_conv_front_match & m) {
    static const bool keep = ggml_env_flag("GGML_CUDA_NO_GDN_CONV_QK_SKIP", false);
    const ggml_tensor * silu = m.silu;
    if (keep || (silu->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const size_t row = silu->nb[1];
    const size_t qk  = (size_t) m.l2->src[0]->ne[1]*GDN_CONV_FRONT_HEAD*sizeof(float);
    auto past_qk = [&](const ggml_tensor * t) {
        size_t ext = ggml_element_size(t);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] > 1 && t->nb[d] % row != 0) {
                ext += (size_t) (t->ne[d] - 1)*t->nb[d];
            }
        }
        const size_t o = t->view_offs % row;
        return o >= qk && o + ext <= row;
    };
    for (int p = m.i_l2 + 1; p < g->n_nodes; ++p) {
        const ggml_tensor * node = g->nodes[p];
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            const ggml_tensor * t = node->src[s];
            if (t == silu || (t->view_src == silu && !past_qk(t))) {
                return false;
            }
        }
    }
    return true;
}

// halo-hybrid: q/k and v of the recurrence head-major ([head][nt][128]) at prefill widths on RDNA3. In-model their token
//     strides are the l2 output's and the SiLU output's rows (16 KiB and 40 KiB on Qwen3.8), multiples of 4 KiB: the
//     gfx11 bf16 scan's 64-token tiles then camp on a few memory channels (scan 3.63 -> 2.58 ms, kkt 1.29 -> 0.46 ms per
//     4096-token call with the layouts moved). The conv front writes both layouts in the tensors' own memory when one
//     gated_delta_net is the only reader of the l2 output and of the SiLU output past the Q/K heads (y_skip_l2: nothing
//     reads those), reading q, k and v as the plain views qwen4exp builds, for one sequence. GGML_CUDA_NO_GDN_HEAD_MAJOR=1
//     disables.
static const ggml_tensor * ggml_cuda_gdn_head_major_find(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * g,
        const ggml_cuda_gdn_conv_front_match & m) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_GDN_HEAD_MAJOR", false);
    const ggml_tensor * silu = m.silu;
    const ggml_tensor * l2   = m.l2;
    if (disabled || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[cuda_ctx->device].cc) || (l2->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (silu->flags & GGML_TENSOR_FLAG_OUTPUT) || silu->ne[2] != 1 || silu->ne[3] != 1 || l2->ne[1] % 2 != 0) {
        return nullptr;
    }
    const int64_t nt  = silu->ne[1];
    const int64_t hk  = l2->ne[1] / 2;
    const size_t  row = GDN_CONV_FRONT_HEAD*sizeof(float);
    const ggml_tensor * gdn = nullptr;
    for (int p = m.i_l2 + 1; p < g->n_nodes; ++p) {
        const ggml_tensor * node = g->nodes[p];
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            const ggml_tensor * t = node->src[s];
            const bool of_l2 = t == l2 || t->view_src == l2, of_y = t == silu || t->view_src == silu;
            if (!of_l2 && !of_y) {
                continue;
            }
            if (node->op != GGML_OP_GATED_DELTA_NET || (gdn != nullptr && gdn != node) || t == l2 || t == silu ||
                    (of_l2 && s != 0 && s != 1) || (of_y && s != 2)) {
                return nullptr;
            }
            gdn = node;
        }
    }
    if (gdn == nullptr) {
        return nullptr;
    }
    const ggml_tensor * q = gdn->src[0], * k = gdn->src[1], * v = gdn->src[2];
    const int64_t hv = silu->ne[0] / GDN_CONV_FRONT_HEAD - 2*hk;
    auto plain = [&](const ggml_tensor * t, const ggml_tensor * base, int64_t heads, size_t offs) {
        return t->view_src == base && t->type == GGML_TYPE_F32 && t->view_offs == offs && t->ne[0] == GDN_CONV_FRONT_HEAD &&
               t->ne[1] == heads && t->ne[2] == nt && t->ne[3] == 1 && t->nb[0] == sizeof(float) && t->nb[1] == row &&
               t->nb[2] == base->nb[1 + (base == l2)];
    };
    if (!plain(q, l2, hk, 0) || !plain(k, l2, hk, hk*row) || hv <= 0 || !plain(v, silu, hv, 2*hk*row) ||
            silu->ne[0] != (2*hk + hv)*GDN_CONV_FRONT_HEAD) {
        return nullptr;
    }
    return gdn;
}

// a free registry slot for gdn (nullptr: none, write the plain layout)
static ggml_backend_cuda_context::gdn_head_major_entry * ggml_cuda_gdn_head_major_slot(ggml_backend_cuda_context * cuda_ctx,
        const ggml_tensor * gdn) {
    if (gdn == nullptr) {
        return nullptr;
    }
    for (auto & e : cuda_ctx->gdn_head_major) {
        if (e.gdn == nullptr) {
            return &e;
        }
    }
    return nullptr;
}

static void ggml_cuda_gdn_head_major_register(ggml_backend_cuda_context::gdn_head_major_entry * e, const ggml_tensor * gdn,
        const ggml_cuda_gdn_conv_front_args & a) {
    if (e != nullptr && a.head_major) {
        e->gdn = gdn;
        e->qk  = (const float *) a.l2->data;
        e->v   = (const float *) a.y->data;
        e->nt  = a.y->ne[1];
    }
}

static int ggml_cuda_try_fuse_gdn_conv_front(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_gdn_conv_front_disabled()) {
        return 0;
    }
    ggml_cuda_gdn_conv_front_match m;
    if (!ggml_cuda_gdn_conv_front_find(cgraph, i, m, /*adjacent =*/ true)) {
        return 0;
    }
    // GGML_CUDA_NO_GDN_CONV_FRONT_LONG=1: the unfused path at prefill widths, with graph_optimize's reordering and
    // alloc deps left in place (the baseline for an exactness check of the prefill kernel)
    static const bool no_long = ggml_env_flag("GGML_CUDA_NO_GDN_CONV_FRONT_LONG", false);
    if (no_long && m.silu->ne[1] > GDN_CONV_FRONT_MAX_TOKENS) {
        return 0;
    }
    if (!ggml_cuda_gdn_conv_front_disjoint(m)) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s: an output overlaps x, the states or a slot, unfused path (logged once)\n", __func__, m.silu->name);
        }
        return 0;
    }
    ggml_cuda_gdn_conv_front_args a = {};
    a.states = m.c3->src[0];
    a.xt     = m.c3->src[1];
    a.w      = m.conv->src[1];
    a.y      = m.silu;
    a.l2     = m.l2;
    a.eps    = ggml_get_op_params_f32(m.l2, 0);
    // prefill widths only: the reader scan walks the rest of the graph, a cost the decode kernel's few bytes don't repay
    a.y_skip_l2 = m.silu->ne[1] > GDN_CONV_FRONT_MAX_TOKENS && ggml_cuda_gdn_conv_front_qk_unread(cgraph, m);
    const ggml_tensor * gdn = a.y_skip_l2 ? ggml_cuda_gdn_head_major_find(cuda_ctx, cgraph, m) : nullptr;
    auto * hm = ggml_cuda_gdn_head_major_slot(cuda_ctx, gdn);
    a.head_major = hm != nullptr;
    a.n_dst  = m.n_cpy;
    for (int k = 0; k < m.n_cpy; ++k) {
        a.dst[k]   = (float *) m.cpy[k]->src[1]->data;
        a.s_idx[k] = m.s_idx[k];
    }
    ggml_cuda_op_gdn_conv_front(*cuda_ctx, a);
    ggml_cuda_gdn_head_major_register(hm, gdn, a);
    return m.i_l2 - i;
}

// halo-hybrid: the qkv projection with the GDN conv front as its epilogue at prefill widths (ggml_cuda_mul_mat_q_wmma_gdn_conv,
//     mmq-wmma.cu): MUL_MAT(w, cur) = x, then the conv front's run (graph_optimize puts the GEMM right before it), and x is
//     read by nothing but its views into the CONCAT. x is then written only at the GEMM tiles' edges (the boundary kernel's
//     rows) instead of in full and read back: 2 x 134 MB less traffic per DeltaNet layer at 4096 tokens on Qwen3.8.
//     GGML_CUDA_NO_GDN_CONV_GEMM=1 disables.
static bool ggml_cuda_gdn_conv_gemm_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_GDN_CONV_GEMM", false);
    return disabled;
}

// x = the GEMM output is read only through views by the CONCAT
static bool ggml_cuda_gdn_conv_gemm_x_private(const ggml_cgraph * g, const ggml_tensor * mm, const ggml_tensor * c3) {
    if (mm->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    for (int p = 0; p < g->n_nodes; ++p) {
        const ggml_tensor * node = g->nodes[p];
        if (node == c3 || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
                node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            if (node->src[s] == mm || node->src[s]->view_src == mm) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_cuda_gdn_conv_gemm_candidate(const ggml_tensor * mm, const ggml_cuda_gdn_conv_front_match & m) {
    return mm->op == GGML_OP_MUL_MAT && mm->src[0]->type == GGML_TYPE_Q8_0 && mm->type == GGML_TYPE_F32 &&
           m.silu->ne[1] > GDN_CONV_FRONT_MAX_TOKENS && ggml_cuda_fuse_root(m.c3->src[1]) == mm;
}

static int ggml_cuda_try_fuse_gdn_conv_gemm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * mm = cgraph->nodes[i];
    if (ggml_cuda_gdn_conv_front_disabled() || ggml_cuda_gdn_conv_gemm_disabled() || mm->op != GGML_OP_MUL_MAT ||
            mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[1]->ne[1] <= GDN_CONV_FRONT_MAX_TOKENS) {
        return 0;
    }
    static const bool no_long = ggml_env_flag("GGML_CUDA_NO_GDN_CONV_FRONT_LONG", false);
    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    ggml_cuda_gdn_conv_front_match m;
    if (no_long || j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONCAT ||
            !ggml_cuda_gdn_conv_front_find(cgraph, j, m, /*adjacent =*/ true) || !ggml_cuda_gdn_conv_gemm_candidate(mm, m) ||
            !ggml_cuda_gdn_conv_front_disjoint(m) || !ggml_cuda_gdn_conv_gemm_x_private(cgraph, mm, m.c3)) {
        return 0;
    }
    // the epilogue writes the SiLU and l2 outputs while the GEMM reads its activations
    if (!ggml_cuda_fuse_disjoint(m.silu, mm->src[1]) || !ggml_cuda_fuse_disjoint(m.l2, mm->src[1])) {
        return 0;
    }
    ggml_cuda_gdn_conv_front_args a = {};
    a.states    = m.c3->src[0];
    a.xt        = m.c3->src[1];
    a.w         = m.conv->src[1];
    a.y         = m.silu;
    a.l2        = m.l2;
    a.eps       = ggml_get_op_params_f32(m.l2, 0);
    a.y_skip_l2 = ggml_cuda_gdn_conv_front_qk_unread(cgraph, m);
    const ggml_tensor * gdn = a.y_skip_l2 ? ggml_cuda_gdn_head_major_find(cuda_ctx, cgraph, m) : nullptr;
    auto * hm = ggml_cuda_gdn_head_major_slot(cuda_ctx, gdn);
    a.head_major = hm != nullptr;
    a.n_dst     = m.n_cpy;
    for (int k = 0; k < m.n_cpy; ++k) {
        a.dst[k]   = (float *) m.cpy[k]->src[1]->data;
        a.s_idx[k] = m.s_idx[k];
    }
    if (!ggml_cuda_mul_mat_q_wmma_gdn_conv(*cuda_ctx, mm->src[0], mm->src[1], mm, a)) {
        return 0;
    }
    ggml_cuda_gdn_head_major_register(hm, gdn, a);
    return m.i_l2 - i;
}

// halo-hybrid: the recurrent-state gather at decode. build_rs gathers one cache row (get_rows by the s_copy
// index: the rollback snapshot plane the sequence resumes from) into a scratch tensor that only the layer's
// gated_delta_net reads, through a reshape. Leave the get_rows out and let the gdn kernel read the cache row
// through the index (gated_delta_net.cu, gather_t): one ~12 us launch and a 4 MB copy per KDA layer at decode.
// Gated to one sequence (a single index; n_rs == n_seqs, so build_rs's extra-state shuffle is empty) and to no
// node between the two, nor the gdn's own output, writing into the cache tensor or the index, so reading both late
// reads the same bytes. The index is the one that matters under real allocation: ggml-alloc frees s_copy after its
// last reader (the last layer's gather) and hands its bytes to a later node. graph_optimize keeps it alive until the
// gdn (alloc dep); where that did not run (an RPC server's graphs are allocated by the client) the range check
// keeps that layer's get_rows. The kernel reads each (head, column) of the row before the same thread writes that
// column's snapshots, so the gdn -> cache cpy fusion writing into the row it reads from is safe.
// GGML_CUDA_NO_KDA_STATE_GATHER=1 disables it.
static bool ggml_cuda_gdn_state_gather_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_KDA_STATE_GATHER", false);
    return disabled;
}

// structural match (no data pointers: graph_optimize runs it before allocation); the gdn's node index or -1
static int ggml_cuda_gdn_state_gather_find(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rows = cgraph->nodes[i];
    if (rows->op != GGML_OP_GET_ROWS) {
        return -1;
    }
    const ggml_tensor * src = rows->src[0];
    const ggml_tensor * idx = rows->src[1];
    // one row of a 2D, row-contiguous f32 source by a one-element index that is the whole index tensor
    // (a view of a longer s_copy means n_rs > n_seqs: the extra-state shuffle then writes other rows).
    // After upstream #29856 (436f6f89e), build_rs reads states_all through two views when n_rs == 1:
    // output_states (1-row identity view) and states_extra (0-element view into a no-op cpy).
    const int rows_uses = ggml_node_get_use_count(cgraph, i);
    if (rows->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 ||
            (rows->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_nelements(idx) != 1 ||
            (idx->view_src != nullptr && ggml_nelements(idx->view_src) != 1) ||
            src->ne[2] != 1 || src->ne[3] != 1 || src->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(rows) || rows->ne[0] != src->ne[0] || rows->ne[1] != 1 ||
            rows_uses < 1 || rows_uses > 2) {
        return -1;
    }
    if (rows_uses == 2) {
        int n_empty = 0;
        for (int u = i + 1; u < cgraph->n_nodes; ++u) {
            const ggml_tensor * nu = cgraph->nodes[u];
            if (nu->op == GGML_OP_VIEW && nu->src[0] == rows && ggml_nelements(nu) == 0 && !(nu->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                ++n_empty;
            }
        }
        if (n_empty != 1) {
            return -1;
        }
    }
    const ggml_tensor * cur = rows; // the gathered state, through its identity view / reshapes
    const int n_scan = std::min(cgraph->n_nodes, i + 512);
    for (int j = i + 1; j < n_scan; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->src[0] == rows && ggml_nelements(n) == 0) {
            continue; // empty states_extra view when n_rs == n_seqs
        }
        if ((n->op == GGML_OP_RESHAPE || (n->op == GGML_OP_VIEW && n->view_offs == 0 && ggml_are_same_shape(n, cur) && ggml_is_contiguous(n))) &&
                n->src[0] == cur) {
            if (ggml_node_get_use_count(cgraph, j) != 1 || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return -1;
            }
            cur = n;
            continue;
        }
        if (n->op == GGML_OP_GATED_DELTA_NET && n->src[5] == cur) {
            const bool ok = n->type == GGML_TYPE_F32 && n->src[2]->ne[3] == 1 && cur->ne[3] == 1 && ggml_is_contiguous(cur) &&
                cur->ne[0]*cur->ne[1]*cur->ne[2] == src->ne[0] && (n->flags & GGML_TENSOR_FLAG_COMPUTE);
            return ok ? j : -1;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] == cur) {
                return -1; // another reader of the gathered state
            }
        }
    }
    return -1;
}

static bool ggml_cuda_try_defer_gdn_state_gather(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_gdn_state_gather_disabled()) {
        return false;
    }
    const int ig = ggml_cuda_gdn_state_gather_find(cgraph, i);
    if (ig < 0) {
        return false;
    }
    const ggml_tensor * rows = cgraph->nodes[i];
    const ggml_tensor * gdn  = cgraph->nodes[ig];
    const ggml_tensor * src  = rows->src[0];
    const ggml_tensor * idx  = rows->src[1];
    if (src->data == nullptr || idx->data == nullptr || gdn->data == nullptr) {
        return false;
    }
    const char * c0 = (const char *) src->data; // the cache
    const char * c1 = c0 + ggml_nbytes(src);
    const char * x0 = (const char *) idx->data; // the index
    const char * x1 = x0 + ggml_nbytes(idx);
    auto writes_either = [&](const ggml_tensor * n) {
        const char * a0 = (const char *) n->data;
        const char * a1 = a0 + ggml_nbytes(n);
        return (a0 < c1 && c0 < a1) || (a0 < x1 && x0 < a1);
    };
    // nothing in between, nor the gdn's own output, may write into the cache tensor or the index
    for (int j = i + 1; j <= ig; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (!ggml_is_empty(n) && n->data != nullptr && !ggml_cuda_is_view_or_noop(n) && writes_either(n)) {
            return false;
        }
    }
    for (auto & e : cuda_ctx->gdn_state_gather) {
        if (e.gdn == nullptr) {
            e = { gdn, rows };
            return true;
        }
    }
    return false;
}

// halo-hybrid: the KDA gate prologue at decode widths (n <= 4) as ONE mul_mat_vec_q launch. The graph is
//     MUL_MAT(f_b) -> ADD(dt_b) -> RESHAPE -> MUL(A, per head) -> SCALE(-1) -> SIGMOID -> SCALE(lower bound)
//     and, with the GEMV hoist (graph_optimize) having pulled the beta GEMV into the grouped launch, the beta's
//     RESHAPE -> SIGMOID comes right behind it. Unfused: GEMV + bin_bcast (the reshape of the ADD's output stops the
//     element-wise chain fuser) + ewchain + sigmoid. The GEMV's fused epilogue takes the bias (broadcast over the
//     columns), the per-head multiplier, both scales and the sigmoid; block 0 does the beta sigmoid on the side.
//     Every piece is optional except the MUL_MAT and the sigmoid. GGML_CUDA_NO_KDA_GATE_PROLOGUE=1 disables.
static bool kda_gate_rowshape(const ggml_tensor * t, int64_t nrows, int64_t ncols) {
    // a contiguous f32 reshape of the [nrows, ncols] GEMV output that keeps the column in dims >= 1 or >= 2
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return false;
    }
    return (t->ne[0] == nrows && t->ne[1]*t->ne[2]*t->ne[3] == ncols) ||
           (t->ne[0]*t->ne[1] == nrows && t->ne[2]*t->ne[3] == ncols);
}

static int ggml_cuda_try_fuse_kda_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_KDA_GATE_PROLOGUE", false);
    const int n = cgraph->n_nodes;
    ggml_tensor * mm = cgraph->nodes[i];
    if (disabled || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            mm->ne[2] != 1 || mm->ne[3] != 1 || mm->src[1]->type != GGML_TYPE_F32 || !ggml_is_quantized(mm->src[0]->type) ||
            mm->src[0]->ne[2] != 1 || mm->src[0]->ne[3] != 1 || !ggml_cuda_should_fuse_mul_mat_vec_q(mm)) {
        return 0;
    }
    const int64_t nrows = mm->ne[0], ncols = mm->ne[1];

    const ggml_tensor * chain[8];   // mm + the absorbed nodes whose results are never written
    int n_chain = 0;
    chain[n_chain++] = mm;
    ggml_cuda_mm_fusion_args_host f{};
    const ggml_tensor * bias = nullptr;
    int last = i;
    int stage = 0;   // 0: bias, 1: mul, 2: scale0, 3: sigmoid, 4: scale1, 5: done
    bool has_tail = false;
    while (stage < 5 && n_chain < 8) {
        const ggml_tensor * prev = cgraph->nodes[last];
        if (!ggml_cuda_fuse_uses1(cgraph, last) || (prev->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            break;
        }
        const int j = ggml_cuda_fuse_next(cgraph, last + 1);
        if (j >= n) {
            break;
        }
        ggml_tensor * t = cgraph->nodes[j];
        // the node's chain input: prev itself or a reshape of it
        auto from_prev = [&](const ggml_tensor * s) {
            return s == prev || (s->op == GGML_OP_RESHAPE && s->src[0] == prev);
        };
        if (!kda_gate_rowshape(t, nrows, ncols)) {
            break;
        }
        bool took = false;
        if (stage <= 0 && t->op == GGML_OP_ADD) {
            const ggml_tensor * b = t->src[0] == prev ? t->src[1] : t->src[1] == prev ? t->src[0] : nullptr;
            // [rows] broadcast over the columns, or a per-column [rows, ncols] operand (x_bias_stride_col)
            if (b && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && ggml_are_same_shape(t, prev) &&
                    ((b->ne[0] == nrows && ggml_nelements(b) == nrows) || ggml_are_same_shape(b, mm))) {
                bias = b; stage = 1; took = true;
            }
        } else if (stage <= 1 && t->op == GGML_OP_MUL && t->src[0] != t->src[1]) {
            const ggml_tensor * a = from_prev(t->src[0]) ? t->src[0] : from_prev(t->src[1]) ? t->src[1] : nullptr;
            const ggml_tensor * m = a == t->src[0] ? t->src[1] : t->src[0];
            if (a && ggml_are_same_shape(a, t) && m->type == GGML_TYPE_F32 && ggml_is_contiguous(m) &&
                    m->ne[2] == 1 && m->ne[3] == 1) {
                // m broadcasts over the columns; per row r it reads m[r / div]
                uint32_t div = 0;
                if (ggml_nelements(m) == 1) {
                    div = (uint32_t) nrows;
                } else if (t->ne[0] == nrows && m->ne[0] == nrows && m->ne[1] == 1) {
                    div = 1;
                } else if (t->ne[0] != nrows && t->ne[0]*t->ne[1] == nrows && m->ne[1] == t->ne[1] && (m->ne[0] == 1 || m->ne[0] == t->ne[0])) {
                    div = m->ne[0] == 1 ? (uint32_t) t->ne[0] : 1;
                }
                if (div) {
                    f.x_mul = m; f.x_mul_div = div; stage = 2; took = true;
                }
            }
        } else if (stage <= 2 && t->op == GGML_OP_SCALE && from_prev(t->src[0])) {
            f.tail_s0 = ggml_cuda_fuse_param_f32(t, 0); f.tail_b0 = ggml_cuda_fuse_param_f32(t, 1); stage = 3; took = true;
        } else if (stage <= 3 && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && from_prev(t->src[0])) {
            f.tail_act = 1; stage = 4; took = true;
        } else if (stage == 4 && t->op == GGML_OP_SCALE && from_prev(t->src[0])) {
            f.tail_s1 = ggml_cuda_fuse_param_f32(t, 0); f.tail_b1 = ggml_cuda_fuse_param_f32(t, 1); stage = 5; took = true;
        }
        if (!took) {
            break;
        }
        // views between the two must not view an intermediate (the fused kernel never writes one), except the
        // reshape of prev that t itself consumes
        for (int q = last + 1; q < j; ++q) {
            const ggml_tensor * v = cgraph->nodes[q];
            for (int c = 0; c < n_chain; ++c) {
                if (ggml_cuda_fuse_root(v) == chain[c] && !(v->op == GGML_OP_RESHAPE && v->src[0] == prev && ggml_cuda_fuse_uses1(cgraph, q) && (t->src[0] == v || t->src[1] == v))) {
                    return 0;
                }
            }
        }
        has_tail = has_tail || stage >= 2;
        chain[n_chain++] = t;
        last = j;
    }
    // only gate-shaped tails (a sigmoid in them): a plain bias is the MUL_MAT + ADD fusion's, and a GEMV with a
    // bare scale or multiplier behind it keeps whatever path it had
    if (last == i || !has_tail || f.tail_act != 1) {
        return 0;
    }
    // a chain that ends in the sigmoid read by a MUL is the SIGMOID+MUL fusion's (the KDA output gate g_b: taking
    // the sigmoid here would only move the launch to a bare MUL)
    if (stage == 4) {
        const int j2 = ggml_cuda_fuse_next(cgraph, last + 1);
        if (j2 < n && cgraph->nodes[j2]->op == GGML_OP_MUL &&
                (cgraph->nodes[j2]->src[0] == cgraph->nodes[last] || cgraph->nodes[j2]->src[1] == cgraph->nodes[last])) {
            return 0;
        }
    }
    f.x_bias = bias;
    ggml_tensor * out = cgraph->nodes[last];

    // the beta sigmoid right behind: SIGMOID(RESHAPE(x)) with x computed before i (topological order: nothing
    // between i and here but the chain and views), contiguous, small
    int end = last;
    {
        const int k = ggml_cuda_fuse_next(cgraph, last + 1);
        if (k < n) {
            ggml_tensor * sg = cgraph->nodes[k];
            const ggml_tensor * src = sg->src[0];
            const ggml_tensor * x = src && src->op == GGML_OP_RESHAPE ? src->src[0] : src;
            bool ok = sg->op == GGML_OP_UNARY && ggml_get_unary_op(sg) == GGML_UNARY_OP_SIGMOID && sg->type == GGML_TYPE_F32 &&
                      x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_is_contiguous(sg) &&
                      ggml_nelements(sg) == ggml_nelements(x) && ggml_nelements(sg) <= 4096 &&
                      x->op != GGML_OP_NONE && !ggml_cuda_fuse_is_view(x);
            for (int c = 0; ok && c < n_chain; ++c) {
                ok = ggml_cuda_fuse_root(x) != chain[c];
            }
            // views between the chain's end and the sigmoid: of the output, of x, or of the sigmoid's input
            for (int q = last + 1; ok && q < k; ++q) {
                const ggml_tensor * v = cgraph->nodes[q];
                for (int c = 0; ok && c < n_chain - 1; ++c) {
                    ok = ggml_cuda_fuse_root(v) != chain[c];
                }
            }
            // the sigmoid is in place over x or apart from it; it never lands on the gate output
            ok = ok && (sg->data == x->data || ggml_cuda_fuse_disjoint(sg, x)) && ggml_cuda_fuse_disjoint(sg, out) && ggml_cuda_fuse_disjoint(out, x);
            if (ok) {
                f.aux_src = x;
                f.aux_dst = sg;
                end = k;
            }
        }
    }
    // weights, but check: the kernel writes out while reading them
    if ((bias && !ggml_cuda_fuse_disjoint(out, bias)) || (f.x_mul && !ggml_cuda_fuse_disjoint(out, f.x_mul))) {
        return 0;
    }
    // out may sit on src1's memory (dead after the GEMV in the unfused graph): mul_mat_vec_q reads only the q8_1
    // copy that the quantize launch (or an earlier producer) made before the kernel starts, never src1 itself

    ggml_tensor d = *mm;   // the GEMV's own [nrows, ncols] view of the output
    d.data = out->data;
    d.view_src = nullptr;
    ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm->src[0], mm->src[1], nullptr, &d, &f);
    return end - i;
}

// halo-hybrid: the MLA/DSA attention tail at decode widths: the batched per-head GEMV (wv_b over the flash-attention
//     output) -> PERMUTE(0,2,1,3) -> CONT is one mul_mat_vec_q launch that writes the permuted layout through its
//     dst strides (token stride = the cont's nb[2], head stride = its nb[1]); the cpy launch goes away. Same kernel
//     and arguments as the unfused GEMV otherwise. GGML_CUDA_NO_MLA_V_PERMUTE=1 disables.
static int ggml_cuda_try_fuse_mla_v_permute(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_MLA_V_PERMUTE", false);
    const int n = cgraph->n_nodes;
    ggml_tensor * mm = cgraph->nodes[i];
    if (disabled || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || mm->ne[3] != 1 ||
            !ggml_is_quantized(mm->src[0]->type) || mm->src[0]->ne[3] != 1 || mm->src[1]->type != GGML_TYPE_F32 ||
            mm->ne[1] < 1 || mm->ne[1] > MMVQ_MAX_BATCH_SIZE || !ggml_cuda_fuse_uses1(cgraph, i) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            mm->ne[0] % 64 != 0) {
        // (whole row blocks: mul_mat_vec_q bounds a partial row block by stride_col_dst, which is not the row
        // count once the columns are strided)
        return 0;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
    // only where the unfused MUL_MAT takes mul_mat_vec_q itself (ggml_cuda_mul_mat's order)
    if (!ggml_cuda_should_use_mmvq(mm->src[0]->type, cc, mm->ne[1]) ||
            ggml_cuda_should_use_mmf(mm->src[0]->type, cc, warp_size, mm->src[0]->ne, mm->src[0]->nb, mm->ne[1], false)) {
        return 0;
    }
    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= n) {
        return 0;
    }
    ggml_tensor * cont = cgraph->nodes[j];
    const ggml_tensor * p = cont->src[0];
    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
            !p || p->op != GGML_OP_PERMUTE || p->src[0] != mm) {
        return 0;
    }
    const int32_t * ax = (const int32_t *) p->op_params;
    if (ax[0] != 0 || ax[1] != 2 || ax[2] != 1 || ax[3] != 3) {
        return 0;
    }
    // the CONT must have the permute's own shape: the strides below are the permuted layout (the non-FA MLA branch
    // uses ggml_cont_2d(permute(...)), a [v*H, T] shape whose nb[2] spans the tensor: writes would run past it)
    for (int k = 0; k < GGML_MAX_DIMS; ++k) {
        if (cont->ne[k] != p->ne[k]) {
            return 0;
        }
    }
    // the permute is the only node between, and nothing else reads it
    for (int q = i + 1; q < j; ++q) {
        const ggml_tensor * v = cgraph->nodes[q];
        if (v != p && ggml_cuda_fuse_root(v) == mm) {
            return 0;
        }
        if (v == p && !ggml_cuda_fuse_uses1(cgraph, q)) {
            return 0;
        }
    }
    ggml_tensor d = *mm;
    d.data  = cont->data;
    d.nb[1] = cont->nb[2];   // token
    d.nb[2] = cont->nb[1];   // head
    d.nb[3] = cont->nb[3];
    d.view_src = nullptr;
    ggml_cuda_mul_mat_vec_q(*cuda_ctx, mm->src[0], mm->src[1], nullptr, &d);
    return j - i;
}

// halo-hybrid: MoE tail at decode widths (mmvq.cu ggml_cuda_mmvq_moe_tail), matched from the expert down GEMV:
//   MUL_MAT_ID(down_exps, act, ids) -> [MUL expert_scale] -> MUL weights -> VIEW x k -> ADD x (k-1)   => moe_out
//   MUL_MAT(down_shexp, sact) ; UNARY SIGMOID(g) ; MUL(shexp, sig) ; ADD(moe_out, gated)               => ffn_out
// with only view-type no-ops (any root) between the pieces and every intermediate used once, inside the chain.
struct ggml_cuda_moe_tail_match {
    const ggml_tensor * mmid   = nullptr;
    const ggml_tensor * shexp  = nullptr;   // MUL_MAT(down_shexp, sact)
    const ggml_tensor * g      = nullptr;   // pre-sigmoid gate logits
    ggml_cuda_moe_weighted_reduction_match red;
    ggml_tensor *       out    = nullptr;   // ffn_out
    int                 last   = -1;
};

static bool ggml_cuda_moe_tail_find(int device, const ggml_cgraph * cgraph, int i, ggml_cuda_moe_tail_match & m) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * mmid = cgraph->nodes[i];
    if (mmid->op != GGML_OP_MUL_MAT_ID || mmid->type != GGML_TYPE_F32 || !ggml_is_quantized(mmid->src[0]->type) ||
            mmid->src[1]->type != GGML_TYPE_F32 || mmid->src[2]->type != GGML_TYPE_I32 || !ggml_is_contiguous(mmid) ||
            mmid->ne[3] != 1 || mmid->ne[2] < 1 || mmid->ne[2] > 4 || mmid->src[1]->ne[1] != mmid->ne[1] ||
            mmid->src[1]->ne[2] != mmid->ne[2] || mmid->src[2]->ne[0] != mmid->ne[1] || mmid->src[2]->ne[1] != mmid->ne[2] ||
            mmid->src[2]->nb[0] != sizeof(int32_t) || !ggml_cuda_fuse_uses1(cgraph, i) || (mmid->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= n || cgraph->nodes[j]->op != GGML_OP_MUL || !ggml_cuda_match_moe_weighted_reduction(cgraph, j, m.red) ||
            m.red.experts != mmid) {
        return false;
    }
    const int red_last = j + m.red.node_count - 1;
    const ggml_tensor * moe_out = m.red.dst;
    const int64_t nt = mmid->ne[2];
    if (cgraph->nodes[red_last] != moe_out || !ggml_cuda_fuse_uses1(cgraph, red_last) || (moe_out->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(m.red.weights) || moe_out->ne[0] != mmid->ne[0] || moe_out->ne[1] != nt) {
        return false;
    }
    for (int q = j; q < red_last; ++q) {   // the reduction's own nodes feed nothing outside it
        if (cgraph->nodes[q]->flags & GGML_TENSOR_FLAG_OUTPUT) { return false; }
    }
    const int k0 = ggml_cuda_fuse_next(cgraph, red_last + 1);   // shared-expert down
    if (k0 >= n) { return false; }
    const ggml_tensor * sh = cgraph->nodes[k0];
    if (sh->op != GGML_OP_MUL_MAT || sh->type != GGML_TYPE_F32 || !ggml_is_quantized(sh->src[0]->type) ||
            sh->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(sh) || !ggml_are_same_shape(sh, moe_out) ||
            sh->src[1]->ne[1] != nt || sh->src[1]->ne[2] != 1 || sh->src[1]->ne[3] != 1 ||
            sh->src[0]->ne[2] != 1 || sh->src[0]->ne[3] != 1 || !ggml_cuda_fuse_uses1(cgraph, k0) || (sh->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const int k1 = ggml_cuda_fuse_next(cgraph, k0 + 1);   // SIGMOID(g), g one value per token
    if (k1 >= n || !ggml_cuda_fuse_unary(cgraph->nodes[k1], GGML_UNARY_OP_SIGMOID)) { return false; }
    const ggml_tensor * sig = cgraph->nodes[k1];
    const ggml_tensor * g   = sig->src[0];
    if (g->type != GGML_TYPE_F32 || !ggml_is_contiguous(g) || g->ne[0] != 1 || g->ne[1] != nt || g->ne[2] != 1 || g->ne[3] != 1 ||
            !ggml_cuda_fuse_uses1(cgraph, k1) || (sig->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const int k2 = ggml_cuda_fuse_next(cgraph, k1 + 1);   // MUL(shexp, sig)
    if (k2 >= n) { return false; }
    const ggml_tensor * mul = cgraph->nodes[k2];
    if (mul->op != GGML_OP_MUL || !((mul->src[0] == sh && mul->src[1] == sig) || (mul->src[1] == sh && mul->src[0] == sig)) ||
            !ggml_are_same_shape(mul, sh) || !ggml_is_contiguous(mul) || !ggml_cuda_fuse_uses1(cgraph, k2) || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const int k3 = ggml_cuda_fuse_next(cgraph, k2 + 1);   // ADD(moe_out, gated)
    if (k3 >= n) { return false; }
    ggml_tensor * add = cgraph->nodes[k3];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, moe_out) ||
            !((add->src[0] == moe_out && add->src[1] == mul) || (add->src[1] == moe_out && add->src[0] == mul))) {
        return false;
    }
    if (!ggml_cuda_mmvq_moe_tail_supported(device, mmid->src[0], mmid->src[1], sh->src[0], sh->src[1], mmid->ne[1], nt)) {
        return false;
    }
    m.mmid  = mmid;
    m.shexp = sh;
    m.g     = g;
    m.out   = add;
    m.last  = k3;
    return true;
}

static int ggml_cuda_try_fuse_moe_tail(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_moe_tail_match m;
    if (!ggml_cuda_moe_tail_find(cuda_ctx->device, cgraph, i, m)) {
        return 0;
    }
    // every block reads ids / router weights / the gate logit and writes its own ffn_out element: ffn_out must not
    // sit over them (graph_optimize keeps them alive until ffn_out is allocated; this is the runtime guard)
    if (!ggml_cuda_fuse_disjoint(m.out, m.mmid->src[2]) || !ggml_cuda_fuse_disjoint(m.out, m.red.weights) ||
            !ggml_cuda_fuse_disjoint(m.out, m.red.expert_scale) || !ggml_cuda_fuse_disjoint(m.out, m.g)) {
        return 0;
    }
    ggml_cuda_mmvq_moe_tail(*cuda_ctx, m.mmid->src[0], m.mmid->src[1], m.mmid->src[2], m.red.weights, m.red.expert_scale,
        m.shexp->src[0], m.shexp->src[1], m.g, m.out);
    return m.last - i;
}

// halo-hybrid: qwen4exp's decode block scoring MUL_MAT(block keys, queries) -> RESHAPE -> QSA_HEAD_SUM as one kernel
// (qsa-topk.cu ggml_cuda_qsa_score_fused), only where the unfused MUL_MAT runs mul_mat_vec_f, whose arithmetic it
// replays: the result is bit-identical. At prefill widths (64+ query rows) the pair runs as ggml_cuda_qsa_score_fused_wide
// instead (f32, another summation order than the MUL_MAT; GGML_CUDA_NO_QSA_SCORE_WIDE=1). GGML_CUDA_NO_QSA_SCORE=1
// disables both.
static int ggml_cuda_try_fuse_hc_stream_read(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * mm      = cgraph->nodes[i];
    const ggml_tensor * weights = mm->src[0];
    const ggml_tensor * streams = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            weights->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(weights) || !ggml_is_contiguous(streams) ||
            weights->ne[0] < 2 || weights->ne[0] > 4 || weights->ne[1] != 1 || weights->ne[2] != 1 || weights->ne[3] != 1 ||
            streams->ne[0] != weights->ne[0] || streams->ne[2] != 1 || streams->ne[3] != 1 ||
            !ggml_cuda_fuse_uses1(cgraph, i)) {
        return 0;
    }

    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * rn = cgraph->nodes[j];
    const ggml_tensor * x  = rn->src[0];
    if (rn->op != GGML_OP_RMS_NORM || rn->type != GGML_TYPE_F32 || (rn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            rn->ne[2] != 1 || rn->ne[3] != 1 || rn->ne[0] * rn->ne[1] != streams->ne[1] ||
            x->op != GGML_OP_RESHAPE || x->src[0] != mm || !ggml_is_contiguous(x) ||
            !ggml_cuda_fuse_uses1(cgraph, j)) {
        return 0;
    }
    for (int u = i + 1; u < j; ++u) {
        const ggml_tensor * v = cgraph->nodes[u];
        if (v == x) {
            if (!ggml_cuda_fuse_uses1(cgraph, u)) {
                return 0;
            }
        } else if (ggml_cuda_fuse_root(v) == mm) {
            return 0;
        }
    }

    const int k = ggml_cuda_fuse_next(cgraph, j + 1);
    if (k >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[k];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
        return 0;
    }
    const ggml_tensor * norm_w = nullptr;
    if (mul->src[0] == rn) {
        norm_w = mul->src[1];
    } else if (mul->src[1] == rn) {
        norm_w = mul->src[0];
    } else {
        return 0;
    }
    if (norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != rn->ne[0] || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return 0;
    }
    for (int u = j + 1; u < k; ++u) {
        const ggml_tensor * r = ggml_cuda_fuse_root(cgraph->nodes[u]);
        if (r == rn || r == mm) {
            return 0;
        }
    }
    if (!ggml_cuda_fuse_disjoint(mul, weights) || !ggml_cuda_fuse_disjoint(mul, streams) || !ggml_cuda_fuse_disjoint(mul, norm_w)) {
        return 0;
    }

    float eps = 0.0f;
    memcpy(&eps, rn->op_params, sizeof(float));
    ggml_cuda_hc_stream_read_rms_norm(*cuda_ctx, weights, streams, norm_w, mul, eps);
    return k - i;
}

static int ggml_cuda_try_fuse_hc_stream_write(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_MUL_MAT || first->type != GGML_TYPE_F32 || (first->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_cuda_fuse_uses1(cgraph, i)) {
        return 0;
    }

    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * second = cgraph->nodes[j];
    if (second->op != GGML_OP_MUL_MAT || second->type != GGML_TYPE_F32 || (second->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_cuda_fuse_uses1(cgraph, j)) {
        return 0;
    }

    // accept either order: (mix*streams, w*u) or (w*u, mix*streams)
    const ggml_tensor * m_mix = nullptr;
    const ggml_tensor * m_wu  = nullptr;
    if (first->src[0]->ne[0] >= 2 && first->src[0]->ne[0] <= 4 && first->src[0]->ne[1] == first->src[0]->ne[0] &&
            second->src[0]->ne[0] == 1 && second->src[0]->ne[1] == first->src[0]->ne[0]) {
        m_mix = first;
        m_wu  = second;
    } else if (first->src[0]->ne[0] == 1 && first->src[0]->ne[1] >= 2 && first->src[0]->ne[1] <= 4 &&
            second->src[0]->ne[0] == first->src[0]->ne[1] && second->src[0]->ne[1] == first->src[0]->ne[1]) {
        m_wu  = first;
        m_mix = second;
    } else {
        return 0;
    }

    const ggml_tensor * mix     = m_mix->src[0];
    const ggml_tensor * streams = m_mix->src[1];
    const ggml_tensor * w       = m_wu->src[0];
    const ggml_tensor * u       = m_wu->src[1];
    const int64_t S = mix->ne[0];
    if (mix->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mix) || !ggml_is_contiguous(streams) || !ggml_is_contiguous(w) || !ggml_is_contiguous(u) ||
            mix->ne[2] != 1 || mix->ne[3] != 1 ||
            streams->ne[0] != S || streams->ne[2] != 1 || streams->ne[3] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 ||
            u->ne[0] != 1 || u->ne[1] != streams->ne[1] || u->ne[2] != 1 || u->ne[3] != 1) {
        return 0;
    }

    const int k = ggml_cuda_fuse_next(cgraph, j + 1);
    if (k >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[k];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) {
        return 0;
    }
    if (!((add->src[0] == first && add->src[1] == second) || (add->src[0] == second && add->src[1] == first))) {
        return 0;
    }
    for (int t = i + 1; t < k; ++t) {
        if (t == j) {
            continue;
        }
        const ggml_tensor * r = ggml_cuda_fuse_root(cgraph->nodes[t]);
        if (r == first || r == second) {
            return 0;
        }
    }
    if (!ggml_cuda_fuse_disjoint(add, mix) || !ggml_cuda_fuse_disjoint(add, w) || !ggml_cuda_fuse_disjoint(add, u) ||
            (add->data != streams->data && !ggml_cuda_fuse_disjoint(add, streams))) {
        return 0;
    }

    ggml_cuda_hc_stream_write(*cuda_ctx, mix, streams, w, u, add);
    return k - i;
}

// halo-hybrid: fused GDP output: CONT(out_view[V, H, T]) -> SILU(gate) -> MUL -> RESHAPE -> RMS_NORM(V) -> RESHAPE -> MUL(ssm_norm)
static int ggml_cuda_try_fuse_gdp_out_gate_rms_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * cont = cgraph->nodes[i];
    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(cont) || cont->ne[2] != 1 || cont->ne[3] != 1 ||
            !ggml_cuda_fuse_uses1(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * out_view = cont->src[0];
    if (!out_view || out_view->type != GGML_TYPE_F32 || out_view->ne[3] != 1 ||
            out_view->nb[0] != sizeof(float) || out_view->nb[1] != (size_t) out_view->ne[0] * sizeof(float) ||
            out_view->nb[2] % sizeof(float) != 0 ||
            out_view->ne[0] * out_view->ne[1] != cont->ne[0] || out_view->ne[2] != cont->ne[1]) {
        return 0;
    }
    const int64_t V = out_view->ne[0];
    const int64_t H = out_view->ne[1];
    const int64_t T = out_view->ne[2];
    if (V != 32 && V != 64 && V != 128) {
        return 0;
    }

    const int j1 = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j1 >= n || !ggml_cuda_fuse_unary(cgraph->nodes[j1], GGML_UNARY_OP_SILU) ||
            (cgraph->nodes[j1]->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(cgraph, j1)) {
        return 0;
    }
    const ggml_tensor * silu = cgraph->nodes[j1];
    const ggml_tensor * gate = silu->src[0];
    if (!gate || gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) || !ggml_are_same_shape(gate, cont)) {
        return 0;
    }

    const int j2 = ggml_cuda_fuse_next(cgraph, j1 + 1);
    if (j2 >= n || cgraph->nodes[j2]->op != GGML_OP_MUL ||
            (cgraph->nodes[j2]->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(cgraph, j2)) {
        return 0;
    }
    const ggml_tensor * mul1 = cgraph->nodes[j2];
    if (!((mul1->src[0] == cont && mul1->src[1] == silu) || (mul1->src[0] == silu && mul1->src[1] == cont))) {
        return 0;
    }

    const int j3 = ggml_cuda_fuse_next(cgraph, j2 + 1);
    if (j3 >= n || cgraph->nodes[j3]->op != GGML_OP_RMS_NORM ||
            (cgraph->nodes[j3]->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(cgraph, j3)) {
        return 0;
    }
    const ggml_tensor * rms = cgraph->nodes[j3];
    if (!rms->src[0] || rms->src[0]->op != GGML_OP_RESHAPE || rms->src[0]->src[0] != mul1 ||
            rms->ne[0] != V || rms->ne[1] != H || rms->ne[2] != T || rms->ne[3] != 1) {
        return 0;
    }

    const int j4 = ggml_cuda_fuse_next(cgraph, j3 + 1);
    if (j4 >= n || cgraph->nodes[j4]->op != GGML_OP_MUL) {
        return 0;
    }
    ggml_tensor * mul2 = cgraph->nodes[j4];
    if (mul2->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul2) || !ggml_are_same_shape(mul2, cont)) {
        return 0;
    }
    const ggml_tensor * a = mul2->src[0];
    const ggml_tensor * b = mul2->src[1];
    const ggml_tensor * norm_w = nullptr;
    if (a && a->op == GGML_OP_RESHAPE && a->src[0] == rms) {
        norm_w = b;
    } else if (b && b->op == GGML_OP_RESHAPE && b->src[0] == rms) {
        norm_w = a;
    } else {
        return 0;
    }
    if (!norm_w || norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
            norm_w->ne[0] != V * H || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cuda_fuse_views_belong(cgraph, i, j4, { cont, silu, mul1, rms })) {
        return 0;
    }
    if (!ggml_cuda_fuse_disjoint(mul2, out_view) || !ggml_cuda_fuse_disjoint(mul2, norm_w) ||
            (mul2->data != gate->data && !ggml_cuda_fuse_disjoint(mul2, gate))) {
        return 0;
    }

    const float eps = ggml_cuda_fuse_param_f32(rms, 0);
    ggml_cuda_gdp_out_gate_rms_norm(*cuda_ctx, out_view, gate, norm_w, mul2, eps);
    return j4 - i;
}

static int ggml_cuda_try_fuse_qsa_score(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_QSA_SCORE", false);
    ggml_tensor * mm = cgraph->nodes[i];
    const ggml_tensor * k = mm->src[0];
    const ggml_tensor * q = mm->src[1];
    if (disabled || mm->op != GGML_OP_MUL_MAT || k->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || k->ne[0] != 128 || !ggml_cuda_fuse_uses1(cgraph, i) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    // ggml_cuda_mul_mat's route to mul_mat_vec_f
    const int cc        = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(k->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(k) != ggml_backend_buffer_get_alloc_size(k->buffer, k) && k->view_src;
    if (ggml_cuda_op_mul_mat_use_fwht(mm)) {
        return 0;
    }
    // vec: the decode kernel (bit-identical to mul_mat_vec_f); otherwise prefill widths take the wide kernel
    const bool vec = !bad_padding_clear && ggml_cuda_should_use_mmvf(k->type, cc, warp_size, k->ne, k->nb, q->ne[1]);
    if (!vec && q->ne[1] < 64) {
        return 0;
    }
    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * hs = cgraph->nodes[j];
    const ggml_tensor * x = hs->src[0];
    if (hs->op != GGML_OP_QSA_HEAD_SUM || x->op != GGML_OP_RESHAPE || x->src[0] != mm) {
        return 0;
    }
    // the reshape is the only reader of the MUL_MAT and only the head sum reads it
    for (int u = i + 1; u < j; ++u) {
        const ggml_tensor * v = cgraph->nodes[u];
        if (v != x && ggml_cuda_fuse_root(v) == mm) {
            return 0;
        }
        if (v == x && !ggml_cuda_fuse_uses1(cgraph, u)) {
            return 0;
        }
    }
    // the fused kernel writes the head sum while it reads the keys, queries and bias: the allocator may have put the
    // head sum's output over a buffer the unfused graph had finished with (the queries). At prefill widths the kernel
    // then writes into the MUL_MAT's own (larger, dead) scores buffer and the head sum is copied out.
    const ggml_tensor * bias = hs->src[1];
    const bool clash = !ggml_cuda_fuse_disjoint(hs, k) || !ggml_cuda_fuse_disjoint(hs, q) || (bias && !ggml_cuda_fuse_disjoint(hs, bias));
    if (vec) {
        if (clash || !ggml_cuda_qsa_score_fused(*cuda_ctx, mm, hs)) {
            return 0;
        }
        return j - i;
    }
    float * scratch = nullptr;
    if (clash) {
        if (!ggml_is_contiguous(hs) || ggml_nbytes(mm) < ggml_nbytes(hs) || !ggml_cuda_fuse_disjoint(mm, k) ||
                !ggml_cuda_fuse_disjoint(mm, q) || (bias && !ggml_cuda_fuse_disjoint(mm, bias))) {
            return 0;
        }
        scratch = (float *) mm->data;
    }
    if (!ggml_cuda_qsa_score_fused_wide(*cuda_ctx, mm, hs, scratch)) {
        return 0;
    }
    if (scratch != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(hs->data, scratch, ggml_nbytes(hs), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    }
    return j - i;
}

// halo-hybrid: qwen4exp's gated attention at prefill: FLASH_ATTN_EXT -> RESHAPE ; SIGMOID(gate) ; MUL(attn, sig) as the
//     QSA attention kernel with the gate in its epilogue (fattn-wmma-gqa.cu), plus the f16 copy the output projection's
//     WMMA pre-pass would make. The attention output is not written. GGML_CUDA_NO_FA_GATE_FUSE=1 disables.
static int ggml_cuda_try_fuse_fa_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = ggml_env_flag("GGML_CUDA_NO_FA_GATE_FUSE", false);
    const int n = cgraph->n_nodes;
    ggml_tensor * fa = cgraph->nodes[i];
    if (off || (fa->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(cgraph, i)) {
        return 0;
    }
    int j = ggml_cuda_fuse_next(cgraph, i + 1);
    // qwen4exp builds the gate's CONT (of a strided view of the Q projection) right here: read the view instead
    const ggml_tensor * cont = nullptr;
    if (j < n && cgraph->nodes[j]->op == GGML_OP_CONT && ggml_cuda_fuse_uses1(cgraph, j)) {
        cont = cgraph->nodes[j];
        j = ggml_cuda_fuse_next(cgraph, j + 1);
    }
    if (j >= n || !ggml_cuda_fuse_unary(cgraph->nodes[j], GGML_UNARY_OP_SIGMOID) || !ggml_cuda_fuse_uses1(cgraph, j) ||
            (cont && cgraph->nodes[j]->src[0] != cont)) {
        return 0;
    }
    const ggml_tensor * gate = cont ? cont->src[0] : cgraph->nodes[j]->src[0];
    const int l = ggml_cuda_fuse_next(cgraph, j + 1);
    if (l >= n || cgraph->nodes[l]->op != GGML_OP_MUL) {
        return 0;
    }
    ggml_tensor * out = cgraph->nodes[l];
    const ggml_tensor * a = out->src[0] == cgraph->nodes[j] ? out->src[1] : (out->src[1] == cgraph->nodes[j] ? out->src[0] : nullptr);
    if (a == nullptr || ggml_cuda_fuse_root(a) != fa || a->data != fa->data || !ggml_is_contiguous(a)) {
        return 0;
    }
    // the views in between: of the attention output, of the gate's source, or of a leaf (a weight reshape the builder
    // expanded here for the next mix)
    for (int q = i + 1; q < l; ++q) {
        const ggml_tensor * t = cgraph->nodes[q];
        if (ggml_cuda_fuse_is_view(t) && ggml_cuda_fuse_root(t) != fa && ggml_cuda_fuse_root(t) != ggml_cuda_fuse_root(gate) &&
                ggml_cuda_fuse_root(t)->op != GGML_OP_NONE) {
            return 0;
        }
    }
    // the reshape of the attention output is read by the MUL alone
    for (int q = i + 1; q < l; ++q) {
        if (cgraph->nodes[q] == a && !ggml_cuda_fuse_uses1(cgraph, q)) {
            return 0;
        }
    }
    for (int s = 0; s < 4; ++s) {
        if (!ggml_cuda_fuse_disjoint(out, fa->src[s])) {
            return 0;
        }
    }
    // the gate may be the MUL's own memory (in place through the SIGMOID): each element is read, then written, by one thread
    if (!ggml_cuda_fuse_disjoint(out, gate) && !(out->data == gate->data && ggml_is_contiguous(gate) && gate->nb[1] == out->nb[1])) {
        return 0;
    }
    half * d16 = nullptr;
    const int m = ggml_cuda_fuse_next(cgraph, l + 1);
    if (m < n && cgraph->nodes[m]->op == GGML_OP_MUL_MAT && ggml_cuda_fuse_root(cgraph->nodes[m]->src[1]) == out &&
            cgraph->nodes[m]->src[1]->data == out->data && ggml_cuda_fuse_uses1(cgraph, l) &&
            ggml_cuda_mul_mat_q_wmma_prepass(*cuda_ctx, cgraph->nodes[m]->src[0], cgraph->nodes[m]->src[1])) {
        d16 = ggml_cuda_f16_side_reserve(*cuda_ctx, out);
    }
    ggml_cuda_set_device(cuda_ctx->device);
    if (!ggml_cuda_flash_attn_ext_wmma_gqa12_gated(*cuda_ctx, fa, gate, out, d16)) {
        if (d16) {
            cuda_ctx->f16_side_prod = nullptr;   // reserved for nothing
        }
        return 0;
    }
    return l - i;
}

// halo-hybrid: two thin f32 projections of the same activations at prefill widths (qwen4exp ssm_beta and ssm_alpha)
// as one f32 tile launch: one pass over the activations, bit-identical outputs (sgemm-tile.cu). True when node i (and
// the later one, now in ctx.f32_pair_done) was computed here.
static bool ggml_cuda_try_f32_pair(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_F32 || node->src[1]->type != GGML_TYPE_F32 ||
            node->ne[1] <= 16 || !GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        return false;
    }
    // the second may sit a few nodes later (qwen4exp: beta's reshape and sigmoid in between); it runs early, so the
    // nodes between must not touch its inputs or its output, nor read it
    int j = i;
    for (int hop = 0; hop < 4; ++hop) {
        j = ggml_cuda_fuse_next(cgraph, j + 1);
        if (j >= cgraph->n_nodes) {
            return false;
        }
        ggml_tensor * n2 = cgraph->nodes[j];
        if (n2->op != GGML_OP_MUL_MAT || n2->src[1] != node->src[1]) {
            continue;
        }
        if (n2->src[0]->type != GGML_TYPE_F32 || !ggml_cuda_fuse_disjoint(node, n2->src[0]) ||
                !ggml_cuda_fuse_disjoint(node, node->src[1]) || !ggml_cuda_fuse_disjoint(n2, node->src[0]) ||
                !ggml_cuda_fuse_disjoint(n2, node->src[1]) || !ggml_cuda_fuse_disjoint(n2, node)) {
            return false;
        }
        for (int q = i + 1; q < j; ++q) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (!ggml_cuda_fuse_disjoint(t, n2) || !ggml_cuda_fuse_disjoint(t, n2->src[0]) || !ggml_cuda_fuse_disjoint(t, node->src[1])) {
                return false;
            }
            for (int sx = 0; sx < GGML_MAX_SRC && t->src[sx] != nullptr; ++sx) {
                if (!ggml_cuda_fuse_disjoint(n2, t->src[sx])) {
                    return false;
                }
            }
        }
        if (!ggml_cuda_mul_mat_f32_tile_pair(*cuda_ctx, node->src[0], n2->src[0], node->src[1], node, n2)) {
            return false;
        }
        cuda_ctx->f32_pair_done = n2;   // the evaluator skips it when it gets there
        return true;
    }
    return false;
}

// halo-hybrid: qwen4exp's PLE conv (ple-conv.cuh): per tap k CONT(TRANSPOSE(VIEW(p, start k))) * w_k (w_k a CONT of one
//     column of the conv weight), the ADD chain over the taps, SILU and a CONT, as one launch that reads p once
//     (Qwen3.8 at 4096 tokens: ~25 ms of copies and element-wise passes per PLE block -> ~2 ms). Starts at the first tap's
//     CONT; every non-view node up to the final CONT must belong to the pattern and every intermediate have one reader.
//     GGML_CUDA_NO_PLE_CONV=1 disables.
struct ggml_cuda_ple_conv_match {
    const ggml_tensor * p      = nullptr;
    const ggml_tensor * out    = nullptr;   // the final CONT
    int                 n_taps = 0;
    int64_t             start[PLE_CONV_MAX_TAPS] = {};
    const ggml_tensor * wv[PLE_CONV_MAX_TAPS]    = {};   // the weight column view the graph copies
    int                 i_end  = -1;
};

static bool ggml_cuda_ple_conv_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_PLE_CONV", false);
    return disabled;
}

// c = CONT(TRANSPOSE(VIEW(p))) with the view a token window [start, start + T) of every channel row of p
static bool ggml_cuda_ple_conv_shift(const ggml_tensor * c, const ggml_tensor ** p, int64_t * start) {
    if (c->op != GGML_OP_CONT || c->type != GGML_TYPE_F32 || !c->src[0] || c->src[0]->op != GGML_OP_TRANSPOSE) {
        return false;
    }
    const ggml_tensor * v = c->src[0]->src[0];
    if (!v || v->op != GGML_OP_VIEW || !v->src[0]) {
        return false;
    }
    const ggml_tensor * pp = v->src[0];
    if (pp->type != GGML_TYPE_F32 || pp->view_src || !ggml_is_contiguous(pp) || pp->ne[3] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != pp->nb[1] || v->nb[2] != pp->nb[2] || v->ne[1] != pp->ne[1] ||
            v->ne[2] != pp->ne[2] || v->view_offs % sizeof(float) != 0) {
        return false;
    }
    const int64_t st = (int64_t) (v->view_offs / sizeof(float));
    if (st + v->ne[0] > pp->ne[0] || c->ne[0] != v->ne[1] || c->ne[1] != v->ne[0] || c->ne[2] != v->ne[2]) {
        return false;
    }
    *p     = pp;
    *start = st;
    return true;
}

// w = [RESHAPE(]CONT(VIEW(W))[)], the view one column of a weight leaf: returns the view, or nullptr
static const ggml_tensor * ggml_cuda_ple_conv_weight(const ggml_tensor * w, int64_t C) {
    while (w && w->op == GGML_OP_RESHAPE) {
        w = w->src[0];
    }
    if (!w || w->op != GGML_OP_CONT || w->type != GGML_TYPE_F32 || !w->src[0] || w->src[0]->op != GGML_OP_VIEW) {
        return nullptr;
    }
    const ggml_tensor * v = w->src[0];
    if (v->type != GGML_TYPE_F32 || ggml_cuda_fuse_root(v)->op != GGML_OP_NONE || v->ne[0] != 1 || v->ne[1] != C ||
            v->ne[2] != 1 || v->ne[3] != 1) {
        return nullptr;
    }
    return v;
}

// structure only (safe before allocation); uses = false skips the reader counts (graph_optimize)
static bool ggml_cuda_ple_conv_find(const ggml_cgraph * g, int i, ggml_cuda_ple_conv_match & m, bool uses) {
    const ggml_tensor * c0 = g->nodes[i];
    const ggml_tensor * p  = nullptr;
    int64_t st = 0;
    if (!ggml_cuda_ple_conv_shift(c0, &p, &st)) {
        return false;
    }
    const int64_t C = c0->ne[0];
    const ggml_tensor * shift = nullptr;   // the latest tap's shifted copy, waiting for its MUL
    const ggml_tensor * term  = nullptr;   // the latest MUL after the first, waiting for its ADD
    const ggml_tensor * acc   = nullptr;
    const ggml_tensor * silu  = nullptr;
    m = {};
    m.p = p;
    const int jmax = std::min(g->n_nodes, i + 128);
    for (int j = i; j < jmax; ++j) {
        const ggml_tensor * t = g->nodes[j];
        if (ggml_cuda_fuse_is_view(t)) {
            continue;
        }
        bool inner = true;   // an intermediate: one reader, not an output
        if (t->op == GGML_OP_CONT && silu && t->src[0] == silu) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, c0)) {
                return false;
            }
            m.out   = t;
            m.i_end = j;
            inner   = false;
        } else if (t->op == GGML_OP_CONT && ggml_cuda_ple_conv_shift(t, &p, &st)) {
            if (p != m.p || shift || term || silu || !ggml_are_same_shape(t, c0) || m.n_taps >= PLE_CONV_MAX_TAPS ||
                    (m.n_taps > 0 && st < m.start[m.n_taps - 1])) {
                return false;
            }
            shift = t;
            m.start[m.n_taps] = st;
        } else if (t->op == GGML_OP_CONT) {
            // a weight column copy: checked when its MUL reads it
            if (t->src[0] == nullptr || t->src[0]->op != GGML_OP_VIEW || ggml_nelements(t) != C) {
                return false;
            }
        } else if (t->op == GGML_OP_MUL) {
            const ggml_tensor * wv = ggml_cuda_ple_conv_weight(t->src[1], C);
            if (!shift || t->src[0] != shift || !wv || t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, c0)) {
                return false;
            }
            m.wv[m.n_taps++] = wv;
            shift = nullptr;
            if (acc) {
                term = t;
            } else {
                acc = t;
            }
        } else if (t->op == GGML_OP_ADD) {
            if (!term || t->src[0] != acc || t->src[1] != term || t->type != GGML_TYPE_F32) {
                return false;
            }
            acc  = t;
            term = nullptr;
        } else if (ggml_cuda_fuse_unary(t, GGML_UNARY_OP_SILU)) {
            if (!acc || term || shift || silu || t->src[0] != acc) {
                return false;
            }
            silu = t;
        } else {
            return false;
        }
        if (inner && ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || (uses && !ggml_cuda_fuse_uses1(g, j)))) {
            return false;
        }
        if (m.out) {
            return m.n_taps >= 2;
        }
    }
    return false;
}

static int ggml_cuda_try_fuse_ple_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_ple_conv_disabled()) {
        return 0;
    }
    ggml_cuda_ple_conv_match m;
    if (!ggml_cuda_ple_conv_find(cgraph, i, m, /*uses =*/ true)) {
        return 0;
    }
    if (!ggml_cuda_fuse_disjoint(m.out, m.p)) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s overlaps the padded input, unfused path (logged once)\n", __func__, m.out->name);
        }
        return 0;
    }
    ggml_cuda_ple_conv_args a = {};
    a.p      = (const float *) m.p->data;
    a.L      = m.p->ne[0];
    a.p_nb1  = m.p->nb[1];
    a.p_nb2  = m.p->nb[2];
    a.C      = m.out->ne[0];
    a.T      = m.out->ne[1];
    a.S      = m.out->ne[2];
    a.n_taps = m.n_taps;
    for (int k = 0; k < m.n_taps; ++k) {
        a.start[k] = m.start[k];
        a.w[k]     = (const char *) m.wv[k]->data;
        a.w_nb[k]  = m.wv[k]->nb[1];
    }
    a.out = (float *) m.out->data;
    ggml_cuda_op_ple_conv(*cuda_ctx, a);
    return m.i_end - i;
}

// halo-hybrid: qwen4exp's sparse KQ mask (qsa-mask.cuh): FILL(dup(kq_mask), -inf) and FILL(zeros, 0) in either order,
//     SET_ROWS(zeros into the filled mask viewed as [1, n_kv, R, S], top_k) and ADD_inplace(that viewed back, kq_mask),
//     as one launch (Qwen3.8 at 11K: ~1.3 ms of fills, scatter and add per layer and ubatch). The filled mask's memory
//     is the output, so later readers of any view of it see the same bytes; only the zeros are never written.
//     GGML_CUDA_NO_QSA_MASK=1 disables.
struct ggml_cuda_qsa_mask_match {
    const ggml_tensor * mask   = nullptr;   // kq_mask
    const ggml_tensor * filled = nullptr;   // FILL(-inf), the output's memory
    const ggml_tensor * zeros  = nullptr;   // FILL(0)
    const ggml_tensor * rows   = nullptr;   // SET_ROWS
    const ggml_tensor * idx    = nullptr;   // SET_ROWS's index view
    const ggml_tensor * out    = nullptr;   // the ADD
    int                 i_end  = -1;
};

static bool ggml_cuda_qsa_mask_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_QSA_MASK", false);
    return disabled;
}

// structure only (safe before allocation)
static bool ggml_cuda_qsa_mask_find(const ggml_cgraph * g, int i, ggml_cuda_qsa_mask_match & m) {
    if (g->nodes[i]->op != GGML_OP_FILL) {
        return false;
    }
    m = {};
    const int jmax = std::min(g->n_nodes, i + 16);
    for (int j = i; j < jmax; ++j) {
        const ggml_tensor * t = g->nodes[j];
        if (ggml_cuda_fuse_is_view(t)) {
            continue;
        }
        if (t->op == GGML_OP_FILL) {
            const float v = ggml_cuda_fuse_param_f32(t, 0);
            if (t->type == GGML_TYPE_F32 && v == 0.0f && !std::signbit(v) && !m.zeros && ggml_is_contiguous(t)) {
                // never written by the fused kernel: one reader (the SET_ROWS), not an output
                if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(g, j)) {
                    return false;
                }
                m.zeros = t;
            } else if (t->type == GGML_TYPE_F16 && std::isinf(v) && v < 0.0f && !m.filled && t->src[0] &&
                    t->src[0]->type == GGML_TYPE_F16 && ggml_are_same_layout(t, t->src[0]) && t->ne[2] == 1) {
                m.filled = t;
                m.mask   = t->src[0];
            } else {
                return false;
            }
        } else if (t->op == GGML_OP_SET_ROWS) {
            const ggml_tensor * b = t->src[0];
            const ggml_tensor * c = t->src[1];
            const ggml_tensor * a = t->src[2];
            const ggml_tensor * M = m.filled;
            if (!m.zeros || !M || m.rows || b != m.zeros || !a || ggml_cuda_fuse_root(a) != M || t->type != GGML_TYPE_F16) {
                return false;
            }
            // a: the filled mask as one-element rows [1, n_kv, R, S]
            if (a->ne[0] != 1 || a->ne[1] != M->ne[0] || a->ne[2] != M->ne[1] || a->ne[3] != M->ne[3] ||
                    a->nb[1] != M->nb[0] || a->nb[2] != M->nb[1] || a->nb[3] != M->nb[3] || a->view_offs != 0) {
                return false;
            }
            if ((c->type != GGML_TYPE_I32 && c->type != GGML_TYPE_I64) || c->nb[0] != ggml_type_size(c->type) ||
                    c->ne[0] != b->ne[1] || c->ne[3] != 1) {
                return false;
            }
            m.rows = t;
            m.idx  = c;
        } else if (t->op == GGML_OP_ADD) {
            const ggml_tensor * M = m.filled;
            if (!m.rows || t->type != GGML_TYPE_F16 || !t->src[0] || t->src[0]->src[0] != m.rows ||
                    ggml_cuda_fuse_root(t) != M || t->src[1] != m.mask || t->view_offs != 0 ||
                    !ggml_are_same_shape(t, M) || t->nb[1] != M->nb[1] || t->nb[3] != M->nb[3]) {
                return false;
            }
            m.out   = t;
            m.i_end = j;
            return ggml_cuda_fuse_views_belong(g, i, j, { M, ggml_cuda_fuse_root(m.idx) });
        } else {
            return false;
        }
    }
    return false;
}

// halo-hybrid: leave the sparse mask unwritten when its one reader is a FLASH_ATTN_EXT the RDNA3/4 QSA kernel runs:
//     the key lists and each row's mask values at their cells are built here, while the top-k indices and kq_mask are
//     still live (qsa-mask.cuh ggml_cuda_qsa_mask_lists), and that attention launch reads them instead of compacting
//     the mask. One sequence. At 128K a mask is 1 GiB per layer and ubatch. GGML_CUDA_NO_QSA_MASK_LISTS=1 writes it.
//     Uses persistent per-slot device buffers (VMM-safe and capture-safe).
static const ggml_tensor * ggml_cuda_qsa_mask_skip_fa(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * g,
        const ggml_cuda_qsa_mask_match & m) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_QSA_MASK_LISTS", false);
    const ggml_tensor * M = m.filled;
    if (disabled || M->ne[3] != 1 || M->ne[2] != 1 || m.idx->ne[2] != 1 || (M->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (m.out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    const ggml_tensor * fa = nullptr;
    for (int p = m.i_end + 1; p < g->n_nodes; ++p) {
        const ggml_tensor * node = g->nodes[p];
        if (ggml_cuda_fuse_is_view(node)) {
            if (ggml_cuda_fuse_root(node) == M && (node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return nullptr;
            }
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            if (ggml_cuda_fuse_root(node->src[s]) != M) {
                continue;
            }
            const ggml_tensor * t = node->src[s];
            if (node->op != GGML_OP_FLASH_ATTN_EXT || s != 3 || fa != nullptr || t->data != M->data ||
                    t->ne[0] != M->ne[0] || t->ne[1] != M->ne[1] || t->nb[1] != M->nb[1]) {
                return nullptr;
            }
            fa = node;
        }
    }
    if (fa == nullptr || !ggml_cuda_flash_attn_ext_wmma_gqa12_fits(*cuda_ctx, fa) ||
            ggml_cuda_qsa_mask_lists_smem(M->ne[0], m.idx->ne[0], 4) > 60*1024) {
        return nullptr;
    }
    return fa;
}

static bool ggml_cuda_qsa_mask_skip_reserve(ggml_backend_cuda_context * cuda_ctx,
        ggml_backend_cuda_context::qsa_mask_skip_entry & e, size_t need) {
    if (e.buf_cap >= need) {
        return true;
    }
    cudaStream_t stream = cuda_ctx->stream();
    if (ggml_cuda_stream_is_capturing(stream)) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    if (e.buf != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(e.buf));
        e.buf     = nullptr;
        e.buf_cap = 0;
    }
    if (cudaMalloc(&e.buf, need) != cudaSuccess) {
        (void) cudaGetLastError();
        e.buf     = nullptr;
        e.buf_cap = 0;
        return false;
    }
    e.buf_cap = need;
    return true;
}

static int ggml_cuda_try_fuse_qsa_mask(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_qsa_mask_disabled()) {
        return 0;
    }
    ggml_cuda_qsa_mask_match m;
    if (!ggml_cuda_qsa_mask_find(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * M = m.filled;
    if (M->ne[0] > ggml_cuda_qsa_mask_max_kv() || M->ne[3] > 65535 || !ggml_cuda_fuse_disjoint(M, m.mask) ||
            !ggml_cuda_fuse_disjoint(M, ggml_cuda_fuse_root(m.idx))) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s too wide or overlapping its inputs, unfused path (logged once)\n", __func__, m.out->name);
        }
        return 0;
    }
    ggml_cuda_qsa_mask_args a = {};
    a.mask    = (const half *) m.mask->data;
    a.out     = (half *) M->data;
    a.n_kv    = M->ne[0];
    a.R       = M->ne[1];
    a.S       = M->ne[3];
    a.nb1     = M->nb[1];
    a.nb3     = M->nb[3];
    a.idx     = (const char *) m.idx->data;
    a.idx_i64 = m.idx->type == GGML_TYPE_I64;
    a.n_top   = m.idx->ne[0];
    a.idx_ne1 = m.idx->ne[1];
    a.idx_ne2 = m.idx->ne[2];
    a.idx_nb1 = m.idx->nb[1];
    a.idx_nb2 = m.idx->nb[2];
    if (const ggml_tensor * fa = ggml_cuda_qsa_mask_skip_fa(cuda_ctx, cgraph, m)) {
        ggml_backend_cuda_context::qsa_mask_skip_entry * e = nullptr;
        for (auto & slot : cuda_ctx->qsa_mask_skip) {
            if (slot.mask == nullptr) {
                e = &slot;
                break;
            }
        }
        if (e != nullptr) {
            // the attention launch's list geometry (fattn-wmma-gqa.cu): groups of 4 queries, cap = min(4*n_kv_max, n_kv)
            const int G      = 4;
            const int cap    = (int) std::min<int64_t>(int64_t(G) * ggml_get_op_params_i32(fa, 4), fa->src[1]->ne[1]);
            const int groups = (int) ((M->ne[1] + G - 1) / G);
            const size_t n_list = GGML_PAD(size_t(groups) * (cap + 1) * sizeof(int32_t), 256);
            const size_t n_vals = size_t(groups) * cap * G * sizeof(half);
            if (ggml_cuda_qsa_mask_skip_reserve(cuda_ctx, *e, n_list + n_vals)) {
                e->mask   = M->data;
                e->lists  = (int32_t *) e->buf;
                e->vals   = (half *) ((char *) e->buf + n_list);
                e->cap    = cap;
                e->groups = groups;
                ggml_cuda_qsa_mask_lists(a, e->lists, e->vals, cap, G, cuda_ctx->stream());
                return m.i_end - i;
            }
        }
    }
    ggml_cuda_op_qsa_mask(*cuda_ctx, a);
    return m.i_end - i;
}



static bool hy4_rope_node_ok(const ggml_tensor * rope) {
    if (!rope || rope->op != GGML_OP_ROPE || rope->type != GGML_TYPE_F32 || rope->ne[3] != 1 ||
            !rope->src[0] || !rope->src[1] || rope->src[1]->type != GGML_TYPE_I32 || rope->src[2] != nullptr) {
        return false;
    }
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_offs = ((const int32_t *) rope->op_params)[3];
    return n_dims == rope->ne[0] && n_offs == 0 && (n_dims % 2 == 0) && mode != GGML_ROPE_TYPE_VISION;
}

// Match either ROPE directly or hy_v4_flash_rope_to_neox (CONT -> RESHAPE(2,n_rot/2) -> PERMUTE(1,0,2,3) -> CONT -> RESHAPE -> ROPE).
// Returns the pre-reorder input tensor and sets neox_reorder and i_rope; nullptr on mismatch.
static const ggml_tensor * hy4_match_rope_prefix(const ggml_cgraph * cgraph, int idx, bool & neox_reorder, int & i_rope) {
    const int n = cgraph->n_nodes;
    if (idx >= n) {
        return nullptr;
    }
    const ggml_tensor * t = cgraph->nodes[idx];
    if (t->op == GGML_OP_ROPE) {
        neox_reorder = false;
        i_rope = idx;
        return t->src[0];
    }
    if (t->op != GGML_OP_CONT || !ggml_cuda_fuse_uses1(cgraph, idx) || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    const int i2 = ggml_cuda_fuse_next(cgraph, idx + 1);
    if (i2 >= n || cgraph->nodes[i2]->op != GGML_OP_CONT || !ggml_cuda_fuse_uses1(cgraph, i2) ||
            (cgraph->nodes[i2]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return nullptr;
    }
    const ggml_tensor * c2 = cgraph->nodes[i2];
    const ggml_tensor * p  = c2->src[0];
    if (!p || p->op != GGML_OP_PERMUTE) {
        return nullptr;
    }
    const int32_t * ax = (const int32_t *) p->op_params;
    if (ax[0] != 1 || ax[1] != 0 || ax[2] != 2 || ax[3] != 3) {
        return nullptr;
    }
    const ggml_tensor * r = p->src[0];
    if (!r || r->op != GGML_OP_RESHAPE || r->src[0] != t || r->ne[0] != 2 || r->ne[1] * 2 != t->ne[0]) {
        return nullptr;
    }
    const int ir = ggml_cuda_fuse_next(cgraph, i2 + 1);
    if (ir >= n || cgraph->nodes[ir]->op != GGML_OP_ROPE || ggml_cuda_fuse_root(cgraph->nodes[ir]->src[0]) != c2 ||
            cgraph->nodes[ir]->ne[0] != t->ne[0]) {
        return nullptr;
    }
    for (int q = idx + 1; q < ir; ++q) {
        const ggml_tensor * v = cgraph->nodes[q];
        if (ggml_cuda_fuse_is_view(v) && (ggml_cuda_fuse_root(v) == t || ggml_cuda_fuse_root(v) == c2) &&
                !ggml_cuda_fuse_uses1(cgraph, q)) {
            return nullptr;
        }
    }
    neox_reorder = true;
    i_rope = ir;
    return t->src[0];
}

// 1. MLA KV prep: RMS_NORM(kv_cmpr) -> MUL(w_kv) -> [neox reorder] -> ROPE(k_pe) -> CONCAT -> [HY4_KV_STORE] + [SET_ROWS]
static int ggml_cuda_try_fuse_hy4_mla_kv_prep(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    ggml_tensor * rms = cgraph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 ||
            rms->ne[0] != 512 || rms->ne[1] < 1 || rms->ne[1] > 8192 || rms->ne[2] != 1 || rms->ne[3] != 1 ||
            !ggml_cuda_fuse_uses1(cgraph, i) || (rms->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * kv_view = rms->src[0];
    if (!kv_view || kv_view->op != GGML_OP_VIEW || kv_view->view_offs != 0 || !kv_view->view_src) {
        return 0;
    }
    const ggml_tensor * kv_src = kv_view->view_src;
    if (kv_src->type != GGML_TYPE_F32 || kv_src->nb[0] != sizeof(float) ||
            kv_src->ne[1] != rms->ne[1] || kv_src->ne[2] != 1 || kv_src->ne[3] != 1) {
        return 0;
    }
    const int i_mul = ggml_cuda_fuse_next(cgraph, i + 1);
    if (i_mul >= n || cgraph->nodes[i_mul]->op != GGML_OP_MUL ||
            !ggml_cuda_fuse_uses1(cgraph, i_mul) || (cgraph->nodes[i_mul]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * mul  = cgraph->nodes[i_mul];
    const ggml_tensor * w_kv = mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    if (!w_kv || w_kv->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_kv) ||
            w_kv->ne[0] != 512 || ggml_nrows(w_kv) != 1 || ((uintptr_t) w_kv->data) % 16 != 0) {
        return 0;
    }
    const int i_r0 = ggml_cuda_fuse_next(cgraph, i_mul + 1);
    bool neox_reorder = false;
    int i_rope = -1;
    const ggml_tensor * kpe_view = hy4_match_rope_prefix(cgraph, i_r0, neox_reorder, i_rope);
    if (!kpe_view || !hy4_rope_node_ok(cgraph->nodes[i_rope]) ||
            !ggml_cuda_fuse_uses1(cgraph, i_rope) || (cgraph->nodes[i_rope]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * rope = cgraph->nodes[i_rope];
    const int64_t n_rot = rope->ne[0];
    if (n_rot <= 0 || n_rot > 128 || kv_src->ne[0] != 512 + n_rot ||
            kpe_view->op != GGML_OP_VIEW || kpe_view->view_src != kv_src ||
            kpe_view->view_offs != 512 * sizeof(float) || kpe_view->ne[0] != n_rot ||
            kpe_view->ne[1] != 1 || kpe_view->ne[2] != rms->ne[1] ||
            kpe_view->nb[0] != sizeof(float) || kpe_view->nb[2] != kv_src->nb[1]) {
        return 0;
    }
    const int i_cat = ggml_cuda_fuse_next(cgraph, i_rope + 1);
    if (i_cat >= n || cgraph->nodes[i_cat]->op != GGML_OP_CONCAT || (cgraph->nodes[i_cat]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * cat = cgraph->nodes[i_cat];
    if (ggml_get_op_params_i32(cat, 0) != 0 || ggml_cuda_fuse_root(cat->src[0]) != mul || cat->src[1] != rope ||
            cat->ne[0] != 512 + n_rot || cat->ne[1] != 1 || cat->ne[2] != rms->ne[1]) {
        return 0;
    }
    // check consumers of cat: [HY4_KV_STORE] and/or [SET_ROWS]
    const int j1 = ggml_cuda_fuse_next(cgraph, i_cat + 1);
    if (j1 >= n) {
        return 0;
    }
    const ggml_tensor * kv_store = nullptr;
    const ggml_tensor * set_rows = nullptr;
    int last = -1;
    if (cgraph->nodes[j1]->op == GGML_OP_HY4_KV_STORE && ggml_cuda_fuse_root(cgraph->nodes[j1]->src[0]) == cat) {
        kv_store = cgraph->nodes[j1];
        last = j1;
        const int j2 = ggml_cuda_fuse_next(cgraph, j1 + 1);
        if (j2 < n && cgraph->nodes[j2]->op == GGML_OP_SET_ROWS && ggml_cuda_fuse_root(cgraph->nodes[j2]->src[0]) == cat) {
            set_rows = cgraph->nodes[j2];
            last = j2;
        }
    } else if (cgraph->nodes[j1]->op == GGML_OP_SET_ROWS && ggml_cuda_fuse_root(cgraph->nodes[j1]->src[0]) == cat) {
        set_rows = cgraph->nodes[j1];
        last = j1;
    } else {
        return 0;
    }
    // verify cat (and any view of it) has no consumers outside {kv_store, set_rows}
    const int n_cons = (kv_store ? 1 : 0) + (set_rows ? 1 : 0);
    const int cat_uses = ggml_node_get_use_count(cgraph, i_cat);
    if (cat_uses == 1) {
        const ggml_tensor * csrc = kv_store ? kv_store->src[0] : set_rows->src[0];
        if (csrc == cat) {
            if (n_cons != 1) { return 0; }
        } else {
            if (kv_store && set_rows && set_rows->src[0] != csrc) { return 0; }
            int iv = -1;
            for (int q = i_cat + 1; q < j1; ++q) {
                if (cgraph->nodes[q] == csrc) { iv = q; break; }
            }
            if (iv < 0 || ggml_node_get_use_count(cgraph, iv) != n_cons) { return 0; }
        }
    } else if (cat_uses == n_cons) {
        // each consumer reads cat directly or via its own single-use view
        for (int q = i_cat + 1; q < last; ++q) {
            const ggml_tensor * v = cgraph->nodes[q];
            if (ggml_cuda_fuse_is_view(v) && ggml_cuda_fuse_root(v) == cat && !ggml_cuda_fuse_uses1(cgraph, q)) {
                return 0;
            }
        }
    } else {
        return 0;
    }
    if (kv_store) {
        if (kv_store->src[0]->ne[0] != 512 + n_rot || kv_store->src[0]->ne[1] != rms->ne[1] ||
                (kv_store->src[1]->type != GGML_TYPE_I64 && kv_store->src[1]->type != GGML_TYPE_I32) ||
                ggml_get_op_params_i32(kv_store, 4) != GGML_TYPE_F16) {
            return 0;
        }
    }
    if (set_rows) {
        if (set_rows->type != GGML_TYPE_F16 || set_rows->nb[0] != sizeof(half) ||
                set_rows->ne[0] != 512 + n_rot || set_rows->src[1]->type != GGML_TYPE_I64 ||
                !ggml_cuda_fuse_disjoint(set_rows, kv_src) || !ggml_cuda_fuse_disjoint(set_rows, w_kv) ||
                !ggml_cuda_fuse_disjoint(set_rows, rope->src[1]) || !ggml_cuda_fuse_disjoint(set_rows, set_rows->src[1])) {
            return 0;
        }
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    ggml_cuda_op_hy4_mla_kv_prep(*cuda_ctx, kv_src, w_kv, eps, rope, neox_reorder, kv_store, set_rows);
    return last - i;
}

// 1b. MLA query absorption: wk_b * q_nope + [neox reorder] + ROPE(q_pe) -> CONCAT -> direct F16 MLA64 side copy
// (RDNA3.5 prefill; replaces MUL_MAT(wk_b) + q_pe rope + F32 concat + mla_q_to_f16)
static int ggml_cuda_try_fuse_hy4_mla_absorb(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 ||
            cuda_ctx->mla_q16_buf == nullptr || (node->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_cuda_fuse_uses1(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * wk = node->src[0];
    const ggml_tensor * qn = node->src[1];
    if (!wk || !qn || wk->type != GGML_TYPE_Q8_0 || wk->ne[0] != 192 || wk->ne[1] != 512 ||
            wk->ne[3] != 1 || !ggml_is_contiguous(wk)) {
        return 0;
    }
    const int64_t heads = wk->ne[2];
    if (heads != 32 && heads != 64) {
        return 0;
    }
    const int64_t n_tokens = node->ne[1];
    if (node->ne[0] != 512 || node->ne[2] != heads || node->ne[3] != 1 ||
            qn->type != GGML_TYPE_F32 || qn->ne[0] != 192 || qn->ne[1] != n_tokens ||
            qn->ne[2] != heads || qn->ne[3] != 1 || qn->nb[0] != sizeof(float) ||
            qn->nb[2] != (int64_t) 256*sizeof(float) || qn->nb[1] != heads*256*sizeof(float) ||
            ((uintptr_t) qn->data) % 16 != 0) {
        return 0;
    }
    if (n_tokens < 32) {
        return 0;
    }
    const int64_t nelem = n_tokens * heads * 576;
    if (nelem > (int64_t) cuda_ctx->mla_q16_cap) {
        return 0;
    }

    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    bool neox_reorder = false;
    int i_rope = -1;
    const ggml_tensor * qpe = hy4_match_rope_prefix(cgraph, j, neox_reorder, i_rope);
    if (!qpe || i_rope < 0 || i_rope >= n) {
        return 0;
    }
    const ggml_tensor * rope = cgraph->nodes[i_rope];
    if (!hy4_rope_node_ok(rope) || !ggml_cuda_fuse_uses1(cgraph, i_rope) ||
            (rope->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            qpe->type != GGML_TYPE_F32 || qpe->nb[0] != sizeof(float) ||
            qpe->ne[0] != rope->ne[0] || qpe->ne[1] != heads || qpe->ne[2] != n_tokens || qpe->ne[3] != 1 ||
            ((uintptr_t) qpe->data) % 16 != 0) {
        return 0;
    }
    const int i_cat = ggml_cuda_fuse_next(cgraph, i_rope + 1);
    if (i_cat >= n || cgraph->nodes[i_cat]->op != GGML_OP_CONCAT) {
        return 0;
    }
    ggml_tensor * cat = cgraph->nodes[i_cat];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) ||
            cat->ne[0] != 576 || cat->ne[1] != heads || cat->ne[2] != n_tokens || cat->ne[3] != 1 ||
            ggml_cuda_fuse_root(cat->src[0]) != node || cat->src[1] != rope ||
            !ggml_cuda_fuse_uses1(cgraph, i_cat) || (cat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    bool consumer_ok = false;
    for (int q = i_cat + 1; q < n && q <= i_cat + 256; ++q) {
        const ggml_tensor * t = cgraph->nodes[q];
        if (t->op == GGML_OP_FLASH_ATTN_EXT && ggml_cuda_fuse_root(t->src[0]) == cat &&
                t->src[0]->data == cat->data && ggml_cuda_flash_attn_ext_mla64_fits(*cuda_ctx, t)) {
            const ggml_tensor * qf = t->src[0];
            if (qf->nb[2] != (int64_t) 576*sizeof(float) || qf->nb[1] != heads*576*sizeof(float)) {
                return 0;
            }
            bool views_ok = true;
            for (int u = i_cat + 1; u < q; ++u) {
                const ggml_tensor * v = cgraph->nodes[u];
                if (ggml_cuda_fuse_is_view(v) && ggml_cuda_fuse_root(v) == cat && !ggml_cuda_fuse_uses1(cgraph, u)) {
                    views_ok = false;
                    break;
                }
            }
            consumer_ok = views_ok;
            break;
        }
    }
    if (!consumer_ok) {
        return 0;
    }
    ggml_cuda_op_hy4_mla_absorb(*cuda_ctx, wk, qn, qpe, rope, neox_reorder, cuda_ctx->mla_q16_buf);
    cuda_ctx->mla_q16_src   = cat->data;
    cuda_ctx->mla_q16_nelem = nelem;
    return i_cat - i;
}

// Hy4 attention tail at prefill widths: MUL_MAT(wv_b, permute(FA)) -> PERMUTE -> CONT -> MUL(attn, sigmoid(gate))
// as one kernel writing the gated binary16 copy that wo's WMMA pre-pass reads (the F32 CONCAT/MUL writes are skipped).
struct ggml_cuda_hy4_attn_tail_match {
    int i = -1, j = -1, s = -1, l = -1, m = -1, i_gate = -1;
    const ggml_tensor * wv = nullptr;
    const ggml_tensor * fa = nullptr;
    const ggml_tensor * cont = nullptr;
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * out = nullptr;
    const ggml_tensor * wo = nullptr;
};

static bool ggml_cuda_hy4_attn_tail_find(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i,
        ggml_cuda_hy4_attn_tail_match & m) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || (node->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_contiguous(node) || !ggml_cuda_fuse_uses1(cgraph, i)) {
        return false;
    }
    const ggml_tensor * wv = node->src[0];
    const ggml_tensor * b  = node->src[1];
    if (!wv || !b || wv->type != GGML_TYPE_Q8_0 || wv->ne[0] != 512 || wv->ne[1] != 256 || wv->ne[3] != 1 ||
            !ggml_is_contiguous(wv) || (wv->ne[2] != 32 && wv->ne[2] != 64) || b->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t heads    = wv->ne[2];
    const int64_t n_tokens = node->ne[1];
    if (n_tokens < 64 || node->ne[0] != 256 || node->ne[2] != heads || node->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * fa = ggml_cuda_fuse_root(b);
    if (!fa || fa->op != GGML_OP_FLASH_ATTN_EXT || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa) ||
            b->data != fa->data || b->view_offs != 0 || b->ne[0] != 512 || b->ne[1] != n_tokens || b->ne[2] != heads ||
            fa->ne[0] != 512 || fa->ne[1] != heads || fa->ne[2] != n_tokens || fa->ne[3] != 1 ||
            fa->nb[0] != sizeof(float) || fa->nb[1] != 512*sizeof(float) || fa->nb[2] != heads*512*sizeof(float)) {
        return false;
    }
    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= n || cgraph->nodes[j]->op != GGML_OP_CONT) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[j];
    const ggml_tensor * pv = cont->src[0];
    if (!pv || pv->op != GGML_OP_PERMUTE || pv->src[0] != node || cont->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(cont) || !ggml_cuda_fuse_uses1(cgraph, j) ||
            (cont->flags & GGML_TENSOR_FLAG_OUTPUT) || cont->ne[0] != 256 || cont->ne[1] != heads ||
            cont->ne[2] != n_tokens || cont->ne[3] != 1) {
        return false;
    }
    const int32_t * ax = (const int32_t *) pv->op_params;
    if (ax[0] != 0 || ax[1] != 2 || ax[2] != 1 || ax[3] != 3) {
        return false;
    }
    const int s = ggml_cuda_fuse_next(cgraph, j + 1);
    if (s >= n || cgraph->nodes[s]->op != GGML_OP_UNARY ||
            ggml_get_unary_op(cgraph->nodes[s]) != GGML_UNARY_OP_SIGMOID ||
            !ggml_cuda_fuse_uses1(cgraph, s) || (cgraph->nodes[s]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * gate_sig = cgraph->nodes[s];
    const ggml_tensor * gate = gate_sig->src[0];
    if (!gate || gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) ||
            gate->ne[0] != heads*256 || gate->ne[1] != n_tokens || gate->ne[2] != 1 || gate->ne[3] != 1 ||
            ((uintptr_t) gate->data) % 16 != 0) {
        return false;
    }
    int i_gate = -1;
    for (int q = 0; q < i; ++q) {
        if (cgraph->nodes[q] == gate) { i_gate = q; break; }
    }
    if (i_gate < 0) {
        return false;
    }
    const int l = ggml_cuda_fuse_next(cgraph, s + 1);
    if (l >= n || cgraph->nodes[l]->op != GGML_OP_MUL) {
        return false;
    }
    ggml_tensor * out = cgraph->nodes[l];
    bool attn_ok = false;
    bool gate_ok = false;
    for (int z = 0; z < 2; ++z) {
        const ggml_tensor * x = out->src[z];
        if (x && ggml_cuda_fuse_root(x) == cont && x->data == cont->data) {
            attn_ok = true;
        }
        if (x == gate_sig) {
            gate_ok = true;
        }
    }
    if (!attn_ok || !gate_ok || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            out->ne[0] != heads*256 || out->ne[1] != n_tokens || out->ne[2] != 1 || out->ne[3] != 1 ||
            (out->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(cgraph, l)) {
        return false;
    }
    for (int q = i + 1; q < l; ++q) {
        const ggml_tensor * t = cgraph->nodes[q];
        if (ggml_cuda_fuse_is_view(t)) {
            const ggml_tensor * r = ggml_cuda_fuse_root(t);
            if ((r == cont || r == fa) && !ggml_cuda_fuse_uses1(cgraph, q)) {
                return false;
            }
        } else if (t != cont && t != gate_sig) {
            return false;
        }
    }
    const int m_i = ggml_cuda_fuse_next(cgraph, l + 1);
    if (m_i >= n || cgraph->nodes[m_i]->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * wo = cgraph->nodes[m_i];
    if (!wo->src[0] || wo->src[0]->type != GGML_TYPE_Q8_0 || wo->src[0]->ne[0] != heads*256 ||
            ggml_cuda_fuse_root(wo->src[1]) != out || wo->src[1]->data != out->data ||
            !ggml_cuda_mul_mat_q_wmma_prepass(*cuda_ctx, wo->src[0], wo->src[1])) {
        return false;
    }
    m.i = i; m.j = j; m.s = s; m.l = l; m.m = m_i; m.i_gate = i_gate;
    m.wv = wv; m.fa = fa; m.cont = cont; m.gate = gate; m.out = out; m.wo = wo;
    return true;
}

// bind the F16 attention side buffer before the FA node executes when the full tail chain matches
static void ggml_cuda_try_enable_hy4_fa16(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = ggml_env_flag("GGML_CUDA_NO_HY4_ATTN_TAIL", false);
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (off || !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return;
    }
    ggml_tensor * fa = cgraph->nodes[i];
    if (fa->op != GGML_OP_FLASH_ATTN_EXT || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa) ||
            (fa->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_cuda_fuse_uses1(cgraph, i) ||
            fa->ne[0] != 512 || (fa->ne[1] != 32 && fa->ne[1] != 64) || fa->ne[2] < 64 || fa->ne[3] != 1 ||
            fa->nb[0] != sizeof(float) || fa->nb[1] != 512*sizeof(float) ||
            fa->nb[2] != fa->ne[1]*512*sizeof(float) ||
            !ggml_cuda_flash_attn_ext_mla64_fits(*cuda_ctx, fa)) {
        return;
    }
    const int wi = ggml_cuda_fuse_next(cgraph, i + 1);
    if (wi >= cgraph->n_nodes || cgraph->nodes[wi]->op != GGML_OP_MUL_MAT) {
        return;
    }
    const ggml_tensor * wv1 = cgraph->nodes[wi]->src[1];
    if (!wv1 || ggml_cuda_fuse_root(wv1) != fa || wv1->data != fa->data) {
        return;
    }
    for (int q = i + 1; q < wi; ++q) {
        const ggml_tensor * v = cgraph->nodes[q];
        if (!ggml_cuda_fuse_is_view(v) || ggml_cuda_fuse_root(v) != fa || !ggml_cuda_fuse_uses1(cgraph, q)) {
            return;
        }
    }
    ggml_cuda_hy4_attn_tail_match m;
    if (!ggml_cuda_hy4_attn_tail_find(cuda_ctx, cgraph, wi, m) || m.fa != fa) {
        return;
    }
    if (ggml_cuda_attn16_reserve(*cuda_ctx, fa) == nullptr) {
        return;
    }
    if (ggml_cuda_tail16_reserve(*cuda_ctx, m.out) == nullptr) {
        return;
    }
    ggml_cuda_attn16_bind(*cuda_ctx, fa);
}

static int ggml_cuda_try_fuse_hy4_attn_tail(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = ggml_env_flag("GGML_CUDA_NO_HY4_ATTN_TAIL", false);
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (off || !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return 0;
    }
    ggml_cuda_hy4_attn_tail_match m;
    if (!ggml_cuda_hy4_attn_tail_find(cuda_ctx, cgraph, i, m)) {
        return 0;
    }
    const bool fa16 = cuda_ctx->attn16_buf != nullptr && cuda_ctx->attn16_src == m.fa->data &&
            cuda_ctx->attn16_nelem == ggml_nelements(m.fa);
    half * d16 = ggml_cuda_tail16_reserve(*cuda_ctx, m.out);
    if (d16 == nullptr) {
        return 0;
    }
    ggml_cuda_op_hy4_attn_tail(*cuda_ctx, m.wv, m.fa, m.gate, fa16 ? cuda_ctx->attn16_buf : nullptr, d16);
    cuda_ctx->attn16_src = nullptr;
    return m.l - i;
}

// 2. MLA Q prep: [neox reorder] -> ROPE(q_pe) -> CONCAT(q_nope_absorbed, q_pe) [+ direct F16 side copy for MLA64]
static int ggml_cuda_try_fuse_hy4_mla_q_prep(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    if (cgraph->nodes[i]->op != GGML_OP_ROPE && cgraph->nodes[i]->op != GGML_OP_CONT) {
        return 0;
    }
    bool neox_reorder = false;
    int i_rope = -1;
    const ggml_tensor * qpe_src = hy4_match_rope_prefix(cgraph, i, neox_reorder, i_rope);
    if (!qpe_src || !hy4_rope_node_ok(cgraph->nodes[i_rope]) ||
            !ggml_cuda_fuse_uses1(cgraph, i_rope) || (cgraph->nodes[i_rope]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * rope = cgraph->nodes[i_rope];
    const int64_t n_rot = rope->ne[0];
    if (n_rot <= 0 || n_rot > 64 || rope->ne[2] < 1 || rope->ne[2] > 8192 ||
            qpe_src->type != GGML_TYPE_F32 || qpe_src->nb[0] != sizeof(float) ||
            qpe_src->ne[0] != n_rot || qpe_src->ne[1] != rope->ne[1] || qpe_src->ne[2] != rope->ne[2] || qpe_src->ne[3] != 1) {
        return 0;
    }
    const int i_cat = ggml_cuda_fuse_next(cgraph, i_rope + 1);
    if (i_cat >= n || cgraph->nodes[i_cat]->op != GGML_OP_CONCAT) {
        return 0;
    }
    ggml_tensor * cat = cgraph->nodes[i_cat];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->src[1] != rope || cat->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(cat) || cat->ne[0] != 512 + n_rot ||
            cat->ne[1] != rope->ne[1] || cat->ne[2] != rope->ne[2] || cat->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * qn = cat->src[0];
    if (!qn || qn->type != GGML_TYPE_F32 || qn->ne[0] != 512 || qn->ne[1] != cat->ne[1] ||
            qn->ne[2] != cat->ne[2] || qn->ne[3] != 1 || qn->nb[0] != sizeof(float) ||
            ((uintptr_t) qn->data) % 16 != 0 || qn->nb[1] % 16 != 0 || qn->nb[2] % 16 != 0 ||
            ((uintptr_t) cat->data) % 16 != 0 || cat->nb[1] % 16 != 0 || cat->nb[2] % 16 != 0) {
        return 0;
    }
    if (!ggml_cuda_fuse_disjoint(cat, qpe_src) || !ggml_cuda_fuse_disjoint(cat, qn) ||
            !ggml_cuda_fuse_disjoint(cat, rope->src[1])) {
        return 0;
    }
    // Check if the sole consumer of cat is a FLASH_ATTN_EXT that takes MLA64: write F16 side buffer directly
    // (skipping mla_q_to_f16 and the F32 Qcur write).
    ggml_tensor * dst_f32 = cat;
    half *        dst_f16 = nullptr;
    const int64_t nelem   = ggml_nelements(cat);
    if (cuda_ctx->mla_q16_buf != nullptr && cat->ne[0] == 576 && (cat->ne[1] == 32 || cat->ne[1] == 64) &&
            nelem <= (int64_t) cuda_ctx->mla_q16_cap &&
            !(cat->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cuda_fuse_uses1(cgraph, i_cat)) {
        for (int q = i_cat + 1; q < n && q <= i_cat + 256; ++q) {
            const ggml_tensor * t = cgraph->nodes[q];
            if (t->op == GGML_OP_FLASH_ATTN_EXT && ggml_cuda_fuse_root(t->src[0]) == cat &&
                    t->src[0]->data == cat->data && ggml_cuda_flash_attn_ext_mla64_fits(*cuda_ctx, t)) {
                bool view_ok = true;
                for (int u = i_cat + 1; u < q; ++u) {
                    const ggml_tensor * v = cgraph->nodes[u];
                    if (ggml_cuda_fuse_is_view(v) && ggml_cuda_fuse_root(v) == cat && !ggml_cuda_fuse_uses1(cgraph, u)) {
                        view_ok = false;
                        break;
                    }
                }
                const ggml_tensor * q = t->src[0];
                const int64_t heads = cat->ne[1];
                if (view_ok && q->nb[2] == (int64_t) 576*sizeof(float) &&
                        q->nb[1] == heads*576*sizeof(float)) {
                    dst_f16 = cuda_ctx->mla_q16_buf;
                    dst_f32 = nullptr;
                    cuda_ctx->mla_q16_src   = cat->data;
                    cuda_ctx->mla_q16_nelem = nelem;
                }
                break;
            }
        }
    }
    ggml_cuda_op_hy4_mla_q_prep(*cuda_ctx, qn, qpe_src, rope, neox_reorder, dst_f32, dst_f16);
    return i_cat - i;
}

// 3. Indexer K prep: RMS_NORM(ik) -> MUL(w) -> MUL_MAT(W_v) + MUL_MAT(W_g) -> CONCAT -> SET_ROWS(k_lid F16)
static int ggml_cuda_try_fuse_hy4_indexer_k_prep(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    ggml_tensor * rms = cgraph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 ||
            rms->ne[0] != 128 || rms->ne[1] < 1 || rms->ne[1] > 8192 || rms->ne[2] != 1 || rms->ne[3] != 1 ||
            !ggml_cuda_fuse_uses1(cgraph, i) || (rms->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * ik = rms->src[0];
    if (!ik || ik->type != GGML_TYPE_F32 || ik->nb[0] != sizeof(float)) {
        return 0;
    }
    const int i_mul = ggml_cuda_fuse_next(cgraph, i + 1);
    if (i_mul >= n || cgraph->nodes[i_mul]->op != GGML_OP_MUL ||
            ggml_node_get_use_count(cgraph, i_mul) != 2 || (cgraph->nodes[i_mul]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * mul     = cgraph->nodes[i_mul];
    const ggml_tensor * w_knorm = mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    if (!w_knorm || w_knorm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_knorm) ||
            w_knorm->ne[0] != 128 || ggml_nrows(w_knorm) != 1 || ((uintptr_t) w_knorm->data) % 16 != 0) {
        return 0;
    }
    const int i_mv = ggml_cuda_fuse_next(cgraph, i_mul + 1);
    const int i_mg = i_mv < n ? ggml_cuda_fuse_next(cgraph, i_mv + 1) : n;
    if (i_mg >= n || cgraph->nodes[i_mv]->op != GGML_OP_MUL_MAT || cgraph->nodes[i_mg]->op != GGML_OP_MUL_MAT ||
            !ggml_cuda_fuse_uses1(cgraph, i_mv) || !ggml_cuda_fuse_uses1(cgraph, i_mg) ||
            ((cgraph->nodes[i_mv]->flags | cgraph->nodes[i_mg]->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * mv = cgraph->nodes[i_mv];
    const ggml_tensor * mg = cgraph->nodes[i_mg];
    if (mv->src[1] != mul || mg->src[1] != mul) {
        return 0;
    }
    const ggml_tensor * w_v = mv->src[0];
    const ggml_tensor * w_g = mg->src[0];
    auto wtype_ok = [](ggml_type tp) {
        return tp == GGML_TYPE_F32 || tp == GGML_TYPE_F16 || tp == GGML_TYPE_Q8_0 || tp == GGML_TYPE_Q5_0;
    };
    if (!w_v || !w_g || w_v->type != w_g->type || !wtype_ok(w_v->type) ||
            !ggml_is_contiguous(w_v) || !ggml_is_contiguous(w_g) ||
            w_v->ne[0] != 128 || w_v->ne[1] != 128 || w_v->ne[2] != 1 || w_v->ne[3] != 1 ||
            w_g->ne[0] != 128 || w_g->ne[1] != 128 || w_g->ne[2] != 1 || w_g->ne[3] != 1) {
        return 0;
    }
    const int i_cat = ggml_cuda_fuse_next(cgraph, i_mg + 1);
    if (i_cat >= n || cgraph->nodes[i_cat]->op != GGML_OP_CONCAT ||
            !ggml_cuda_fuse_uses1(cgraph, i_cat) || (cgraph->nodes[i_cat]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * cat = cgraph->nodes[i_cat];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->src[0] != mv || cat->src[1] != mg) {
        return 0;
    }
    const int i_sr = ggml_cuda_fuse_next(cgraph, i_cat + 1);
    if (i_sr >= n || cgraph->nodes[i_sr]->op != GGML_OP_SET_ROWS) {
        return 0;
    }
    const ggml_tensor * sr = cgraph->nodes[i_sr];
    if (sr->type != GGML_TYPE_F16 || sr->nb[0] != sizeof(half) || sr->ne[0] != 256 ||
            sr->src[1]->type != GGML_TYPE_I64 || ggml_cuda_fuse_root(sr->src[0]) != cat) {
        return 0;
    }
    for (int q = i_cat + 1; q < i_sr; ++q) {
        const ggml_tensor * v = cgraph->nodes[q];
        if (ggml_cuda_fuse_is_view(v) && ggml_cuda_fuse_root(v) == cat && !ggml_cuda_fuse_uses1(cgraph, q)) {
            return 0;
        }
    }
    if (!ggml_cuda_fuse_disjoint(sr, ik) || !ggml_cuda_fuse_disjoint(sr, w_knorm) ||
            !ggml_cuda_fuse_disjoint(sr, w_v) || !ggml_cuda_fuse_disjoint(sr, w_g) ||
            !ggml_cuda_fuse_disjoint(sr, sr->src[1])) {
        return 0;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    ggml_cuda_op_hy4_indexer_k_prep(*cuda_ctx, ik, w_knorm, eps, w_v, w_g, sr);
    return i_sr - i;
}

// 4. Indexer Q / pool-K RoPE: CONT(front) -> CONT(back) [-> neox CONT] -> ROPE(back) -> CONCAT(front, back)
static int ggml_cuda_try_fuse_hy4_indexer_q_rope(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    ggml_tensor * cf = cgraph->nodes[i];
    if (cf->op != GGML_OP_CONT || cf->type != GGML_TYPE_F32 ||
            !ggml_cuda_fuse_uses1(cgraph, i) || (cf->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * vf = cf->src[0];
    if (!vf || vf->op != GGML_OP_VIEW || !vf->view_src || vf->type != GGML_TYPE_F32 ||
            vf->nb[0] != sizeof(float) || vf->ne[0] <= 0 || vf->ne[0] > 64 || vf->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * iq_root = vf->view_src;
    const int i_cb = ggml_cuda_fuse_next(cgraph, i + 1);
    if (i_cb >= n || cgraph->nodes[i_cb]->op != GGML_OP_CONT ||
            !ggml_cuda_fuse_uses1(cgraph, i_cb) || (cgraph->nodes[i_cb]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const ggml_tensor * cb = cgraph->nodes[i_cb];
    const ggml_tensor * vb = cb->src[0];
    if (!vb || vb->op != GGML_OP_VIEW || vb->view_src != iq_root ||
            vb->view_offs != vf->view_offs + (size_t) vf->ne[0] * sizeof(float) ||
            vb->ne[0] <= 0 || vb->ne[0] > 128 || vb->ne[3] != 1 ||
            vb->ne[1] != vf->ne[1] || vb->ne[2] != vf->ne[2] ||
            vb->nb[0] != sizeof(float) || vb->nb[1] != vf->nb[1] || vb->nb[2] != vf->nb[2]) {
        return 0;
    }
    // Next is either ROPE(cb) or hy_v4_flash_rope_to_neox's second CONT(permute(reshape(cb))) -> ROPE
    bool neox_reorder = false;
    int i_rope = ggml_cuda_fuse_next(cgraph, i_cb + 1);
    const ggml_tensor * rope_root = cb;
    if (i_rope < n && cgraph->nodes[i_rope]->op == GGML_OP_CONT) {
        const ggml_tensor * c2 = cgraph->nodes[i_rope];
        const ggml_tensor * p  = c2->src[0];
        if (!ggml_cuda_fuse_uses1(cgraph, i_rope) || (c2->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                !p || p->op != GGML_OP_PERMUTE) {
            return 0;
        }
        const int32_t * ax = (const int32_t *) p->op_params;
        const ggml_tensor * r = p->src[0];
        if (ax[0] != 1 || ax[1] != 0 || ax[2] != 2 || ax[3] != 3 ||
                !r || r->op != GGML_OP_RESHAPE || r->src[0] != cb || r->ne[0] != 2 || r->ne[1] * 2 != vb->ne[0]) {
            return 0;
        }
        neox_reorder = true;
        rope_root = c2;
        i_rope = ggml_cuda_fuse_next(cgraph, i_rope + 1);
    }
    if (i_rope >= n || !hy4_rope_node_ok(cgraph->nodes[i_rope]) ||
            !ggml_cuda_fuse_uses1(cgraph, i_rope) || (cgraph->nodes[i_rope]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_fuse_root(cgraph->nodes[i_rope]->src[0]) != rope_root ||
            cgraph->nodes[i_rope]->ne[0] != vb->ne[0]) {
        return 0;
    }
    const ggml_tensor * rope = cgraph->nodes[i_rope];
    const int i_cat = ggml_cuda_fuse_next(cgraph, i_rope + 1);
    if (i_cat >= n || cgraph->nodes[i_cat]->op != GGML_OP_CONCAT) {
        return 0;
    }
    ggml_tensor * cat = cgraph->nodes[i_cat];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->src[0] != cf || cat->src[1] != rope ||
            cat->type != GGML_TYPE_F32 || cat->nb[0] != sizeof(float) ||
            cat->ne[0] != vf->ne[0] + vb->ne[0] || cat->ne[1] != vf->ne[1] || cat->ne[2] != vf->ne[2] || cat->ne[3] != 1) {
        return 0;
    }
    if (!ggml_cuda_fuse_disjoint(cat, iq_root) || !ggml_cuda_fuse_disjoint(cat, rope->src[1])) {
        return 0;
    }
    // vf carries the exact 3D strides (nb[1], nb[2]) and base pointer of the front/back pair
    ggml_cuda_op_hy4_indexer_q_rope(*cuda_ctx, vf, rope, neox_reorder, cat);
    return i_cat - i;
}

// 5. Fold SCALE(weights, s) into the immediately following LIGHTNING_INDEXER.
static int ggml_cuda_try_fuse_hy4_indexer_scale(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * sc = cgraph->nodes[i];
    if (sc->op != GGML_OP_SCALE || sc->type != GGML_TYPE_F32 ||
            !ggml_cuda_fuse_uses1(cgraph, i) || (sc->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return 0;
    }
    const int j = ggml_cuda_fuse_next(cgraph, i + 1);
    if (j >= n || cgraph->nodes[j]->op != GGML_OP_LIGHTNING_INDEXER) {
        return 0;
    }
    ggml_tensor * li = cgraph->nodes[j];
    const ggml_tensor * w_src = sc->src[0];
    if (li->src[2] != sc || !w_src || w_src->type != GGML_TYPE_F32 ||
            w_src->nb[0] != sizeof(float) || !ggml_cuda_fuse_disjoint(li, w_src)) {
        return 0;
    }
    ggml_cuda_lightning_indexer(*cuda_ctx, li, w_src, ggml_get_op_params_f32(sc, 0));
    return j - i;
}

// 6. Engram apply (27 graph nodes -> 1 launch at decode widths nt <= 8).
struct ggml_cuda_hy4_engram_match {
    const ggml_tensor * x           = nullptr;
    const ggml_tensor * kv_mm       = nullptr;
    const ggml_tensor * kv_b        = nullptr;
    const ggml_tensor * engram_gate = nullptr;
    const ggml_tensor * pre_gamma   = nullptr;
    const ggml_tensor * hc_scale    = nullptr;
    const ggml_tensor * valid       = nullptr;
    ggml_tensor       * out         = nullptr;
    int                 n_cols      = 0;
    float               eps         = 0.0f;
    int                 last        = -1;
};

static bool ggml_cuda_hy4_engram_find(const ggml_cgraph * cgraph, int i, ggml_cuda_hy4_engram_match & m, bool check_uses) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * kv = cgraph->nodes[i];
    if (kv->op != GGML_OP_ADD || kv->type != GGML_TYPE_F32 || kv->ne[3] != 1 ||
            kv->ne[0] <= 0 || kv->ne[0] > 4096 || (kv->ne[0] % 4 != 0) ||
            kv->ne[1] != 5 || kv->ne[2] < 1 || kv->ne[2] > 8192) {
        return false;
    }
    const int64_t n_embd = kv->ne[0];
    const int64_t hc     = 4;
    const int64_t nt     = kv->ne[2];
    const ggml_tensor * kv_r = kv->src[0];
    const ggml_tensor * kv_b = kv->src[1];
    if (!kv_r || kv_r->op != GGML_OP_RESHAPE || !kv_r->src[0] || kv_r->src[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(kv_r->src[0]) || kv_r->src[0]->ne[0] != n_embd * (hc + 1) || kv_r->src[0]->ne[1] != nt ||
            !kv_b || kv_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(kv_b) ||
            kv_b->ne[0] != n_embd || kv_b->ne[1] != hc + 1 || kv_b->ne[2] != 1 || kv_b->ne[3] != 1) {
        return false;
    }

    int idx[27];
    idx[0] = i;
    for (int k = 1; k < 27; ++k) {
        idx[k] = ggml_cuda_fuse_next(cgraph, idx[k - 1] + 1);
        if (idx[k] >= n) {
            return false;
        }
    }
    const ggml_tensor * nd[27];
    for (int k = 0; k < 27; ++k) {
        nd[k] = cgraph->nodes[idx[k]];
    }
    // Check op sequence matching build_engram in hy-v4-flash.cpp
    if (nd[1]->op  != GGML_OP_CONT || nd[2]->op != GGML_OP_RMS_NORM || nd[3]->op != GGML_OP_MUL ||
            nd[4]->op  != GGML_OP_REPEAT || nd[5]->op != GGML_OP_RMS_NORM || nd[6]->op != GGML_OP_CONT ||
            nd[7]->op  != GGML_OP_RMS_NORM || nd[8]->op != GGML_OP_MUL || nd[9]->op != GGML_OP_MUL ||
            nd[10]->op != GGML_OP_SUM_ROWS || nd[11]->op != GGML_OP_SCALE ||
            !ggml_cuda_fuse_unary(nd[12], GGML_UNARY_OP_ABS) || nd[13]->op != GGML_OP_CLAMP ||
            nd[14]->op != GGML_OP_SQRT || !ggml_cuda_fuse_unary(nd[15], GGML_UNARY_OP_NEG) ||
            !ggml_cuda_fuse_unary(nd[16], GGML_UNARY_OP_STEP) || nd[17]->op != GGML_OP_SCALE ||
            nd[18]->op != GGML_OP_MUL || !ggml_cuda_fuse_unary(nd[19], GGML_UNARY_OP_SIGMOID) ||
            nd[20]->op != GGML_OP_REPEAT || nd[21]->op != GGML_OP_ADD || nd[22]->op != GGML_OP_MUL ||
            nd[23]->op != GGML_OP_SUM_ROWS || !ggml_cuda_fuse_unary(nd[24], GGML_UNARY_OP_STEP) ||
            nd[25]->op != GGML_OP_MUL || nd[26]->op != GGML_OP_ADD) {
        return false;
    }

    // Verify dataflow links
    const ggml_tensor * v_view = nd[1]->src[0];
    const ggml_tensor * k_view = nd[6]->src[0];
    if (!v_view || v_view->op != GGML_OP_VIEW || v_view->view_src != kv || v_view->view_offs != (size_t) hc * kv->nb[1] ||
            !k_view || k_view->op != GGML_OP_VIEW || k_view->view_src != kv || k_view->view_offs != 0) {
        return false;
    }
    const ggml_tensor * x = nd[5]->src[0];
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[0] != n_embd || x->ne[1] != hc || x->ne[2] != nt || x->ne[3] != 1) {
        return false;
    }
    if (nd[2]->src[0] != nd[1] || nd[3]->src[0] != nd[2] || nd[4]->src[0] != nd[3] ||
            nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[5] || nd[8]->src[1] != nd[7] ||
            nd[9]->src[0] != nd[8] || nd[10]->src[0] != nd[9] || nd[11]->src[0] != nd[10] ||
            nd[12]->src[0] != nd[11] || nd[13]->src[0] != nd[12] || nd[14]->src[0] != nd[13] ||
            nd[15]->src[0] != nd[11] || nd[16]->src[0] != nd[15] || nd[17]->src[0] != nd[16] ||
            nd[18]->src[0] != nd[14] || nd[18]->src[1] != nd[17] || nd[19]->src[0] != nd[18] ||
            nd[20]->src[0] != nd[19] || nd[21]->src[0] != nd[20] ||
            nd[22]->src[0] != nd[4]  || nd[22]->src[1] != nd[21] ||
            nd[24]->src[0] != nd[23] || nd[25]->src[0] != nd[22] || ggml_cuda_fuse_root(nd[25]->src[1]) != nd[24] ||
            nd[26]->src[0] != x || nd[26]->src[1] != nd[25]) {
        return false;
    }

    float eps_v = 0.0f, eps_x = 0.0f, eps_k = 0.0f;
    memcpy(&eps_v, nd[2]->op_params, sizeof(float));
    memcpy(&eps_x, nd[5]->op_params, sizeof(float));
    memcpy(&eps_k, nd[7]->op_params, sizeof(float));
    if (eps_v != eps_x || eps_v != eps_k) {
        return false;
    }
    // Check constants: dot scale == 1/sqrt(n_embd), clamp == [1e-6, inf], sign scale == -2, bias == +1
    const float sc_dot = ggml_get_op_params_f32(nd[11], 0);
    if (fabsf(sc_dot - 1.0f / sqrtf((float) n_embd)) > 1e-6f || ggml_get_op_params_f32(nd[11], 1) != 0.0f ||
            fabsf(ggml_get_op_params_f32(nd[13], 0) - 1e-6f) > 1e-9f || !std::isinf(ggml_get_op_params_f32(nd[13], 1)) ||
            ggml_get_op_params_f32(nd[17], 0) != -2.0f || ggml_get_op_params_f32(nd[17], 1) != 1.0f) {
        return false;
    }

    const ggml_tensor * pre_gamma   = nd[3]->src[1];
    const ggml_tensor * engram_gate = nd[9]->src[1];
    const ggml_tensor * hc_scale    = nd[21]->src[1];
    const ggml_tensor * valid_2d    = nd[23]->src[0];
    const ggml_tensor * valid       = ggml_cuda_fuse_root(valid_2d);
    if (!pre_gamma || pre_gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre_gamma) || pre_gamma->ne[0] != n_embd ||
            !engram_gate || engram_gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(engram_gate) ||
            engram_gate->ne[0] != n_embd || engram_gate->ne[1] != hc ||
            !hc_scale || hc_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_scale) ||
            hc_scale->ne[0] != n_embd || hc_scale->ne[1] != hc ||
            !valid || valid->type != GGML_TYPE_F32 || !ggml_is_contiguous(valid) ||
            valid_2d->ne[1] != nt || valid_2d->ne[0] <= 0 || valid_2d->ne[0] > 64) {
        return false;
    }

    if (check_uses) {
        for (int k = 0; k < 26; ++k) {
            if (nd[k]->flags & GGML_TENSOR_FLAG_OUTPUT) {
                return false;
            }
            const int expect = (k == 0 || k == 11) ? 2 : 1;
            if (ggml_node_get_use_count(cgraph, idx[k]) != expect) {
                return false;
            }
        }
    }

    m.x           = x;
    m.kv_mm       = kv_r->src[0];
    m.kv_b        = kv_b;
    m.engram_gate = engram_gate;
    m.pre_gamma   = pre_gamma;
    m.hc_scale    = hc_scale;
    m.valid       = valid;
    m.out         = cgraph->nodes[idx[26]];
    m.n_cols      = (int) valid_2d->ne[0];
    m.eps         = eps_v;
    m.last        = idx[26];
    return true;
}

static int ggml_cuda_try_fuse_hy4_engram_apply(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_ADD) {
        return 0;
    }
    ggml_cuda_hy4_engram_match m;
    if (!ggml_cuda_hy4_engram_find(cgraph, i, m, /*check_uses =*/ true)) {
        return 0;
    }
    if (!ggml_is_contiguous(m.out) || m.out->type != GGML_TYPE_F32 ||
            ((uintptr_t) m.x->data) % 16 != 0 || ((uintptr_t) m.kv_mm->data) % 16 != 0 ||
            ((uintptr_t) m.kv_b->data) % 16 != 0 || ((uintptr_t) m.engram_gate->data) % 16 != 0 ||
            ((uintptr_t) m.pre_gamma->data) % 16 != 0 || ((uintptr_t) m.hc_scale->data) % 16 != 0 ||
            ((uintptr_t) m.out->data) % 16 != 0) {
        return 0;
    }
    if (!ggml_cuda_fuse_disjoint(m.out, m.kv_mm) || !ggml_cuda_fuse_disjoint(m.out, m.valid) ||
            !ggml_cuda_fuse_disjoint(m.out, m.kv_b) || !ggml_cuda_fuse_disjoint(m.out, m.engram_gate) ||
            !ggml_cuda_fuse_disjoint(m.out, m.pre_gamma) || !ggml_cuda_fuse_disjoint(m.out, m.hc_scale) ||
            (m.out->data != m.x->data && !ggml_cuda_fuse_disjoint(m.out, m.x))) {
        return 0;
    }
    ggml_cuda_op_hy4_engram_apply(*cuda_ctx, m.x, m.kv_mm, m.kv_b, m.engram_gate, m.pre_gamma, m.hc_scale, m.valid,
            m.n_cols, m.eps, m.out);
    return m.last - i;
}

// 7. MTP draft entry: RMS_NORM(a)->MUL(wa) + RMS_NORM(b)->MUL(wb) + CONCAT(e, h, 0) + q8_side for eh_proj.
static int ggml_cuda_try_fuse_hy4_mtp_eh_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * r1 = cgraph->nodes[i];
    if (r1->op != GGML_OP_RMS_NORM || r1->type != GGML_TYPE_F32 ||
            r1->ne[2] != 1 || r1->ne[3] != 1 || r1->ne[1] < 1 || r1->ne[1] > 8 ||
            r1->ne[0] % QK8_1 != 0 || !rms_norm_vec_order((int) r1->ne[0]) ||
            !ggml_cuda_fuse_uses1(cgraph, i) || (r1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int im1 = ggml_cuda_fuse_next(cgraph, i + 1);
    const int ir2 = im1 < n ? ggml_cuda_fuse_next(cgraph, im1 + 1) : n;
    const int im2 = ir2 < n ? ggml_cuda_fuse_next(cgraph, ir2 + 1) : n;
    const int ic  = im2 < n ? ggml_cuda_fuse_next(cgraph, im2 + 1) : n;
    if (ic >= n || cgraph->nodes[im1]->op != GGML_OP_MUL || cgraph->nodes[ir2]->op != GGML_OP_RMS_NORM ||
            cgraph->nodes[im2]->op != GGML_OP_MUL || cgraph->nodes[ic]->op != GGML_OP_CONCAT) {
        return 0;
    }
    const ggml_tensor * m1  = cgraph->nodes[im1];
    const ggml_tensor * r2  = cgraph->nodes[ir2];
    const ggml_tensor * m2  = cgraph->nodes[im2];
    ggml_tensor       * cat = cgraph->nodes[ic];
    if (!ggml_cuda_fuse_uses1(cgraph, im1) || !ggml_cuda_fuse_uses1(cgraph, ir2) || !ggml_cuda_fuse_uses1(cgraph, im2) ||
            ((m1->flags | r2->flags | m2->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat)) {
        return 0;
    }
    const ggml_tensor * w1 = m1->src[0] == r1 ? m1->src[1] : (m1->src[1] == r1 ? m1->src[0] : nullptr);
    const ggml_tensor * w2 = m2->src[0] == r2 ? m2->src[1] : (m2->src[1] == r2 ? m2->src[0] : nullptr);
    if (!w1 || !w2 || !ggml_are_same_shape(r1, r2) ||
            w1->type != GGML_TYPE_F32 || !ggml_is_contiguous(w1) || w1->ne[0] != r1->ne[0] || ggml_nrows(w1) != 1 ||
            w2->type != GGML_TYPE_F32 || !ggml_is_contiguous(w2) || w2->ne[0] != r1->ne[0] || ggml_nrows(w2) != 1) {
        return 0;
    }
    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, r1->op_params, sizeof(float));
    memcpy(&eps2, r2->op_params, sizeof(float));
    if (eps1 != eps2) {
        return 0;
    }
    const ggml_tensor * e = nullptr, * we = nullptr, * h = nullptr, * wh = nullptr;
    if (cat->src[0] == m1 && cat->src[1] == m2) {
        e = r1->src[0]; we = w1; h = r2->src[0]; wh = w2;
    } else if (cat->src[0] == m2 && cat->src[1] == m1) {
        e = r2->src[0]; we = w2; h = r1->src[0]; wh = w1;
    } else {
        return 0;
    }
    if (!e || !h || e->type != GGML_TYPE_F32 || h->type != GGML_TYPE_F32 ||
            e->nb[0] != sizeof(float) || h->nb[0] != sizeof(float) ||
            ((uintptr_t) e->data) % 16 != 0 || ((uintptr_t) h->data) % 16 != 0 ||
            ((uintptr_t) cat->data) % 16 != 0 ||
            !ggml_cuda_fuse_disjoint(cat, e) || !ggml_cuda_fuse_disjoint(cat, h) ||
            !ggml_cuda_fuse_disjoint(cat, we) || !ggml_cuda_fuse_disjoint(cat, wh)) {
        return 0;
    }
    ggml_cuda_op_hy4_mtp_eh_norm(*cuda_ctx, e, we, h, wh, eps1, cat);
    return ic - i;
}

// 8. Sublayer boundary: RMS_NORM(x)->MUL(w1)->ADD(res)->RMS_NORM->MUL(w2) + q8_side (2x per MTP draft step).
static int ggml_cuda_try_fuse_hy4_norm_add_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    const ggml_tensor * r1 = cgraph->nodes[i];
    if (r1->op != GGML_OP_RMS_NORM || r1->type != GGML_TYPE_F32 ||
            r1->ne[2] != 1 || r1->ne[3] != 1 || r1->ne[1] < 1 || r1->ne[1] > 8 ||
            r1->ne[0] % QK8_1 != 0 || !rms_norm_vec_order((int) r1->ne[0]) ||
            !ggml_cuda_fuse_uses1(cgraph, i) || (r1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const int im1 = ggml_cuda_fuse_next(cgraph, i + 1);
    const int ia  = im1 < n ? ggml_cuda_fuse_next(cgraph, im1 + 1) : n;
    const int ir2 = ia  < n ? ggml_cuda_fuse_next(cgraph, ia  + 1) : n;
    const int im2 = ir2 < n ? ggml_cuda_fuse_next(cgraph, ir2 + 1) : n;
    if (im2 >= n || cgraph->nodes[im1]->op != GGML_OP_MUL || cgraph->nodes[ia]->op != GGML_OP_ADD ||
            cgraph->nodes[ir2]->op != GGML_OP_RMS_NORM || cgraph->nodes[im2]->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * m1  = cgraph->nodes[im1];
    ggml_tensor       * add = cgraph->nodes[ia];
    const ggml_tensor * r2  = cgraph->nodes[ir2];
    ggml_tensor       * m2  = cgraph->nodes[im2];
    if (!ggml_cuda_fuse_uses1(cgraph, im1) || !ggml_cuda_fuse_uses1(cgraph, ir2) ||
            ((m1->flags | r2->flags) & GGML_TENSOR_FLAG_OUTPUT) || r2->src[0] != add) {
        return 0;
    }
    const ggml_tensor * w1  = m1->src[0]  == r1 ? m1->src[1]  : (m1->src[1]  == r1 ? m1->src[0]  : nullptr);
    const ggml_tensor * res = add->src[0] == m1 ? add->src[1] : (add->src[1] == m1 ? add->src[0] : nullptr);
    const ggml_tensor * w2  = m2->src[0]  == r2 ? m2->src[1]  : (m2->src[1]  == r2 ? m2->src[0]  : nullptr);
    const ggml_tensor * x   = r1->src[0];
    if (!x || !w1 || !res || !w2 || x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32 || m2->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(x, res) || !ggml_are_same_shape(x, add) || !ggml_are_same_shape(x, m2) ||
            x->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || add->nb[0] != sizeof(float) || m2->nb[0] != sizeof(float) ||
            w1->type != GGML_TYPE_F32 || !ggml_is_contiguous(w1) || w1->ne[0] != x->ne[0] || ggml_nrows(w1) != 1 ||
            w2->type != GGML_TYPE_F32 || !ggml_is_contiguous(w2) || w2->ne[0] != x->ne[0] || ggml_nrows(w2) != 1) {
        return 0;
    }
    if (!ggml_cuda_fuse_disjoint(add, x) || !ggml_cuda_fuse_disjoint(add, w1) || !ggml_cuda_fuse_disjoint(add, w2) ||
            (add->data != res->data && !ggml_cuda_fuse_disjoint(add, res)) ||
            !ggml_cuda_fuse_disjoint(m2, x) || !ggml_cuda_fuse_disjoint(m2, res) || !ggml_cuda_fuse_disjoint(m2, add) ||
            !ggml_cuda_fuse_disjoint(m2, w1) || !ggml_cuda_fuse_disjoint(m2, w2)) {
        return 0;
    }
    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, r1->op_params, sizeof(float));
    memcpy(&eps2, r2->op_params, sizeof(float));
    ggml_cuda_op_hy4_norm_add_norm(*cuda_ctx, x, w1, eps1, res, add, w2, eps2, m2);
    return im2 - i;
}

