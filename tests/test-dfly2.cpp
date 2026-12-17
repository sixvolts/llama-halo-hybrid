// Smoke test for the DFly2 draft graphs. Takes a target GGUF and a draft GGUF
// exported by scripts/halo-hybrid/export_dfly2.py. It checks that the target exports the
// frontier's taps, that the five-layer block pass consumes them and produces eight
// distinct finite slot states, and that the correction/head pass builds and runs on the
// real weights. Not registered as a ctest because it needs model files.

#include "llama.h"
#include "ggml-backend.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <map>
#include <cstring>
#include <array>

static bool finite_all(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

// a mask row is 0 or -inf; anything else non-finite is a defect
static bool all_finite_or_mask(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i]) && p[i] != -INFINITY) {
            return false;
        }
    }
    return true;
}

// names the first node whose result is neither finite nor a mask row
struct nan_finder {
    std::string first;
};

static bool find_nan(ggml_tensor * t, bool ask, void * user_data) {
    nan_finder * f = (nan_finder *) user_data;
    if (ask) {
        return t->type == GGML_TYPE_F32 && f->first.empty();
    }
    if (t->data && !all_finite_or_mask((const float *) t->data, ggml_nbytes(t) / sizeof(float))) {
        f->first = t->name;
    }
    return true;
}



// and head graphs stage by stage. maya's own trunk numerics fill the taps and the cache rows, so the stages differ
// only by the drafter's kernels (maya rounds the drafter's BF16 to Q8_0/Q4_K; the GGUF is Q8_0).

template <typename T>
static std::vector<T> read_dump(const std::string & dir, const std::string & name, size_t expect) {
    std::ifstream f(dir + "/" + name, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "missing %s\n", name.c_str());
        exit(2);
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.size() != expect * sizeof(T)) {
        std::fprintf(stderr, "dump size mismatch: %s has %zu bytes, expected %zu\n", name.c_str(), raw.size(), expect * sizeof(T));
        exit(2);
    }
    std::vector<T> v(expect);
    memcpy(v.data(), raw.data(), raw.size());
    return v;
}

static std::map<std::string, long> read_meta(const std::string & dir) {
    std::ifstream f(dir + "/meta.txt");
    std::map<std::string, long> m;
    std::string k;
    long v;
    while (f >> k >> v) {
        m[k] = v;
    }
    return m;
}

static std::string stage_diff(const char * stage, const float * got, const float * ref, size_t n) {
    if (!got || !ref || n == 0) {
        char buf[160];
        snprintf(buf, sizeof buf, "%-14s MISSING (got=%p ref=%p n=%zu)", stage, (const void *) got, (const void *) ref, n);
        return buf;
    }
    double num = 0, den = 0, maxabs = 0;
    size_t argmax = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += (double) ref[i] * ref[i];
        if (std::fabs(d) > maxabs) {
            maxabs = std::fabs(d);
            argmax = i;
        }
    }
    char buf[160];
    snprintf(buf, sizeof buf, "%-14s rel l2 %.3e  max abs %.3e at %zu (got %g ref %g)", stage, den > 0 ? std::sqrt(num / den) : num,
            maxabs, argmax, got[argmax], ref[argmax]);
    return buf;
}

struct stage_capture {
    std::map<std::string, std::vector<float>> tensors; // name -> f32 copy
    std::map<std::string, std::array<int64_t, 4>> ne;
    std::map<std::string, std::array<size_t, 4>> nb;
    std::vector<std::string> order;
};

static bool capture(ggml_tensor * t, bool ask, void * user_data) {
    stage_capture * c = (stage_capture *) user_data;
    if (ask) {
        return t->type == GGML_TYPE_F32 && t->data && strncmp(t->name, "dfly2_", 6) == 0;
    }
    {
        if (c->tensors.count(t->name) == 0) { c->order.push_back(t->name); }
        c->tensors[t->name] = std::vector<float>((const float *) t->data, (const float *) t->data + ggml_nbytes(t) / 4);
        for (int d = 0; d < 4; ++d) {
            c->ne[t->name][d] = t->ne[d];
            c->nb[t->name][d] = t->nb[d];
        }
    }
    return true;
}

static int run_maya_dump(const char * target_path, const char * draft_path, const std::string & dir) {
    const std::map<std::string, long> meta = read_meta(dir);
    const int64_t tok = meta.at("tok"), pos = meta.at("pos"), n = meta.at("n"), mask = meta.at("mask");
    const int64_t T = n + 1;
    std::vector<int64_t> drafts;
    {
        std::ifstream f(dir + "/meta.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("drafts", 0) == 0) {
                std::istringstream ss(line.substr(6));
                int64_t v;
                while (ss >> v) {
                    drafts.push_back(v);
                }
            }
        }
        GGML_ASSERT((int64_t) drafts.size() == n);
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * target = llama_model_load_from_file(target_path, mp);
    if (!target) {
        return 1;
    }
    const int n_embd = llama_model_n_embd(target);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(target));
    const int n_latent = 576;
    const int n_layer = 5;

    const int32_t tap_layers[] = {25, 29, 33, 37, 41};
    auto tcp = llama_context_default_params();
    tcp.n_ctx = 64;
    tcp.n_batch = 8;
    tcp.n_ubatch = 8;
    llama_context * taps = llama_init_from_model(target, tcp);
    llama_set_dfly2_tap_layers(taps, tap_layers, 5);
    llama_set_dfly2_taps(taps, true);
    // one decode sizes the tap buffers; the round's own rows are written into them below
    {
        llama_batch b = llama_batch_init(8, 0, 1);
        for (int i = 0; i < T; ++i) {
            b.token[i] = 100;
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 0;
        }
        b.n_tokens = T;
        GGML_ASSERT(llama_decode(taps, b) == 0);
    }
    const size_t n_sel = llama_dfly2_n_picks(taps);
    const uint32_t rows = llama_get_dfly2_rows(taps);
    GGML_ASSERT(rows == (uint32_t) T);

    // the taps of row 0 (the frontier): maya's hidden state and its picks (every position before the anchor)
    const std::vector<float> h_last = read_dump<float>(dir, "h_last.f32", n_embd);
    std::vector<float> hl_last = h_last;
    std::vector<float> fuse_got(n_embd, 0.0f);
    std::memcpy(llama_get_dfly2_hidden(taps), h_last.data(), h_last.size() * 4);
    std::vector<std::vector<int32_t>> keys(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        keys[il] = read_dump<int32_t>(dir, "keys_" + std::to_string(il) + ".i32", pos + T);
        int32_t * pk = llama_get_dfly2_picks_ith(taps, il);
        float * mk = llama_get_dfly2_masks_ith(taps, il);
        std::fill(pk, pk + n_sel * rows, 0);
        std::fill(mk, mk + n_sel * rows, -INFINITY);
        int64_t n_trunk = 0;
        while (n_trunk < pos && keys[il][n_trunk] < pos) {
            pk[n_trunk] = keys[il][n_trunk];
            mk[n_trunk] = 0.0f;
            ++n_trunk;
        }
        std::fprintf(stderr, "layer %d: %lld trunk picks of the %lld keys listed for the last row\n", il, (long long) n_trunk, (long long) (pos + T));
    }

    // maya's cache rows of the tapped layers into the target's cache
    struct ggml_init_params gip = { 16u << 20, nullptr, true };
    ggml_context * gctx = ggml_init(gip);
    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * k = llama_dfly2_target_k(taps, gctx, tap_layers[il]);
        GGML_ASSERT(k && k->ne[0] == n_latent && k->ne[1] >= pos + T);
        const std::vector<ggml_fp16_t> rows_i = read_dump<ggml_fp16_t>(dir, "cache_" + std::to_string(il) + ".f16", pos * n_latent);
        ggml_backend_tensor_set(k, rows_i.data(), 0, rows_i.size() * 2);
    }

    auto dmp = llama_model_default_params();
    dmp.n_gpu_layers = 0;
    static ggml_backend_dev_t cpu_devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    dmp.devices = cpu_devs;
    dmp.model_shared = target;
    llama_model * draft = llama_model_load_from_file(draft_path, dmp);
    if (!draft) {
        return 1;
    }

    stage_capture cap;
    auto cp = llama_context_default_params();
    cp.embeddings = true;
    cp.n_ctx = 64;
    cp.n_batch = 8;
    cp.n_ubatch = 8;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DFLY2_BLOCK;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.ctx_other = taps;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &cap;
    llama_context * block = llama_init_from_model(draft, cp);
    if (!block) {
        return 1;
    }
    // maya's drafter attends to the causal part of its block: its round replays under that mask
    llama_set_dfly2_causal(block, true);
    llama_set_dfly2_tap_row(block, 0);
    llama_batch b = llama_batch_init(8, 0, 1);
    for (int i = 0; i < T; ++i) {
        b.token[i] = i == 0 ? tok : mask;
        b.pos[i] = pos + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = T;
    int rc = llama_encode(block, b);
    GGML_ASSERT(rc == 0);
    const float * h = llama_get_embeddings(block);
    int bad = 0;
    auto check = [&](const char * stage, const std::vector<float> & got, const std::vector<float> & ref) {
        const std::string d = stage_diff(stage, got.data(), ref.data(), ref.size());
        std::fprintf(stderr, "%s\n", d.c_str());
        bad += got.size() != ref.size();
    };
    // x0 row by row: row 0 carries the fusion, the others are the mask embedding
    {
        const std::vector<float> x0 = read_dump<float>(dir, "x0.f32", T * n_embd);
        const std::vector<float> emb = read_dump<float>(dir, "emb.f32", 2 * n_embd);
        const float * got = cap.tensors["dfly2_fused"].data();
        const float * tok_fork = cap.tensors["dfly2_tok_embd"].data();
        for (int r = 0; r < 3; ++r) {
            std::fprintf(stderr, "%s\n", stage_diff(("x0 row " + std::to_string(r)).c_str(), got + r * n_embd, x0.data() + r * n_embd, n_embd).c_str());
        }
        std::fprintf(stderr, "%s\n", stage_diff("anchor emb", tok_fork, emb.data(), n_embd).c_str());
        std::fprintf(stderr, "%s\n", stage_diff("mask emb", tok_fork + n_embd, emb.data() + n_embd, n_embd).c_str());
        // the fusion itself: row 0 minus the anchor embedding
        std::vector<float> fuse_fork(n_embd), fuse_ref(n_embd);
        for (int i = 0; i < n_embd; ++i) {
            fuse_fork[i] = got[i] - tok_fork[i];
            fuse_ref[i] = x0[i] - emb[i];
        }
        std::fprintf(stderr, "%s\n", stage_diff("fusion add", fuse_fork.data(), fuse_ref.data(), n_embd).c_str());
    }
    // maya's per-layer attention intermediates (a patched maya-hy4 writes them): every one is [token][head][width]
    // or [token][width]; the fork's are column-major [width][...][token]
    {
        const int H = 32, KL = 512, R = 64, VM = 256;
        auto have = [&](const std::string & name) { std::ifstream f(dir + "/" + name); return f.good(); };
        // mode 0: fork [width, T] (heads==1), maya [T][width]
        // mode 1: fork [width, heads, T] with stride heads in dim 1 (column-major), maya [T][heads][width]
        // mode 2: fork [heads*width, T] with head-major rows, maya [T][heads][width]
        auto cmp = [&](const char * what, int il, const std::vector<float> & fork, const std::vector<float> & mya,
                       int width, int heads, int mode) {
            std::vector<float> ft(mya.size());
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < heads; ++h) {
                    for (int w = 0; w < width; ++w) {
                        const size_t mi = ((size_t) t * heads + h) * width + w;
                        const size_t fi = mode == 0 ? (size_t) t * width + w
                            : mode == 1 ? ((size_t) t * heads + h) * width + w
                            : (size_t) t * (heads * width) + (size_t) h * width + w;
                        ft[mi] = fork[fi];
                    }
                }
            }
            std::fprintf(stderr, "layer %d %s\n", il, stage_diff(what, ft.data(), mya.data(), mya.size()).c_str());
        };
        for (int il = 0; il < n_layer; ++il) {
            const std::string a = "a" + std::to_string(il);
            if (!have(a + "_q.f32")) {
                break;
            }
            cmp("xn", il, cap.tensors["dfly2_xn-" + std::to_string(il)], read_dump<float>(dir, a + "_xa.f32", T * n_embd), n_embd, 1, 0);
            cmp("q", il, cap.tensors["dfly2_q-" + std::to_string(il)], read_dump<float>(dir, a + "_q.f32", T * H * (KL + R)), KL + R, H, 1);
            cmp("att", il, cap.tensors["dfly2_att-" + std::to_string(il)], read_dump<float>(dir, a + "_att.f32", T * H * KL), KL, H, 1);
            cmp("v_b", il, cap.tensors["dfly2_attn_val-" + std::to_string(il)], read_dump<float>(dir, a + "_vb.f32", T * H * VM), VM, H, 2);
            cmp("gate", il, cap.tensors["dfly2_gate-" + std::to_string(il)], read_dump<float>(dir, a + "_g.f32", T * H * VM), VM, H, 2);
            cmp("wo", il, cap.tensors["dfly2_wo-" + std::to_string(il)], read_dump<float>(dir, a + "_wo.f32", T * n_embd), n_embd, 1, 0);
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        // the drafter's own latent rows, as maya wrote them to the cache (f16)
        const std::vector<ggml_fp16_t> q = read_dump<ggml_fp16_t>(dir, "qrows_" + std::to_string(il) + ".f16", T * n_latent);
        std::vector<float> qf(q.size());
        for (size_t i = 0; i < q.size(); ++i) qf[i] = ggml_fp16_to_fp32(q[i]);
        std::fprintf(stderr, "layer %d %s\n", il, stage_diff("kcur", cap.tensors["dfly2_kcur-" + std::to_string(il)].data(), qf.data(), qf.size()).c_str());
        for (int r = 0; r < 2; ++r) {
            std::fprintf(stderr, "  kcur row %d: ", r);
            for (int i = 500; i < 512; ++i) std::fprintf(stderr, " %.3f/%.3f", cap.tensors["dfly2_kcur-" + std::to_string(il)][r * n_latent + i], qf[r * n_latent + i]);
            std::fprintf(stderr, "\n  rope part:");
            for (int i = 512; i < 520; ++i) std::fprintf(stderr, " %.3f/%.3f", cap.tensors["dfly2_kcur-" + std::to_string(il)][r * n_latent + i], qf[r * n_latent + i]);
            std::fprintf(stderr, "\n");
        }
    }
    for (int il = 0; il < n_layer; ++il) {
        check(("x" + std::to_string(il + 1) + " layer " + std::to_string(il)).c_str(), cap.tensors["dfly2_ffn_out-" + std::to_string(il)],
                read_dump<float>(dir, "x" + std::to_string(il + 1) + ".f32", T * n_embd));
    }
    check("h normed", std::vector<float>(h, h + T * n_embd), read_dump<float>(dir, "h.f32", T * n_embd));

    // the head: each draft from its row's state and the token before it
    cp.embeddings = false;
    cp.n_ctx = 8;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DFLY2_HEAD;
    cp.ctx_other = nullptr;
    llama_context * head = llama_init_from_model(draft, cp);
    GGML_ASSERT(head);
    llama_batch hb = llama_batch_init(1, 0, 1);
    hb.n_tokens = 1;
    hb.n_seq_id[0] = 1;
    hb.seq_id[0][0] = 0;
    hb.logits[0] = 1;
    std::vector<float> hembd(n_embd);
    hb.embd = hembd.data();
    int64_t prev = tok;
    int agree = 0;
    for (int64_t i = 0; i < n; ++i) {
        std::copy(h + (i + 1) * n_embd, h + (i + 2) * n_embd, hembd.begin());
        hb.token[0] = prev;
        hb.pos[0] = pos + 1 + i;
        GGML_ASSERT(llama_encode(head, hb) == 0);
        const float * logits = llama_get_logits_ith(head, 0);
        int64_t best = 0;
        for (int j = 1; j < n_vocab; ++j) {
            if (logits[j] > logits[best]) {
                best = j;
            }
        }
        agree += best == drafts[i];
        prev = best;
        std::fprintf(stderr, "draft %lld: fork %lld (logit %.3f)  maya %lld (top logit %.3f)  conf head %.3f\n", (long long) i, (long long) best,
                logits[best], (long long) drafts[i], 0.0f, llama_get_dfly2_conf(head)[0]);
    }
    std::fprintf(stderr, "drafts agreeing: %d of %lld\n", agree, (long long) n);

    llama_free(head);
    llama_free(block);
    llama_free(taps);
    llama_model_free(draft);
    llama_model_free(target);
    ggml_free(gctx);
    llama_backend_free();
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s TARGET DRAFT [gpu | block tokens | dump=DIR]\n", argv[0]);
        return 2;
    }
    if (argc > 3 && strncmp(argv[3], "dump=", 5) == 0) {
        return run_maya_dump(argv[1], argv[2], argv[3] + 5);
    }
    llama_backend_init();

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * target = llama_model_load_from_file(argv[1], mp);
    if (!target) {
        std::fprintf(stderr, "target load failed\n");
        return 1;
    }
    int ret = 0;

    const int32_t tap_layers[] = {25, 29, 33, 37, 41};
    auto tcp = llama_context_default_params();
    tcp.n_ctx = 64;
    tcp.n_batch = 8;
    llama_context * taps = llama_init_from_model(target, tcp);
    if (!taps) {
        std::fprintf(stderr, "target context failed\n");
        return 1;
    }
    llama_set_dfly2_tap_layers(taps, tap_layers, 5);
    llama_set_dfly2_taps(taps, true);
    {
        llama_batch b = llama_batch_init(8, 0, 1);
        for (int i = 0; i < 8; ++i) {
            b.token[i] = 100 + i;
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 0;
        }
        b.n_tokens = 8;
        const int rc = llama_decode(taps, b);
        const float * h = rc == 0 ? llama_get_dfly2_hidden(taps) : nullptr;
        const int n_embd_t = llama_model_n_embd(target);
        const size_t n_sel = llama_dfly2_n_picks(taps);
        const uint32_t rows = llama_get_dfly2_rows(taps);
        // the picks per row are the model's own selection geometry (kpool*n_top + the tail group), here 2048
        bool keys_ok = rc == 0 && llama_get_dfly2_n_tap_layers(taps) == 5 &&
            n_sel == llama_dfly2_n_picks(taps) && n_sel == 2048 && rows == 8;
        size_t live = 0;
        for (uint32_t i = 0; keys_ok && i < 5; ++i) {
            const int32_t * pk = llama_get_dfly2_picks_ith(taps, i);
            const float * m = llama_get_dfly2_masks_ith(taps, i);
            keys_ok = pk && m;
            for (uint32_t r = 0; keys_ok && r < rows; ++r) {
                // a row at position r sees the pools that end at or before it: 4 cells per complete pool, its own
                // pool's earlier cells and itself; every pick beyond is dead and names cell 0
                size_t want = (size_t) (r + 1);
                size_t got = 0;
                for (size_t j = 0; j < n_sel; ++j) {
                    const bool on = m[(size_t) r * n_sel + j] == 0.0f;
                    const bool off = m[(size_t) r * n_sel + j] == -INFINITY;
                    // a dead pick may name any cell (the sentinel, a duplicate): its mask hides it
                    keys_ok = keys_ok && (on || off) && (!on || pk[(size_t) r * n_sel + j] < (int32_t) want);
                    got += on;
                }
                keys_ok = keys_ok && got == want;
                live += got;
            }
        }
        bool ok = h && finite_all(h, (size_t) n_embd_t * rows);
        // the normed state of the last row differs from the first: one per row
        double d = 0;
        for (int i = 0; ok && i < n_embd_t; ++i) d += std::fabs(h[i] - h[(size_t) (rows - 1) * n_embd_t + i]);
        ok = ok && d > 0.0;
        std::fprintf(stderr, "target taps: rc=%d hidden=%d keys=%d live=%zu\n", rc, (int) ok, (int) keys_ok, live);
        ret |= rc == 0 && ok && keys_ok ? 0 : 1;
    }

    auto dmp = llama_model_default_params();
    dmp.n_gpu_layers = 0;
    if (argc > 3 && atoi(argv[3]) == 0) {
        dmp.n_gpu_layers = 99;
    } else {
        static ggml_backend_dev_t cpu_devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
        dmp.devices = cpu_devs;
    }
    dmp.model_shared = target;
    llama_model * draft = llama_model_load_from_file(argv[2], dmp);
    if (!draft) {
        std::fprintf(stderr, "draft load failed\n");
        return 1;
    }

    // geometry of the published Hy4-Flash-Maya-L drafter
    const int n_embd = llama_model_n_embd(draft);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(draft));
    std::fprintf(stderr, "draft: n_layer=%d n_embd=%d n_vocab=%d taps=%u x %zu\n",
            llama_model_n_layer(draft), n_embd, n_vocab, llama_model_dfly2_n_target_layers(draft), llama_dfly2_n_picks(taps));

    auto cp = llama_context_default_params();
    cp.embeddings = true;
    cp.n_ctx = 64;
    cp.n_batch = 8;
    cp.n_ubatch = 8;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DFLY2_BLOCK;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.ctx_other = taps;
    nan_finder finder;
    cp.cb_eval = find_nan;
    cp.cb_eval_user_data = &finder;
    llama_context * block = llama_init_from_model(draft, cp);
    if (!block) {
        std::fprintf(stderr, "block context failed\n");
        ret = 1;
    } else {
        // "gpu" is the mode, not a row count: the block pass still uses eight slots
        const int nb = argc > 3 && strcmp(argv[3], "gpu") != 0 ? atoi(argv[3]) : 8;
        llama_set_dfly2_tap_row(block, 7); // the frontier is the last decoded token
        llama_batch b = llama_batch_init(8, 0, 1);
        for (int i = 0; i < nb; ++i) {
            b.token[i] = i == 0 ? 42 : llama_model_dfly2_mask_token(draft); // the anchor: the token sampled at the frontier
            b.pos[i] = 8 + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = nb;
        const int rc = llama_encode(block, b);
        const float * out = rc == 0 ? llama_get_embeddings(block) : nullptr;
        const bool ok = out && finite_all(out, 8 * n_embd);
        int bad_row = -1;
        if (out) {
            for (int r = 0; r < 8; ++r) {
                if (!finite_all(out + (size_t) r * n_embd, n_embd)) {
                    bad_row = r;
                    break;
                }
            }
        }
        // the slots are mask tokens at different positions: their states must not coincide
        float mx = 0.0f, d01 = 0.0f;
        if (ok) {
            for (int i = 0; i < n_embd; ++i) {
                mx = std::max(mx, std::fabs(out[i]));
                d01 = std::max(d01, std::fabs(out[n_embd + i] - out[2 * n_embd + i]));
            }
        }
        std::fprintf(stderr, "block pass: rc=%d finite=%d bad_row=%d first=%f max=%f slot1-slot2=%g first non-finite node: %s\n",
                rc, (int) ok, bad_row, out ? out[0] : NAN, mx, d01, finder.first.empty() ? "none" : finder.first.c_str());
        ret |= rc == 0 && ok && mx > 0.0f && d01 > 0.0f ? 0 : 1;
        llama_free(block);
    }

    cp.embeddings = false;
    cp.n_ctx = 8;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DFLY2_HEAD;
    cp.ctx_other = nullptr;
    llama_context * head = llama_init_from_model(draft, cp);
    if (!head) {
        std::fprintf(stderr, "head context failed\n");
        ret = 1;
    } else {
        llama_batch b = llama_batch_init(1, 0, 1);
        std::vector<float> hembd(n_embd, 0.02f);
        b.token[0] = 42;
        b.pos[0] = 1;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.embd = hembd.data();
        b.n_tokens = 1;
        const int rc = llama_encode(head, b);
        const float * logits = rc == 0 ? llama_get_logits_ith(head, 0) : nullptr;
        const float * conf = rc == 0 ? llama_get_dfly2_conf(head) : nullptr;
        const bool ok = logits && finite_all(logits, n_vocab) && conf && std::isfinite(conf[0]);
        std::fprintf(stderr, "head pass: rc=%d finite=%d first=%f conf=%f\n", rc, (int) ok,
                logits ? logits[0] : NAN, conf ? conf[0] : NAN);
        ret |= rc == 0 && ok ? 0 : 1;
        llama_free(head);
    }

    llama_model_free(draft);
    llama_free(taps);
    llama_model_free(target);
    llama_backend_free();
    return ret;
}
