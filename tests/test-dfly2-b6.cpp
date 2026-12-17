// Oracle dump for the DFly2-B6 drafter (AngelSlim's three MoE layers with attentive correction,
// exported by scripts/halo-hybrid/export_dfly2_b6.py).
//
// usage: test-dfly2-b6 TARGET.gguf B6.gguf [dump=DIR]
//
// The target decodes a short prompt on the CPU with the DFly2 taps on and drafts one block after
// its own next token. Without `dump=DIR` this is a smoke test (finite, distinct slot states, finite
// drafts and correction keys). With it, every input of the round (the frontier's taps, the tapped
// layers' cache rows, the block's tokens and positions) and the fork's intermediates are written to
// DIR for tests/ref-dfly2-b6.py, which recomputes each stage from the GGUF weights in float64.
// Not registered as a ctest because it needs model files.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static const char * kPrompt =
    "The library was quiet that afternoon. Maya shelved the returned books one by one, stopping at a small blue"
    " atlas that someone had left open to the map of the river valley. She turned the page and found a note"
    " written in pencil along the margin, in a hand she did not recognize.";

static bool finite_all(const float * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

// The graph's intermediates, in evaluation order: F32 and I32 nodes named dfly2_* or ffn_moe_*.
struct captured {
    std::vector<std::string> names;
    std::vector<std::vector<int32_t>> ints;
    std::vector<std::vector<float>> floats;
    std::vector<std::array<int64_t, 4>> ne;
    std::vector<bool> is_int;

    void clear() {
        names.clear();
        ints.clear();
        floats.clear();
        ne.clear();
        is_int.clear();
    }

    const float * find(const char * name, int64_t * ne4 = nullptr) const {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == name && !is_int[i]) {
                if (ne4) {
                    for (int d = 0; d < 4; ++d) {
                        ne4[d] = ne[i][d];
                    }
                }
                return floats[i].data();
            }
        }
        return nullptr;
    }
};

static bool capture_cb(ggml_tensor * t, bool ask, void * user_data) {
    captured * c = (captured *) user_data;
    const bool wanted = strncmp(t->name, "dfly2_", 6) == 0 || strncmp(t->name, "ffn_moe_", 8) == 0;
    if (ask) {
        return wanted && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32);
    }
    if (!wanted || !t->data) {
        return true;
    }
    c->names.emplace_back(t->name);
    c->is_int.push_back(t->type == GGML_TYPE_I32);
    // element-wise copy along the strides: a node may be a strided view, whose ggml_nbytes overruns its data
    const size_t count = (size_t) ggml_nelements(t);
    std::vector<int32_t> ints;
    std::vector<float> floats;
    const uint8_t * base = (const uint8_t *) t->data;
    for (size_t i = 0; i < count; ++i) {
        size_t rem = i, off = 0;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            const int64_t k = rem % t->ne[d];
            rem /= t->ne[d];
            off += (size_t) k * t->nb[d];
        }
        if (t->type == GGML_TYPE_I32) {
            ints.push_back(*(const int32_t *) (base + off));
        } else {
            floats.push_back(*(const float *) (base + off));
        }
    }
    c->ints.push_back(std::move(ints));
    c->floats.push_back(std::move(floats));
    auto & n = c->ne.emplace_back();
    for (int d = 0; d < 4; ++d) {
        n[d] = t->ne[d];
    }
    return true;
}

struct dump_dir {
    std::string dir;
    bool on = false;

    void write(const std::string & name, const void * p, size_t bytes) const {
        if (!on) {
            return;
        }
        std::ofstream f(dir + "/" + name, std::ios::binary);
        f.write((const char *) p, (std::streamsize) bytes);
        if (!f) {
            std::fprintf(stderr, "failed to write %s\n", name.c_str());
            exit(2);
        }
    }

    template <typename T>
    void vec(const std::string & name, const std::vector<T> & v) const {
        write(name, v.data(), v.size() * sizeof(T));
    }

    // every captured node: <prefix><index>_<name>.f32|i32 plus a dims line in <prefix>dims.txt
    void capture(const captured & c, const std::string & prefix) const {
        if (!on) {
            return;
        }
        std::ofstream m(dir + "/" + prefix + "dims.txt");
        for (size_t i = 0; i < c.names.size(); ++i) {
            const std::string base = prefix + std::to_string(i) + "_" + c.names[i];
            if (c.is_int[i]) {
                write(base + ".i32", c.ints[i].data(), c.ints[i].size() * 4);
            } else {
                write(base + ".f32", c.floats[i].data(), c.floats[i].size() * 4);
            }
            m << i << " " << c.names[i] << (c.is_int[i] ? " i32" : " f32");
            for (int d = 0; d < 4; ++d) {
                m << " " << c.ne[i][d];
            }
            m << "\n";
        }
    }
};

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s TARGET.gguf B6.gguf [dump=DIR]\n", argv[0]);
        return 2;
    }
    dump_dir dd;
    if (argc > 3 && strncmp(argv[3], "dump=", 5) == 0) {
        dd.dir = argv[3] + 5;
        dd.on = true;
        if (system(("mkdir -p '" + dd.dir + "'").c_str()) != 0) {
            return 2;
        }
    }

    llama_backend_init();
    int ret = 0;

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    static ggml_backend_dev_t cpu_devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    mp.devices = cpu_devs;
    llama_model * target = llama_model_load_from_file(argv[1], mp);
    if (!target) {
        std::fprintf(stderr, "target load failed\n");
        return 1;
    }

    auto dmp = llama_model_default_params();
    dmp.n_gpu_layers = 0;
    dmp.devices = cpu_devs;
    dmp.model_shared = target;
    llama_model * draft = llama_model_load_from_file(argv[2], dmp);
    if (!draft) {
        std::fprintf(stderr, "draft load failed\n");
        return 1;
    }

    const int n_embd = llama_model_n_embd(draft);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(draft));
    const uint32_t n_layer = llama_model_dfly2_n_target_layers(draft);
    const int32_t block_size = (int32_t) llama_model_dfly2_block_size(draft);
    const int32_t n_latent = (int32_t) llama_model_dfly2_n_latent(draft);
    const llama_token mask_token = llama_model_dfly2_mask_token(draft);
    if (n_layer == 0 || !llama_model_dfly2_has_ac(draft) || block_size < 2) {
        std::fprintf(stderr, "not a DFly2-B6 draft (layers %u, ac %d, block %d)\n", n_layer,
                (int) llama_model_dfly2_has_ac(draft), block_size);
        return 1;
    }
    std::vector<int32_t> tap_layers(n_layer);
    for (uint32_t i = 0; i < n_layer; ++i) {
        tap_layers[i] = llama_model_dfly2_target_layer(draft, i);
    }
    std::fprintf(stderr, "draft: %u layers over target layers", n_layer);
    for (uint32_t i = 0; i < n_layer; ++i) {
        std::fprintf(stderr, " %d", tap_layers[i]);
    }
    std::fprintf(stderr, ", block %d, latent %d, mask %d\n", block_size, n_latent, (int) mask_token);

    auto tcp = llama_context_default_params();
    tcp.n_ctx = 256;
    tcp.n_batch = 64;
    tcp.n_ubatch = 64;
    llama_context * taps = llama_init_from_model(target, tcp);
    if (!taps) {
        std::fprintf(stderr, "target context failed\n");
        return 1;
    }
    llama_set_dfly2_tap_layers(taps, tap_layers.data(), n_layer);
    llama_set_dfly2_taps(taps, true);

    std::vector<llama_token> prompt(96);
    const int n_prompt = llama_tokenize(llama_model_get_vocab(target), kPrompt, (int32_t) strlen(kPrompt),
            prompt.data(), (int32_t) prompt.size(), false, true);
    if (n_prompt <= 8 || n_prompt > 64) {
        std::fprintf(stderr, "tokenization gave %d tokens\n", n_prompt);
        return 1;
    }
    prompt.resize(n_prompt);

    llama_token anchor = 0;
    {
        llama_batch b = llama_batch_init(n_prompt, 0, 1);
        for (int i = 0; i < n_prompt; ++i) {
            b.token[i] = prompt[i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i == n_prompt - 1;
        }
        b.n_tokens = n_prompt;
        const int rc = llama_decode(taps, b);
        llama_batch_free(b);
        if (rc != 0) {
            std::fprintf(stderr, "target decode failed (%d)\n", rc);
            return 1;
        }
        const float * logits = llama_get_logits_ith(taps, n_prompt - 1);
        for (int j = 1; j < n_vocab; ++j) {
            if (logits[j] > logits[anchor]) {
                anchor = j;
            }
        }
    }
    const int32_t pos0 = n_prompt; // the anchor sits right after the frontier
    const uint32_t rows = llama_get_dfly2_rows(taps);
    const size_t n_sel = llama_dfly2_n_picks(taps);
    const int32_t tap_row = (int32_t) rows - 1;
    std::fprintf(stderr, "target: %d prompt tokens, anchor %d at position %d, %u tap rows, %zu picks\n",
            n_prompt, (int) anchor, pos0, rows, n_sel);
    if (rows == 0 || n_sel == 0) {
        return 1;
    }


    {
        const float * h = llama_get_dfly2_hidden(taps) + (size_t) tap_row * n_embd;
        if (!finite_all(h, n_embd)) {
            std::fprintf(stderr, "tap hidden is not finite\n");
            return 1;
        }
        dd.write("h_tap.f32", h, n_embd * 4);
        for (uint32_t il = 0; il < n_layer; ++il) {
            const int32_t * pk = llama_get_dfly2_picks_ith(taps, (int32_t) il);
            const float * mk = llama_get_dfly2_masks_ith(taps, (int32_t) il);
            if (!pk || !mk) {
                std::fprintf(stderr, "no taps for layer %u\n", il);
                return 1;
            }
            dd.write("picks_" + std::to_string(il) + ".i32", pk + (size_t) tap_row * n_sel, n_sel * 4);
            dd.write("mask_" + std::to_string(il) + ".f32", mk + (size_t) tap_row * n_sel, n_sel * 4);
        }

        struct ggml_init_params gip = { 16u << 20, nullptr, true };
        ggml_context * gctx = ggml_init(gip);
        std::vector<ggml_fp16_t> cells;
        int64_t n_cells = 0;
        for (uint32_t il = 0; il < n_layer; ++il) {
            ggml_tensor * k = llama_dfly2_target_k(taps, gctx, tap_layers[il]);
            if (!k || k->ne[0] != n_latent || k->type != GGML_TYPE_F16) {
                std::fprintf(stderr, "no F16 K cache of target layer %d\n", tap_layers[il]);
                return 1;
            }
            n_cells = k->ne[1];
            cells.resize((size_t) n_latent * n_cells);
            ggml_backend_tensor_get(k, cells.data(), 0, ggml_nbytes(k));
            dd.write("cache_" + std::to_string(il) + ".f16", cells.data(), cells.size() * 2);
        }
        ggml_free(gctx);

        std::ofstream m(dd.dir + "/meta.txt");
        m << "n_embd " << n_embd << "\nn_layer " << n_layer << "\nn_sel " << n_sel << "\nblock_size " << block_size
          << "\nn_latent " << n_latent << "\nn_cells " << n_cells << "\npos0 " << pos0 << "\nanchor " << anchor
          << "\nmask " << mask_token << "\nn_prompt " << n_prompt << "\nn_vocab " << n_vocab << "\ntap_row " << tap_row;
        for (uint32_t il = 0; il < n_layer; ++il) {
            m << "\ntap_layer_" << il << " " << tap_layers[il];
        }
        m << "\n";
        dd.vec("prompt.i32", prompt);
    }


    captured cap;
    auto cp = llama_context_default_params();
    cp.embeddings = true;
    cp.n_ctx = block_size;
    cp.n_batch = block_size;
    cp.n_ubatch = block_size;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DFLY2_BLOCK;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.ctx_other = taps;
    cp.cb_eval = capture_cb;
    cp.cb_eval_user_data = &cap;
    llama_context * block = llama_init_from_model(draft, cp);
    if (!block) {
        std::fprintf(stderr, "block context failed\n");
        return 1;
    }
    llama_set_dfly2_tap_row(block, tap_row);
    std::vector<llama_token> block_tokens(block_size);
    std::vector<llama_pos> block_pos(block_size);
    for (int i = 0; i < block_size; ++i) {
        block_tokens[i] = i == 0 ? anchor : mask_token;
        block_pos[i] = pos0 + i;
    }
    dd.vec("block_tokens.i32", block_tokens);
    std::vector<float> h((size_t) block_size * n_embd);
    {
        llama_batch b = llama_batch_init(block_size, 0, 1);
        for (int i = 0; i < block_size; ++i) {
            b.token[i] = block_tokens[i];
            b.pos[i] = block_pos[i];
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = block_size;
        const int rc = llama_encode(block, b);
        llama_batch_free(b);
        const float * out = rc == 0 ? llama_get_embeddings(block) : nullptr;
        const bool ok = out && finite_all(out, h.size());
        float d01 = 0.0f;
        if (ok) {
            std::copy(out, out + h.size(), h.data());
            for (int i = 0; i < n_embd; ++i) {
                d01 = std::max(d01, std::fabs(out[n_embd + i] - out[2 * n_embd + i]));
            }
        }
        std::fprintf(stderr, "block pass: rc=%d finite=%d slot1-slot2 max diff %g, %zu captured nodes\n",
                rc, (int) ok, d01, cap.names.size());
        ret |= rc == 0 && ok && d01 > 0.0f ? 0 : 1;
        dd.vec("h.f32", h);
        dd.capture(cap, "block_");
    }


    // the block keys of the slots before it
    cp.embeddings = false;
    cp.n_ctx = block_size;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DFLY2_HEAD;
    llama_context * head = llama_init_from_model(draft, cp);
    if (!head) {
        std::fprintf(stderr, "head context failed\n");
        return 1;
    }
    llama_set_dfly2_tap_row(head, tap_row);
    {
        std::vector<float> ac_kv((size_t) n_latent * block_size, 0.0f);
        std::vector<float> head_embd(n_embd);
        llama_batch b = llama_batch_init(1, 0, 1);
        b.n_tokens = 1;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        b.embd = head_embd.data();
        std::ofstream dm;
        if (dd.on) {
            dm.open(dd.dir + "/head_meta.txt");
        }
        llama_token prev = anchor;
        for (int32_t k = 0; k < block_size; ++k) {
            std::copy(h.begin() + (size_t) k * n_embd, h.begin() + (size_t) (k + 1) * n_embd, head_embd.begin());
            // the keys of the slots after k are not drafted yet: the drafter's buffer holds zeros there
            std::fill(ac_kv.begin() + (size_t) k * n_latent, ac_kv.end(), 0.0f);
            llama_set_dfly2_ac(head, ac_kv.data(), k);
            b.token[0] = prev;
            b.pos[0] = pos0 + k;
            cap.clear();
            const int rc = llama_encode(head, b);
            const float * key = rc == 0 ? llama_get_dfly2_ac_key(head) : nullptr;
            const float * logits = rc == 0 ? llama_get_logits_ith(head, 0) : nullptr;
            const bool ok = key && logits && finite_all(key, n_latent) && finite_all(logits, n_vocab);
            llama_token best = 0;
            if (ok) {
                for (int j = 1; j < n_vocab; ++j) {
                    if (logits[j] > logits[best]) {
                        best = j;
                    }
                }
            }
            std::fprintf(stderr, "head pass %d: rc=%d finite=%d key[0]=%g logit[best=%d]=%g\n", k, rc, (int) ok,
                    key ? key[0] : NAN, (int) best, logits ? logits[best] : NAN);
            ret |= rc == 0 && ok ? 0 : 1;
            if (!ok) {
                break;
            }
            if (dd.on) {
                const std::string p = "head" + std::to_string(k) + "_";
                int32_t token = b.token[0], pos = b.pos[0], slot = k;
                dm << k << " " << token << " " << pos << " " << best << "\n";
                dd.write(p + "token.i32", &token, 4);
                dd.write(p + "pos.i32", &pos, 4);
                dd.write(p + "ac_prev.f32", ac_kv.data(), ac_kv.size() * 4);
                dd.write(p + "ac_slot.i32", &slot, 4);
                dd.write(p + "ac_key.f32", key, n_latent * 4);
                dd.write(p + "logits.f32", logits, (size_t) n_vocab * 4);
                dd.capture(cap, p);
            }
            std::copy(key, key + n_latent, ac_kv.begin() + (size_t) k * n_latent);
            prev = best;
        }
        b.embd = nullptr; // borrowed from head_embd: llama_batch_free would free it
        llama_batch_free(b);
    }

    llama_free(head);
    llama_free(block);
    llama_free(taps);
    llama_model_free(draft);
    llama_model_free(target);
    llama_backend_free();
    std::fprintf(stderr, "%s\n", ret == 0 ? "PASS" : "FAIL");
    return ret;
}
