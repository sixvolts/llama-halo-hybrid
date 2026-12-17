#include "ple-prefetch.h"

#include "ggml-env.h"
#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <deque>
#include <future>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace llama_ple {

namespace {

struct prefetch {
    const llama_model *         model = nullptr;
    rows_t                      idx;
    std::shared_ptr<out_t>      out;
    std::shared_future<void>    done;
    int                         age = 0;
};

std::mutex         pf_mu;
std::deque<prefetch> pf;
constexpr size_t   pf_max = 8;      // two lanes of a pair, plus hints and stale guesses
constexpr int      pf_max_age = 4;

struct row_key {
    const ggml_tensor * w;
    int64_t             row;
    int64_t             hd;

    bool operator==(const row_key & other) const {
        return w == other.w && row == other.row && hd == other.hd;
    }
};

struct row_key_hash {
    size_t operator()(const row_key & k) const {
        size_t h = std::hash<uintptr_t>()((uintptr_t) k.w);
        h ^= std::hash<int64_t>()(k.row) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(k.hd)  + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
};

struct row_cache {
    std::mutex mu;
    std::unordered_map<row_key, std::shared_ptr<const std::vector<float>>, row_key_hash> rows;
    std::deque<row_key> order;
    size_t bytes = 0;
};

row_cache cache;
constexpr size_t cache_max_bytes = 64ull * 1024 * 1024;

// called with cache.mu held
void cache_evict() {
    while (cache.bytes > cache_max_bytes && !cache.order.empty()) {
        const row_key key = cache.order.front();
        cache.order.pop_front();
        const auto it = cache.rows.find(key);
        if (it != cache.rows.end()) {
            const size_t bytes = it->second->size()*sizeof(float);
            cache.bytes = cache.bytes > bytes ? cache.bytes - bytes : 0;
            cache.rows.erase(it);
        }
    }
}

void cache_drop(const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(cache.mu);
    if (w == nullptr) {
        cache.rows.clear();
        cache.order.clear();
        cache.bytes = 0;
        return;
    }
    for (auto it = cache.rows.begin(); it != cache.rows.end(); ) {
        if (it->first.w == w) {
            cache.bytes -= std::min(cache.bytes, it->second->size()*sizeof(float));
            it = cache.rows.erase(it);
        } else {
            ++it;
        }
    }
    std::deque<row_key> keep;
    for (const auto & key : cache.order) {
        if (cache.rows.count(key)) {
            keep.push_back(key);
        }
    }
    cache.order.swap(keep);
}

} // namespace

bool enabled() {
    static const bool value = ggml_env_flag("LLAMA_PLE_PREFETCH", true);
    return value;
}

bool debug_trace() {
    static const int level = ggml_env_int("LLAMA_LANES_DEBUG", 0);
    return level >= 3;
}

bool host_gather(const llama_model & model) {
    const auto * w = model.per_layer_tok_embd;
    return w != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer) &&
        !ggml_env_flag("LLAMA_PLE_GET_ROWS", false);
}

void gather(const ggml_tensor * w, int64_t hd, const rows_t & idx, out_t & out) {
    const size_t d = (size_t) hd;
    out.resize(idx.size() * d);
    if (idx.empty()) {
        return;
    }

    struct unique_row {
        int32_t id;
        size_t  first;
        size_t  count;
    };
    std::unordered_map<int32_t, size_t> seen;
    seen.reserve(idx.size());
    std::vector<unique_row> unique;
    unique.reserve(idx.size());
    std::vector<size_t> slot(idx.size());
    for (size_t r = 0; r < idx.size(); ++r) {
        const auto ins = seen.emplace(idx[r], unique.size());
        if (ins.second) {
            unique.push_back({idx[r], r, 1});
        } else {
            ++unique[ins.first->second].count;
        }
        slot[r] = ins.first->second;
    }

    std::vector<size_t> missing;   // indices into unique
    missing.reserve(unique.size());
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        for (size_t u = 0; u < unique.size(); ++u) {
            const auto it = cache.rows.find({w, unique[u].id, hd});
            if (it == cache.rows.end()) {
                missing.push_back(u);
            } else {
                memcpy(out.data() + unique[u].first*d, it->second->data(), d*sizeof(float));
            }
        }
    }

    if (!missing.empty()) {
        const auto * tt = ggml_get_type_traits(w->type);   // same dequant the CPU get_rows uses
        const char * base = (const char *) w->data;
        static const int n_thr_env = (int) ggml_env_int("LLAMA_PLE_THREADS", 8);
        // a decode step's few hundred rows are page faults into the table (a page-cache miss is a disk read, and
        // the APU's GTT leaves little page cache on this host), so they are read concurrently as soon as there
        // are a few per thread; prefill-sized gathers run at the full width as before
        const int n_thr = (int) std::max<int64_t>(1, std::min<int64_t>(n_thr_env, (int64_t) (missing.size() + 15)/16));
        auto work = [&](int t) {
            const size_t r0 = missing.size() * t / n_thr, r1 = missing.size() * (t + 1) / n_thr;
            for (size_t r = r0; r < r1; ++r) {
                const auto & u = unique[missing[r]];
                float * dst = out.data() + u.first*d;
                const char * row = base + (size_t) u.id * w->nb[1];
                if (w->type == GGML_TYPE_F32) {   // f32 has no to_float trait
                    memcpy(dst, row, d*sizeof(float));
                } else {
                    tt->to_float(row, dst, d);
                }
            }
        };
        if (n_thr == 1) {
            work(0);
        } else {
            std::vector<std::thread> thr;
            for (int t = 1; t < n_thr; ++t) { thr.emplace_back(work, t); }
            work(0);
            for (auto & th : thr) { th.join(); }
        }

        {
            std::lock_guard<std::mutex> lock(cache.mu);
            for (const size_t u : missing) {
                const auto & row = unique[u];
                // a singleton in a large gather is unlikely to be used again; caching it would only churn
                if (row.count == 1 && idx.size() >= 256) {
                    continue;
                }
                const row_key key{w, row.id, hd};
                if (cache.rows.count(key)) {
                    continue;
                }
                auto data = std::make_shared<std::vector<float>>(out.begin() + row.first*d,
                        out.begin() + (row.first + 1)*d);
                cache.rows.emplace(key, std::move(data));
                cache.order.push_back(key);
                cache.bytes += d*sizeof(float);
            }
            cache_evict();
        }
    }

    for (size_t r = 0; r < idx.size(); ++r) {
        const size_t first = unique[slot[r]].first;
        if (first != r) {
            memcpy(out.data() + r*d, out.data() + first*d, d*sizeof(float));
        }
    }
    if (debug_trace()) {
        LLAMA_LOG_INFO("ple gather: %zu rows, %zu unique, %zu cached, %zu dequantized\n",
                idx.size(), unique.size(), unique.size() - missing.size(), missing.size());
    }
}

void start(const llama_model * model, const ggml_tensor * w, int64_t hd, const rows_t & idx) {
    if (idx.empty()) {
        return;
    }
    {
        // a gather already queued for these rows, or a longer hint starting with them, covers them
        std::lock_guard<std::mutex> lock(pf_mu);
        for (const auto & q : pf) {
            if (q.model == model && q.idx.size() >= idx.size() && std::equal(idx.begin(), idx.end(), q.idx.begin())) {
                return;
            }
        }
    }

    prefetch e;
    e.model = model;
    e.idx = idx;
    e.out = std::make_shared<out_t>();
    const bool trace = debug_trace();
    if (trace) {
        LLAMA_LOG_INFO("ple prefetch: start %zu rows\n", idx.size());
    }
    try {
        e.done = std::async(std::launch::async,
            [w, hd, idx = e.idx, out = e.out, trace] {
                const int64_t t0 = trace ? ggml_time_us() : 0;
                gather(w, hd, idx, *out);
                if (trace) {
                    LLAMA_LOG_INFO("ple prefetch: gathered %zu rows in %.1f ms\n",
                            idx.size(), (ggml_time_us() - t0)/1000.0);
                }
            }).share();
    } catch (const std::system_error &) {
        return;   // no thread for it: set_input gathers synchronously as it would without a prefetch
    }

    prefetch old;
    {
        std::lock_guard<std::mutex> lock(pf_mu);
        if (pf.size() >= pf_max) {
            old = std::move(pf.front());
            pf.pop_front();
        }
        pf.push_back(std::move(e));
    }
    if (old.out) {
        old.done.wait();
    }
}

std::shared_ptr<out_t> take(const llama_model * model, const rows_t & idx, int64_t n_heads,
        int64_t hd, std::vector<int32_t> * missing, int * n_stale) {
    missing->clear();
    const int64_t n_tok = (int64_t) idx.size() / n_heads;
    const bool prefill = n_tok >= 64;
    auto group_hash = [n_heads](const int32_t * g) {
        uint64_t h = 1469598103934665603ull;
        for (int64_t k = 0; k < n_heads; ++k) {
            h = (h ^ (uint32_t) g[k]) * 1099511628211ull;
        }
        return h;
    };

    prefetch hit;
    prefetch best;
    size_t best_k = SIZE_MAX;   // its index in pf
    std::vector<int32_t> best_src; // per token of idx: its token in best, or -1
    std::vector<prefetch> dropped;
    {
        std::lock_guard<std::mutex> lock(pf_mu);
        for (auto it = pf.begin(); it != pf.end(); ++it) {
            // a gather whose rows start with these (a hinted chunk cut shorter) serves them as is. Prefill only:
            // a decode step's few rows can equal the first rows of a queued hint, and waiting would lose the hint
            const bool prefix_ok = prefill && it->idx.size() < 2*idx.size();
            if (it->model == model && (it->idx == idx || (prefix_ok && it->idx.size() > idx.size() &&
                    std::equal(idx.begin(), idx.end(), it->idx.begin()))) ) {
                hit = std::move(*it);
                pf.erase(it);
                break;
            }
        }
        if (!hit.out && prefill) {
            int64_t best_n = 0;
            std::unordered_map<uint64_t, int32_t> at;
            std::vector<int32_t> src(n_tok);
            for (size_t k = 0; k < pf.size(); ++k) {
                const auto & e = pf[k];
                if (e.model != model || e.idx.size() % n_heads != 0) {
                    continue;
                }
                at.clear();
                for (int64_t t = (int64_t) e.idx.size() / n_heads - 1; t >= 0; --t) {
                    at[group_hash(e.idx.data() + t*n_heads)] = (int32_t) t;
                }
                int64_t n = 0;
                for (int64_t t = 0; t < n_tok; ++t) {
                    const auto f = at.find(group_hash(idx.data() + t*n_heads));
                    src[t] = f != at.end() && std::equal(idx.begin() + t*n_heads, idx.begin() + (t + 1)*n_heads,
                                                         e.idx.begin() + (int64_t) f->second*n_heads) ? f->second : -1;
                    n += src[t] >= 0;
                }
                // a few shared n-grams (repeated text) are not worth the wait for another ubatch's gather
                if (n > best_n && n*2 >= n_tok) {
                    best_n   = n;
                    best_k   = k;
                    best_src = src;
                }
            }
            if (best_k != SIZE_MAX) {
                best = pf[best_k];   // a copy: shares the gather's output and future
            }
        }
        *n_stale = 0;
        if (prefill) {
            // age the entries this take did not use; drop the old ones (their gathers finished long ago)
            std::deque<prefetch> keep;
            for (size_t k = 0; k < pf.size(); ++k) {
                auto & e = pf[k];
                if (e.model == model) {
                    if (k == best_k) {
                        e.age = 0;
                    } else {
                        ++*n_stale;
                        if (++e.age > pf_max_age) {
                            dropped.push_back(std::move(e));
                            continue;
                        }
                    }
                }
                keep.push_back(std::move(e));
            }
            pf.swap(keep);
        } else if (!hit.out) {
            // a hinted decode batch (fewer than 64 tokens) that this step did not take is never coming: drop it
            std::deque<prefetch> keep;
            for (auto & e : pf) {
                if (e.model == model && e.idx.size() < (size_t) (64*n_heads)) {
                    dropped.push_back(std::move(e));
                } else {
                    keep.push_back(std::move(e));
                }
            }
            pf.swap(keep);
        }
    }
    for (auto & d : dropped) {
        d.done.wait();
    }
    if (hit.out) {
        hit.done.wait();
        return hit.out->size() == hit.idx.size()*hd ? hit.out : nullptr;
    }
    if (!best.out) {
        return nullptr;
    }
    best.done.wait();
    if (best.out->size() != best.idx.size()*hd) {
        return nullptr;   // a failed gather: ages out with the rest
    }
    auto rows = std::make_shared<out_t>(idx.size()*hd);
    const int64_t g = n_heads*hd;
    for (int64_t t = 0; t < n_tok; ++t) {
        if (best_src[t] >= 0) {
            std::copy(best.out->begin() + best_src[t]*g, best.out->begin() + (best_src[t] + 1)*g, rows->begin() + t*g);
        } else {
            missing->push_back((int32_t) t);
        }
    }
    return rows;
}

void drop(const llama_model * model) {
    std::vector<prefetch> dropped;
    {
        std::lock_guard<std::mutex> lock(pf_mu);
        for (auto it = pf.begin(); it != pf.end(); ) {
            if (model == nullptr || it->model == model) {
                dropped.push_back(std::move(*it));
                it = pf.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto & e : dropped) {
        if (e.out) {
            e.done.wait();
        }
    }
    cache_drop(model ? model->per_layer_tok_embd : nullptr);
}

} // namespace llama_ple
