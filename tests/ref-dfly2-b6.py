#!/usr/bin/env python3
"""Float64 reference of one DFly2-B6 draft round, compared stage by stage against the fork's graphs.

usage: ref-dfly2-b6.py TARGET.gguf B6.gguf DUMP_DIR [--block {bidir,causal}] [--combine {ffn,residual}]
                                     [--routed-clamp 10] [--tol 3e-2]

DUMP_DIR comes from `test-dfly2-b6 TARGET B6 dump=DIR`: the target's taps and cache rows at the frontier,
the block's tokens, and the intermediates the fork's block and head graphs produced for them. This script
recomputes the round from the GGUF weights (the same Q8_0 matrices the fork loads, dequantized) in float64
and prints the relative L2 error of every stage, each from the fork's own inputs. The semantics follow gufo's
hy4-gufo-extension drafter (runtime/hy4_dfly.cpp) and the trunk: the post-FFN norm is applied to the MoE output
before the residual add (`--combine residual` norms the residual inside it instead and drafts nothing), the
routed experts clamp their SwiGLU at 10, and the shared experts and the hidden correction do not clamp.
Every slot attends to the whole block (`--block causal` is maya's layout).

The fork's dump comes from its CPU path, whose matmuls round the activations to q8_0: matmul stages differ
by 1e-3 to 2e-2, exact stages (norms, adds, masks, softmaxes) by float32 rounding, and a wrong formula by
O(1). Exit status is non-zero when a stage exceeds --tol or a draft disagrees with the fork outside a near tie.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES, GGUFReader, dequantize  # noqa: E402

HEAD_K, KV_LORA, NOPE, HEAD_V, HEADS = 256, 512, 192, 256, 32


class Weights:
    """A GGUF's tensors, dequantized to float64 in GGUF order (ne0 fastest): get() gives (..., ne1, ne0)."""

    def __init__(self, path):
        self.path = path
        self.reader = GGUFReader(path)
        self.by_name = {t.name: t for t in self.reader.tensors}
        self.cache = {}

    def tensor(self, name):
        t = self.by_name.get(name)
        if t is None:
            raise SystemExit(f"{name}: not in {self.path}")
        return t

    def rows(self, name, start=0, count=None):
        """Rows [start, start + count) of the tensor (a row is ne0 wide; rows run over ne1, then ne2)."""
        t = self.tensor(name)
        n_rows = int(np.prod(t.shape[1:]))
        count = n_rows - start if count is None else count
        ne0 = int(t.shape[0])
        if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            dt = np.float32 if t.tensor_type == GGMLQuantizationType.F32 else np.float16
            flat = np.ascontiguousarray(t.data).reshape(-1).view(dt)
            return flat[start * ne0:(start + count) * ne0].astype(np.float64)
        bs, ts = GGML_QUANT_SIZES[t.tensor_type]
        raw = np.ascontiguousarray(t.data).reshape(-1).view(np.uint8)
        row_bytes = ne0 // bs * ts
        blocks = raw[start * row_bytes:(start + count) * row_bytes].reshape(-1, ts)
        out = dequantize(blocks, t.tensor_type).astype(np.float64).reshape(-1, bs)
        return out.reshape(count, ne0)

    def get(self, name):
        if name not in self.cache:
            t = self.tensor(name)
            full = self.rows(name, 0, int(np.prod(t.shape)) // int(t.shape[0]))
            self.cache[name] = full.reshape(tuple(int(s) for s in t.shape[::-1]))
        return self.cache[name]


def read_meta(path):
    meta = {}
    for line in open(path):
        k, *v = line.split()
        meta[k] = int(v[0]) if len(v) == 1 else [int(x) for x in v]
    return meta


class Dump:
    def __init__(self, d):
        self.dir = d
        self._dims = {}

    def raw(self, name, dtype):
        return np.fromfile(os.path.join(self.dir, name), dtype=dtype)

    def dims(self, prefix):
        if prefix not in self._dims:
            out = []
            for line in open(os.path.join(self.dir, prefix + "dims.txt")):
                p = line.split()
                out.append((int(p[0]), " ".join(p[1:-5]), p[-5], [int(x) for x in p[-4:]]))
            self._dims[prefix] = out
        return self._dims[prefix]

    def captured(self, prefix, name, nth=0):
        """The nth captured node called `name`, shaped (ne3, ne2, ne1, ne0); None when the dump lacks it."""
        seen = 0
        for idx, n, typ, ne in self.dims(prefix):
            if n == name:
                if seen == nth:
                    dt = np.float32 if typ == "f32" else np.int32
                    return self.raw(f"{prefix}{idx}_{n}.{typ}", dt).reshape(tuple(ne[::-1]))
                seen += 1
        return None


def rmsnorm(x, w, eps=1e-5):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, pos, base, sections=(12, 10, 10, 0)):
    """The reference's interleaved RoPE as the fork stores it: pairs (2i, 2i + 1) of the input turn by
    pos * base^(-2i/n), and the result is laid out as NeoX halves (all even elements, then all odd ones),
    the order the target's cache and the fork's graphs keep. Text carries t on every position plane."""
    n = x.shape[-1]
    half = n // 2
    i = np.arange(half)
    plane = np.searchsorted(np.cumsum(sections), i, side="right")
    p = np.asarray(pos, dtype=np.float64)  # one position per leading token (x is (tokens, ..., n))
    planes = np.stack([p, p, p, p], axis=0)
    ang = np.moveaxis(planes[plane] * (base ** (-2.0 * i / n))[:, None], 0, -1)  # (tokens, half)
    ang = ang.reshape((ang.shape[0],) + (1,) * (x.ndim - 2) + (half,))
    cos, sin = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return np.concatenate([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


def swiglu(g, u, limit=0.0):
    if limit > 0.0:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    return silu(g) * u


def sink_softmax(scores, sink):
    """Probabilities over the last axis with one more, denominator-only term `sink` (one per row)."""
    sink = np.asarray(sink, dtype=np.float64).reshape(-1, 1)
    m = np.maximum(np.max(scores, axis=-1, keepdims=True), sink)
    e = np.exp(scores - m)
    return e / (np.exp(sink - m) + np.sum(e, axis=-1, keepdims=True))


class Compare:
    def __init__(self, tol):
        self.tol = tol
        self.rows = []
        self.bad = []

    def __call__(self, stage, fork, ref, exact=False, tol=None):
        tol = self.tol if tol is None else tol
        if fork is None:
            self.rows.append((stage, float("nan"), float("nan"), "missing in the dump"))
            self.bad.append(stage)
            return
        a = np.asarray(fork, dtype=np.float64).reshape(-1)
        b = np.asarray(ref, dtype=np.float64).reshape(-1)
        if a.shape != b.shape:
            self.rows.append((stage, float("nan"), float("nan"), f"shape {a.shape} vs {b.shape}"))
            self.bad.append(stage)
            return
        if exact:
            rel = 0.0 if np.array_equal(a, b) else 1.0
            mx = float(np.max(np.abs(a - b)))
            note = "same" if rel == 0.0 else f"{int(np.sum(a != b))} differ"
        else:
            num, den = np.sum((a - b) ** 2), np.sum(b * b)
            rel = float(np.sqrt(num / den)) if den > 0 else float(np.sqrt(num))
            mx = float(np.max(np.abs(a - b)))
            note = ""
        self.rows.append((stage, rel, mx, note))
        if not np.isfinite(rel) or rel > tol:
            self.bad.append(stage)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target")
    ap.add_argument("draft")
    ap.add_argument("dump")
    ap.add_argument("--block", choices=("bidir", "causal"), default="bidir")
    ap.add_argument("--combine", choices=("ffn", "residual"), default="ffn")
    ap.add_argument("--routed-clamp", type=float, default=10.0)
    ap.add_argument("--rope-base", type=float, default=1e7)
    ap.add_argument("--tol", type=float, default=3e-2)
    a = ap.parse_args()

    d = Dump(a.dump)
    meta = read_meta(os.path.join(a.dump, "meta.txt"))
    head_meta = {}
    for line in open(os.path.join(a.dump, "head_meta.txt")):
        k, token, pos, best = (int(v) for v in line.split())
        head_meta[k] = (token, pos, best)

    E, L, T, LAT, pos0 = meta["n_embd"], meta["n_layer"], meta["block_size"], meta["n_latent"], meta["pos0"]
    n_cells = meta["n_cells"]
    last = L - 1
    draft, target = Weights(a.draft), Weights(a.target)
    cmp = Compare(a.tol)
    P = "model.dfly_layers."

    h_tap = d.raw("h_tap.f32", np.float32).astype(np.float64)
    picks = [d.raw(f"picks_{i}.i32", np.int32) for i in range(L)]
    mask = [d.raw(f"mask_{i}.f32", np.float32).astype(np.float64) for i in range(L)]
    cache = [d.raw(f"cache_{i}.f16", np.float16).astype(np.float64).reshape(n_cells, LAT) for i in range(L)]
    tokens = d.raw("block_tokens.i32", np.int32)
    pos = pos0 + np.arange(T)
    scale = 1.0 / np.sqrt(HEAD_K)

    tok_embd = d.captured("block_", "dfly2_tok_embd").reshape(T, E)  # the anchor and mask rows as the fork dequantized them
    emb = {int(tokens[0]): tok_embd[0].astype(np.float64), int(tokens[1]): tok_embd[1].astype(np.float64)}

    def embedding(tok):
        tok = int(tok)
        if tok not in emb:
            emb[tok] = target.rows("token_embd.weight", tok, 1)[0]
        return emb[tok]

    def anchor(name, nth=0):
        """A tensor the fork computed, to re-anchor the reference on it: every stage is then one op away from
        the fork's own inputs, and a stage's error is its own arithmetic, not the chain's."""
        t = d.captured("block_", name, nth)
        return None if t is None else t.astype(np.float64).reshape(T, -1)

    # ---- the block: embeddings, the anchor's fusion with the target's state, three MoE layers
    x = np.stack([embedding(t) for t in tokens])
    enorm, hnorm = draft.get(P + "mtp_fusion.enorm.weight"), draft.get(P + "mtp_fusion.hnorm.weight")
    eh, fgate = draft.get(P + "mtp_fusion.eh_proj.weight"), draft.get(P + "mtp_fusion.gate")
    fused = np.zeros((T, E))
    fused[0] = (eh @ np.concatenate([rmsnorm(x[0], enorm), rmsnorm(h_tap, hnorm)])) * fgate
    x = x + fused
    cmp("block input (embeddings + slot 0 fusion)", anchor("dfly2_fused"), x)

    for il in range(L):
        q = f"{P}{il}."
        s = q + "self_attn."
        f_x = anchor("dfly2_fused") if il == 0 else anchor(f"dfly2_x-{il - 1}")
        xn = rmsnorm(f_x, draft.get(q + "input_layernorm.weight"))
        cmp(f"layer {il} attn norm", anchor(f"dfly2_xn-{il}"), xn)
        f_xn = anchor(f"dfly2_xn-{il}")
        qr = rmsnorm(f_xn @ draft.get(s + "q_a_proj.weight").T, draft.get(s + "q_a_layernorm.weight"))
        kva = f_xn @ draft.get(s + "kv_a_proj_with_mqa.weight").T
        kcur = np.concatenate([rmsnorm(kva[:, :KV_LORA], draft.get(s + "kv_a_layernorm.weight")),
                               rope(kva[:, KV_LORA:], pos, a.rope_base)], axis=-1)
        cmp(f"layer {il} block key", d.captured("block_", f"dfly2_kcur-{il}").reshape(T, LAT), kcur)
        qh = (qr @ draft.get(s + "q_b_proj.weight").T).reshape(T, HEADS, HEAD_K)
        kv_b = draft.get(s + "kv_b_proj.weight").reshape(HEADS, NOPE + HEAD_V, KV_LORA)
        wk, wv = kv_b[:, :NOPE, :], kv_b[:, NOPE:, :]
        Q = np.concatenate([np.einsum("thc,hci->thi", qh[..., :NOPE], wk), rope(qh[..., NOPE:], pos, a.rope_base)], axis=-1)
        cmp(f"layer {il} block query", d.captured("block_", f"dfly2_q-{il}"), Q)

        rows_k = cache[il][picks[il]]  # (n_sel, LAT)
        sinks = draft.get(s + "learnable_sink_param")
        att = np.zeros((T, HEADS, KV_LORA))
        for t in range(T):
            # the picks, then the block's rows: all of them, or the causal part up to t
            n_rows = T if a.block == "bidir" else t + 1
            keys = np.concatenate([rows_k, kcur[:n_rows]])
            m = np.concatenate([mask[il], np.zeros(n_rows)])
            att[t] = sink_softmax((Q[t] @ keys.T) * scale + m, sinks) @ keys[:, :KV_LORA]
        cmp(f"layer {il} block attention", d.captured("block_", f"dfly2_att-{il}"), att)
        f_att = d.captured("block_", f"dfly2_att-{il}").astype(np.float64).reshape(T, HEADS, KV_LORA)
        attv = np.einsum("thc,hvc->thv", f_att, wv).reshape(T, HEADS * HEAD_V)
        cmp(f"layer {il} attention value", d.captured("block_", f"dfly2_attn_val-{il}").reshape(T, -1), attv)
        gate = 1.0 / (1.0 + np.exp(-(f_xn @ draft.get(s + "linear_gate.weight").T)))
        cmp(f"layer {il} attention gate", d.captured("block_", f"dfly2_gate-{il}").reshape(T, -1), gate)
        f_attv = d.captured("block_", f"dfly2_attn_val-{il}").astype(np.float64).reshape(T, -1)
        f_gate = d.captured("block_", f"dfly2_gate-{il}").astype(np.float64).reshape(T, -1)
        o = (f_attv * f_gate) @ draft.get(s + "o_proj.weight").T
        cmp(f"layer {il} wo", d.captured("block_", f"dfly2_wo-{il}"), o)
        f_o = d.captured("block_", f"dfly2_wo-{il}").astype(np.float64)
        x_attn = f_x + rmsnorm(f_o, draft.get(s + "post_proj_norm.weight"))
        cmp(f"layer {il} residual after attention", anchor(f"dfly2_x_attn-{il}"), x_attn)

        # MoE FFN
        f_xa = anchor(f"dfly2_x_attn-{il}")
        xn = rmsnorm(f_xa, draft.get(q + "post_attention_layernorm.weight"))
        cmp(f"layer {il} FFN norm", anchor(f"dfly2_ffn_xn-{il}"), xn)
        f_xn = anchor(f"dfly2_ffn_xn-{il}")
        logits = f_xn @ draft.get(q + "mlp.gate_inp.weight").T
        cmp(f"layer {il} router logits", d.captured("block_", f"dfly2_moe_logits-{il}"), logits)
        f_logits = d.captured("block_", f"dfly2_moe_logits-{il}").astype(np.float64).reshape(T, -1)
        probs = 1.0 / (1.0 + np.exp(-f_logits))
        sel = probs + draft.get(q + "mlp.expert_bias")
        ids = np.argsort(-sel, axis=-1, kind="stable")[:, :3]
        cmp(f"layer {il} routed expert ids", d.captured("block_", f"ffn_moe_topk-{il}").reshape(T, 3), ids, exact=True)
        f_ids = d.captured("block_", f"ffn_moe_topk-{il}").reshape(T, 3)
        w = np.take_along_axis(probs, ids, axis=-1)
        w = w / np.maximum(w.sum(axis=-1, keepdims=True), 6.103515625e-5) * 3.998
        cmp(f"layer {il} routed weights", d.captured("block_", f"ffn_moe_weights_scaled-{il}").reshape(T, 3), w)
        f_w = d.captured("block_", f"ffn_moe_weights_scaled-{il}").astype(np.float64).reshape(T, 3)
        latent = f_xn @ draft.get(q + "mlp.routed_expert_down_proj.weight").T
        n_ff = latent.shape[1]
        f_moe = d.captured("block_", f"dfly2_moe_out-{il}")
        moe = np.zeros((T, n_ff))
        for t in range(T):
            for j in range(3):
                e = int(f_ids[t, j])
                lat = latent[t]
                g = lat @ draft.rows(q + "mlp.experts.gate_exps.weight", e * n_ff, n_ff).T
                u = lat @ draft.rows(q + "mlp.experts.up_exps.weight", e * n_ff, n_ff).T
                down = draft.rows(q + "mlp.experts.down_exps.weight", e * n_ff, n_ff)
                moe[t] += (swiglu(g, u, a.routed_clamp) * f_w[t, j]) @ down.T
        cmp(f"layer {il} routed sum", f_moe, moe)
        f_moe = d.captured("block_", f"dfly2_moe_out-{il}").astype(np.float64).reshape(T, n_ff)
        sh = swiglu(f_xn @ draft.get(q + "mlp.shared_experts.gate_proj.weight").T,
                    f_xn @ draft.get(q + "mlp.shared_experts.up_proj.weight").T)
        shexp = sh @ draft.get(q + "mlp.shared_experts.down_proj.weight").T
        cmp(f"layer {il} shared expert", d.captured("block_", f"dfly2_shexp-{il}"), shexp)
        f_shexp = d.captured("block_", f"dfly2_shexp-{il}").astype(np.float64)
        routed_up = f_moe @ draft.get(q + "mlp.routed_expert_up_proj.weight").T
        cmp(f"layer {il} routed up", d.captured("block_", f"dfly2_moe_up-{il}"), routed_up)
        f_rup = d.captured("block_", f"dfly2_moe_up-{il}").astype(np.float64)
        up = f_rup + f_shexp
        cn = draft.get(q + "mlp.combine_output_norm.weight")
        if a.combine == "residual":
            x = rmsnorm(f_xa + up, cn)
        else:
            x = f_xa + rmsnorm(up, cn)
            cmp(f"layer {il} FFN out (trunk norm)", d.captured("block_", f"dfly2_ffn_out-{il}"), rmsnorm(up, cn))
        cmp(f"layer {il} FFN out ({a.combine} norm) + residual", anchor(f"dfly2_x-{il}"), x)
    h = rmsnorm(anchor(f"dfly2_x-{last}"), draft.get(P + "final_norm.weight"))
    cmp("slot states (final norm)", d.raw("h.f32", np.float32).reshape(T, E), h)
    f_h = d.raw("h.f32", np.float32).astype(np.float64).reshape(T, E)

    # ---- the head: the hidden correction, then the attentive correction over the last tapped layer's picks
    # and the block keys of the slots drafted so far, then the target's LM head
    c_hnorm, c_enorm = draft.get(P + "hidden_correction.hidden_norm.weight"), draft.get(P + "hidden_correction.embed_norm.weight")
    c_gate, c_up, c_down = (draft.get(P + f"hidden_correction.{n}_proj.weight") for n in ("gate", "up", "down"))
    ac = P + "ac."
    ac_q_in, ac_q_a_norm, ac_q_b = draft.get(ac + "q_in.weight"), draft.get(ac + "q_a_norm.weight"), draft.get(ac + "q_b.weight")
    ac_kv_in, ac_kv_a_norm = draft.get(ac + "kv_in.weight"), draft.get(ac + "kv_a_norm.weight")
    ac_kv_b = draft.get(ac + "kv_b.weight").reshape(HEADS, NOPE + HEAD_V, KV_LORA)
    ac_wk, ac_wv = ac_kv_b[:, :NOPE, :], ac_kv_b[:, NOPE:, :]
    ac_o, ac_sinks = draft.get(ac + "o.weight"), draft.get(ac + "sinks")
    b_gate, b_gate_bias, b_rel, b_sink = (draft.get(ac + n) for n in ("block_gate.weight", "block_gate_bias", "block_rel_bias", "block_sink"))
    out_head = target.rows("output.weight")  # (n_vocab, E)
    rows_k = cache[last][picks[last]]
    n_agree = 0
    for k in range(T):
        p = f"head{k}_"
        token, hpos, fbest = head_meta[k]
        hs = f_h[k]
        cat = np.concatenate([rmsnorm(hs, c_hnorm), rmsnorm(embedding(token), c_enorm)])
        hk = hs + swiglu(cat @ c_gate.T, cat @ c_up.T) @ c_down.T
        cmp(f"head {k} hidden correction", d.captured(p, "dfly2_hcorr", 0).reshape(E), hk)
        f_hk = d.captured(p, "dfly2_hcorr", 0).astype(np.float64).reshape(E)
        qr = rmsnorm(cat @ ac_q_in.T, ac_q_a_norm)
        kva = cat @ ac_kv_in.T
        key = np.concatenate([rmsnorm(kva[:KV_LORA], ac_kv_a_norm), rope(kva[KV_LORA:][None], [hpos], a.rope_base)[0]])
        cmp(f"head {k} AC key", d.raw(p + "ac_key.f32", np.float32).astype(np.float64), key)
        qh = (qr @ ac_q_b.T).reshape(HEADS, HEAD_K)
        Q = np.concatenate([np.einsum("hc,hci->hi", qh[:, :NOPE], ac_wk), rope(qh[:, NOPE:], np.full(HEADS, hpos), a.rope_base)], axis=-1)
        att = sink_softmax((Q @ rows_k.T) * scale + mask[last], ac_sinks) @ rows_k[:, :KV_LORA]
        prev = d.raw(p + "ac_prev.f32", np.float32).astype(np.float64).reshape(T, LAT)  # the fork's block keys
        blk = np.concatenate([prev[:k], key[None]])  # slots 0..k - 1, then the current key
        dist = np.concatenate([k - np.arange(k), [0]])
        g = np.tanh(cat @ b_gate.T + b_gate_bias[:, k])
        att = att + g[:, None] * (sink_softmax((Q @ blk.T) * scale + b_rel[:, dist], b_sink) @ blk[:, :KV_LORA])
        hk2 = f_hk + np.einsum("hc,hvc->hv", att, ac_wv).reshape(HEADS * HEAD_V) @ ac_o.T
        cmp(f"head {k} corrected state", d.captured(p, "dfly2_corrected", 0).reshape(E), hk2)
        f_hk2 = d.captured(p, "dfly2_corrected", 0).astype(np.float64).reshape(E)
        logits = f_hk2 @ out_head.T
        flogits = d.raw(p + "logits.f32", np.float32).astype(np.float64)
        cmp(f"head {k} logits (from the fork's state)", flogits, logits, tol=0.05)
        best = int(np.argmax(logits))
        order = np.argsort(-logits)
        gap = float(logits[order[0]] - logits[order[1]])
        if best != fbest:
            # a fork top-1 that sits in the reference's near tie is activation rounding, not a formula
            near_tie = fbest == order[1] and gap < 0.5
            cmp(f"head {k} draft", np.array([float(fbest)]), np.array([float(best)]), tol=1.0 if near_tie else 0.0)
        n_agree += best == fbest
        print(f"head {k}: fork argmax {fbest}, reference argmax {best} (top {order[:3].tolist()}, gap {gap:.3f},"
              f" fork logit at reference top {flogits[best]:.3f} vs its own {flogits[fbest]:.3f})")
    print(f"drafts agreeing with the fork: {n_agree}/{T}")

    print(f"{'stage':52s} {'rel l2':>10s} {'max abs':>10s}")
    for stage, rel, mx, note in cmp.rows:
        print(f"{stage:52s} {rel:10.2e} {mx:10.2e} {note}")
    print(f"combine={a.combine} routed_clamp={a.routed_clamp}: {len(cmp.rows) - len(cmp.bad)}/{len(cmp.rows)} stages within {a.tol:g}")
    return 0 if not cmp.bad else 1


if __name__ == "__main__":
    sys.exit(main())
