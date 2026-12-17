#!/usr/bin/env python3
"""Export AngelSlim's Hy4-flash-DFly2-B6 safetensors as a fork-loadable GGUF.

B6 is the 3-MoE-layer DFly2 drafter (block size 6, attentive correction) from
the AngelSlim checkpoint. It carries no tokenizer/vocabulary or rope keys; this
script copies those from the target GGUF and maps the B6 tensor names onto the
fork's hy_v4_flash_dfly layout. Matrices are quantized to Q8_0; vectors and
biases stay F32. The expert gate_up tensor is split into gate and up.

usage: export_dfly2_b6.py TARGET.gguf B6.safetensors OUT.gguf
"""
import argparse
import json
import struct

import numpy as np
import gguf
from gguf import GGMLQuantizationType, quants

B6_BLOCK_SIZE = 6
B6_TARGET_LAYERS = [33, 37, 41]
B6_TARGET_TOPK = 2048
B6_MASK_TOKEN = 120009
B6_N_EXPERT = 128
B6_N_EXPERT_USED = 3
B6_EXPERT_FF = 1536
B6_EXPERT_LATENT = 1536
B6_N_EXPERT_SHARED = 1
B6_ROUTE_SCALE = 3.998
# the checkpoint ships no config: the routed experts take the trunk's clamp (gufo's B6 loader uses 10)
B6_SWIGLU_CLAMP = 10.0

F32 = GGMLQuantizationType.F32
Q8_0 = GGMLQuantizationType.Q8_0

# keys that describe the target trunk, not the drafter; all are replaced below
TARGET_GEOMETRY = {
    "block_count", "feed_forward_length", "attention.head_count",
    "attention.head_count_kv", "attention.layer_norm_rms_epsilon",
    "attention.key_length", "attention.value_length",
    "attention.key_length_mla", "attention.value_length_mla",
    "attention.q_lora_rank", "attention.kv_lora_rank",
    "attention.sliding_window", "attention.sliding_window_pattern",
    "attention.indexer.head_count", "attention.indexer.key_length",
    "attention.indexer.top_k", "attention.indexer.types",
    "attention.indexer.kpool", "attention.indexer.kpool_select_tail",
    "rope.dimension_count", "rope.freq_base", "rope.freq_base_swa",
    "rope.dimension_sections", "rope.scaling.type", "rope.scaling.factor",
    "rope.scaling.original_context_length", "embedding_length",
    "embedding_length_per_layer_input", "vocab_size", "expert_count",
    "expert_used_count", "expert_feed_forward_length",
    "expert_latent_length", "expert_shared_count", "expert_gating_func",
    "expert_weights_norm", "expert_weights_scale",
    "leading_dense_block_count", "hidden_correction", "mask_token_id",
    "num_speculative_tokens", "target_index_layers", "target_index_topk",
    "target_kv_layers", "mtp_fusion", "nextn_shared_target_tensors",
}


def b6_tensor_map(name: str):
    """B6 safetensors name -> (fork name, kind)."""
    if name.startswith("model.layers."):
        parts = name.split(".")
        idx = parts[2]
        tail = ".".join(parts[3:])
        layer = f"model.dfly_layers.{idx}"
        mlp = {
            "mlp.gate.weight": ("mlp.gate_inp.weight", "matrix_f32"),
            "mlp.expert_bias": ("mlp.expert_bias", "vector"),
            "mlp.routed_expert_down_proj.weight": ("mlp.routed_expert_down_proj.weight", "matrix"),
            "mlp.routed_expert_up_proj.weight": ("mlp.routed_expert_up_proj.weight", "matrix"),
            "mlp.experts.gate_up_proj": ("mlp.experts.gate_up_proj", "gate_up"),
            "mlp.experts.down_proj": ("mlp.experts.down_proj", "down"),
            "mlp.shared_experts.gate_proj.weight": ("mlp.shared_experts.gate_proj.weight", "matrix"),
            "mlp.shared_experts.up_proj.weight": ("mlp.shared_experts.up_proj.weight", "matrix"),
            "mlp.shared_experts.down_proj.weight": ("mlp.shared_experts.down_proj.weight", "matrix"),
            "mlp.combine_output_norm.weight": ("mlp.combine_output_norm.weight", "vector"),
            "post_attention_layernorm.weight": ("post_attention_layernorm.weight", "vector"),
            "input_layernorm.weight": ("input_layernorm.weight", "vector"),
        }
        if tail in mlp:
            mapped, kind = mlp[tail]
            return f"{layer}.{mapped}", kind
        if tail.endswith("learnable_sink_param") or (tail.endswith(".weight") and tail.split(".")[-2].endswith("norm")):
            return f"{layer}.{tail}", "vector"
        return f"{layer}.{tail}", "matrix"
    if name == "model.norm.weight":
        return "model.dfly_layers.final_norm.weight", "vector"
    if name.startswith("model.mtp_fusion."):
        tail = name[len("model.mtp_fusion."):]
        return f"model.dfly_layers.mtp_fusion.{tail}", "vector" if tail in ("enorm.weight", "hnorm.weight", "gate") else "matrix"
    if name.startswith("model.hidden_correction.attention."):
        tail = name[len("model.hidden_correction.attention."):]
        ac = {
            "q_in.weight": ("ac.q_in.weight", "matrix"),
            "q_a_layernorm.weight": ("ac.q_a_norm.weight", "vector"),
            "q_b_proj.weight": ("ac.q_b.weight", "matrix"),
            "kv_in.weight": ("ac.kv_in.weight", "matrix"),
            "kv_a_layernorm.weight": ("ac.kv_a_norm.weight", "vector"),
            "kv_b_proj.weight": ("ac.kv_b.weight", "matrix"),
            "o_proj.weight": ("ac.o.weight", "matrix"),
            "learnable_sink_param": ("ac.sinks", "vector"),
            "block_gate.weight": ("ac.block_gate.weight", "matrix"),
            "block_gate_bias": ("ac.block_gate_bias", "vector"),
            "block_rel_bias": ("ac.block_rel_bias", "vector"),
            "block_sink": ("ac.block_sink", "vector"),
        }
        if tail not in ac:
            raise KeyError(f"unmapped AC tensor: {name}")
        mapped, kind = ac[tail]
        return f"model.dfly_layers.{mapped}", kind
    if name.startswith("model.hidden_correction."):
        tail = name[len("model.hidden_correction."):]
        return f"model.dfly_layers.hidden_correction.{tail}", "vector" if tail.endswith("norm.weight") else "matrix"
    raise KeyError(f"unmapped B6 tensor: {name}")


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data_start = 8 + n
        data = f.read()
    return header, data_start, data


GGUF_MAGIC = b"GGUF"
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B",
       10: "Q", 11: "q", 12: "d"}
T_ARRAY = 9
T_STRING = 8


def wstr(b):
    return struct.pack("<Q", len(b)) + b


def wval(t, v):
    if t in FMT:
        return struct.pack("<" + FMT[t], v)
    if t == T_STRING:
        return wstr(v if isinstance(v, bytes) else str(v).encode())
    if t == T_ARRAY:
        subtype, items = v
        return struct.pack("<IQ", subtype, len(items)) + b"".join(wval(subtype, x) for x in items)
    raise SystemExit(f"cannot write metadata type {t}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="target GGUF (any shard)")
    ap.add_argument("b6", help="AngelSlim DFly2-B6 model.safetensors")
    ap.add_argument("out", help="draft GGUF to write")
    a = ap.parse_args()

    header, data_start, data = read_safetensors(a.b6)
    reader = gguf.GGUFReader(a.target)

    kv = {}

    def put(key, field):
        types = [int(t) for t in field.types]
        val = field.contents()
        if types[0] == T_ARRAY:
            kv[key] = (T_ARRAY, (types[1], val))
        else:
            kv[key] = (types[0], val)

    kv["general.architecture"] = (T_STRING, b"hy_v4_flash_dfly")
    for field in reader.fields.values():
        name = field.name
        if name == "general.architecture":
            continue
        if name.startswith("hy_v4_flash."):
            suffix = name[len("hy_v4_flash."):]
            if suffix in TARGET_GEOMETRY:
                continue
            put("hy_v4_flash_dfly." + suffix, field)
        elif name.startswith("tokenizer.") or name in ("general.name", "general.quantization_version"):
            put(name, field)

    # scalar / array helpers
    def K(key, t, v):
        kv[key] = (t, v)

    K("hy_v4_flash_dfly.block_count", 4, 3)
    K("hy_v4_flash_dfly.feed_forward_length", 4, B6_EXPERT_FF)
    K("hy_v4_flash_dfly.embedding_length", 4, 3072)
    K("hy_v4_flash_dfly.vocab_size", 4, 120832)
    K("hy_v4_flash_dfly.attention.head_count", 4, 32)
    K("hy_v4_flash_dfly.attention.head_count_kv", 4, 1)
    K("hy_v4_flash_dfly.attention.layer_norm_rms_epsilon", 6, 1e-5)
    K("hy_v4_flash_dfly.attention.key_length", 4, 576)
    K("hy_v4_flash_dfly.attention.value_length", 4, 512)
    K("hy_v4_flash_dfly.attention.key_length_mla", 4, 256)
    K("hy_v4_flash_dfly.attention.value_length_mla", 4, 256)
    K("hy_v4_flash_dfly.attention.q_lora_rank", 4, 1024)
    K("hy_v4_flash_dfly.attention.kv_lora_rank", 4, 512)
    K("hy_v4_flash_dfly.attention.sliding_window", 4, 512)
    K("hy_v4_flash_dfly.rope.dimension_count", 4, 64)
    K("hy_v4_flash_dfly.rope.freq_base", 6, 10000000.0)
    K("hy_v4_flash_dfly.rope.freq_base_swa", 6, 10000.0)
    K("hy_v4_flash_dfly.rope.dimension_sections", T_ARRAY, (5, [12, 10, 10, 0]))
    K("hy_v4_flash_dfly.expert_count", 4, B6_N_EXPERT)
    K("hy_v4_flash_dfly.expert_used_count", 4, B6_N_EXPERT_USED)
    K("hy_v4_flash_dfly.expert_feed_forward_length", 4, B6_EXPERT_FF)
    K("hy_v4_flash_dfly.expert_latent_length", 4, B6_EXPERT_LATENT)
    K("hy_v4_flash_dfly.expert_shared_count", 4, B6_N_EXPERT_SHARED)
    K("hy_v4_flash_dfly.expert_gating_func", 4, 2)
    K("hy_v4_flash_dfly.expert_weights_norm", 7, True)
    K("hy_v4_flash_dfly.expert_weights_scale", 6, B6_ROUTE_SCALE)
    K("hy_v4_flash_dfly.swiglu_clamp_exp", 6, B6_SWIGLU_CLAMP)
    K("hy_v4_flash_dfly.leading_dense_block_count", 4, 0)
    K("hy_v4_flash_dfly.hidden_correction", 7, True)
    K("hy_v4_flash_dfly.attentive_correction", 7, True)
    K("hy_v4_flash_dfly.confidence_head", 7, False)
    K("hy_v4_flash_dfly.is_moe", 7, True)
    K("hy_v4_flash_dfly.block_size", 4, B6_BLOCK_SIZE)
    K("hy_v4_flash_dfly.num_speculative_tokens", 4, B6_BLOCK_SIZE - 1)
    K("hy_v4_flash_dfly.mask_token_id", 4, B6_MASK_TOKEN)
    K("hy_v4_flash_dfly.target_index_layers", T_ARRAY, (5, B6_TARGET_LAYERS))
    K("hy_v4_flash_dfly.target_index_topk", 4, B6_TARGET_TOPK)
    K("hy_v4_flash_dfly.target_kv_layers", T_ARRAY, (5, B6_TARGET_LAYERS))
    K("hy_v4_flash_dfly.mtp_fusion", T_STRING, b"slot0")
    K("hy_v4_flash_dfly.nextn_shared_target_tensors", 7, True)

    tensors = []  # (name, dims, type, bytes)

    def add(name, dims, qtype, raw):
        tensors.append((name, list(dims), int(qtype), raw))

    for name, info in header.items():
        if name == "__metadata__":
            continue
        mapped, kind = b6_tensor_map(name)
        shape = info["shape"]
        off0, off1 = info["data_offsets"]
        raw = data[off0:off1]
        if info["dtype"] == "BF16":
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype=np.float32)
        else:
            raise SystemExit(f"{name}: unsupported dtype {info['dtype']}")

        if kind == "gate_up":
            e, two_f, l = shape
            assert two_f == 2 * B6_EXPERT_FF and l == B6_EXPERT_LATENT
            x = arr.reshape(e, two_f, l)
            base = mapped.removesuffix(".gate_up_proj")
            for part, sl in (("gate_exps", slice(0, B6_EXPERT_FF)), ("up_exps", slice(B6_EXPERT_FF, 2 * B6_EXPERT_FF))):
                mat = x[:, sl, :].reshape(e * B6_EXPERT_FF, l)
                q = quants.quantize(mat, Q8_0)
                add(base + f".{part}.weight", [l, B6_EXPERT_FF, e], Q8_0, q.tobytes())
        elif kind == "down":
            e, l, f = shape
            assert l == B6_EXPERT_LATENT and f == B6_EXPERT_FF
            down = arr.reshape(e * l, f)
            base = mapped.removesuffix(".down_proj")
            q = quants.quantize(down, Q8_0)
            add(base + ".down_exps.weight", [f, l, e], Q8_0, q.tobytes())
        elif kind == "vector":
            if len(shape) == 2 and name.endswith(("block_gate_bias", "block_rel_bias")):
                add(mapped, [shape[1], shape[0]], F32, arr.reshape(-1).tobytes())
            else:
                add(mapped, shape, F32, arr.reshape(-1).tobytes())
        elif kind == "matrix":
            q = quants.quantize(arr.reshape(shape), Q8_0)
            add(mapped, list(reversed(shape)), Q8_0, q.tobytes())
        elif kind == "matrix_f32":
            add(mapped, list(reversed(shape)), F32, arr.reshape(-1).tobytes())
        else:
            raise AssertionError(kind)

    align = 32
    hdr = GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, (t, v) in kv.items():
        hdr += wstr(key.encode()) + struct.pack("<I", t) + wval(t, v)
    infos = b""
    off = 0
    for name, dims, qtype, raw in tensors:
        infos += wstr(name.encode()) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", qtype, off)
        off = (off + len(raw) + align - 1) // align * align
    hdr += infos
    data_start = (len(hdr) + align - 1) // align * align
    with open(a.out, "wb") as f:
        f.write(hdr)
        f.write(b"\0" * (data_start - len(hdr)))
        off = 0
        for name, dims, qtype, raw in tensors:
            f.seek(data_start + off)
            f.write(raw)
            off = (off + len(raw) + align - 1) // align * align
        f.truncate(data_start + off)
    print(f"wrote {a.out}: {len(tensors)} tensors, {off // 1000000} MB")


if __name__ == "__main__":
    main()
