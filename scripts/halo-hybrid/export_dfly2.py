#!/usr/bin/env python3
"""Turn a published Hy4 Flash DFly2 GGUF into a fork-loadable draft model.

The published file carries the five drafter blocks but none of the target's
vocabulary, tokenizer or rope keys. This script keeps its tensors byte for byte
and supplies those keys from the target GGUF, like export_mtp.py does for the
NextN block. The output is used as `-md` with `-dft dfly2`.

usage: export_dfly2.py TARGET.gguf DFLY2.gguf OUT.gguf
"""
import argparse
import struct

GGUF_MAGIC = b"GGUF"
FMT = {0: "b", 1: "b", 2: "h", 3: "h", 4: "i", 5: "i", 6: "f", 7: "?",
       10: "Q", 11: "q", 12: "d"}
T_BOOL, T_STR, T_ARR = 7, 8, 9


def ggml_type_size(t):
    return {0: 4, 1: 2, 25: 2, 26: 4, 27: 8, 28: 8, 30: 2}.get(t, 1)


def read_gguf(path):
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise SystemExit(f"{path}: not a GGUF file")

        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr():
            return f.read(rd("Q"))

        def rval(t):
            if t in FMT:
                return rd(FMT[t])
            if t == T_STR:
                return rstr()
            if t == T_ARR:
                et = rd("I")
                n = rd("Q")
                return (et, [rval(et) for _ in range(n)])
            raise SystemExit(f"{path}: unknown metadata type {t}")

        version = rd("I")
        nt = rd("Q")
        nkv = rd("Q")
        kv = [(rstr().decode(), t := rd("I"), rval(t)) for _ in range(nkv)]
        tensors = []
        for _ in range(nt):
            name = rstr().decode()
            nd = rd("I")
            dims = [rd("Q") for _ in range(nd)]
            ty = rd("I")
            off = rd("Q")
            tensors.append((name, dims, ty, off))
        align = 32
        for k, t, v in kv:
            if k == "general.alignment":
                align = v
        data_start = (f.tell() + align - 1) // align * align
        return version, kv, tensors, data_start, align


def wstr(b):
    return struct.pack("<Q", len(b)) + b


def wval(t, v):
    if t in FMT:
        return struct.pack("<" + FMT[t], v)
    if t == T_STR:
        return wstr(v)
    if t == T_ARR:
        et, items = v
        return struct.pack("<IQ", et, len(items)) + b"".join(wval(et, x) for x in items)
    raise SystemExit(f"cannot write metadata type {t}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="the target model GGUF (any shard)")
    ap.add_argument("dfly", help="the published *.dfly2 GGUF")
    ap.add_argument("out", help="the draft GGUF to write")
    a = ap.parse_args()

    t_ver, t_kv, _, _, _ = read_gguf(a.target)
    d_ver, d_kv, d_tensors, d_data, align = read_gguf(a.dfly)
    if t_ver != d_ver:
        raise SystemExit(f"GGUF version mismatch: {t_ver} vs {d_ver}")
    t_arch = next(v.decode() for k, t, v in t_kv if k == "general.architecture")
    d_arch = next(v.decode() for k, t, v in d_kv if k == "general.architecture")
    if d_arch != "hy_v4_flash_dfly":
        raise SystemExit(f"{a.dfly}: expected a hy_v4_flash_dfly file, got {d_arch}")

    # The target's vocabulary and rope keys, under the drafter's prefix. The
    # drafter's own geometry overrides them below.
    kv = {}
    for k, t, v in t_kv:
        if k.startswith("split."):
            continue
        out_k = d_arch + "." + k[len(t_arch) + 1:] if k.startswith(t_arch + ".") else k
        kv[out_k] = (t, v)

    for k, t, v in d_kv:
        if k.startswith(d_arch + "."):
            kv[k] = (t, v)
    kv["general.architecture"] = (T_STR, d_arch.encode())
    kv[f"{d_arch}.nextn_shared_target_tensors"] = (T_BOOL, True)

    # the published file has no ffn width; the gate projection carries it
    n_ff = next(dims[1] for name, dims, _, _ in d_tensors if name.endswith("mlp.gate_proj.weight"))
    kv[f"{d_arch}.feed_forward_length"] = (4, n_ff)

    out_kv = [(k, t, v) for k, (t, v) in sorted(kv.items())]
    hdr = GGUF_MAGIC + struct.pack("<IQQ", d_ver, len(d_tensors), len(out_kv))
    for k, t, v in out_kv:
        hdr += wstr(k.encode()) + struct.pack("<I", t) + wval(t, v)
    # tensor offsets are relative to the data section
    blocks = dict((t, (1, ggml_type_size(t))) for t in range(0, 43))
    blocks.update({2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
                   8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110),
                   12: (256, 144), 14: (256, 210), 16: (256, 66),
                   17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
                   21: (256, 110), 22: (256, 82), 23: (256, 136), 30: (1, 2)})
    infos = b""
    off = 0
    layout = []
    for name, dims, ty, src in d_tensors:
        n = 1
        for d in dims:
            n *= d
        bs, ts = blocks[ty]
        if n % bs:
            raise SystemExit(f"{name}: invalid element count for type {ty}")
        nbytes = n // bs * ts
        infos += wstr(name.encode()) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ty, off)
        layout.append((src, nbytes, off))
        off = (off + nbytes + align - 1) // align * align
    hdr += infos
    data_start = (len(hdr) + align - 1) // align * align
    with open(a.out, "wb") as f:
        f.write(hdr)
        f.write(b"\0" * (data_start - len(hdr)))
        with open(a.dfly, "rb") as src:
            for src_off, nbytes, dst in layout:
                src.seek(d_data + src_off)
                f.seek(data_start + dst)
                left = nbytes
                while left:
                    chunk = src.read(min(left, 64 << 20))
                    if not chunk:
                        raise SystemExit(f"{a.dfly}: truncated tensor data")
                    f.write(chunk)
                    left -= len(chunk)
        f.truncate(data_start + off)
    print(f"wrote {a.out}: {len(d_tensors)} tensors, {off // 1000000} MB")


if __name__ == "__main__":
    main()
