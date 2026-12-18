#!/usr/bin/env python3
"""Export the NextN/MTP block (blk.<n_layer>) of a GGUF into a draft-only GGUF that borrows the target's
token_embd/output/output_norm (halo loader: <arch>.nextn_shared_target_tensors = true).
usage: export_mtp.py <model.gguf, any shard of a split model, or a directory of its shards> <out.gguf>
                      [--block-from mtp.gguf] [--quantize q8_0]
--block-from takes the block's tensors from a file that ships the block alone (the Hy4-flash Maya set's
Hy4-Flash-mtp-BF16.gguf, written for another engine: no vocabulary, the hy_v4_flash.* keys of the whole model);
the model then only lends the vocabulary and the keys the block file lacks. --quantize uses libggml-base.so's
ggml_bf16_to_fp32_row / ggml_quantize_chunk on the BF16 matrices; norms and other tensors stay as they are."""
import argparse
import ctypes
import glob
import os
import re
import struct

GGUF_MAGIC = b'GGUF'
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FMT = {T_U8: 'B', T_I8: 'b', T_U16: 'H', T_I16: 'h', T_U32: 'I', T_I32: 'i', T_F32: 'f', T_BOOL: '?', T_U64: 'Q', T_I64: 'q',
       T_F64: 'd'}
# ggml type -> (block size, bytes per block), as gguf-py's GGML_QUANT_SIZES
TS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
      11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
      18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2),
      26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
      40: (64, 36), 41: (128, 18), 42: (64, 18)}


LONG_LIST = 4096  # a list of more values than this is a vocabulary's: not the block's
T_Q8_0 = 8
T_BF16 = 30


def load_quantizer():
    path = os.environ.get('GGML_LIB') or os.path.join(os.path.dirname(__file__), '..', '..', 'build', 'bin', 'libggml-base.so')
    if not os.path.isfile(path):
        raise SystemExit(f'{path}: libggml-base.so not found; set GGML_LIB or build the fork')
    g = ctypes.CDLL(path)
    g.ggml_bf16_to_fp32_row.argtypes = (ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
    g.ggml_quantize_chunk.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
                                      ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
    g.ggml_quantize_chunk.restype = ctypes.c_size_t
    return g


def write_q8_0(g, fi, src_off, ne0, nrows, out):
    if ne0 % 32:
        raise SystemExit(f'Q8_0 needs a row length divisible by 32, got {ne0}')
    rows_chunk = max(1, 1_000_000 // ne0)
    start = 0
    fi.seek(src_off)
    while start < nrows:
        nr = min(rows_chunk, nrows - start)
        n = nr*ne0
        raw = fi.read(n*2)
        if len(raw) != n*2:
            raise SystemExit('truncated BF16 tensor')
        src = (ctypes.c_uint16*n).from_buffer_copy(raw)
        f32 = (ctypes.c_float*n)()
        g.ggml_bf16_to_fp32_row(src, f32, n)
        q8 = (ctypes.c_uint8*(nr*(ne0//32)*34))()
        got = g.ggml_quantize_chunk(T_Q8_0, f32, q8, 0, nr, ne0, None)
        if got != len(q8):
            raise SystemExit(f'ggml_quantize_chunk wrote {got} of {len(q8)} bytes')
        out.write(q8)
        start += nr


def read_gguf(path):
    f = open(path, 'rb')
    if f.read(4) != GGUF_MAGIC:
        raise SystemExit(f"{path}: not a GGUF file")

    def rd(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]

    def rstr():
        return f.read(rd('Q'))

    def rval(t):
        if t in FMT:
            return rd(FMT[t])
        if t == T_STR:
            return rstr()
        if t == T_ARR:
            et = rd('I')
            n = rd('Q')
            return (et, [rval(et) for _ in range(n)])
        raise SystemExit(f"{path}: unknown metadata value type {t}")

    rd('I')  # version
    nt = rd('Q')
    nkv = rd('Q')
    kv = []
    for _ in range(nkv):
        k = rstr().decode()
        t = rd('I')
        kv.append((k, t, rval(t)))
    tensors = []
    for _ in range(nt):
        name = rstr().decode()
        nd = rd('I')
        dims = [rd('Q') for _ in range(nd)]
        ty = rd('I')
        off = rd('Q')
        tensors.append((name, dims, ty, off))
    align = 32
    for k, t, v in kv:
        if k == 'general.alignment':
            align = v
    data_start = (f.tell() + align - 1) // align * align
    return kv, tensors, data_start, align, f


def nbytes(name, dims, ty):
    if ty not in TS:
        raise SystemExit(f"{name}: unknown tensor type {ty}; add its (block size, bytes per block) to TS")
    bs, ts = TS[ty]
    n = 1
    for d in dims:
        n *= d
    assert n % bs == 0
    return n // bs * ts


def shard_paths(src):
    if os.path.isdir(src):
        return sorted(glob.glob(os.path.join(src, '*.gguf')))
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", src)
    return sorted(glob.glob(m.group(1) + "-*-of-" + m.group(2) + ".gguf")) if m else [src]


def wstr(b):
    return struct.pack('<Q', len(b)) + b


def wval(t, v):
    if t in FMT:
        return struct.pack('<' + FMT[t], v)
    if t == T_STR:
        return wstr(v)
    if t == T_ARR:
        et, items = v
        return struct.pack('<IQ', et, len(items)) + b''.join(wval(et, x) for x in items)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="the model GGUF, any shard of a split model, or a directory holding its shards")
    ap.add_argument("out", help="the draft GGUF to write")
    ap.add_argument("--block-from", metavar="F",
                    help="a GGUF that ships the block alone; the model then lends the vocabulary and the keys it lacks")
    ap.add_argument("--quantize", choices=("q8_0",),
                    help="quantize the block's BF16 matrices to Q8_0 with libggml-base")
    a = ap.parse_args()

    def scalar(kv, key, default=None):
        return next((v for k, t, v in kv if k == key), default)

    shards = shard_paths(a.src)
    if not shards:
        raise SystemExit(f"{a.src}: no GGUF files")
    kv_model, _, _, align, _ = read_gguf(shards[0])
    arch = scalar(kv_model, 'general.architecture').decode()
    n_nextn = scalar(kv_model, f'{arch}.nextn_predict_layers', 0)

    # the block's tensors: every shard of the model, or the block file alone
    picked = []
    if a.block_from:
        kv_block, tensors, data_start, align_block, _ = read_gguf(a.block_from)
        if scalar(kv_block, 'general.architecture').decode() != arch:
            raise SystemExit(f"{a.block_from}: not a {arch} file")
        n_layer_all, n_nextn = scalar(kv_block, f'{arch}.block_count'), scalar(kv_block, f'{arch}.nextn_predict_layers', 0)
        if n_nextn != 1 or n_layer_all - n_nextn != scalar(kv_model, f'{arch}.block_count'):
            raise SystemExit(f"{a.block_from}: block {n_layer_all - n_nextn} of {n_layer_all} is not the block after " 
                             f"block {scalar(kv_model, f'{arch}.block_count') - 1} of {shards[0]}")
        align = align_block
        for name, dims, ty, off in tensors:
            if name.startswith(f'blk.{n_layer_all - n_nextn}.'):
                picked.append((name, dims, ty, a.block_from, data_start + off))
        if any(not name.startswith(f'blk.{n_layer_all - n_nextn}.') for name, *_ in tensors):
            raise SystemExit(f"{a.block_from}: not the block alone")
    else:
        n_layer_all = scalar(kv_model, f'{arch}.block_count')
        for path in shards:
            kv, tensors, data_start, al, f = read_gguf(path)
            for name, dims, ty, off in tensors:
                if name.startswith(f'blk.{n_layer_all - n_nextn}.'):
                    picked.append((name, dims, ty, path, data_start + off))
    if n_nextn == 0:
        raise SystemExit(f"{shards[0]}: no {arch}.nextn_predict_layers; the model has no MTP block")
    if not picked:
        raise SystemExit(f"{a.src}: no blk.{n_layer_all - n_nextn}.* tensors")
    print(f"arch {arch}, block_count {n_layer_all}, nextn {n_nextn}: exporting blk.{n_layer_all - n_nextn}.*")  # noqa: NP100
    print("tensors:", len(picked), "bytes:", sum(nbytes(n, d, t) for n, d, t, _, _ in picked) // 1000000, "MB")  # noqa: NP100

    # metadata: the model's, drop split.*, add the shared flag. A block file declares the whole stack's keys
    # (block_count, nextn_predict_layers, the per-layer lists): those and its names replace the model's; the
    # vocabulary and the vocabulary-length lists stay the model's
    out_kv = [(k, t, v) for k, t, v in kv_model if not k.startswith('split.')]
    if a.block_from:
        block = [(k, t, v) for k, t, v in kv_block
                 if k in ('general.name', 'general.description')
                 or (k.startswith(arch + '.') and not (t == T_ARR and len(v[1]) > LONG_LIST))]
        for k, t, v in block:
            out_kv = [e for e in out_kv if e[0] != k] + [(k, t, v)]
    out_kv.append((f'{arch}.nextn_shared_target_tensors', T_BOOL, True))
    quantize = a.quantize == 'q8_0'
    g = load_quantizer() if quantize else None
    if quantize:
        out_kv = [(k, T_U32, T_Q8_0) if k == 'general.file_type' else (k, t, v) for k, t, v in out_kv]
        if not any(k == 'general.file_type' for k, _, _ in out_kv):
            out_kv.append(('general.file_type', T_U32, T_Q8_0))
    hdr = GGUF_MAGIC + struct.pack('<IQQ', 3, len(picked), len(out_kv))
    for k, t, v in out_kv:
        hdr += wstr(k.encode()) + struct.pack('<I', t) + wval(t, v)
    off = 0
    infos = b''
    layout = []
    for name, dims, ty, path, src_off in picked:
        qty = T_Q8_0 if quantize and ty == T_BF16 else ty
        infos += wstr(name.encode()) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', qty, off)
        n = nbytes(name, dims, qty)
        layout.append((path, src_off, n, off, ty, dims))
        off = (off + n + align - 1) // align * align
    hdr += infos
    data_start = (len(hdr) + align - 1) // align * align
    with open(a.out, 'wb') as o:
        o.write(hdr)
        o.write(b'\0' * (data_start - len(hdr)))
        for path, src_off, n, dst, ty, dims in layout:
            o.seek(data_start + dst)
            with open(path, 'rb') as f:
                if quantize and ty == T_BF16:
                    nrows = 1
                    for d in dims[1:]:
                        nrows *= d
                    write_q8_0(g, f, src_off, dims[0], nrows, o)
                else:
                    f.seek(src_off)
                    left = n
                    while left > 0:
                        chunk = f.read(min(left, 64 << 20))
                        if not chunk:
                            raise SystemExit(f"{path}: truncated tensor data")
                        o.write(chunk)
                        left -= len(chunk)
        o.truncate(data_start + off)
    print("wrote", a.out, os.path.getsize(a.out) // 1000000, "MB")  # noqa: NP100


if __name__ == '__main__':
    main()
