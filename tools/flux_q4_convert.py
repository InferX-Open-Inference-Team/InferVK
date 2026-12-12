#!/usr/bin/env python3
# Convert Flux/SD3 fp8 (or fp16) safetensors shards into W4A16 shards that InferVK loads
# straight into VRAM. Every 32 input weights become 16 packed int4 bytes plus one fp16
# scale: 4.5 bits per weight, about half the size of the fp8 checkpoint.
#
#   python tools/flux_q4_convert.py <checkpoint-dir-or-first-shard> <out-dir>
#
# The output keeps the same tensor names with `.q4` / `.s` suffixes for quantised 2-D
# weights. Biases, norms and other small tensors stay F32. Source shards are read one
# tensor at a time, so peak host RAM is bounded by the largest tensor (~150 MB).
#
# ComfyUI's `*_fp8_scaled` checkpoints (e.g. Flux.1 Krea dev) store a scalar
# `<layer>.scale_weight` beside each fp8 `<layer>.weight`. Comfy multiplies the
# stored fp8 weight by that scalar when it converts to the compute dtype. Fold it
# into the W4 scale here and omit both scale_weight/scale_input from the output;
# otherwise the converted model would be numerically wrong.
import json
import os
import re
import struct
import sys

import numpy as np

ALIGN = 32
GROUP = 32


def shard_paths(src):
    if os.path.isdir(src):
        paths = [os.path.join(src, n) for n in sorted(os.listdir(src)) if n.endswith(".safetensors")]
    else:
        paths = [src]
        m = re.match(r"^(.*?)(\d+)-of-(\d+)\.safetensors$", os.path.basename(src))
        if m:
            stem, width, count = m.group(1), len(m.group(2)), int(m.group(3))
            d = os.path.dirname(src)
            paths = [os.path.join(d, f"{stem}{i:0{width}d}-of-{m.group(3)}.safetensors")
                     for i in range(1, count + 1)]
    for p in paths:
        if not os.path.isfile(p):
            raise RuntimeError(f"missing shard {p}")
    return paths


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise RuntimeError(f"{path}: truncated header length")
        n = struct.unpack("<Q", raw)[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


ELEMSZ = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1}


def read_scalar(path, hdr, data_start, name, default=1.0):
    """Read a scalar checkpoint tensor (Comfy's fp8_scaled scale_weight)."""
    t = hdr.get(name)
    if t is None:
        return default
    a, b = t["data_offsets"]
    ne = b - a
    if ne != ELEMSZ.get(t["dtype"], 0):
        raise RuntimeError(f"{path}:{name}: expected scalar, got {ne} bytes")
    with open(path, "rb") as f:
        f.seek(data_start + a)
        raw = f.read(ne)
    if t["dtype"] == "F32":
        return struct.unpack("<f", raw)[0]
    if t["dtype"] == "F16":
        return struct.unpack("<e", raw)[0]
    if t["dtype"] == "BF16":
        u = struct.unpack("<H", raw)[0]
        return struct.unpack("<f", struct.pack("<I", u << 16))[0]
    raise RuntimeError(f"{path}:{name}: unsupported scalar dtype {t['dtype']}")


def decode(buf, dtype, ne):
    if dtype == "F32":
        return np.frombuffer(buf, dtype="<f4", count=ne).astype(np.float32)
    if dtype == "F16":
        return np.frombuffer(buf, dtype="<f2", count=ne).astype(np.float32)
    if dtype == "BF16":
        u = np.frombuffer(buf, dtype="<u2", count=ne).astype(np.uint32)
        return (u << 16).view(np.float32)
    if dtype == "F8_E4M3":
        u = np.frombuffer(buf, dtype=np.uint8, count=ne).astype(np.uint32)
        sign = np.where((u & 0x80) != 0, -1.0, 1.0).astype(np.float32)
        e = (u >> 3) & 0xF
        m = u & 0x7
        v = np.where(e == 0,
                     (m.astype(np.float32) / 8.0) * (2.0 ** -6),
                     (1.0 + m.astype(np.float32) / 8.0) * np.exp2(e.astype(np.float32) - 7.0))
        return (sign * v).astype(np.float32)
    raise RuntimeError(f"unsupported source dtype {dtype}")


def quant_q4(x):
    ne = x.size
    assert ne % GROUP == 0
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, GROUP)
    amax = np.abs(xb).max(axis=1)
    scale = (amax / 7.0).astype("<f2")
    inv = np.where(amax > 0, 7.0 / np.maximum(amax, 1e-30), 0.0).astype(np.float32)
    q = np.clip(np.rint(xb * inv[:, None]), -8, 7).astype(np.int8)
    # signed nibble, -8..7 -> 0..15
    packed = (q.astype(np.uint8) & 0x0F).reshape(-1, 2)
    lo = packed[:, 0]
    hi = packed[:, 1] << 4
    return (lo | hi).astype(np.uint8).tobytes(), scale.tobytes()


def out_name(path, outdir):
    base = os.path.basename(path)
    m = re.match(r"^(.*?)(\d+)-of-(\d+)\.safetensors$", base)
    if m:
        stem = m.group(1).rstrip("-")
        for suffix in ("-q4", "-fp8", "-f16", "-bf16"):
            if stem.endswith(suffix):
                stem = stem[:-len(suffix)]
                break
        base = f"{stem}-q4-{m.group(2)}-of-{m.group(3)}.safetensors"
    else:
        stem = base[:-12].rstrip("-")
        for suffix in ("-q4", "-fp8", "-f16", "-bf16"):
            if stem.endswith(suffix):
                stem = stem[:-len(suffix)]
                break
        base = stem + "-q4.safetensors"
    return os.path.join(outdir, base)


def convert_shard(path, outdir):
    hdr, data_start = read_header(path)
    plan = []
    for name, t in sorted(hdr.items()):
        if name == "__metadata__":
            continue
        # Folded into the W4 scale below; the runtime never binds these.
        if name.endswith(".scale_weight") or name.endswith(".scale_input"):
            continue
        shape = [int(d) for d in t["shape"]]
        ne = 1
        for d in shape:
            ne *= d
        a, b = t["data_offsets"]
        src_off = data_start + int(a)
        nbytes = int(b) - int(a)
        dtype = t["dtype"]
        quant = (len(shape) >= 2 and ne >= 1024 and shape[1] % GROUP == 0 and
                 dtype in ("F32", "F16", "BF16", "F8_E4M3"))
        if quant:
            qne = ne // 2
            sne = ne // GROUP
            # C++ convention: `<name>.q4` keeps the LOGICAL shape [N, K] (U8) but the
            # payload holds only N*K/2 packed bytes; `<name>.s` holds one F16 scale
            # per 32 logical weights. Runtime dequant reads shape for dims, raw
            # byte spans for payload.
            plan.append((name + ".q4", "U8", shape, qne, src_off, nbytes, True, dtype, ne))
            plan.append((name + ".s", "F16", [shape[0], shape[1] // GROUP], sne, 0, 0, False, "S", sne))
        else:
            plan.append((name, "F32", shape, ne, src_off, nbytes, False, dtype, ne))

    out_hdr = {}
    if "__metadata__" in hdr:
        out_hdr["__metadata__"] = hdr["__metadata__"]
    offsets = []
    cur = 0
    for name, dtype, shape, ne, _, _, _, _, _ in plan:
        nbytes = ne * (1 if dtype == "U8" else 2 if dtype == "F16" else 4)
        off = cur
        offsets.append(off)
        cur = (off + nbytes + ALIGN - 1) // ALIGN * ALIGN
        out_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
    for name, dtype, _, ne, _, _, _, _, _ in plan:
        out_hdr[name]["data_offsets"][1] = out_hdr[name]["data_offsets"][0] + ne * (
            1 if dtype == "U8" else 2 if dtype == "F16" else 4)

    header = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    header += b" " * ((8 - len(header) % 8) % 8)
    dst = out_name(path, outdir)
    os.makedirs(outdir, exist_ok=True)
    written = 0
    pending_scales = {}
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        pos = 8 + len(header)
        for i, (name, dtype, shape, ne, src_off, src_bytes, quant, sdtype, sne) in enumerate(plan):
            want = out_hdr[name]["data_offsets"][0]
            if pos < want:
                f.write(b"\0" * (want - pos))
                pos = want
            if quant:
                # Stream row chunks: decode+quantize ~4M elements at a time so the
                # fp8 expansion temporaries never exceed a few hundred MB of RAM.
                n_rows, k_cols = shape
                bec = ELEMSZ[sdtype]
                # Comfy's fp8_scaled convention: dequant = stored_fp8 * scale_weight.
                # `name` is the output tensor (`...weight.q4`), so recover the source name.
                src_name = name[:-3] if name.endswith(".q4") else name
                wscale = (read_scalar(path, hdr, data_start, src_name[:-6] + "scale_weight")
                          if src_name.endswith("weight") else 1.0)
                rows_per_chunk = max(1, (4 << 20) // k_cols)
                scales = []
                with open(path, "rb") as src:
                    r0 = 0
                    while r0 < n_rows:
                        r = min(rows_per_chunk, n_rows - r0)
                        src.seek(src_off + r0 * k_cols * bec)
                        buf = src.read(r * k_cols * bec)
                        if len(buf) != r * k_cols * bec:
                            raise RuntimeError(f"{path}:{name}: short read")
                        x = decode(buf, sdtype, r * k_cols).reshape(r, k_cols)
                        if wscale != 1.0:
                            x = (x * wscale).astype(np.float32)
                        qb, sb = quant_q4(x)
                        del x
                        f.write(qb)
                        pos += len(qb)
                        scales.append(sb)
                        r0 += r
                pending_scales[name[:-3] + ".s"] = b"".join(scales)
            elif name in pending_scales:
                blob = pending_scales.pop(name)
                f.write(blob)
                pos += len(blob)
            elif dtype == "F32" and sdtype != "F32" and src_off:
                with open(path, "rb") as src:
                    src.seek(src_off)
                    buf = src.read(ne * ELEMSZ[sdtype])
                if len(buf) != ne * ELEMSZ[sdtype]:
                    raise RuntimeError(f"{path}:{name}: short read")
                blob = decode(buf, sdtype, ne).astype("<f4").tobytes()
                f.write(blob)
                pos += len(blob)
            elif src_off:
                with open(path, "rb") as src:
                    src.seek(src_off)
                    blob = src.read(src_bytes)
                if len(blob) != src_bytes:
                    raise RuntimeError(f"{path}:{name}: short read")
                f.write(blob)
                pos += len(blob)
            written += 1
            if written % 200 == 0:
                print(f"  {os.path.basename(path)}: {written}/{len(plan)} tensors")
    print(f"{os.path.basename(path)} -> {os.path.basename(dst)}  {len(plan)} tensors  {os.path.getsize(dst) / 2**30:.2f} GB")
    return dst


def main():
    if len(sys.argv) != 3:
        print("usage: flux_q4_convert.py <checkpoint-dir-or-first-shard> <out-dir>")
        return 1
    paths = shard_paths(sys.argv[1])
    print(f"converting {len(paths)} shard(s) to W4A16 (group 32)")
    for p in paths:
        convert_shard(p, sys.argv[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
