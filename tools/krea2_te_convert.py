#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 InferX Open Inference Team
"""Convert ComfyUI's fp8-scaled Qwen3-VL-4B text encoder into a qwen3 GGUF for InferVK.

Why GGUF: the engine's LM path (LmModel) already implements qwen3 (GQA, per-head qk-norm,
SwiGLU, rope) and is numerically validated against Z-Image's Qwen3-4B. Converting instead of
writing a new safetensors/fp8 container reuses all of that, and only needs the multi-layer
hidden tap added.

Weights: F8_E4M3 with a **per-tensor** F32 scale (``<prefix>.weight_scale``), not block-scaled.
Dequant is ``w = fp8 * scale`` (verified bit-exact against torch.float8_e4m3fn for all 256 byte
values). We store Q8_0, which is *more* precise than the E4M3 source (~0.4% vs ~6% relative),
so the conversion adds no meaningful error.

The visual tower (``model.visual.*``, 0.83 GB) is dropped: Krea2 prompts are text-only.

Usage:
  python tools/krea2_te_convert.py --st <qwen3vl_4b_fp8_scaled.safetensors> \
      --tok <tokenizer.json> --out <qwen3vl_4b_q8_0.gguf> [--layers N] [--dtype f16]
"""
import argparse
import json
import struct
import sys
import time

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

T_F32 = 0
T_Q8_0 = 8


# ---------------------------------------------------------------- safetensors

def st_open(path):
    f = open(path, "rb")
    (hlen,) = struct.unpack("<Q", f.read(8))
    hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta = hdr.pop("__metadata__", None)
    return f, hdr, 8 + hlen, meta


def fp8_e4m3_to_f32(u):
    """Bit-exact float8_e4m3fn decode (verified against torch for all 256 byte values)."""
    sign = np.where((u >> 7) & 1, -1.0, 1.0).astype(np.float32)
    exp = ((u >> 3) & 0xF).astype(np.int32)
    man = (u & 0x7).astype(np.float32)
    val = np.where(exp == 0,
                   man / 8.0 * np.float32(2.0 ** -6),
                   (1.0 + man / 8.0) * np.power(2.0, (exp - 7).astype(np.float32)))
    out = sign * val.astype(np.float32)
    out[(u & 0x7F) == 0x7F] = np.nan
    return out


def st_read(f, hdr, name, data_start):
    t = hdr[name]
    b, e = t["data_offsets"]
    f.seek(data_start + b)
    raw = f.read(e - b)
    dt = t["dtype"]
    if dt == "F8_E4M3":
        out = fp8_e4m3_to_f32(np.frombuffer(raw, dtype=np.uint8))
    elif dt == "BF16":
        out = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F16":
        out = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif dt == "F32":
        out = np.frombuffer(raw, dtype=np.float32)
    else:
        raise SystemExit(f"unsupported dtype {dt} for {name}")
    return out.reshape(t["shape"]).astype(np.float32)


# ---------------------------------------------------------------- quantize

def q8_0(w):
    """Row-major (rows, cols) float32 -> Q8_0 bytes. Requires cols % 32 == 0."""
    rows, cols = w.shape
    assert cols % 32 == 0, (rows, cols)
    blocks = np.ascontiguousarray(w).reshape(rows, cols // 32, 32)
    amax = np.abs(blocks).max(axis=2)
    d = np.where(amax > 0, amax / 127.0, 1e-8).astype(np.float16)
    ds = d.astype(np.float32)[:, :, None]
    q = np.clip(np.rint(blocks / ds), -128, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:34] = q.view(np.uint8)
    return out.tobytes()


# ---------------------------------------------------------------- gguf writer

def wstr(buf, s):
    b = s.encode("utf-8")
    buf.write(struct.pack("<Q", len(b)))
    buf.write(b)


class KV:
    def __init__(self):
        import io
        self.buf = io.BytesIO()
        self.n = 0

    def _key(self, k, t):
        wstr(self.buf, k)
        self.buf.write(struct.pack("<I", t))
        self.n += 1

    def str(self, k, v):
        self._key(k, 8)
        wstr(self.buf, v)

    def u32(self, k, v):
        self._key(k, 4)
        self.buf.write(struct.pack("<I", v))

    def f32(self, k, v):
        self._key(k, 6)
        self.buf.write(struct.pack("<f", v))

    def bool_(self, k, v):
        self._key(k, 7)
        self.buf.write(struct.pack("<B", 1 if v else 0))

    def str_array(self, k, arr):
        self._key(k, 9)
        self.buf.write(struct.pack("<I", 8))
        self.buf.write(struct.pack("<Q", len(arr)))
        for s in arr:
            wstr(self.buf, s)

    def u32_array(self, k, arr):
        self._key(k, 9)
        self.buf.write(struct.pack("<I", 4))
        self.buf.write(struct.pack("<Q", len(arr)))
        for v in arr:
            self.buf.write(struct.pack("<I", v))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--st", required=True)
    ap.add_argument("--tok", required=True, help="tokenizer.json (HF)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="q8_0", choices=["q8_0", "f16"])
    ap.add_argument("--layers", type=int, default=0, help="0 = all; N = truncate (staged validation)")
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.time()
    f, hdr, data_start, meta = st_open(args.st)
    print(f"safetensors: {len(hdr)} tensors, data at {data_start}, meta={meta}", flush=True)

    tok = json.load(open(args.tok, encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    merges = tok["model"]["merges"]
    added = tok["added_tokens"]

    # Qwen/Qwen3-VL-4B-Instruct config.json, cross-checked against the tensor shapes below
    n_layer = args.layers or 36
    dim, ffn, n_head, n_kv, hd = 2560, 9728, 32, 8, 128
    eps, theta, vocab_size = 1e-6, 5000000.0, 151936

    # (gguf name, safetensors name) in write order
    pairs = [("token_embd.weight", "model.embed_tokens.weight"),
             ("output_norm.weight", "model.norm.weight")]
    for i in range(n_layer):
        p, q = f"model.layers.{i}.", f"blk.{i}."
        pairs += [
            (q + "attn_norm.weight", p + "input_layernorm.weight"),
            (q + "attn_q.weight", p + "self_attn.q_proj.weight"),
            (q + "attn_k.weight", p + "self_attn.k_proj.weight"),
            (q + "attn_v.weight", p + "self_attn.v_proj.weight"),
            (q + "attn_output.weight", p + "self_attn.o_proj.weight"),
            (q + "attn_q_norm.weight", p + "self_attn.q_norm.weight"),
            (q + "attn_k_norm.weight", p + "self_attn.k_norm.weight"),
            (q + "ffn_norm.weight", p + "post_attention_layernorm.weight"),
            (q + "ffn_gate.weight", p + "mlp.gate_proj.weight"),
            (q + "ffn_up.weight", p + "mlp.up_proj.weight"),
            (q + "ffn_down.weight", p + "mlp.down_proj.weight"),
        ]

    # ---- pass A: shapes only (no data read)
    expect = {"token_embd.weight": (vocab_size, dim), "output_norm.weight": (dim,)}
    blobs = []
    total = 0
    for gname, sname in pairs:
        if sname not in hdr:
            raise SystemExit(f"missing tensor {sname}")
        shape = tuple(int(x) for x in hdr[sname]["shape"])
        if gname in expect and shape != expect[gname]:
            raise SystemExit(f"{sname}: shape {shape} != {expect[gname]}")
        if gname.endswith("attn_q.weight") and shape != (n_head * hd, dim):
            raise SystemExit(f"{sname}: {shape}")
        if gname.endswith("attn_k.weight") and shape != (n_kv * hd, dim):
            raise SystemExit(f"{sname}: {shape}")
        if gname.endswith("attn_output.weight") and shape != (dim, n_head * hd):
            raise SystemExit(f"{sname}: {shape}")
        if gname.endswith("ffn_gate.weight") and shape != (ffn, dim):
            raise SystemExit(f"{sname}: {shape}")
        if gname.endswith("ffn_down.weight") and shape != (dim, ffn):
            raise SystemExit(f"{sname}: {shape}")
        if args.dtype == "q8_0" and len(shape) == 2 and shape[1] % 32 == 0 and shape[0] >= 4:
            ty, nbytes = T_Q8_0, shape[0] * (shape[1] // 32) * 34
        else:
            ty, nbytes = T_F32, int(np.prod(shape)) * 4
        blobs.append((gname, sname, shape[::-1], ty, nbytes))
        total += nbytes
    print(f"payload: {len(blobs)} tensors, {total/1048576:.1f} MiB, {n_layer} layers", flush=True)

    # ---- tokenizer arrays
    tokens = [None] * vocab_size
    for t, i in vocab.items():
        if i < vocab_size:
            tokens[i] = t
    for t in added:
        if t["id"] < vocab_size:
            tokens[t["id"]] = t["content"]
    for i in range(vocab_size):
        if tokens[i] is None:
            tokens[i] = f"<|unused_{i}|>"
    ttypes = [0] * vocab_size
    for t in added:
        if t["id"] < vocab_size:
            ttypes[t["id"]] = 3 if t.get("special") else 1

    kv = KV()
    kv.str("general.architecture", "qwen3")
    kv.str("general.name", "qwen3-vl-4b-krea2-te")
    kv.u32("general.file_type", 7 if args.dtype == "q8_0" else 1)
    kv.u32("qwen3.block_count", n_layer)
    kv.u32("qwen3.embedding_length", dim)
    kv.u32("qwen3.feed_forward_length", ffn)
    kv.u32("qwen3.attention.head_count", n_head)
    kv.u32("qwen3.attention.head_count_kv", n_kv)
    kv.u32("qwen3.attention.key_length", hd)
    kv.u32("qwen3.attention.value_length", hd)
    kv.f32("qwen3.attention.layer_norm_rms_epsilon", eps)
    kv.f32("qwen3.rope.freq_base", theta)
    kv.u32("qwen3.rope.dimension_count", hd)
    kv.u32("qwen3.context_length", args.ctx)
    kv.u32("qwen3.vocab_size", vocab_size)
    kv.str("tokenizer.ggml.model", "gpt2")
    kv.str("tokenizer.ggml.pre", "qwen2")
    kv.str_array("tokenizer.ggml.tokens", tokens)
    kv.str_array("tokenizer.ggml.merges", merges)
    kv.u32_array("tokenizer.ggml.token_type", ttypes)
    kv.u32("tokenizer.ggml.eos_token_id", 151645)   # <|im_end|>
    kv.u32("tokenizer.ggml.bos_token_id", 151643)   # <|endoftext|>
    kv.u32("tokenizer.ggml.padding_token_id", 151643)
    kv.bool_("tokenizer.ggml.add_bos_token", False)
    kv.bool_("tokenizer.ggml.add_eos_token", False)
    del tokens, ttypes

    # ---- write (streamed; one tensor resident at a time)
    with open(args.out, "wb") as g:
        g.write(GGUF_MAGIC)
        g.write(struct.pack("<I", GGUF_VERSION))
        g.write(struct.pack("<Q", len(blobs)))
        g.write(struct.pack("<Q", kv.n))
        g.write(kv.buf.getvalue())
        del kv
        infos, off = [], 0
        for gname, sname, dims, ty, nbytes in blobs:
            infos.append((gname, sname, dims, ty, off, nbytes))
            off = (off + nbytes + ALIGN - 1) // ALIGN * ALIGN
        for gname, sname, dims, ty, o, nbytes in infos:
            wstr(g, gname)
            g.write(struct.pack("<I", len(dims)))
            for d in dims:
                g.write(struct.pack("<Q", d))
            g.write(struct.pack("<I", ty))
            g.write(struct.pack("<Q", o))
        g.write(b"\x00" * ((ALIGN - (g.tell() % ALIGN)) % ALIGN))
        base = g.tell()
        for i, (gname, sname, dims, ty, o, nbytes) in enumerate(infos):
            assert g.tell() - base == o, (gname, g.tell() - base, o)
            w = st_read(f, hdr, sname, data_start)
            sc = sname[:-len(".weight")] + ".weight_scale"
            if sc in hdr:
                w = w * np.float32(st_read(f, hdr, sc, data_start).reshape(-1)[0])
            data = q8_0(w) if ty == T_Q8_0 else np.ascontiguousarray(w, dtype=np.float32).tobytes()
            del w
            assert len(data) == nbytes, (gname, len(data), nbytes)
            g.write(data)
            del data
            g.write(b"\x00" * ((ALIGN - (g.tell() % ALIGN)) % ALIGN))
            if (i + 1) % 40 == 0:
                print(f"  {i+1}/{len(infos)} tensors, {g.tell()/1048576:.0f} MiB", flush=True)
        size = g.tell()
    print(f"wrote {args.out}: {size/1048576:.1f} MiB, {len(blobs)} tensors, "
          f"{n_layer} layers, vocab {vocab_size}, {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
