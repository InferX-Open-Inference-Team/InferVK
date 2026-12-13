#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 InferX Open Inference Team
"""Ground-truth reference for the Krea2 text encoder (Qwen3-VL-4B, 12-layer tap).

Loads the *converted* GGUF (so quantization is identical to what the engine sees) into a
transformers Qwen3VLTextModel on CPU, runs the Krea2 chat template, and dumps the per-layer
hidden states that the engine must reproduce.

Tap semantics: ComfyUI appends `x` *before* running layer i, so tap k == hidden_states[k] in the
transformers tuple where hidden_states[0] is the embedding output. This script dumps every
hidden state of the (possibly truncated) model so the engine's tap indices can be aligned
empirically rather than by assumption.

Usage:
  python tools/krea2_te_ref.py --gguf <qwen3vl_4b_q8_0_L6.gguf> --tok <tokenizer.json> \
      --prompt "a red sports car..." --out ref_taps.f32 [--layers 6] [--all]
"""
import argparse
import json
import struct
import sys

import numpy as np

KREA2_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
KREA2_TAPS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]


# ------------------------------------------------------------------ gguf reader

def gguf_open(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, = struct.unpack("<I", f.read(4))
    nt, nk = struct.unpack("<QQ", f.read(16))

    def rd_str():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def rd_val(t):
        if t == 8:
            return rd_str()
        if t == 9:
            at, = struct.unpack("<I", f.read(4))
            n, = struct.unpack("<Q", f.read(8))
            return [rd_val(at) for _ in range(n)]
        if t == 4:
            return struct.unpack("<I", f.read(4))[0]
        if t == 5:
            return struct.unpack("<i", f.read(4))[0]
        if t == 6:
            return struct.unpack("<f", f.read(4))[0]
        if t == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if t == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if t == 0:
            return struct.unpack("<B", f.read(1))[0]
        if t == 1:
            return struct.unpack("<b", f.read(1))[0]
        if t == 2:
            return struct.unpack("<H", f.read(2))[0]
        if t == 3:
            return struct.unpack("<h", f.read(2))[0]
        raise SystemExit(f"kv type {t}")

    kv = {}
    for _ in range(nk):
        k = rd_str()
        t, = struct.unpack("<I", f.read(4))
        kv[k] = rd_val(t)
    ts = {}
    for _ in range(nt):
        name = rd_str()
        nd, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ty, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        ts[name] = (dims, ty, off)
    data = (f.tell() + 31) // 32 * 32
    return f, kv, ts, data


def gguf_tensor(f, ts, data, name):
    dims, ty, off = ts[name]
    n = 1
    for d in dims:
        n *= d
    f.seek(data + off)
    if ty == 0:
        w = np.frombuffer(f.read(n * 4), dtype=np.float32)
    elif ty == 8:
        raw = np.frombuffer(f.read(n // 32 * 34), dtype=np.uint8).reshape(-1, 34)
        d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
        q = raw[:, 2:34].copy().view(np.int8).astype(np.float32)
        w = (q * d).reshape(-1)
    else:
        raise SystemExit(f"{name}: ggml type {ty} not handled")
    return w.reshape(dims[::-1]).astype(np.float32)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids-out", default="")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--no-mrope", action="store_true", help="plain 1-D rope instead of Qwen3-VL mrope")
    ap.add_argument("--no-strip", action="store_true", help="skip the system+user prefix strip")
    args = ap.parse_args()

    import torch
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel
    from tokenizers import Tokenizer

    torch.set_grad_enabled(False)

    f, kv, ts, data = gguf_open(args.gguf)
    n_layer = kv["qwen3.block_count"]
    dim = kv["qwen3.embedding_length"]
    print(f"gguf: {n_layer} layers, dim {dim}, {len(ts)} tensors")

    # ---- tokenize exactly like ComfyUI: template, then strip system+user prefix
    tk = Tokenizer.from_file(args.tok)
    text = KREA2_TEMPLATE.format(args.prompt)
    ids = tk.encode(text, add_special_tokens=False).ids
    end = -1
    seen = 0
    for i, t in enumerate(ids):
        if t == 151644 and seen < 2:
            end = i
            seen += 1
    if end >= 0 and len(ids) > end + 3 and ids[end + 1] == 872 and ids[end + 2] == 198:
        end += 3
    if not args.no_strip:
        ids = ids[end:]
    print(f"prompt: {len(ids)} tokens after strip (template_end={end})")
    if args.ids_out:
        open(args.ids_out, "w").write(",".join(str(i) for i in ids))

    # ---- build the model and load the same quantized weights
    cfg = Qwen3VLTextConfig(
        vocab_size=kv["qwen3.vocab_size"],
        hidden_size=dim,
        intermediate_size=kv["qwen3.feed_forward_length"],
        num_hidden_layers=n_layer,
        num_attention_heads=kv["qwen3.attention.head_count"],
        num_key_value_heads=kv["qwen3.attention.head_count_kv"],
        head_dim=kv["qwen3.attention.key_length"],
        rms_norm_eps=kv["qwen3.attention.layer_norm_rms_epsilon"],
        rope_theta=kv["qwen3.rope.freq_base"],
        rope_scaling=None if args.no_mrope else {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
        max_position_embeddings=kv["qwen3.context_length"],
        tie_word_embeddings=True,
    )
    dt = torch.float32 if args.dtype == "float32" else torch.bfloat16
    model = Qwen3VLTextModel(cfg).to(dt).eval()

    # Only the rows we need: the embedding matrix alone is 1.45 GB in f32 and does not have to be
    # resident. The model is fed inputs_embeds, so `embed_tokens` stays untouched.
    def embed_rows(id_list):
        dims, ty, off = ts["token_embd.weight"]
        assert ty == 8
        row_bytes = dims[0] // 32 * 34
        out = np.zeros((len(id_list), dims[0]), dtype=np.float32)
        for k, tid in enumerate(id_list):
            f.seek(data + off + tid * row_bytes)
            raw = np.frombuffer(f.read(row_bytes), dtype=np.uint8).reshape(-1, 34)
            d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)
            q = raw[:, 2:34].copy().view(np.int8).astype(np.float32)
            out[k] = (q * d).reshape(-1)
        return out

    sd = {"norm.weight": torch.from_numpy(gguf_tensor(f, ts, data, "output_norm.weight")).to(dt)}
    for i in range(n_layer):
        p, q = f"layers.{i}.", f"blk.{i}."
        pairs = {
            "input_layernorm.weight": "attn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
        }
        for hf, gg in pairs.items():
            sd[p + hf] = torch.from_numpy(gguf_tensor(f, ts, data, q + gg)).to(dt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print("unexpected keys:", unexpected[:5])
    if missing:
        print("missing keys:", [m for m in missing if "embed_tokens" not in m][:5])
    del sd

    # ---- forward
    emb = torch.from_numpy(embed_rows(ids)).to(dt).unsqueeze(0)
    seq = len(ids)
    pos = torch.arange(seq, dtype=torch.long).unsqueeze(0)
    position_ids = pos.unsqueeze(0).expand(3, -1, -1)  # mrope: text => all three axes identical
    with torch.no_grad():
        out = model(inputs_embeds=emb, position_ids=position_ids, use_cache=False, output_hidden_states=True)
    hs = out.hidden_states
    print(f"hidden states: {len(hs)} x {tuple(hs[0].shape)}")

    taps = [t for t in KREA2_TAPS if t < n_layer]
    stack = torch.stack([hs[t][0] for t in taps], dim=1)  # (seq, T, dim)
    arr = stack.contiguous().float().numpy()
    arr.tofile(args.out)
    print(f"wrote {args.out}: {arr.shape} {arr.nbytes/1e6:.2f} MB, taps={taps}")

    # also dump every hidden state, for empirical tap alignment
    allarr = torch.stack([h[0] for h in hs], dim=1).contiguous().float().numpy()
    allarr.tofile(args.out.replace(".f32", "_all.f32"))
    print(f"wrote all: {allarr.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
