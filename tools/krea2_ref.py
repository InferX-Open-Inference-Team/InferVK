#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 InferX Open Inference Team
"""NumPy reference for Krea2's SingleStreamDiT (the `pig` GGUF), stage by stage.

Reads the Q2_K/Q4_0/F32/F16 GGUF directly, so it shares no code with the engine and can be
diffed against `Krea2.cpp` one stage at a time.

Architecture (comfy/ldm/krea2/model.py):
  context (seq, 12*2560) -> reshape (seq, 12, 2560)
  txtfusion: 2 layerwise blocks over the 12-layer axis (batch = seq), projector 12->1,
             2 refiner blocks over the token axis
  txtmlp: RMSNorm(2560) -> Linear(2560,6144) -> GELU(tanh) -> Linear(6144,6144)
  img:    patchify 2x2 -> (hw, 64) -> first: Linear(64,6144)+bias
  t:      tmlp(timestep_embedding(t,256)) -> tproj(GELU -> Linear(6144,36864)) = 6*6144
  combined = cat(context, img); 3-axis rope axes [32,48,48] theta 1000 (text pos = 0)
  28 single blocks: mod = tproj(t) + blocks.N.mod.lin, chunked 6 ways
  last: (1+scale)*rmsnorm(x) + shift -> Linear(6144, 64) + bias, image slice, unpatchify

Usage:
  python tools/krea2_ref.py --gguf <pig.gguf> --cond <te.f32> --out <out.f32> \
      --latent <latent.f32> --hw 32 32 --timestep 1.0 [--dump DIR]
"""
import argparse
import struct
import sys

import numpy as np

# ------------------------------------------------------------------ gguf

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


def deq_q2k(raw):
    """Q2_K: 84-byte block, 256 values (llama.cpp dequantize_row_q2_K)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 84)
    nb = b.shape[0]
    d = b[:, 80:82].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    dmin = b[:, 82:84].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    sc = b[:, 0:16]
    qs = b[:, 16:80]
    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):          # two 128-value halves
        q = qs[:, half * 32:(half + 1) * 32]
        for j in range(4):         # 4 groups of 32 values, shift 0/2/4/6
            shift = 2 * j
            for sub in range(2):   # 16 low then 16 high
                si = half * 8 + j * 2 + sub
                s = sc[:, si:si + 1]
                dl = d * (s & 0xF).astype(np.float32)
                ml = dmin * (s >> 4).astype(np.float32)
                qq = (q[:, sub * 16:sub * 16 + 16] >> shift) & 3
                out[:, half * 128 + j * 32 + sub * 16: half * 128 + j * 32 + sub * 16 + 16] = \
                    dl * qq.astype(np.float32) - ml
    return out.reshape(-1)


def deq_q4_0(raw):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:18].copy()
    lo = (q & 0xF).astype(np.float32) - 8.0
    hi = (q >> 4).astype(np.float32) - 8.0
    out = np.empty((b.shape[0], 32), dtype=np.float32)
    out[:, :16] = lo * d
    out[:, 16:] = hi * d
    return out.reshape(-1)


def gguf_tensor(f, ts, data, name):
    dims, ty, off = ts[name]
    n = 1
    for d in dims:
        n *= d
    f.seek(data + off)
    if ty == 0:
        w = np.frombuffer(f.read(n * 4), dtype=np.float32)
    elif ty == 1:
        w = np.frombuffer(f.read(n * 2), dtype=np.float16).astype(np.float32)
    elif ty == 2:
        w = deq_q4_0(f.read(n // 32 * 18))
    elif ty == 10:
        w = deq_q2k(f.read(n // 256 * 84))
    else:
        raise SystemExit(f"{name}: ggml type {ty} not handled")
    return w.reshape(dims[::-1]).astype(np.float32)   # ggml dims are [cols, rows]


# ------------------------------------------------------------------ ops

def rmsnorm(x, scale, eps=1e-5):
    """Krea2 RMSNorm: weight = scale + 1 (zero-centred parameter)."""
    w = scale.astype(np.float32) + 1.0
    v = x.astype(np.float32)
    return v / np.sqrt((v * v).mean(-1, keepdims=True) + eps) * w


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, pos, axes=(32, 48, 48), theta=1000.0):
    """comfy EmbedND + apply_rope: adjacent pairing, per-axis frequency ranges."""
    T, H, HD = x.shape
    out = np.empty_like(x)
    off = 0
    for ax, fd in enumerate(axes):
        pairs = fd // 2
        j = np.arange(pairs, dtype=np.float32)
        inv = 1.0 / np.power(theta, j / float(pairs))
        ang = pos[:, ax][:, None].astype(np.float32) * inv[None, :]     # (T, pairs)
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        sl = slice(off, off + pairs)
        a = x[:, :, 2 * off:2 * off + fd:2]
        b = x[:, :, 2 * off + 1:2 * off + fd:2]
        out[:, :, 2 * off:2 * off + fd:2] = a * c - b * s
        out[:, :, 2 * off + 1:2 * off + fd:2] = a * s + b * c
        off += pairs
    return out


def attention(q, k, v, heads, kvheads, scale=None):
    """q: (T, heads*hd), k/v: (T, kvheads*hd). No mask."""
    T = q.shape[0]
    hd = q.shape[1] // heads
    q = q.reshape(T, heads, hd)
    k = k.reshape(T, kvheads, hd)
    v = v.reshape(T, kvheads, hd)
    if scale is None:
        scale = 1.0 / np.sqrt(hd)
    out = np.empty((T, heads, hd), dtype=np.float32)
    rep = heads // kvheads
    for h in range(heads):
        kh = h // rep
        s = (q[:, h, :] @ k[:, kh, :].T) * scale
        s = s - s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        out[:, h, :] = p @ v[:, kh, :]
    return out.reshape(T, heads * hd)


def linear(x, w, b=None):
    y = x @ w.T
    if b is not None:
        y = y + b
    return y


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    a = np.asarray(t, dtype=np.float32).reshape(-1) * freqs[None, :]
    return np.concatenate([np.cos(a), np.sin(a)], axis=1).astype(np.float32)


# ------------------------------------------------------------------ model

class Krea2:
    def __init__(self, gguf):
        self.f, self.kv, self.ts, self.data = gguf_open(gguf)
        self.cache = {}
        self._dbg = None
        self.cfg = dict(features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, layers=28,
                        patch=2, channels=16, theta=1000.0, txtlayers=12, txtheads=20,
                        axes=(32, 48, 48))

    def w(self, name):
        # The 28 main blocks are used exactly once per forward, so caching their f32 form only
        # costs RAM (a single 16384x6144 tensor is 384 MB). Dequantize on demand instead.
        if name.startswith("blocks."):
            return gguf_tensor(self.f, self.ts, self.data, name)
        if name not in self.cache:
            self.cache[name] = gguf_tensor(self.f, self.ts, self.data, name)
        return self.cache[name]

    def drop(self, prefix):
        for k in [k for k in self.cache if k.startswith(prefix)]:
            del self.cache[k]

    # ---- text fusion
    def tf_block(self, x, p, heads, kvheads):
        """x: (B, T, C) -> (B, T, C)"""
        B, T, C = x.shape
        hd = C // heads
        xn = rmsnorm(x, self.w(p + ".prenorm.scale"))
        if self._dbg: self._dbg("tfprenorm", xn)
        q = linear(xn.reshape(B * T, C), self.w(p + ".attn.wq.weight")).reshape(B, T, C)
        if self._dbg: self._dbg("tfq", q)
        k = linear(xn.reshape(B * T, C), self.w(p + ".attn.wk.weight")).reshape(B, T, kvheads * hd)
        v = linear(xn.reshape(B * T, C), self.w(p + ".attn.wv.weight")).reshape(B, T, kvheads * hd)
        g = linear(xn.reshape(B * T, C), self.w(p + ".attn.gate.weight")).reshape(B, T, C)
        q = rmsnorm(q.reshape(B * T, heads, hd), self.w(p + ".attn.qknorm.qnorm.scale")).reshape(B, T, C)
        k = rmsnorm(k.reshape(B * T, kvheads, hd), self.w(p + ".attn.qknorm.knorm.scale")).reshape(B, T, kvheads * hd)
        if self._dbg: self._dbg("tfqn", q)
        a = np.empty((B, T, C), dtype=np.float32)
        for b in range(B):
            a[b] = attention(q[b], k[b], v[b], heads, kvheads)
        if self._dbg: self._dbg("tfattn", a)
        a = a * (1.0 / (1.0 + np.exp(-g)))
        a = linear(a.reshape(B * T, C), self.w(p + ".attn.wo.weight")).reshape(B, T, C)
        if self._dbg: self._dbg("tfwo", a)
        x = x + a
        xn = rmsnorm(x, self.w(p + ".postnorm.scale"))
        h = linear(xn.reshape(B * T, C), self.w(p + ".mlp.gate.weight"))
        u = linear(xn.reshape(B * T, C), self.w(p + ".mlp.up.weight"))
        m = linear(silu(h) * u, self.w(p + ".mlp.down.weight")).reshape(B, T, C)
        return x + m

    def txtfusion(self, ctx, dmp=None):
        """ctx: (seq, 12, 2560) -> (seq, 2560)"""
        seq = ctx.shape[0]
        x = ctx.copy()                       # (seq, 12, 2560): batch=seq, T=12
        for i in range(2):
            if i == 0 and dmp:
                self._dbg = dmp
            x = self.tf_block(x, f"txtfusion.layerwise_blocks.{i}", 20, 20)
            self._dbg = None
            if dmp:
                dmp(f"01_lw{i}", x)
        # rearrange "(b l) n d -> b l d n", then the 12->1 projector over the layer axis
        x = np.transpose(x, (0, 2, 1))       # (seq, 2560, 12)
        x = x @ self.w("txtfusion.projector.weight")   # (seq, 2560)
        if dmp:
            dmp("01_proj", x)
        x = x[None]                          # (1, seq, 2560): refiner blocks run over tokens
        for i in range(2):
            x = self.tf_block(x, f"txtfusion.refiner_blocks.{i}", 20, 20)
            if dmp:
                dmp(f"01_rf{i}", x)
        return x[0]

    # ---- single stream block
    def block(self, x, tvec, pos, i):
        p = f"blocks.{i}"
        mod = tvec + self.w(p + ".mod.lin")
        prescale, preshift, pregate, postscale, postshift, postgate = np.split(mod, 6, axis=-1)
        if self._dbg:
            m = mod.copy(); m[..., :6144] += 1.0; m[..., 3*6144:4*6144] += 1.0
            self._dbg("b0_mod", m)
        if self._dbg:
            m = mod.copy(); m[..., :6144] += 1.0; m[..., 3*6144:4*6144] += 1.0
            self._dbg("b0_mod", m)
        C = x.shape[1]
        heads, kvheads = self.cfg["heads"], self.cfg["kvheads"]
        hd = C // heads

        pre = rmsnorm(x, self.w(p + ".prenorm.scale")) * (1.0 + prescale) + preshift
        if self._dbg: self._dbg("b0_pre", pre)
        q = linear(pre, self.w(p + ".attn.wq.weight"))
        if self._dbg: self._dbg("b0_q", q)
        k = linear(pre, self.w(p + ".attn.wk.weight"))
        v = linear(pre, self.w(p + ".attn.wv.weight"))
        g = linear(pre, self.w(p + ".attn.gate.weight"))
        q = rmsnorm(q.reshape(-1, heads, hd), self.w(p + ".attn.qknorm.qnorm.scale")).reshape(-1, C)
        k = rmsnorm(k.reshape(-1, kvheads, hd), self.w(p + ".attn.qknorm.knorm.scale")).reshape(-1, kvheads * hd)
        q, k = rope(q.reshape(-1, heads, hd), pos, self.cfg["axes"], self.cfg["theta"]), \
            rope(k.reshape(-1, kvheads, hd), pos, self.cfg["axes"], self.cfg["theta"])
        if self._dbg: self._dbg("b0_qrope", q.reshape(-1, C))
        if self._dbg: self._dbg("b0_qrope", q.reshape(-1, C))
        a = attention(q.reshape(-1, C), k.reshape(-1, kvheads * hd), v, heads, kvheads)
        if self._dbg: self._dbg("b0_attn", a)
        if self._dbg: self._dbg("b0_attn", a)
        # Attention.forward returns wo(out * sigmoid(gate)): the gate closes *before* the output
        # projection, not after it.
        sg = 1.0 / (1.0 + np.exp(-g))
        if self._dbg: self._dbg("b0_sg", sg)
        a = a * sg
        if self._dbg: self._dbg("b0_gs", a)
        a = linear(a, self.w(p + ".attn.wo.weight"))
        if self._dbg: self._dbg("b0_wo", a)
        x = x + pregate * a
        if self._dbg: self._dbg("b0_x1", x)

        post = rmsnorm(x, self.w(p + ".postnorm.scale")) * (1.0 + postscale) + postshift
        h = linear(post, self.w(p + ".mlp.gate.weight"))
        u = linear(post, self.w(p + ".mlp.up.weight"))
        m = linear(silu(h) * u, self.w(p + ".mlp.down.weight"))
        return x + postgate * m

    def forward(self, cond, latent, h, w, timestep, dump=None):
        cfg = self.cfg
        patch, ch = cfg["patch"], cfg["channels"]
        seq, fused = cond.shape
        assert fused == cfg["txtlayers"] * cfg["txtdim"]
        ctx = cond.reshape(seq, cfg["txtlayers"], cfg["txtdim"])

        def dmp(tag, arr):
            if dump:
                np.asarray(arr, dtype=np.float32).tofile(f"{dump}/{tag}.f32")

        # ---- text tower
        t_ctx = self.txtfusion(ctx, dmp)
        dmp("01_txtfusion", t_ctx)
        self.drop("txtfusion.")
        tn = rmsnorm(t_ctx, self.w("txtmlp.0.scale"))
        t_ctx = linear(tn, self.w("txtmlp.1.weight"), self.w("txtmlp.1.bias"))
        t_ctx = gelu_tanh(t_ctx)
        t_ctx = linear(t_ctx, self.w("txtmlp.3.weight"), self.w("txtmlp.3.bias"))
        dmp("02_txtmlp", t_ctx)

        # ---- image tower
        hh_, ww_ = h // patch, w // patch
        img = latent.reshape(ch, hh_, patch, ww_, patch).transpose(1, 3, 0, 2, 4)
        img = img.reshape(hh_ * ww_, ch * patch * patch)
        img = linear(img, self.w("first.weight"), self.w("first.bias"))
        dmp("03_first", img)

        te = timestep_embedding(np.array([timestep], dtype=np.float32), cfg["tdim"])
        t = linear(te, self.w("tmlp.0.weight"), self.w("tmlp.0.bias"))
        t = gelu_tanh(t)
        t = linear(t, self.w("tmlp.2.weight"), self.w("tmlp.2.bias"))
        tvec = gelu_tanh(t)
        tvec = linear(tvec, self.w("tproj.1.weight"), self.w("tproj.1.bias"))
        dmp("04_tvec", tvec)

        combined = np.concatenate([t_ctx, img], axis=0)
        pos = np.zeros((combined.shape[0], 3), dtype=np.float32)
        hh, ww = np.meshgrid(np.arange(hh_, dtype=np.float32), np.arange(ww_, dtype=np.float32), indexing="ij")
        pos[seq:, 1] = hh.reshape(-1)
        pos[seq:, 2] = ww.reshape(-1)
        dmp("05_combined", combined)

        for i in range(cfg["layers"]):
            self._dbg = dmp if i == 0 else None
            combined = self.block(combined, tvec, pos, i)
            self._dbg = None
            dmp(f"block{i:02d}", combined)
            self.drop(f"blocks.{i}.")   # 4.2 GB of f32 weights will not fit alongside the rest

        # ---- last
        norm = rmsnorm(combined, self.w("last.norm.scale"))
        mod = t.reshape(-1) + self.w("last.modulation.lin")   # (2, C) + (C,)
        scale, shift = mod[0], mod[1]
        x = (1.0 + scale) * norm + shift
        out = linear(x, self.w("last.linear.weight"), self.w("last.linear.bias"))
        if dump:
            np.asarray(out, dtype=np.float32).tofile(f"{dump}/06_last.f32")
        out = out[seq:seq + hh_ * ww_]
        out = out.reshape(hh_, ww_, ch, patch, patch).transpose(2, 0, 3, 1, 4)
        out = out.reshape(ch, h, w)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--cond", required=True, help="(seq,12*2560) f32 from krea2-te")
    ap.add_argument("--latent", required=True, help="(16,h,w) f32")
    ap.add_argument("--hw", type=int, nargs=2, required=True)
    ap.add_argument("--timestep", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    cond = np.fromfile(args.cond, dtype=np.float32)
    cond = cond.reshape(-1, 12 * 2560)
    h, w = args.hw
    lat = np.fromfile(args.latent, dtype=np.float32).reshape(16, h, w)
    m = Krea2(args.gguf)
    out = m.forward(cond, lat, h, w, args.timestep, dump=args.dump or None)
    out.astype(np.float32).tofile(args.out)
    print(f"out {out.shape} rms {np.sqrt((out*out).mean()):.4f} "
          f"min {out.min():.3f} max {out.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
