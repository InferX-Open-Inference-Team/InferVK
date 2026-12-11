"""Run the official Direct3D-V3 SparseDiT forward on CPU and dump the last-block
hidden state plus the SDF, so it can be diffed against the InferVK Vulkan path.

flash_attn is replaced by plain torch attention; everything else is a verbatim
port of direct3d/models/{sparse_atten,sparse_dit,decoder}.py at commit d18f498.
"""
import json, math, struct, sys, os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.set_grad_enabled(False)
torch.set_num_threads(8)
LAST_S = None


# ------------------------------------------------------------------ sparse_atten
def calc_window_partition(coords, window_size, shift_window=0):
    DIM = coords.shape[1] - 1
    shift_window = (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size
    shifted = coords.clone().detach()
    shifted[:, 1:] += torch.tensor(shift_window, dtype=torch.int32).unsqueeze(0)
    MAX = shifted[:, 1:].max(dim=0).values.tolist()
    NUM = [math.ceil((mc + 1) / ws) for mc, ws in zip(MAX, window_size)]
    OFFSET = torch.cumprod(torch.tensor([1] + NUM[::-1]), dim=0).tolist()[::-1]
    shifted[:, 1:] //= torch.tensor(window_size, dtype=torch.int32).unsqueeze(0)
    idx = (shifted * torch.tensor(OFFSET, dtype=torch.int32).unsqueeze(0)).sum(dim=1)
    fwd = torch.argsort(idx)
    bwd = torch.empty_like(fwd)
    bwd[fwd] = torch.arange(fwd.shape[0])
    seq = torch.bincount(idx)
    return fwd, bwd, seq[seq != 0].tolist()


def sparse_sdpa(q, kv, layout, layout_kv=None):
    k, v = kv[0], kv[1]                             # [Tk,H,D]
    hd = q.shape[-1]
    att = torch.einsum("thd,shd->hts", q, k) * (hd ** -0.5)
    global LAST_S
    if LAST_S is None:
        LAST_S = att.detach()
    att = att.softmax(-1)
    out = torch.einsum("hts,shd->thd", att, v)
    if os.environ.get("SPDIT_TRACE_SDPA"):
        print("  [sdpa] q", tuple(q.shape), "k", tuple(k.shape), "v", tuple(v.shape), "att", tuple(att.shape),
              "out0[:6]", np.round(out.reshape(out.shape[0], -1)[0, :6].detach().numpy(), 4), flush=True)
    return out.reshape(q.shape[0], -1)


def sparse_windowed_sdpa(qkv, window_size, partition):
    fwd, bwd, seq_lens = partition
    qkv = qkv[fwd]                                  # [M,3,H,C]
    outs = []
    start = 0
    for L in seq_lens:
        part = qkv[start:start + L]
        start += L
        q, k, v = part[:, 0], part[:, 1], part[:, 2]   # [L,H,C]
        hd = q.shape[-1]
        att = torch.einsum("lhd,shd->hls", q, k) * (hd ** -0.5)
        outs.append(torch.einsum("hls,shd->lhd", att.softmax(-1), v))
    out = torch.cat(outs, dim=0)
    return out[bwd]


class SparseRotaryPositionEmbedder(nn.Module):
    def __init__(self, head_dim, dim=3, rope_freq=(1.0, 10000.0)):
        super().__init__()
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        self.freq_dim = head_dim // 2 // dim
        f = torch.arange(self.freq_dim, dtype=torch.float32) / self.freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** f)

    def forward(self, q, k, indices):
        freqs = self.freqs
        phases = torch.outer(indices.reshape(-1).float(), freqs)
        phases = torch.polar(torch.ones_like(phases), phases).reshape(*indices.shape[:-1], -1)
        if phases.shape[-1] < self.head_dim // 2:
            padn = self.head_dim // 2 - phases.shape[-1]
            phases = torch.cat([phases, torch.polar(torch.ones(*phases.shape[:-1], padn),
                                                    torch.zeros(*phases.shape[:-1], padn))], dim=-1)

        def rot(x, ph):
            xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
            xr = xc * ph.unsqueeze(-2)
            return torch.view_as_real(xr).reshape(*xr.shape[:-1], -1).to(x.dtype)

        return rot(q, phases), rot(k, phases)


class CrossAttention(nn.Module):
    def __init__(self, qdim, kdim, num_heads, qkv_bias=True, qk_norm=False, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = qdim // num_heads
        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(qdim, qdim, bias=True)

    def forward(self, x, y, layout, layout_y=None, taps=None, tag=""):
        q = self.to_q(x).reshape(x.shape[0], self.num_heads, self.head_dim)
        k = self.to_k(y).unflatten(-1, (self.num_heads, self.head_dim))
        v = self.to_v(y).unflatten(-1, (self.num_heads, self.head_dim))
        if taps is not None:
            taps[tag + "cq"] = q.detach()
            taps[tag + "ck"] = k.detach()
            taps[tag + "cv"] = v.detach()
        q = self.q_norm(q)
        k = self.k_norm(k)
        if taps is not None:
            taps[tag + "cq_n"] = q.detach()
            taps[tag + "ck_n"] = k.detach()
        ctx = sparse_sdpa(q, torch.stack([k, v], dim=0), layout, layout_y)
        if taps is not None:
            _a = torch.einsum("thd,shd->hts", q, k) * (q.shape[-1] ** -0.5)
            _o = torch.einsum("hts,shd->thd", _a.softmax(-1), v).reshape(q.shape[0], -1)
            print("CHECK", tag, "q", tuple(q.shape), "k", tuple(k.shape), "v", tuple(v.shape), "ctx",
                  tuple(ctx.shape), "recomp_diff", (_o - ctx).abs().max().item(), flush=True)
        if taps is not None:
            taps[tag + "cctx"] = ctx.detach()
        return self.out_proj(ctx.reshape(x.shape[0], -1))


class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, qk_norm=False, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.out_proj = nn.Linear(dim, dim)
        self.rope = SparseRotaryPositionEmbedder(head_dim=self.head_dim, dim=3)

    def forward(self, x, index, window_size, window_cache):
        N = len(x)
        qkv = torch.stack([self.to_q(x), self.to_k(x), self.to_v(x)], dim=1)   # [N,3,1536]
        qkv = qkv.reshape(N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        q, k = self.rope(q, k, index[..., 1:])
        q, k = self.q_norm(q), self.k_norm(k)
        qkv = torch.stack([q, k, v], dim=1)
        half = self.num_heads // 2
        x0 = sparse_windowed_sdpa(qkv[:, :, :half].contiguous(), window_size, window_cache[0])
        x1 = sparse_windowed_sdpa(qkv[:, :, half:].contiguous(), window_size, window_cache[1])
        return self.out_proj(torch.cat([x0, x1], dim=1).reshape(N, -1))


class MLP(nn.Module):
    def __init__(self, *, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


# ------------------------------------------------------------------ sparse_dit
class LayerNorm(nn.LayerNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).type_as(x)


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x):
        w = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), self.normalized_shape, w, self.eps).type_as(x)


class Timesteps(nn.Module):
    def __init__(self, num_channels, downscale_freq_shift=0.0, scale=1, max_period=10000):
        super().__init__()
        self.num_channels = num_channels
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale
        self.max_period = max_period

    def forward(self, timesteps):
        half = self.num_channels // 2
        exponent = -math.log(self.max_period) * torch.arange(0, half, dtype=torch.float32)
        exponent = exponent / (half - self.downscale_freq_shift)
        emb = torch.exp(exponent)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = self.scale * emb
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.num_channels % 2 == 1:
            emb = F.pad(emb, (0, 1, 0, 0))
        return emb


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, frequency_embedding_size, bias=True),
            nn.GELU(),
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
        )
        self.time_embed = Timesteps(hidden_size)

    def forward(self, t):
        return self.mlp(self.time_embed(t)).unsqueeze(1)


class SparseDiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, text_states_dim=1024, qk_norm=False,
                 norm_layer=nn.LayerNorm, qk_norm_layer=nn.RMSNorm, qkv_bias=True, skip_connection=False):
        super().__init__()
        self.norm1 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
        self.attn1 = Attention(hidden_size, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm,
                               norm_layer=qk_norm_layer)
        self.norm2 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
        self.attn2 = CrossAttention(hidden_size, text_states_dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                    qk_norm=qk_norm, norm_layer=qk_norm_layer)
        self.norm3 = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
        if skip_connection:
            self.skip_norm = norm_layer(hidden_size, elementwise_affine=True, eps=1e-6)
            self.skip_linear = nn.Linear(2 * hidden_size, hidden_size)
        else:
            self.skip_linear = None
        self.mlp = MLP(width=hidden_size)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x, c=None, text_states=None, index=None, layout=None, skip_value=None,
                window_size=None, window_cache=None, taps=None, tag=""):
        if self.skip_linear is not None:
            x = self.skip_norm(self.skip_linear(torch.cat([skip_value, x], dim=-1)))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).squeeze(1).chunk(6, dim=1))
        xn = self.norm1(x) * (1 + scale_msa) + shift_msa
        attn_out = self.attn1(xn, index, window_size=window_size, window_cache=window_cache)
        x = x + attn_out * gate_msa
        cross = self.attn2(self.norm2(x), text_states, layout, taps=taps, tag=tag)
        x = x + cross
        mln = self.norm3(x) * (1 + scale_mlp) + shift_mlp
        x = x + self.mlp(mln) * gate_mlp
        if taps is not None:
            taps[tag + "att"] = attn_out.detach()
            taps[tag + "cross"] = cross.detach()
            taps[tag + "block_end"] = x.detach()
        return x


# ------------------------------------------------------------------ decoder
class DecoderFinalLayer(nn.Module):
    def __init__(self, model_channels, out_channels, norm_layer=nn.LayerNorm, *, elementwise_affine=False):
        super().__init__()
        self.norm_final = norm_layer(model_channels, elementwise_affine=elementwise_affine, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)

    def forward(self, x):
        return self.linear(self.norm_final(x))


class PixelAttentionBlock(nn.Module):
    def __init__(self, channels, z_channels, patch_size, num_heads, norm_layer=nn.LayerNorm,
                 qkv_bias=True, qk_norm=False, qk_norm_layer=nn.RMSNorm):
        super().__init__()
        self.channels = channels
        self.patch_size = patch_size
        self.norm1 = norm_layer(channels, elementwise_affine=True, eps=1e-6)
        self.compact_proj = nn.Linear(patch_size ** 3 * channels, z_channels)
        self.compact_unproj = nn.Linear(z_channels, patch_size ** 3 * channels)
        self.attn1 = Attention(z_channels, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm,
                               norm_layer=qk_norm_layer)
        self.norm2 = norm_layer(channels, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(z_channels, patch_size ** 3 * 6 * channels, bias=True))

    def forward(self, x, y, index, *, window_size, window_cache, taps=None, tag=""):
        patches = self.patch_size ** 3
        scale_shift = self.adaLN_modulation(y).reshape(-1, patches, 6, self.channels)
        shift, scale = scale_shift[:, :, 0], scale_shift[:, :, 1]
        normalized = (1 + scale) * self.norm1(x) + shift
        compact = self.compact_proj(normalized.flatten(1))
        attended = self.attn1(compact, index, window_size=window_size, window_cache=window_cache)
        modulation = self.adaLN_modulation(y).reshape(-1, patches, 6, self.channels)
        gate, shift, scale, mlp_gate = modulation[:, :, 2:].unbind(dim=2)
        residual = x + gate * self.compact_unproj(attended).reshape(-1, patches, self.channels)
        x = residual + mlp_gate * self.mlp((1 + scale) * self.norm2(residual) + shift)
        if taps is not None:
            taps[tag + "dec_compact"] = compact.detach()
            taps[tag + "dec_att"] = attended.detach()
            taps[tag + "dec_xd"] = x.detach()
        return x


class PixelAttentionDecoder(nn.Module):
    def __init__(self, in_channels, model_channels, out_channels, z_channels, num_res_blocks, patch_size,
                 num_heads, norm_layer=nn.LayerNorm, qkv_bias=True, qk_norm=False, qk_norm_layer=nn.RMSNorm):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = nn.ModuleList([
            PixelAttentionBlock(model_channels, z_channels, patch_size, num_heads=num_heads,
                                norm_layer=norm_layer, qkv_bias=qkv_bias, qk_norm=qk_norm,
                                qk_norm_layer=qk_norm_layer) for _ in range(num_res_blocks)])
        self.final_layer = DecoderFinalLayer(model_channels, out_channels, norm_layer=norm_layer)

    def forward(self, x, c, index, *, window_cache, window_size, taps=None):
        x = self.input_proj(x)
        for i, block in enumerate(self.res_blocks):
            x = block(x, c, index, window_size=window_size, window_cache=window_cache,
                      taps=taps, tag=f"d{i}_")
        return self.final_layer(x)


class SparseDiT(nn.Module):
    def __init__(self, *, in_channels, hidden_size, context_dim, depth, num_heads, patch_size,
                 decoder_hidden_size, num_decoder_blocks, window_size, shift_window, time_factor,
                 qk_norm, qkv_bias, cam_channels=0):
        super().__init__()
        self.depth = depth
        self.out_channels = in_channels
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.window_size = window_size
        self.shift_window = shift_window
        self.time_factor = time_factor
        self.x_embedder = nn.Linear(in_channels * patch_size ** 3, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size, hidden_size * 4)
        self.blocks = nn.ModuleList([
            SparseDiTBlock(hidden_size=hidden_size, num_heads=num_heads, text_states_dim=context_dim,
                           qk_norm=qk_norm, norm_layer=LayerNorm, qk_norm_layer=RMSNorm, qkv_bias=qkv_bias,
                           skip_connection=layer > depth // 2) for layer in range(depth)])
        self.decoder = PixelAttentionDecoder(in_channels=in_channels, model_channels=decoder_hidden_size,
                                             out_channels=in_channels, z_channels=hidden_size,
                                             num_res_blocks=num_decoder_blocks, patch_size=patch_size,
                                             num_heads=num_heads, norm_layer=LayerNorm, qkv_bias=qkv_bias,
                                             qk_norm=qk_norm, qk_norm_layer=RMSNorm)

    def forward(self, x, index, layout, t, cond, taps=None):
        x, t = x.to(cond.dtype), t.to(cond.dtype)
        c = self.t_embedder(t * self.time_factor)
        s = self.x_embedder(x)
        w0 = calc_window_partition(index, self.window_size, 0)
        w1 = calc_window_partition(index, self.window_size, self.shift_window)
        skips = []
        for layer, block in enumerate(self.blocks):
            skip = None if layer <= self.depth // 2 else skips.pop()
            s = block(s, c, cond, index, layout, skip_value=skip, window_size=self.window_size,
                      window_cache=(w0, w1), taps=taps, tag=f"b{layer}_")
            if layer < self.depth // 2:
                skips.append(s)
        x = x.reshape(-1, self.patch_size ** 3, self.in_channels)
        sdf = self.decoder(x, s, index, window_cache=(w0, w1), window_size=self.window_size, taps=taps).squeeze(-1)
        return sdf.clamp(-1.0, 1.0), s


# ------------------------------------------------------------------ driver
def load_ckpt(path):
    import mmap
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    n = struct.unpack("<Q", mm[:8])[0]
    hdr = json.loads(mm[8:8 + n].decode("utf-8"))
    base = 8 + n
    out = {}
    for name, m in hdr.items():
        if name == "__metadata__":
            continue
        s, e = m["data_offsets"]
        out[name] = torch.from_numpy(np.frombuffer(mm[base + s:base + e], dtype=np.float16).reshape(m["shape"]).copy())
    return out


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else r"E:\ofc-data\d3d_v3_int8\feas\model_fp16.safetensors"
    coords_p = sys.argv[2] if len(sys.argv) > 2 else r"E:\ofc-data\d3d_v3_int8\feas\coords_6400.txt"
    cond_p = sys.argv[3] if len(sys.argv) > 3 else r"E:\ofc-data\d3d_v3_int8\feas\car_cond.f32"
    lat_p = sys.argv[4] if len(sys.argv) > 4 else r"E:\ofc-data\d3d_v3_int8\feas\latents.f32"
    ntokens = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    outp = sys.argv[6] if len(sys.argv) > 6 else r"E:\ofc-data\d3d_v3_int8\feas\py_out"

    cfg = json.load(open(r"E:\ofc-data\d3d_v3_int8\shape_transformers_512\config.json"))
    d = cfg["denoiser"]
    model = SparseDiT(in_channels=d["in_channels"], hidden_size=d["hidden_size"], context_dim=d["context_dim"],
                      depth=d["depth"], num_heads=d["num_heads"], patch_size=d["patch_size"],
                      decoder_hidden_size=d["decoder_hidden_size"], num_decoder_blocks=d["num_decoder_blocks"],
                      window_size=d["window_size"], shift_window=d["shift_window"], time_factor=d["time_factor"],
                      qk_norm=d["qk_norm"], qkv_bias=d["qkv_bias"])
    sd = load_ckpt(ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing", [m for m in missing][:8], "unexpected", [u for u in unexpected][:8], flush=True)
    model.eval()

    rows = [l.split() for l in open(coords_p).read().splitlines()[1:]]
    idx = np.array([[int(t) for t in r] for r in rows], dtype=np.int32)[:ntokens]
    index = torch.from_numpy(idx)
    cond = torch.from_numpy(np.fromfile(cond_p, dtype=np.float32).reshape(-1, d["context_dim"]))
    lat = torch.from_numpy(np.fromfile(lat_p, dtype=np.float32).reshape(ntokens, d["patch_size"] ** 3 * d["in_channels"]))
    t = torch.tensor([0.0])
    layout = [slice(0, ntokens)]

    taps = {}
    sdf, s = model(lat, index, layout, t, cond, taps=taps)
    print("sdf", sdf.shape, "mean %.4f std %.4f" % (sdf.mean().item(), sdf.std().item()), flush=True)
    print("s   mean %.4f std %.4f" % (s.mean().item(), s.std().item()), flush=True)
    np.save(outp + "_sdf.npy", sdf.numpy())
    np.save(outp + "_s.npy", s.numpy())
    if LAST_S is not None:
        print("b0_S            first16", np.array2string(LAST_S[0,0,:16].numpy(), precision=4), "absmax %.4f" % LAST_S.abs().max(), flush=True)
    tapdir = outp + "_taps"
    os.makedirs(tapdir, exist_ok=True)
    for k, v in taps.items():
        np.save(os.path.join(tapdir, k + ".npy"), v.float().numpy())
    if LAST_S is not None:
        np.save(os.path.join(tapdir, "b0_S.npy"), LAST_S.float().numpy())
    print("saved taps to", tapdir, flush=True)
    for k, v in taps.items():
        a = v.float().numpy().ravel()
        print("%-16s first16 %s  absmax %.4f" % (k, np.array2string(a[:16], precision=4), np.abs(a).max()), flush=True)


if __name__ == "__main__":
    main()
