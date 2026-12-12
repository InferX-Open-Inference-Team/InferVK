#!/usr/bin/env python3
"""TripoSR CPU reference: image -> DINO ViT-B/16 -> triplane transformer -> triplane -> density.

Ported line by line from the upstream sources (`tsr/system.py`, `tsr/models/*`), fetched through
jsdelivr because github/raw are unreachable from this machine. Every stage dumps raw float32 so the
C++ port can be aligned one stage at a time (same pattern as `tools/d3d_official_ref.py`).

Upstream facts this encodes, each of which was a silent bug when guessed:
  * image: resize_foreground(alpha bbox, fg=0.85) -> composite over **0.5 grey** -> bilinear +
    antialias resize to cond_image_size -> ImageNet mean/std (NOT 0.5/0.5)
  * backbone input is channels-first `[B, C, N]` and is **GroupNorm(32, 1024, eps 1e-6)**ed before
    proj_in; the whole backbone has an outer residual `proj_out(...) + tokens`
  * plane sampling order is (x,y), (x,z), (y,z) and positions are divided by `radius` first
  * the NeRF MLP returns `[density, feature0..2]` — density is channel **0**, not 3
  * density = exp(raw - 1.0), isosurface threshold = 25.0, grid spans [-radius, radius], r = 0.87

Stages and their dumps (all little-endian f32, C order):
  cond      [N, 768]            DINO last_hidden_state, N = (size/16)^2 + 1
  triplane  [3, 40, 64, 64]     post_processor output, plane-major
  density   [res, res, res]     index x + y*res + z*res^2
  sdf       [res, res, res]     threshold - density, so iso = 0 for the engine's mesher

Usage:
  <python-with-torch> tools/triposr_ref.py E:/ofc-data/triposr/model.ckpt 6_rgb.png out/triposr \\
      --size 512 --res 128
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

torch.set_grad_enabled(False)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- helpers

def load_state(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck.get("state_dict", ck)


def linear(x, w, b=None):
    y = x @ w.t()
    return y if b is None else y + b


def layernorm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) * torch.rsqrt(var + eps) * w + b


def groupnorm(x, w, b, groups=32, eps=1e-6):
    """GroupNorm over channels-first input [B, C, N]."""
    b_, c, n = x.shape
    g = x.reshape(b_, groups, c // groups * n)
    mu = g.mean(-1, keepdim=True)
    var = g.var(-1, unbiased=False, keepdim=True)
    g = (g - mu) * torch.rsqrt(var + eps)
    g = g.reshape(b_, c, n)
    return g * w.reshape(1, c, 1) + b.reshape(1, c, 1)


def silu(x):
    return x * torch.sigmoid(x)


def gelu(x):
    # exact (erf) gelu: F.gelu default, which is what GEGLU uses
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def write_f32(path, tensor):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tensor.detach().to(torch.float32).contiguous().cpu().numpy().tofile(path)


def stats(name, x):
    x = x.float()
    print(f"  {name:22s} {str(tuple(x.shape)):22s} "
          f"min {x.min():+.4f} max {x.max():+.4f} mean {x.mean():+.4f} std {x.std():.4f}")


# ---------------------------------------------------------------- image

def matte_from_background(a, tol=0.30, edge=0.9, feather=1.2, border=4):
    """Alpha from a border flood fill, used in place of upstream's rembg.

    A studio render on a smooth backdrop does not need a learned matte. Two properties separate
    the subject from the backdrop: the backdrop colour is close to the border median, and the
    backdrop is locally flat while the silhouette has a gradient. Flood filling from the border
    through pixels that satisfy both reaches the whole backdrop (including its gradient and the
    floor reflection) and stops at the subject's edge, so the subject is `~reached`. Holes are
    filled to keep specular highlights inside the silhouette, then the mask is feathered by one
    pixel so the composite edge is antialiased instead of a staircase.
    Returns float32 [H, W, 1] in 0..1.
    """
    from scipy import ndimage

    rgb = a[..., :3]
    h, w = rgb.shape[:2]
    ring = np.concatenate([rgb[:border].reshape(-1, 3), rgb[h - border:].reshape(-1, 3),
                           rgb[:, :border].reshape(-1, 3), rgb[:, w - border:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    dist = np.abs(rgb - bg).max(axis=2)
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    grad = np.hypot(ndimage.sobel(lum, 1), ndimage.sobel(lum, 0))
    free = (dist < tol) & (grad < edge)
    seed = np.zeros((h, w), bool)
    seed[:border] = seed[h - border:] = True
    seed[:, :border] = seed[:, w - border:] = True
    seed &= free
    bgmask = ndimage.binary_propagation(seed, mask=free)
    fg = ndimage.binary_fill_holes(~bgmask)
    al = ndimage.gaussian_filter(fg.astype(np.float32), feather)
    return np.clip(al, 0.0, 1.0)[..., None]


def prepare_image(path, size, foreground=0.85, background=0.5, crop=True, matte=False):
    """Port of `resize_foreground` + the composite in `run.py`, then ImagePreprocessor.

    The upstream path is rembg -> resize_foreground(0.85) -> composite over mid grey -> bilinear
    resize. Input here already carries alpha, so rembg is skipped; `matte=True` derives that
    alpha from the backdrop instead (see `matte_from_background`).
    """
    a = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0
    if matte:
        a[..., 3:4] = matte_from_background(a)
    if crop:
        ys, xs = np.nonzero(a[..., 3] > 0)
        # upstream uses .min()/.max() on the alpha coordinates, i.e. an inclusive right/bottom edge
        y1, y2, x1, x2 = ys.min(), ys.max(), xs.min(), xs.max()
        fg = a[y1:y2, x1:x2]
        side = max(fg.shape[0], fg.shape[1])
        ph0, pw0 = (side - fg.shape[0]) // 2, (side - fg.shape[1]) // 2
        square = np.pad(fg, ((ph0, side - fg.shape[0] - ph0), (pw0, side - fg.shape[1] - pw0),
                             (0, 0)))
        outer = int(square.shape[0] / foreground)
        ph0 = (outer - side) // 2
        pw0 = (outer - side) // 2
        a = np.pad(square, ((ph0, outer - side - ph0), (pw0, outer - side - pw0), (0, 0)))

    rgb, alpha = a[..., :3], a[..., 3:4]
    img = rgb * alpha + (1.0 - alpha) * background
    chw = torch.from_numpy(img).permute(2, 0, 1)[None]
    chw = F.interpolate(chw, size=(size, size), mode="bilinear", align_corners=False,
                        antialias=True)
    return chw.clamp(0.0, 1.0)


# ---------------------------------------------------------------- DINO ViT-B/16

def interpolate_pos_embedding(pos, gh, gw):
    """HF ViTModel.interpolate_pos_encoding, verbatim semantics (bicubic, align_corners=False)."""
    cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
    n = patch_pos.shape[1]
    old = int(round(math.sqrt(n)))
    dim = patch_pos.shape[-1]
    pp = patch_pos.reshape(1, old, old, dim).permute(0, 3, 1, 2)
    pp = F.interpolate(pp, scale_factor=(gh / old, gw / old), mode="bicubic",
                       align_corners=False)
    pp = pp[:, :, :gh, :gw]
    pp = pp.permute(0, 2, 3, 1).reshape(1, gh * gw, dim)
    return torch.cat([cls_pos, pp], dim=1)


def vit_forward(sd, pixel, prefix="image_tokenizer.model.", heads=12, depth=12, eps=1e-12,
                dump=None):
    """DINO ViT-B/16: pre-norm, no qk-norm, 768 wide, mlp 3072, exact-gelu.

    `pixel` is [1,3,H,W] in [0,1]; the ImageNet normalisation lives here because upstream applies
    it in `DINOSingleImageTokenizer.forward`, after the resize.
    """
    mean = torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1)
    pixel = (pixel - mean) / std
    w = sd[prefix + "embeddings.patch_embeddings.projection.weight"]
    b = sd[prefix + "embeddings.patch_embeddings.projection.bias"]
    x = F.conv2d(pixel, w, b, stride=16)
    gh, gw = x.shape[-2], x.shape[-1]
    x = x.flatten(2).transpose(1, 2)
    cls = sd[prefix + "embeddings.cls_token"]
    x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
    x = x + interpolate_pos_embedding(sd[prefix + "embeddings.position_embeddings"], gh, gw)
    stats("vit.patch+pos", x)
    if dump:
        write_f32(os.path.join(dump, "vit_embed.f32"), x)

    hd = x.shape[-1] // heads
    for i in range(depth):
        p = f"{prefix}encoder.layer.{i}."
        h = layernorm(x, sd[p + "layernorm_before.weight"], sd[p + "layernorm_before.bias"], eps)
        q = linear(h, sd[p + "attention.attention.query.weight"], sd[p + "attention.attention.query.bias"])
        k = linear(h, sd[p + "attention.attention.key.weight"], sd[p + "attention.attention.key.bias"])
        v = linear(h, sd[p + "attention.attention.value.weight"], sd[p + "attention.attention.value.bias"])
        n = x.shape[1]
        q = q.reshape(1, n, heads, hd).transpose(1, 2)
        k = k.reshape(1, n, heads, hd).transpose(1, 2)
        v = v.reshape(1, n, heads, hd).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd), dim=-1)
        h = (att @ v).transpose(1, 2).reshape(1, n, heads * hd)
        h = linear(h, sd[p + "attention.output.dense.weight"], sd[p + "attention.output.dense.bias"])
        x = x + h

        h = layernorm(x, sd[p + "layernorm_after.weight"], sd[p + "layernorm_after.bias"], eps)
        h = linear(h, sd[p + "intermediate.dense.weight"], sd[p + "intermediate.dense.bias"])
        h = gelu(h)
        h = linear(h, sd[p + "output.dense.weight"], sd[p + "output.dense.bias"])
        x = x + h
        if dump and (i + 1) % 4 == 0:
            write_f32(os.path.join(dump, f"vit_block_{i + 1:02d}.f32"), x)

    x = layernorm(x, sd[prefix + "layernorm.weight"], sd[prefix + "layernorm.bias"], eps)
    stats("vit.out", x)
    return x


# ---------------------------------------------------------------- triplane transformer

def attn(q, k, v, heads, qchunk=384):
    """Scaled dot-product attention, chunked over *queries*.

    Upstream runs `F.scaled_dot_product_attention` on 3072 tokens, which materialises
    [16, 3072, 3072] fp32 scores (604 MB) plus a softmax copy. This box has ~4.5 GB free, so the
    allocation fails and Windows reports it as a segfault rather than an OOM. Chunking queries is
    exact -- every query still attends over all keys -- and caps the transient at
    16 * qchunk * m * 4 bytes (75 MB at qchunk=384).
    """
    n, m = q.shape[0], k.shape[0]
    hd = q.shape[-1] // heads
    k = k.reshape(m, heads, hd).transpose(0, 1).contiguous()
    v = v.reshape(m, heads, hd).transpose(0, 1).contiguous()
    out = torch.empty(heads, n, hd, dtype=q.dtype)
    for i in range(0, n, qchunk):
        j = min(i + qchunk, n)
        qc = q[i:j].reshape(j - i, heads, hd).transpose(0, 1)
        a = torch.softmax(qc @ k.transpose(-1, -2) / math.sqrt(hd), dim=-1)
        out[:, i:j] = a @ v
    return out.transpose(0, 1).reshape(n, heads * hd)


def backbone_forward(sd, tokens, cond, depth=16, heads=16, eps=1e-5, dump=None):
    """Transformer1D: GroupNorm -> proj_in -> 16 x (self-attn, cross-attn, GEGLU FF) -> proj_out,
    with an outer residual around the whole stack (`output = hidden_states + residual`)."""
    p = "backbone."
    x = tokens.t().unsqueeze(0)                                  # [1, C, N] channels-first
    residual = x
    x = groupnorm(x, sd[p + "norm.weight"], sd[p + "norm.bias"]).transpose(1, 2)  # [1, N, C]
    x = linear(x, sd[p + "proj_in.weight"], sd[p + "proj_in.bias"])
    x = x[0]
    for i in range(depth):
        b = f"{p}transformer_blocks.{i}."
        h = layernorm(x, sd[b + "norm1.weight"], sd[b + "norm1.bias"], eps)
        h = attn(linear(h, sd[b + "attn1.to_q.weight"]),
                 linear(h, sd[b + "attn1.to_k.weight"]),
                 linear(h, sd[b + "attn1.to_v.weight"]), heads)
        h = linear(h, sd[b + "attn1.to_out.0.weight"], sd[b + "attn1.to_out.0.bias"])
        x = x + h

        h = layernorm(x, sd[b + "norm2.weight"], sd[b + "norm2.bias"], eps)
        h = attn(linear(h, sd[b + "attn2.to_q.weight"]),
                 linear(cond, sd[b + "attn2.to_k.weight"]),
                 linear(cond, sd[b + "attn2.to_v.weight"]), heads)
        h = linear(h, sd[b + "attn2.to_out.0.weight"], sd[b + "attn2.to_out.0.bias"])
        x = x + h

        h = layernorm(x, sd[b + "norm3.weight"], sd[b + "norm3.bias"], eps)
        g = linear(h, sd[b + "ff.net.0.proj.weight"], sd[b + "ff.net.0.proj.bias"])
        value, gate = g.chunk(2, dim=-1)
        h = value * gelu(gate)
        h = linear(h, sd[b + "ff.net.2.weight"], sd[b + "ff.net.2.bias"])
        x = x + h
        if dump and (i + 1) % 4 == 0:
            write_f32(os.path.join(dump, f"backbone_block_{i + 1:02d}.f32"), x)

    # upstream goes straight from the last block to proj_out: no final norm
    x = linear(x, sd[p + "proj_out.weight"], sd[p + "proj_out.bias"])
    x = x.transpose(0, 1).unsqueeze(0) + residual                # [1, C, N] + residual
    x = x[0].transpose(0, 1)
    stats("backbone.out", x)
    return x


def make_triplane(sd, tokens, plane=32, channels=1024, joint=True):
    """tokenizer.embeddings is [3, C, H, W]; the 1D transformer sees [3*H*W, C] (or per plane)."""
    e = sd["tokenizer.embeddings"]                     # [3, 1024, 32, 32]
    planes = e.flatten(2).transpose(1, 2)              # [3, HW, C]
    if joint:
        return planes.reshape(-1, channels)
    return planes.reshape(3, -1, channels)


def post_process(sd, tokens, plane=32, channels=1024, joint=True):
    """[3*HW, C] -> [3, 40, 2*plane, 2*plane] via ConvTranspose2d(1024->40, k2, s2)."""
    t = tokens if joint else tokens.reshape(-1, channels)
    t = t.reshape(3, plane, plane, channels).permute(0, 3, 1, 2)   # [3, C, H, W]
    w = sd["post_processor.upsample.weight"]
    b = sd["post_processor.upsample.bias"]
    t = F.conv_transpose2d(t, w, b, stride=2)
    stats("triplane", t)
    return t


# ---------------------------------------------------------------- density grid

def density_grid(sd, triplane, res, radius=0.87, chunk=8):
    """Port of `TriplaneNeRFRenderer.query_triplane` over a regular grid.

    Positions live in (-radius, radius) and are divided by radius before grid_sample; the planes are
    sampled as (x,y), (x,z), (y,z) and concatenated into 120 features. The MLP returns
    [density, f0, f1, f2], so density is channel 0, then exp(x - 1).
    """
    p = "decoder.layers."
    nlin = max(int(k.split(".")[2]) for k in sd if k.startswith(p)) + 1
    out = torch.empty(res, res, res, dtype=torch.float32)
    lin = torch.linspace(-radius, radius, res)

    for z0 in range(0, res, chunk):
        z1 = min(z0 + chunk, res)
        zz = lin[z0:z1]
        y, x, z = torch.meshgrid(lin, lin, zz, indexing="ij")   # [res, res, dz]
        feats = []
        for pl, (u, v) in enumerate(((x, y), (x, z), (y, z))):
            g = torch.stack([u, v], dim=-1).reshape(1, res, -1, 2) / radius
            f = F.grid_sample(triplane[pl][None], g, mode="bilinear", align_corners=False)
            feats.append(f.reshape(40, res, res, z1 - z0))
        h = torch.cat(feats, dim=0).permute(1, 2, 3, 0).reshape(-1, 120)
        for i in range(0, nlin - 1, 2):
            h = linear(h, sd[f"{p}{i}.weight"], sd[f"{p}{i}.bias"])
            h = silu(h)
        h = linear(h, sd[f"{p}{nlin - 1}.weight"], sd[f"{p}{nlin - 1}.bias"])
        out[:, :, z0:z1] = torch.exp(h[:, 0] - 1.0).reshape(res, res, z1 - z0)
    stats("density", out)
    return out


# ---------------------------------------------------------------- main

def check_vit_hf(sd, chw):
    """Cross-check the hand-written ViT against HF ViTModel on the same pixels.

    transformers >= 5 renamed the ViT internals (encoder.layer.N.attention.attention.query ->
    layers.N.attention.q_proj), so the checkpoint keys are remapped before loading.
    """
    from transformers import ViTConfig, ViTModel

    cfg = ViTConfig(image_size=224, patch_size=16, num_channels=3, hidden_size=768,
                    num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                    layer_norm_eps=1e-12)
    model = ViTModel(cfg, add_pooling_layer=False)
    ren = {"attention.attention.query": "attention.q_proj",
           "attention.attention.key": "attention.k_proj",
           "attention.attention.value": "attention.v_proj",
           "attention.output.dense": "attention.o_proj",
           "intermediate.dense": "mlp.fc1", "output.dense": "mlp.fc2"}
    mapped = {}
    for k, v in sd.items():
        if not k.startswith("image_tokenizer.model."):
            continue
        k = k[len("image_tokenizer.model."):]
        for a, b in ren.items():
            k = k.replace(a, b)
        mapped[k.replace("encoder.layer.", "layers.")] = v
    res = model.load_state_dict(mapped, strict=False)
    print(f"  hf load: {len(res.missing_keys)} missing, {len(res.unexpected_keys)} unexpected")
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1)
    with torch.no_grad():
        ref = model(pixel_values=(chw - mean) / std,
                    interpolate_pos_encoding=True).last_hidden_state
    mine = vit_forward(sd, chw)
    d = (mine - ref).abs()
    print(f"  ViT vs HF: max|diff| {float(d.max()):.3e}  mean|diff| {float(d.mean()):.3e}")
    return float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("image")
    ap.add_argument("out_prefix")
    ap.add_argument("--size", type=int, default=512, help="ViT input size (config cond_image_size)")
    ap.add_argument("--res", type=int, default=128, help="density grid resolution")
    ap.add_argument("--radius", type=float, default=0.87, help="renderer.cfg.radius")
    ap.add_argument("--threshold", type=float, default=25.0, help="isosurface level (extract_mesh)")
    ap.add_argument("--fg", type=float, default=0.85, help="object fraction of the square canvas")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--matte", action="store_true",
                    help="derive alpha from the flat backdrop instead of trusting the file's alpha")
    ap.add_argument("--from-cond", default=None,
                    help="skip the ViT and read <file> as the [N,768] cond block (split runs for low RAM)")
    ap.add_argument("--stop-after-vit", action="store_true",
                    help="write <prefix>_cond.f32 and exit; pair with --from-cond to split the run")
    ap.add_argument("--per-plane", action="store_true", help="run the backbone per plane, not jointly")
    ap.add_argument("--dump", default=None, help="directory for per-stage f32 dumps")
    ap.add_argument("--check-hf", action="store_true", help="diff the ViT against HF ViTModel")
    args = ap.parse_args()

    sd = load_state(args.ckpt)
    print(f"checkpoint: {len(sd)} tensors")

    chw = prepare_image(args.image, args.size, args.fg, crop=not args.no_crop, matte=args.matte)
    print(f"image: {args.image} -> chw {tuple(chw.shape)}")
    if args.dump:
        write_f32(os.path.join(args.dump, "chw.f32"), chw)
    if args.check_hf:
        check_vit_hf(sd, chw)

    if args.from_cond:
        raw = np.fromfile(args.from_cond, dtype="<f4")
        n = raw.size // 768
        cond = torch.from_numpy(raw[:n * 768].copy()).reshape(1, n, 768)
        print(f"cond: {args.from_cond} -> {tuple(cond.shape)}")
        # the ViT is 86 M params (344 MB) and is dead once cond is on disk; drop it so the
        # backbone's attention transients have room
        gone = [k for k in sd if k.startswith("image_tokenizer.")]
        for k in gone:
            del sd[k]
        import gc
        gc.collect()
        print(f"dropped {len(gone)} image_tokenizer tensors")
    else:
        cond = vit_forward(sd, chw, dump=args.dump)
        write_f32(os.path.abspath(args.out_prefix + "_cond.f32"), cond[0])
        if args.stop_after_vit:
            print(f"stop-after-vit: cond written to {args.out_prefix}_cond.f32")
            return

    tokens = make_triplane(sd, cond, joint=not args.per_plane)
    print(f"tokenizer: {tuple(tokens.shape)}")
    if args.per_plane:
        tokens = torch.stack([backbone_forward(sd, tokens[i], cond[0], dump=args.dump)
                              for i in range(3)])
    else:
        tokens = backbone_forward(sd, tokens, cond[0], dump=args.dump)

    tri = post_process(sd, tokens, joint=not args.per_plane)
    p = os.path.abspath(args.out_prefix)
    write_f32(p + "_triplane.f32", tri)

    dens = density_grid(sd, tri, args.res, args.radius)
    write_f32(p + "_density.f32", dens)
    write_f32(p + "_sdf.f32", args.threshold - dens)

    inside = float((dens > args.threshold).float().mean())
    print(f"\nwrote {p}_{{cond,triplane,density,sdf}}.f32   "
          f"density>{args.threshold:g} occupies {inside * 100:.2f}% of the grid")
    print(f"mesh:  build/infervk.exe 3d --sdf {p}_sdf.f32 --res {args.res} "
          f"--iso 0 --out {p}.glb")


if __name__ == "__main__":
    main()
