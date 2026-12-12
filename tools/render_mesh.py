#!/usr/bin/env python3
"""Offline software rasterizer for checking generated GLB/PLY meshes.

No Blender, no CUDA, no display server. Reads a GLB (or ascii/binary PLY), z-buffer rasterizes
the triangles with a cheap Lambert shade and writes a PNG -- either a single view or a turntable
strip, which is the only way to tell a real 3D shape from a flat card when the pipeline that
produced it is the thing under test.

  python tools/render_mesh.py mesh.glb out.png [--views 4] [--size 320] [--elev 15]

The axis convention matches the engine's mesher: the model's up axis is +Z (TripoSR and the
sparse DiT both live in a z-up world), so the turntable spins around Z and the camera looks
horizontally at the object.
"""
import argparse
import json
import struct

import numpy as np
from PIL import Image


# ---------------------------------------------------------------- loaders

def _glb_chunks(path):
    d = open(path, "rb").read()
    magic, ver, _total = struct.unpack_from("<III", d, 0)
    if magic != 0x46546C67 or ver != 2:
        raise SystemExit(f"{path}: not a glTF 2.0 binary")
    off, js, blob = 12, None, b""
    while off < len(d):
        n, kind = struct.unpack_from("<II", d, off)
        body = d[off + 8: off + 8 + n]
        if kind == 0x4E4F534A:
            js = json.loads(body)
        elif kind == 0x004E4942:
            blob = body
        off += 8 + n + ((4 - n % 4) % 4)
    return js, blob


_CT = {5120: ("<i1", 1), 5121: ("<u1", 1), 5122: ("<i2", 2), 5123: ("<u2", 2),
       5125: ("<u4", 4), 5126: ("<f4", 4)}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _accessor(js, blob, idx):
    a = js["accessors"][idx]
    bv = js["bufferViews"][a["bufferView"]]
    dt, sz = _CT[a["componentType"]]
    n = _NC[a["type"]]
    stride = bv.get("byteStride") or sz * n
    base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    if stride == sz * n:
        arr = np.frombuffer(blob, dtype=dt, count=a["count"] * n, offset=base)
        return arr.reshape(a["count"], n) if n > 1 else arr
    rows = [np.frombuffer(blob, dtype=dt, count=n, offset=base + i * stride) for i in range(a["count"])]
    return np.stack(rows)


def load_glb(path):
    js, blob = _glb_chunks(path)
    verts, faces = [], []
    base = 0
    for mesh in js.get("meshes", []):
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "POSITION" not in attrs:
                continue
            p = _accessor(js, blob, attrs["POSITION"]).astype(np.float32)
            verts.append(p)
            if "indices" in prim:
                f = _accessor(js, blob, prim["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                f = np.arange(len(p), dtype=np.int64).reshape(-1, 3)
            faces.append(f + base)
            base += len(p)
    if not verts:
        raise SystemExit(f"{path}: no POSITION attribute")
    return np.concatenate(verts), np.concatenate(faces)


def load_ply(path):
    d = open(path, "rb").read()
    end = d.find(b"end_header")
    if end < 0:
        raise SystemExit(f"{path}: bad PLY header")
    head = d[:end].decode("ascii", "replace").splitlines()
    body = d[end + len(b"end_header"):].lstrip(b"\r\n")
    nv = nf = 0
    fmt = "ascii"
    for ln in head:
        t = ln.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element" and t[1] == "vertex":
            nv = int(t[2])
        elif t[0] == "element" and t[1] == "face":
            nf = int(t[2])
    if fmt == "ascii":
        rows = body.decode("ascii", "replace").split("\n")
        v = np.array([[float(x) for x in rows[i].split()[:3]] for i in range(nv)], dtype=np.float32)
        f = []
        for i in range(nf):
            t = rows[nv + i].split()
            k = int(t[0])
            f.append([int(x) for x in t[1:1 + k]][:3])
        return v, np.array(f, dtype=np.int64)
    # binary_little_endian: 3 floats per vertex, then uchar count + 3 ints per face
    v = np.frombuffer(body, dtype="<f4", count=nv * 3).reshape(nv, 3).astype(np.float32)
    off = nv * 12
    faces = np.empty((nf, 3), dtype=np.int64)
    for i in range(nf):
        k = body[off]
        faces[i] = np.frombuffer(body, dtype="<i4", count=3, offset=off + 1)
        off += 1 + k * 4
    return v, faces


def load_mesh(path):
    return load_ply(path) if path.lower().endswith(".ply") else load_glb(path)


# ---------------------------------------------------------------- render

def decimate(v, f, cells):
    """Vertex-clustering decimation: snap vertices onto a `cells`^3 grid, replace each occupied
    cell with its centroid, drop faces that collapse. Crude but O(n) in numpy and enough to make
    a 4 M-triangle DiT output renderable -- the point of the picture is the silhouette, not the
    tessellation."""
    lo, hi = v.min(0), v.max(0)
    span = np.maximum(hi - lo, 1e-12)
    key = np.floor((v - lo) / span * cells).astype(np.int64)
    key = np.clip(key, 0, cells - 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    rep = np.stack([np.bincount(inv, weights=v[:, k], minlength=n) / cnt for k in range(3)], axis=1)
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    return rep, nf[ok]


def vertex_normals(v, f):
    n = np.zeros_like(v)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    for j in range(3):
        np.add.at(n, f[:, j], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


def render(v, f, size, yaw, elev, up_axis=1, margin=1.06):
    """Turntable view. `up_axis` is the world axis the model stands along -- the mesher does not
    promise a convention (glTF is y-up, the SDF grid is z-up, and `infervk 3d` writes grid
    coordinates straight out), so `main` picks the longest bbox axis by default. The spin is
    about `up_axis`, `elev` tilts towards a top view, and camera space is (right, up, -depth)
    with -depth growing towards the viewer so the z-buffer keeps the maximum."""
    other = [i for i in range(3) if i != up_axis]
    pi, qi = other
    ce, se = np.cos(elev), np.sin(elev)
    ca, sa = np.cos(yaw), np.sin(yaw)

    def to_cam(p):
        u = p[:, up_axis]
        a, b = p[:, pi], p[:, qi]
        right = ca * a + sa * b
        fwd = -sa * a + ca * b
        return right, u * ce - fwd * se, -(fwd * ce + u * se)

    nrm = vertex_normals(v, f)
    sx, sy_, zc = to_cam(v)
    nr, nu, nd = to_cam(nrm)
    ctr_x, ctr_y = (sx.min() + sx.max()) * 0.5, (sy_.min() + sy_.max()) * 0.5
    span = max(float(sx.max() - sx.min()), float(sy_.max() - sy_.min()), 1e-9) * margin
    sc = (size - 1) / span
    px_ = (sx - ctr_x) * sc + size * 0.5
    py_ = -(sy_ - ctr_y) * sc + size * 0.5

    zbuf = np.full((size, size), -1e30, dtype=np.float64)
    img = np.zeros((size, size, 3), dtype=np.float64)
    light = np.array([-0.30, 0.45, 0.84])
    light /= np.linalg.norm(light)
    for tri in f:
        i0, i1, i2 = tri
        x0, y0, x1, y1, x2, y2 = px_[i0], py_[i0], px_[i1], py_[i1], px_[i2], py_[i2]
        minx, maxx = int(max(0, np.floor(min(x0, x1, x2)))), int(min(size - 1, np.ceil(max(x0, x1, x2))))
        miny, maxy = int(max(0, np.floor(min(y0, y1, y2)))), int(min(size - 1, np.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(minx, maxx + 1) + 0.5, np.arange(miny, maxy + 1) + 0.5)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        zz = w0 * zc[i0] + w1 * zc[i1] + w2 * zc[i2]
        sub = zbuf[miny:maxy + 1, minx:maxx + 1]
        hit = inside & (zz > sub)
        if not hit.any():
            continue
        n = (w0[..., None] * np.stack([nr[i0], nu[i0], nd[i0]])
             + w1[..., None] * np.stack([nr[i1], nu[i1], nd[i1]])
             + w2[..., None] * np.stack([nr[i2], nu[i2], nd[i2]]))
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        lam = np.clip(n @ light, 0.0, 1.0)
        shade = 0.16 + 0.84 * lam
        rgb = np.stack([shade * 0.95, shade * 0.93, shade * 0.88], axis=-1)
        sub[hit] = zz[hit]
        img[miny:maxy + 1, minx:maxx + 1][hit] = rgb[hit]
    return np.clip(img, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--views", type=int, default=1, help="turntable views, tiled left to right")
    ap.add_argument("--size", type=int, default=320, help="pixels per view")
    ap.add_argument("--elev", type=float, default=15.0, help="camera elevation in degrees")
    ap.add_argument("--yaw", type=float, default=0.0, help="first view yaw in degrees")
    ap.add_argument("--up", default="auto", choices=["auto", "x", "y", "z"],
                    help="world axis the model stands along (auto = longest bbox axis)")
    ap.add_argument("--decimate", type=int, default=0,
                    help="vertex-cluster to a grid this many cells wide before rendering (0 = off)")
    args = ap.parse_args()

    v, f = load_mesh(args.mesh)
    v = v.astype(np.float64)
    if args.decimate > 0:
        v0, f0 = v, f
        v, f = decimate(v, f, args.decimate)
        print(f"decimated {len(v0)} v / {len(f0)} t -> {len(v)} v / {len(f)} t "
              f"({args.decimate}^3 cells)")
    ext = v.max(0) - v.min(0)
    if args.up == "auto":
        up_axis = int(np.argmax(ext))
    else:
        up_axis = "xyz".index(args.up)
    print(f"{args.mesh}: {len(v)} verts, {len(f)} tris, extents {np.round(ext, 3)} "
          f"-> up = {'xyz'[up_axis]}")
    # centre and scale to unit height so the fit is stable whatever the mesher's spacing was
    v = v - (v.min(0) + v.max(0)) * 0.5
    if ext[up_axis] > 0:
        v = v / ext[up_axis]

    elev = np.deg2rad(args.elev)
    tiles = []
    for i in range(max(1, args.views)):
        yaw = np.deg2rad(args.yaw + 360.0 * i / max(1, args.views))
        tiles.append(render(v, f, args.size, yaw, elev, up_axis))
    strip = np.concatenate(tiles, axis=1) if len(tiles) > 1 else tiles[0]
    Image.fromarray((strip * 255).astype(np.uint8)).save(args.out)
    print(f"wrote {args.out} ({strip.shape[1]}x{strip.shape[0]})")


if __name__ == "__main__":
    main()
