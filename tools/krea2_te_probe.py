#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 InferX Open Inference Team
"""Dump the tensor inventory of a safetensors file (dtype/shape/nbytes).

Usage:  python tools/krea2_te_probe.py <model.safetensors> [--grep PREFIX] [--layers]
"""
import json
import struct
import sys
from collections import Counter, defaultdict

DT_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}


def load_header(path):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    meta = hdr.pop("__metadata__", None)
    return hdr, meta, 8 + hlen


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    grep = None
    if "--grep" in sys.argv:
        grep = sys.argv[sys.argv.index("--grep") + 1]

    ts, meta, data_start = load_header(path)
    print(f"file        : {path}")
    print(f"data start  : {data_start}")
    if meta:
        print(f"metadata    : {json.dumps(meta, ensure_ascii=False)[:800]}")
    print(f"tensors     : {len(ts)}")

    dtc = Counter(t["dtype"] for t in ts.values())
    print(f"dtypes      : {dict(dtc)}")

    # top-level prefixes
    pref = Counter()
    for name in ts:
        pref[name.split(".")[0]] += 1
    print(f"top-level   : {dict(pref)}")

    # layer indices
    layers = set()
    for name in ts:
        for tok in name.split("."):
            if tok.isdigit():
                layers.add(int(tok))
    print(f"numeric tok : {sorted(layers)[:40]}{' ...' if len(layers) > 40 else ''}")

    # per-layer tensor name set (use the layer with most tensors)
    by_layer = defaultdict(list)
    for name in ts:
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p.isdigit():
                by_layer[int(p)].append(".".join(parts[:i] + ["<N>"] + parts[i + 1:]))
                break
    if by_layer:
        big = max(by_layer, key=lambda k: len(by_layer[k]))
        print(f"\nper-layer tensor set (layer {big}, {len(by_layer[big])} tensors):")
        for n in sorted(by_layer[big]):
            t = ts[[k for k in ts if k.replace(f".{big}.", ".0.") == n.replace("<N>", "0")][0]] if False else None
            print("   ", n)

    print("\nnon-layer tensors:")
    for name, t in ts.items():
        if not any(p.isdigit() for p in name.split(".")):
            nb = DT_BYTES.get(t["dtype"], 0)
            for d in t["shape"]:
                nb *= d
            print(f"    {name:60s} {t['dtype']:8s} {t['shape']}  {nb/1e6:.2f} MB")

    if grep:
        print(f"\n--- tensors matching {grep} ---")
        for name in sorted(ts):
            if grep in name:
                t = ts[name]
                print(f"    {name:70s} {t['dtype']:8s} {t['shape']}")

    # sample: one layer's full detail
    print("\n--- layer 0 detail ---")
    for name in sorted(ts):
        if ".layers.0." in name or name.startswith("model.layers.0."):
            t = ts[name]
            print(f"    {name:70s} {t['dtype']:8s} {t['shape']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
