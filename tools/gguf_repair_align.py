#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 InferX Open Inference Team
"""Repair a GGUF whose data section is not at the aligned offset a standard reader expects.

`krea2_turbo-q2k-pig.gguf` was produced by llama-quantize and then patched in place to rewrite
`general.architecture` from "llama" (5 bytes) to "pig" (3 bytes). The patch shortened the header by
2 bytes but left the tensor data where it was, so the data section starts at 27838 while
`align32(end of tensor table) == 27840`. Every reader that follows the spec (llama.cpp, InferVK)
then reads every tensor shifted by 2 bytes — silently, since the tensor table itself is fine.

The repair inserts the missing padding so the data section lands on the aligned offset, keeping
the recorded per-tensor offsets (which are relative to the data section) valid.

Usage:
  python tools/gguf_repair_align.py --in <broken.gguf> --out <fixed.gguf>
"""
import argparse
import os
import shutil
import struct
import sys

CHUNK = 64 << 20


def scan_header(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF"
        ver, = struct.unpack("<I", f.read(4))
        nt, nk = struct.unpack("<QQ", f.read(16))

        def rd_str():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        def skip_val(t):
            if t == 8:
                rd_str()
            elif t == 9:
                at, = struct.unpack("<I", f.read(4))
                n, = struct.unpack("<Q", f.read(8))
                for _ in range(n):
                    skip_val(at)
            else:
                f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t])

        align = 32
        for _ in range(nk):
            k = rd_str()
            t, = struct.unpack("<I", f.read(4))
            if k == "general.alignment":
                assert t == 4, "alignment is not u32"
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(t)

        infos = []
        for _ in range(nt):
            name = rd_str()
            nd, = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty, = struct.unpack("<I", f.read(4))
            off, = struct.unpack("<Q", f.read(8))
            infos.append((name, dims, ty, off))
        table_end = f.tell()
    return align, infos, table_end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    args = ap.parse_args()

    align, infos, table_end = scan_header(args.src)
    want = (table_end + align - 1) // align * align
    size = os.path.getsize(args.src)

    # The true data start is recoverable from the file size and the last tensor's extent.
    BS = {0: 4, 1: 2, 2: 18, 8: 34, 10: 84}
    BE = {0: 1, 1: 1, 2: 32, 8: 32, 10: 256}
    end = 0
    for name, dims, ty, off in infos:
        n = 1
        for d in dims:
            n *= d
        nb = (n // BE[ty]) * BS[ty]
        end = max(end, off + nb)
    have = size - end
    print(f"table end {table_end}, aligned {want}, data start by file size {have}, "
          f"last tensor end {end}, file {size}")
    if have == want:
        print("already aligned; nothing to do")
        return 0
    if have > want:
        print(f"error: data starts after the aligned offset ({have} > {want}); refusing")
        return 1

    pad = want - have
    print(f"inserting {pad} zero bytes at {have} so the data section starts at {want}")

    with open(args.src, "rb") as fi, open(args.dst, "wb") as fo:
        left = have
        while left:
            n = min(CHUNK, left)
            fo.write(fi.read(n))
            left -= n
        fo.write(b"\x00" * pad)
        shutil.copyfileobj(fi, fo, CHUNK)
    print(f"wrote {args.dst}: {os.path.getsize(args.dst)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
