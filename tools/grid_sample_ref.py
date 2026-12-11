"""Cross-check the InferVK grid_sample kernels against torch.nn.functional.grid_sample.

grid_sample_test.exe writes <case>_in.bin / <case>_grid.bin / <case>_out.bin (raw f32 LE).
This script replays each case through PyTorch and reports the diff, so the operator is validated
against the reference implementation rather than against a second copy of our own reasoning.

  python tools/grid_sample_ref.py <dumpDir>

Run with a python that has torch (e.g. D:/Python312/python.exe).
"""
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F


def load(path):
    return np.fromfile(path, dtype=np.float32)


def main():
    dump_dir = sys.argv[1] if len(sys.argv) > 1 else "gsdump"
    names = sorted(f[: -len("_in.bin")] for f in os.listdir(dump_dir) if f.endswith("_in.bin"))
    if not names:
        print("no dumps found in", dump_dir)
        return 1

    worst = 0.0
    failures = 0
    for name in names:
        in_raw = load(os.path.join(dump_dir, name + "_in.bin"))
        grid_raw = load(os.path.join(dump_dir, name + "_grid.bin"))
        got = load(os.path.join(dump_dir, name + "_out.bin"))

        m = re.match(r"([23])d_(\d+)x(\d+)_([\dx]+)_([\dx]+)_(a[01])_(zeros|border)", name)
        if not m:
            print("skip (unparsed):", name)
            continue
        nd = int(m.group(1))
        B, C = int(m.group(2)), int(m.group(3))
        in_sp = [int(v) for v in m.group(4).split("x")]
        out_sp = [int(v) for v in m.group(5).split("x")]
        align = m.group(6) == "a1"
        pad = m.group(7)

        if nd == 2:
            H, W = in_sp
            OH, OW = out_sp
            x = torch.from_numpy(in_raw.reshape(B, C, H, W))
            grid = torch.from_numpy(grid_raw.reshape(B, OH, OW, 2))
        else:
            D, H, W = in_sp
            OD, OH, OW = out_sp
            x = torch.from_numpy(in_raw.reshape(B, C, D, H, W))
            grid = torch.from_numpy(grid_raw.reshape(B, OD, OH, OW, 3))

        ref = F.grid_sample(x, grid, mode="bilinear", padding_mode=pad, align_corners=align)
        ref = ref.numpy().ravel()
        got = got.ravel()

        if ref.size != got.size:
            print("SIZE MISMATCH", name, ref.size, got.size)
            failures += 1
            continue
        d = np.abs(ref - got)
        scale = max(1e-9, float(np.abs(ref).max()))
        rel = float(d.max()) / scale
        worst = max(worst, rel)
        ok = rel <= 1e-5
        if not ok:
            failures += 1
        print("%s %-52s maxAbs=%.3g rel=%.3g  (ref absmax %.4f)"
              % ("PASS" if ok else "FAIL", name, d.max(), rel, np.abs(ref).max()))

    print("\nworst rel %.3g over %d cases -> %s" % (worst, len(names), "OK" if not failures else "FAILURES"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
