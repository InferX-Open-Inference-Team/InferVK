"""Dump the TripoSR checkpoint's tensor names and shapes.

The upstream source (VAST-AI-Research/TripoSR) is unreachable from this machine, so the
architecture has to be reconstructed from the parameter shapes. That works well here because
every module is a plain Linear/Conv2d/Embedding/LayerNorm, whose shape pins down its size; the
only things shapes cannot give are the activation functions and the residual/normalisation order,
and config.yaml supplies the activations.

Run:  <python-with-torch> tools/triposr_inspect.py E:/ofc-data/triposr/model.ckpt
"""
import collections
import sys

import torch


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "E:/ofc-data/triposr/model.ckpt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    print("top-level keys:", list(ck.keys()) if isinstance(ck, dict) else type(ck))
    print("tensor count:", len(sd))

    # group by module prefix so the tree is readable
    groups = collections.OrderedDict()
    for name, t in sd.items():
        parts = name.split(".")
        # strip a trailing ".weight"/".bias" and any numeric block index for grouping
        key = ".".join(p for p in parts[:-1] if not p.isdigit())
        groups.setdefault(key, []).append((name, tuple(t.shape), str(t.dtype)))

    print("\n=== shapes by module (digit-free prefix) ===")
    for key, items in groups.items():
        shapes = sorted({s for _, s, _ in items})
        print(f"{key:70s} {len(items):3d} params  {shapes}")

    print("\n=== first 40 names verbatim ===")
    for name, t in list(sd.items())[:40]:
        print(f"  {name:70s} {tuple(t.shape)}")


if __name__ == "__main__":
    main()
