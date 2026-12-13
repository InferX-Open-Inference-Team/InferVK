#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 InferX Open Inference Team
"""MOSS-Image layout-prompt builder: pixel boxes -> the JSON layout the model was trained on.

MOSS-Image's box control does NOT go through an API parameter or a dedicated weight path.
`MOSSImagePipeline.encode_prompt()` just chat-templates a string and feeds it to Qwen3.5, so the
layout is a *prompt convention*. Getting the convention wrong produces plausible-looking garbage
(the model simply ignores or misplaces the boxes), which is why this file exists as an executable
spec with tests rather than as a paragraph of prose.

Authoritative schema (OpenMOSS/MOSS-Image USERGUIDE_ZH.md, "Layout Prompt（实验性功能）"):

    {
      "summary": {"meta": ["poster"], "canvas": "single", "caption": "<scene/style>"},
      "items": [
        {"label": "text",   "caption": "<desc>", "text": "EXPLORE", "bbox": [-416,-384,-288,384]},
        {"label": "object", "caption": "<desc>",                   "bbox": [-192,-288,384,288]}
      ],
      "bbox_coord_space": "abs_centralized",
      "bbox_format": "yxyx"
    }

  * bbox_format "yxyx"  -> [y_min, x_min, y_max, x_max]   (NOT xyxy)
  * bbox_coord_space "abs_centralized" -> origin at the canvas centre, x right, y down.
    The guide states the conversion literally: for a W x H canvas subtract W/2 from x and H/2
    from y. A 1024x1024 canvas therefore spans -512..+512 on each axis.

Verified against the guide's own example: [-416,-384,-288,384] on 1024^2 is the box
x in [128,896], y in [96,224] - a wide band across the top, which is what "centered at the top"
means. See test_roundtrip() below.

Usage as a library:
    from moss_layout import box_to_yxyx, build_layout
    layout = build_layout("a travel poster", [("text", "EXPLORE", (128, 96, 896, 224))], 1024, 1024)
Usage from the CLI:
    python tools/moss_layout.py --canvas 1024 1024 --caption "a travel poster" \
        --text "EXPLORE" --box 128,96,896,224 --box 224,320,800,896
"""
import argparse
import json
import sys


def box_to_yxyx(x1: float, y1: float, x2: float, y2: float, w: int, h: int):
    """Top-left-origin pixel box -> abs_centralized [y_min, x_min, y_max, x_max].

    The guide's rule is a plain translation: x -= W/2, y -= H/2. Note the *order* changes as
    well: the model wants y before x, and min before max.
    """
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    hx, hy = w / 2.0, h / 2.0
    return [y1 - hy, x1 - hx, y2 - hy, x2 - hx]


def yxyx_to_box(bbox, w: int, h: int):
    """Inverse of box_to_yxyx, for checking what the model was actually told."""
    ymin, xmin, ymax, xmax = bbox
    hx, hy = w / 2.0, h / 2.0
    return (xmin + hx, ymin + hy, xmax + hx, ymax + hy)


def _round(v):
    """Keep the JSON readable: the model is trained on integers, so emit ints when they are exact."""
    r = round(v, 3)
    return int(r) if float(r).is_integer() else r


def build_layout(caption, items, w, h, meta=None, canvas="single"):
    """items: iterable of dicts with keys label/caption/bbox(pixel xyxy)/optional text."""
    out_items = []
    for it in items:
        entry = {"label": it.get("label", "object"), "caption": it.get("caption", "")}
        if it.get("text") is not None:
            entry["text"] = it["text"]
        x1, y1, x2, y2 = it["bbox"]
        entry["bbox"] = [_round(v) for v in box_to_yxyx(x1, y1, x2, y2, w, h)]
        out_items.append(entry)
    return {
        "summary": {"meta": list(meta or []), "canvas": canvas, "caption": caption},
        "items": out_items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }


def layout_prompt(layout) -> str:
    """The exact string that goes into the prompt slot (compact JSON, UTF-8 preserved)."""
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ tests

def test_guide_example():
    """The guide's own numbers must reproduce a top-centred band on a 1024 canvas."""
    x1, y1, x2, y2 = yxyx_to_box([-416, -384, -288, 384], 1024, 1024)
    assert (x1, y1, x2, y2) == (128, 96, 896, 224), (x1, y1, x2, y2)
    assert box_to_yxyx(128, 96, 896, 224, 1024, 1024) == [-416, -384, -288, 384]
    # centred horizontally, top band vertically
    assert abs((x1 + x2) / 2 - 512) < 1e-9
    assert y2 < 512 / 2


def test_roundtrip():
    for w, h in ((1024, 1024), (1456, 1456), (1024, 576), (576, 1024)):
        for box in ((0, 0, w, h), (10, 20, 30, 40), (w - 1, h - 1, 0, 0)):
            bb = box_to_yxyx(*box, w, h)
            back = yxyx_to_box(bb, w, h)
            want = (min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3]))
            assert all(abs(a - b) < 1e-9 for a, b in zip(back, want)), (w, h, box, back, want)


def test_full_canvas_is_centred():
    bb = box_to_yxyx(0, 0, 1024, 1024, 1024, 1024)
    assert bb == [-512, -512, 512, 512], bb


def test_order_is_yxyx_not_xyxy():
    """A tall thin box must stay tall after conversion; xyxy would swap the axes' meaning."""
    bb = box_to_yxyx(500, 0, 524, 1024, 1024, 1024)   # x span 24, y span 1024
    ymin, xmin, ymax, xmax = bb
    assert (ymax - ymin) == 1024 and (xmax - xmin) == 24, bb


def test_json_shape():
    lay = build_layout("a travel poster",
                       [{"label": "text", "caption": "title", "text": "EXPLORE",
                         "bbox": (128, 96, 896, 224)}], 1024, 1024, meta=["poster"])
    assert lay["bbox_format"] == "yxyx"
    assert lay["bbox_coord_space"] == "abs_centralized"
    assert lay["items"][0]["text"] == "EXPLORE"
    assert lay["items"][0]["bbox"] == [-416, -384, -288, 384]
    s = layout_prompt(lay)
    assert s.startswith("{") and "abs_centralized" in s
    json.loads(s)  # must be valid JSON


def run_tests():
    fns = [test_guide_example, test_roundtrip, test_full_canvas_is_centred,
           test_order_is_yxyx_not_xyxy, test_json_shape]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"{len(fns)} passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canvas", type=int, nargs=2, metavar=("W", "H"))
    ap.add_argument("--caption")
    ap.add_argument("--box", action="append", default=[], metavar="X1,Y1,X2,Y2",
                    help="top-left-origin pixel box; repeatable")
    ap.add_argument("--text", default=None, help="literal text for the last --box")
    ap.add_argument("--label", default=None)
    ap.add_argument("--meta", default="", help="comma separated summary.meta tags")
    ap.add_argument("--json", action="store_true", help="pretty JSON instead of the prompt string")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        run_tests()
        return 0
    if not a.canvas or a.caption is None:
        print("error: --canvas W H and --caption are required (or use --selftest)")
        return 2

    items = []
    for spec in a.box:
        parts = [float(v) for v in spec.split(",")]
        if len(parts) != 4:
            print(f"error: --box wants X1,Y1,X2,Y2, got {spec}")
            return 2
        items.append({"label": "object", "caption": "", "bbox": tuple(parts)})
    # --text/--label describe the last box only; earlier boxes stay plain objects.
    if items and (a.text is not None or a.label is not None):
        items[-1]["label"] = a.label or "text"
        if a.text is not None:
            items[-1]["text"] = a.text
    lay = build_layout(a.caption, items, a.canvas[0], a.canvas[1],
                       meta=[m for m in a.meta.split(",") if m])
    print(json.dumps(lay, ensure_ascii=False, indent=2) if a.json else layout_prompt(lay))
    return 0


if __name__ == "__main__":
    sys.exit(main())
