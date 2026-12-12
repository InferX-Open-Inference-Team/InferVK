#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# text -> image -> coarse shape -> sparse DiT -> GLB, entirely on this machine.
#
#   tools/text2d3d.sh "a bronze statue of a bull-headed warrior holding a spear" out/bull
#
# Stage map (each stage is a separate process because this box has ~4.5 GB of free system RAM and
# 8 GB of VRAM; running two model stacks at once is what made the earlier attempts segfault):
#
#   1. infervk image         SDXL text-to-image             ~70 s   512^2, 28 steps
#   2. triposr_ref.py        image -> density grid          ~70 s   DINO ViT then the triplane backbone
#   3. infervk 3d --sdf      density -> coarse GLB          ~5 s    marching tetrahedra
#   4. infervk 3d --dino     image -> DINOv3 condition      ~46 s
#   5. infervk 3d --spdit    coarse GLB -> refined GLB      ~180 s  15 flow steps at 512^3
#   6. render_mesh.py        turntable preview
#
# Everything is overridable from the environment; the defaults are the models that are actually
# on this disk. See HANDOVER 23.8 for why the image stage needs --spacing trailing and why the
# TripoSR input is matted against the backdrop.
set -euo pipefail

PROMPT=${PROMPT:-"a bronze statue of a bull-headed warrior holding a spear, full body, plain white background, studio product photo"}
if [ $# -ge 1 ]; then OUT=$1; fi
if [ $# -ge 2 ]; then PROMPT=$2; fi
OUT=${OUT:-output/3d/t2d}
# Windows MSVC fopen treats a leading backslash as an UNC prefix, so resolve to an absolute
# path up front; every downstream stage inherits it.
OUT=$(cd "$(dirname "$OUT")" && pwd)/"$(basename "$OUT")"

SDXL=${SDXL:-E:/sdvkmodel/models/wai-illustrious-sdxl}
TRIPOSR_CKPT=${TRIPOSR_CKPT:-E:/ofc-data/triposr/model.ckpt}
DINO=${DINO:-E:/sdvkmodel/3d/dinov3-vith16plus/model.safetensors}
DIT=${DIT:-E:/ofc-data/d3d_v3_int8/shape_transformers_512/model.safetensors}
DIT_CFG=${DIT_CFG:-E:/ofc-data/d3d_v3_int8/shape_transformers_512/config.json}
PY=${PY:-/d/Python312/python.exe}
BIN=${BIN:-./build/infervk.exe}

STEPS_IMG=${STEPS_IMG:-28}
STEPS_DIT=${STEPS_DIT:-15}
GUIDANCE=${GUIDANCE:-4.0}
SEED=${SEED:-7}
RES=${RES:-512}

mkdir -p "$OUT"
echo "== prompt: $PROMPT"
echo "== out:    $OUT"

# ---------------------------------------------------------------- 1. text -> image
echo "[1/6] text -> image"
"$BIN" image -m "$SDXL" "$PROMPT" \
    --size 512 --steps "$STEPS_IMG" --cfg 5.5 --sampler euler --spacing trailing \
    --seed "$SEED" --no-watermark --out "$OUT/01_image.png" \
    --param-mb 2900 --step-mb 900 --scratch-mb 700

# ---------------------------------------------------------------- 2. image -> density
# Two passes: the ViT and the triplane backbone together exceed the free RAM, so the ViT writes
# cond and exits, then the backbone reads it back with the ViT weights dropped.
echo "[2/6] image -> density grid (TripoSR, two passes)"
"$PY" tools/triposr_ref.py "$TRIPOSR_CKPT" "$OUT/01_image.png" "$OUT/02_triposr" \
    --res 128 --size "$RES" --matte --stop-after-vit
"$PY" tools/triposr_ref.py "$TRIPOSR_CKPT" "$OUT/01_image.png" "$OUT/02_triposr" \
    --res 128 --size "$RES" --matte --from-cond "$OUT/02_triposr_cond.f32"

# ---------------------------------------------------------------- 3. density -> coarse mesh
echo "[3/6] density -> coarse GLB"
"$BIN" 3d --sdf "$OUT/02_triposr_sdf.f32" --res 128 --iso 0 --out "$OUT/03_coarse.glb"

# ---------------------------------------------------------------- 4. image -> DINOv3 cond
echo "[4/6] image -> DINOv3 condition"
"$BIN" 3d --dino-weights "$DINO" --image "$OUT/01_image.png" --cond-out "$OUT/04_cond.f32"

# ---------------------------------------------------------------- 5. coarse -> refined
# The step arena has to cover one 512^3 forward and scales with the token count.  Rather than
# chasing an ever-larger arena (a busy subject like a fluffy cat yields 9500 tokens and needs
# >3.6 GB, which does not fit alongside the 1.4 GB resident weights), cap the coarse mesh at
# MAX_TOKENS.  6000 tokens -> ~3000 MB step arena, which fits comfortably.  --coarse-mesh reports
# the "scale < 1" it applied when it had to thin the voxelisation.
MAX_TOKENS=${MAX_TOKENS:-6000}
echo "[5/6] sparse DiT refine ($STEPS_DIT steps, max $MAX_TOKENS tokens)"
INFERVK_SPDIT_STEP_MB=${INFERVK_SPDIT_STEP_MB:-3000} \
INFERVK_SPDIT_SCRATCH_MB=${INFERVK_SPDIT_SCRATCH_MB:-1403} \
"$BIN" 3d --spdit --weights "$DIT" --config "$DIT_CFG" \
    --coarse-mesh "$OUT/03_coarse.glb" --max-tokens "$MAX_TOKENS" --cond "$OUT/04_cond.f32" \
    --steps "$STEPS_DIT" --guidance "$GUIDANCE" --res "$RES" --iso 0.1 \
    --out "$OUT/05_refined.glb"

# ---------------------------------------------------------------- 6. preview
echo "[6/6] preview"
"$PY" tools/render_mesh.py "$OUT/05_refined.glb" "$OUT/06_views.png" \
    --views 4 --size 320 --elev 8 --decimate 160
"$PY" tools/render_mesh.py "$OUT/03_coarse.glb" "$OUT/06_coarse_views.png" \
    --views 4 --size 320 --elev 8

echo "== done: $OUT/05_refined.glb"
