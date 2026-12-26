#!/bin/bash
# Acceptance script on the final round-12 tree (frozen_r12b), GPUs 6,7, with --device given without an
# index (G2A-R11-04).
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r12b || exit 1
CUDA_VISIBLE_DEVICES=6,7 $PY tests/pixeltair/gpu_conditioning.py --device cuda --prompt-device cuda:1 \
  --manifest $R/manifests/satext_test_lv2.jsonl > $R/logs/gpu_conditioning_r12b_bare.log 2>&1
echo "ACCEPTANCE_R12_EXIT $?" >> $R/logs/gpu_conditioning_r12b_bare.log
