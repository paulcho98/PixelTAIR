#!/bin/bash
# Acceptance script after fix round 12 (G2A-R12-01..03) on the frozen round-13 tree, GPUs 6,7.
# Run 1: documented device order. Run 2: generator on the GPU that is not current at start (G2A-R10-02).
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r13b || exit 1
CUDA_VISIBLE_DEVICES=6,7 $PY tests/pixeltair/gpu_conditioning.py --device cuda:0 --prompt-device cuda:1 \
  --manifest $R/manifests/satext_test_lv2.jsonl > $R/logs/gpu_conditioning_r13.log 2>&1
echo "ACCEPTANCE_R13_EXIT $?" >> $R/logs/gpu_conditioning_r13.log
CUDA_VISIBLE_DEVICES=6,7 $PY tests/pixeltair/gpu_conditioning.py --device cuda:1 --prompt-device cuda:0 \
  --manifest $R/manifests/satext_test_lv2.jsonl > $R/logs/gpu_conditioning_r13_reversed.log 2>&1
echo "ACCEPTANCE_R13_EXIT $?" >> $R/logs/gpu_conditioning_r13_reversed.log
