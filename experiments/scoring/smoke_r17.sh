#!/bin/bash
# GPU smokes from frozen_r17, GPUs 4,5 only: asl0 with a wrong checkpoint (has to be refused), asl0, a1l1.
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r17 || exit 1
mkdir -p $R/smoke_r17
smoke() {  # log name, cell, overrides
  local name=$1 cell=$2; shift 2
  CUDA_VISIBLE_DEVICES=4,5 $PY tests/pixeltair/gpu_training.py --cell $cell --output $R/smoke_r17/$name \
    --prompt-device cuda:1 data.batch_size=1 "$@" > $R/logs/smoke_r17_$name.log 2>&1
  echo "SMOKE_R17_EXIT $?" >> $R/logs/smoke_r17_$name.log
}
smoke asl0_wrong_init asl0 train.init_weights=$R/smoke_r16c/a1l1/weights/ema-step-0003.safetensors
smoke asl0 asl0
smoke a1l1 a1l1
