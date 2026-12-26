#!/bin/bash
# GPU smoke of the training cell asl0 on the frozen round-16 tree, GPUs 4,5 only; environment of pipeline_driver.sh.
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r16 || exit 1
mkdir -p $R/smoke_r16
( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,5 | tr '\n' ' ')"; sleep 1; done ) > $R/logs/smoke_r16_asl0_memory.log &
SAMPLER=$!
CUDA_VISIBLE_DEVICES=4,5 $PY tests/pixeltair/gpu_training.py --cell asl0 --output $R/smoke_r16/asl0 \
  --prompt-device cuda:1 data.batch_size=1 > $R/logs/smoke_r16_asl0.log 2>&1
echo "SMOKE_R16_EXIT $?" >> $R/logs/smoke_r16_asl0.log
kill $SAMPLER
