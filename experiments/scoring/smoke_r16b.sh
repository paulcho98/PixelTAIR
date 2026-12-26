#!/bin/bash
# GPU smokes from frozen_r16b (reload check with float32), GPUs 4,5 only, after reload_share_steps.
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r16b || exit 1
while ! grep -q STEPS_DONE $R/logs/reload_share_steps.log 2>/dev/null; do sleep 3; done
mkdir -p $R/smoke_r16b
for run in "asl0 3" "a1l1 3" "a1l1 10"; do
  set -- $run
  name=$1; [ $2 = 10 ] && name=$1_10steps
  ( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,5 | tr '\n' ' ')"; sleep 1; done ) > $R/logs/smoke_r16b_${name}_memory.log &
  SAMPLER=$!
  CUDA_VISIBLE_DEVICES=4,5 $PY tests/pixeltair/gpu_training.py --cell $1 --output $R/smoke_r16b/$name \
    --prompt-device cuda:1 --steps $2 data.batch_size=1 > $R/logs/smoke_r16b_$name.log 2>&1
  echo "SMOKE_R16B_EXIT $?" >> $R/logs/smoke_r16b_$name.log
  kill $SAMPLER
done
