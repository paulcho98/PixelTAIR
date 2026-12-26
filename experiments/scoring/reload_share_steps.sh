#!/bin/bash
# After reload_share.py: 30 steps of a1l0 (GPUs 4,5), then the share at 10 and 30 steps, trained and EMA weights.
R=/work/pixeltair_runs; PY=/envs/scalesr/bin/python
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor CUDA_VISIBLE_DEVICES=4,5
cd $R/frozen_r16
while pgrep -f "diagnosis/reload_share.py" > /dev/null; do sleep 3; done
$PY tests/pixeltair/gpu_training.py --cell a1l0 --output $R/smoke_r16/a1l0_30steps --prompt-device cuda:1 --steps 30 data.batch_size=1 > $R/logs/a1l0_30steps.log 2>&1
$PY $R/diagnosis/reload_share_steps.py $PWD $R/diagnosis/reload_share_steps.pt $R/smoke_r16/a1l0_30steps $R/tmp/timing_a1l0_b1 > $R/logs/reload_share_steps.log 2>&1
echo STEPS_DONE >> $R/logs/reload_share_steps.log
