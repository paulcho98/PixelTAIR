#!/bin/bash
# Seconds per optimizer step of one training cell on this machine: time_training.sh <cell> <gpu,gpu> <steps> <tag> [overrides...]
# Runs the reviewed smoke launcher from frozen_r10 (single process, understanding branch on the second
# GPU) and records when each "step=" line appears in train.log and the peak memory of the two GPUs.
R=/work/pixeltair_runs
PY=/envs/scalesr/bin/python
cell=$1 gpus=$2 steps=$3 tag=$4; shift 4
out=$R/tmp/timing_$tag
log=$R/logs/timing_$tag.log
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r10 || exit 1
CUDA_VISIBLE_DEVICES=$gpus $PY tests/pixeltair/gpu_training.py --cell $cell --output $out --prompt-device cuda:1 \
  --steps $steps "$@" > $log 2>&1 &
pid=$!
seen=0; : > $R/logs/timing_$tag.steps; peak0=0; peak1=0
g0=${gpus%,*}; g1=${gpus#*,}
while kill -0 $pid 2>/dev/null; do
  n=$(grep -a -c '^step=' $out/train.log 2>/dev/null); n=${n:-0}
  while [ "$seen" -lt "$n" ]; do seen=$((seen+1)); echo "$seen $(date +%s.%N)" >> $R/logs/timing_$tag.steps; done
  m0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g0 | tr -d ' '); [ "$m0" -gt "$peak0" ] && peak0=$m0
  m1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g1 | tr -d ' '); [ "$m1" -gt "$peak1" ] && peak1=$m1
  [ "$seen" -ge "$steps" ] && [ -z "$done_at" ] && done_at=1 && echo "peak_MiB generator_gpu=$peak0 prompt_gpu=$peak1" >> $R/logs/timing_$tag.steps
  sleep 0.5
done
wait $pid; echo "exit $? peak_MiB_overall generator_gpu=$peak0 prompt_gpu=$peak1" >> $R/logs/timing_$tag.steps
