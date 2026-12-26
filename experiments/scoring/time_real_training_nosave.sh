#!/bin/bash
# As time_real_training.sh, but stops the run itself after <steps> optimizer steps, before any
# checkpoint is written (train.max_steps is set far away), so nothing but a small log folder is left.
#   time_real_training_nosave.sh <tag> <gpus> <processes> <steps> <config> [overrides...]
R=/work/pixeltair_runs
BIN=/envs/scalesr/bin
tag=$1 gpus=$2 procs=$3 stop=$4 config=$5; shift 5
out=$R/tmp/realtiming_$tag
steps=$R/logs/realtiming_$tag.steps
export PATH=$BIN:$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r10 || exit 1
multi=""; [ "$procs" -gt 1 ] && multi="--multi_gpu"
port=$((29600 + RANDOM % 300))
CUDA_VISIBLE_DEVICES=$gpus accelerate launch --main_process_port $port --num_processes $procs $multi --mixed_precision bf16 \
  train.py --config $config paths.output_dir=$out train.max_steps=100000 train.save_every=100000 "$@" > $R/logs/realtiming_$tag.log 2>&1 &
pid=$!
seen=0; : > $steps; declare -A peak
while kill -0 $pid 2>/dev/null; do
  n=$(grep -a -c 'step=' $out/train.log 2>/dev/null); n=${n:-0}
  while [ "$seen" -lt "$n" ]; do seen=$((seen+1)); echo "$seen $(date +%s.%N)" >> $steps; done
  for g in ${gpus//,/ }; do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g | tr -d ' ')
    [ "$m" -gt "${peak[$g]:-0}" ] && peak[$g]=$m
  done
  if [ "$seen" -ge "$stop" ]; then pkill -TERM -P $pid; kill -TERM $pid 2>/dev/null; break; fi
  sleep 0.5
done
wait $pid 2>/dev/null
line="stopped_after $seen peak_MiB"; for g in ${gpus//,/ }; do line="$line gpu$g=${peak[$g]:-0}"; done
echo "$line" >> $steps
