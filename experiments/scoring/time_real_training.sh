#!/bin/bash
# Seconds per optimizer step of the REAL trainer (train.py, no test instrumentation) on this machine:
#   time_real_training.sh <tag> <gpus: 6,7> <processes> <config> [overrides...]
# With one process and a text config, pass text.prompt_device=cuda:1 and two GPUs. Records when each
# "step=" line appears in train.log and the peak memory of every listed GPU.
R=/work/pixeltair_runs
BIN=/envs/scalesr/bin
tag=$1 gpus=$2 procs=$3 config=$4; shift 4
out=$R/tmp/realtiming_$tag
steps=$R/logs/realtiming_$tag.steps
export PATH=$BIN:$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/frozen_r10 || exit 1
multi=""; [ "$procs" -gt 1 ] && multi="--multi_gpu"
port=$((29600 + RANDOM % 300))
CUDA_VISIBLE_DEVICES=$gpus accelerate launch --main_process_port $port --num_processes $procs $multi --mixed_precision bf16 \
  train.py --config $config paths.output_dir=$out "$@" > $R/logs/realtiming_$tag.log 2>&1 &
pid=$!
seen=0; : > $steps; declare -A peak
while kill -0 $pid 2>/dev/null; do
  n=$(grep -a -c 'step=' $out/train.log 2>/dev/null); n=${n:-0}
  while [ "$seen" -lt "$n" ]; do seen=$((seen+1)); echo "$seen $(date +%s.%N)" >> $steps; done
  for g in ${gpus//,/ }; do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g | tr -d ' ')
    [ "$m" -gt "${peak[$g]:-0}" ] && peak[$g]=$m
  done
  sleep 0.5
done
wait $pid; rc=$?
line="exit $rc peak_MiB"; for g in ${gpus//,/ }; do line="$line gpu$g=${peak[$g]:-0}"; done
echo "$line" >> $steps
