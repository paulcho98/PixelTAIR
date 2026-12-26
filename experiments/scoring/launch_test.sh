#!/bin/bash
# Runs a training command exactly as given, in the training tree, and stops it after <steps> optimizer
# steps (long before the first checkpoint): launch_test.sh <tag> <steps> <gpus> <command after CUDA_VISIBLE_DEVICES=...>
R=/work/pixeltair_runs
tag=$1 stop=$2 gpus=$3; shift 3
out=$R/tmp/launchtest_$tag
export PATH=/envs/scalesr/bin:$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $R/train_tree_r16c || exit 1
CUDA_VISIBLE_DEVICES=$gpus "$@" paths.output_dir=$out > $R/logs/launchtest_$tag.log 2>&1 &
pid=$!
seen=0; : > $R/logs/launchtest_$tag.steps
while kill -0 $pid 2>/dev/null; do
  n=$(grep -a -c 'step=' $out/train.log 2>/dev/null); n=${n:-0}
  while [ "$seen" -lt "$n" ]; do seen=$((seen+1)); echo "$seen $(date +%s.%N)" >> $R/logs/launchtest_$tag.steps; done
  if [ "$seen" -ge "$stop" ]; then pkill -TERM -P $pid; kill -TERM $pid 2>/dev/null; break; fi
  sleep 0.5
done
wait $pid 2>/dev/null
echo "stopped_after $seen" >> $R/logs/launchtest_$tag.steps
