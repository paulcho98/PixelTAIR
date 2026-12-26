#!/bin/bash
# Detached driver for the training-free oracle (Option B, approved by the user 2026-12-24).
# Independent of any Claude session: it reads and writes files only.
#   1. acceptance (tests/pixeltair/gpu_conditioning.py on the frozen round-10 tree): wait for the
#      run started from the session; if that run died without finishing, run it again.
#      If any check FAILED: stop here. The oracle is NOT started.
#   2. oracle: Real-Text on GPU 0 and SA-Text-test Lv2 on GPU 1, nine cells each, in parallel.
#   3. evaluation harness for each dataset on the same GPU, after its oracle run.
#   4. training smokes: rerun (GPUs 4,5) any cell that has no "ok" in its log once no smoke is running.
# Status lines go to PIPELINE_STATUS.txt; every step has its own log under logs/.
R=/work/pixeltair_runs
F=$R/frozen_r10
PY=/envs/scalesr/bin/python
BGPY=/envs/conda/mvr/bin/python
CELLS="C0 C1 C2 C3 C4 C5 C6 C7 C4u"
STATUS=$R/PIPELINE_STATUS.txt
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $F || exit 1
say() { echo "$(date '+%F %T') $*" >> $STATUS; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_idle() {  # wait until every listed GPU has < 1000 MiB in use (other people share the machine)
  while :; do
    busy=0; for g in "$@"; do [ "$(gpu_used $g)" -ge 1000 ] && busy=1; done
    [ $busy -eq 0 ] && return 0
    sleep 60
  done
}
running() { pgrep -f "$1" > /dev/null; }
accepted() {  # 0 = passed, 1 = failed, 2 = incomplete
  local log=$1
  [ -f "$log" ] || return 2
  grep -a -q -E '^FAILED|failed:' "$log" && return 1
  grep -a -q -E '^ok +float32: busy_prompts' "$log" && return 0
  return 2
}

say "driver started (pid $$)"

# ---- 1. acceptance ---------------------------------------------------------------------------
LOG=$R/logs/gpu_conditioning_r10.log
while running "tests/pixeltair/gpu_conditioning.py"; do sleep 30; done
accepted $LOG; state=$?
if [ $state -eq 2 ]; then
  say "acceptance run from the session did not finish; running it again on GPUs 6,7"
  LOG=$R/logs/gpu_conditioning_r10_rerun.log
  wait_idle 6 7
  CUDA_VISIBLE_DEVICES=6,7 $PY tests/pixeltair/gpu_conditioning.py --device cuda:0 --prompt-device cuda:1 \
    --manifest $R/manifests/satext_test_lv2.jsonl > $LOG 2>&1
  accepted $LOG; state=$?
fi
if [ $state -ne 0 ]; then
  say "ACCEPTANCE NOT PASSED (state $state; 1 = a check failed, 2 = incomplete). Oracle NOT started. See $LOG"
  touch $R/ACCEPTANCE_FAILED
  exit 2
fi
say "acceptance passed: $LOG"
touch $R/ACCEPTANCE_PASSED

# ---- 4 (in background). training smokes that are missing --------------------------------------
(
  while running "tests/pixeltair/gpu_training.py"; do sleep 60; done
  sleep 180
  while running "tests/pixeltair/gpu_training.py"; do sleep 60; done
  for cell in a0l0 a1l0 a0l1 a1l1 a1position hfaid; do
    grep -a -q -E "^ok +$cell" $R/logs/smoke_r10_$cell.log 2>/dev/null && continue
    grep -a -q -E "^ok +$cell" $R/logs/smoke_r10b_$cell.log 2>/dev/null && continue
    wait_idle 4 5
    rm -rf $R/smoke_r10b/$cell; mkdir -p $R/smoke_r10b
    say "smoke $cell: rerunning (no ok in its log)"
    CUDA_VISIBLE_DEVICES=4,5 $PY tests/pixeltair/gpu_training.py --cell $cell --output $R/smoke_r10b/$cell \
      --prompt-device cuda:1 data.batch_size=1 > $R/logs/smoke_r10b_$cell.log 2>&1
    say "smoke $cell: exit $? ($(grep -a -c -E "^ok +$cell" $R/logs/smoke_r10b_$cell.log) ok lines)"
  done
  say "smokes: checked all six cells"
  touch $R/SMOKES_CHECKED
) &

# ---- 2 + 3. oracle and evaluation, one dataset per GPU ----------------------------------------
one_dataset() {  # name gpu manifest dataset-args...
  local name=$1 gpu=$2 manifest=$3; shift 3
  local out=$R/oracle/$name ev=$R/eval/$name
  if [ ! -f $out/COMPLETE ]; then
    [ -e $out ] && mv $out $R/oracle/${name}_incomplete_$(date +%H%M%S)
    wait_idle $gpu
    say "oracle $name: start on GPU $gpu"
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/oracle_text.py --manifest $manifest --output $out \
      --cells $CELLS --device cuda:0 > $R/logs/oracle_$name.log 2>&1
    say "oracle $name: exit $?"
  fi
  if [ ! -f $out/COMPLETE ]; then say "oracle $name: NOT complete, evaluation skipped. See logs/oracle_$name.log"; return 1; fi
  [ -e $ev ] && mv $ev $R/eval/${name}_old_$(date +%H%M%S)
  wait_idle $gpu
  say "eval $name: start on GPU $gpu"
  $PY scripts/eval/run_eval.py "$@" --manifest $manifest --predictions $out --cells $CELLS --gpu $gpu \
    --out $ev --main-python $PY --background-python $BGPY \
    --checkpoint /work/ScaleSR/weights/parseq-bb5792a6.pt > $R/logs/eval_$name.log 2>&1
  say "eval $name: exit $? (report: $ev/effects.md if it exists)"
}
mkdir -p $R/oracle $R/eval
one_dataset realtext 0 $R/manifests/realtext.jsonl --dataset realtext &
one_dataset satext_lv2 1 $R/manifests/satext_test_lv2.jsonl --dataset satext --level 2 &
wait
say "driver finished"
touch $R/PIPELINE_DONE
