#!/bin/bash
# Scores the averaged weights of a training run on one test set: the oracle script restores the images,
# the evaluation harness scores them, exactly as for the released weights (pipeline_driver.sh), only with
# --weights and --weights-sha256. Conditions: no text, bind, bind with shuffled strings (the control);
# for a run trained with the sentence, set the conditions to no text and sentence: CELLS="C0 C1" score_trained.sh ...
# Runs from frozen_r20 (the code the runs train from; oracle and evaluation code as in frozen_r10).
#   score_trained.sh <run> <step> <realtext|satext_lv2|satext_lv1|satext_lv3> <gpu> [smoke]     smoke: the first 8 images only
R=/work/pixeltair_runs; F=$R/frozen_r20
PY=/envs/scalesr/bin/python; BGPY=/envs/conda/mvr/bin/python
run=${1:?run} step=${2:?step} name=${3:?test set} gpu=${4:?gpu} smoke=${5:-}
CELLS=${CELLS:-"C0 C4 C5"}
W=$R/train/$run/weights/ema-step-$(printf %04d $step).safetensors
[ -s "$W" ] || { echo "no weights: $W"; exit 1; }
case $name in
  realtext)   manifest=$R/manifests/realtext.jsonl;        dataset="--dataset realtext" ;;
  satext_lv2) manifest=$R/manifests/satext_test_lv2.jsonl; dataset="--dataset satext --level 2" ;;
  satext_lv1) manifest=$R/manifests/satext_test_lv1.jsonl; dataset="--dataset satext --level 1" ;;
  satext_lv3) manifest=$R/manifests/satext_test_lv3.jsonl; dataset="--dataset satext --level 3" ;;
  *) echo "unknown test set: $name"; exit 1 ;;
esac
tag=${run}_step${step}_${name}${smoke:+_smoke}
out=$R/trained_scores/$run/step-$step${smoke:+_smoke}
mkdir -p $out/oracle $out/eval
if [ -n "$smoke" ]; then head -n 8 $manifest > $out/$name.small.jsonl; manifest=$out/$name.small.jsonl; fi
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
cd $F || exit 1
sha=$(sha256sum $W | cut -c1-64)
echo "$(date '+%T') $tag: restoring on card $gpu, weights $sha"
CUDA_VISIBLE_DEVICES=$gpu $PY scripts/oracle_text.py --manifest $manifest --output $out/oracle/$name \
  --cells $CELLS --weights $W --device cuda:0 > $R/logs/oracle_trained_$tag.log 2>&1 || { echo "ORACLE_FAILED $tag"; tail -5 $R/logs/oracle_trained_$tag.log; exit 1; }
echo "$(date '+%T') $tag: scoring"
$PY scripts/eval/run_eval.py $dataset --manifest $manifest --predictions $out/oracle/$name --cells $CELLS --gpu $gpu \
  --out $out/eval/$name --main-python $PY --background-python $BGPY \
  --checkpoint /work/ScaleSR/weights/parseq-bb5792a6.pt --weights-sha256 $sha ${smoke:+--smoke} \
  > $R/logs/eval_trained_$tag.log 2>&1 || { echo "EVAL_FAILED $tag"; tail -8 $R/logs/eval_trained_$tag.log; exit 1; }
echo "$(date '+%T') SCORING_DONE $tag: $out/eval/$name/effects.md"
