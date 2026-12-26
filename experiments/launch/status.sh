#!/bin/bash
# Read-only status of the pixeltair work: what trains, what is being scored, disk and cards.
#   bash /work/pixeltair_runs/status.sh
R=/work/pixeltair_runs; cd $R || exit 1
date '+%F %T'
echo "=== training runs (folders in train/)"
for d in train/*/; do
  run=$(basename $d)
  if pgrep -f "paths.output_dir=$R/train/$run\$" > /dev/null; then state="RUNNING: $(timeout 60 python3 watch_run.py $run --once 2>/dev/null | head -2 | tr '\n' ' ')"
  elif [ -e $d/state/step-5000/complete ]; then state="finished (upload: $(tail -1 $d/upload.log 2>/dev/null))"
  else state="STOPPED WITHOUT ITS FINAL CHECKPOINT"; fi
  echo "$run: $state | upload refused/failed: $(grep -ciE 'upload refused|upload failed' $d/upload.log 2>/dev/null) | errors: $(grep -ciE 'traceback|killed|out of memory' $d/train.log 2>/dev/null)"
done
echo "=== queue scripts alive: $(pgrep -fc 'queue_next_run.sh')"
echo "=== scoring: $(pgrep -af 'diagnosis/score_' | grep -v pgrep | cut -c1-100 | tr '\n' ';')"
for l in logs/score_after_no_text_runs.log logs/score_sentence_ocr_loss_all_sets.log; do
  [ -f $l ] && { echo "--- $l (last lines)"; grep -vE 'exists already, skipped|not there' $l | tail -4 | cut -c1-170; }
done
echo "=== text-score reports that exist"
for d in eval/*/ trained_scores/*/step-5000/eval/*/; do [ -f $d/effects.md ] && echo "  $d"; done | sed -E 's#trained_scores/([^/]+)/step-5000/eval/([^/]+)/#\1: \2#; s#eval/([^/]+)/#released weights: \1#' | sort | awk -F': ' '{a[$1]=a[$1]" "$2} END {for (k in a) print "  "k":"a[k]}' | sort
echo "=== cards"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' '; echo
echo "=== disk"; df -h /mnt/nvme1n1 / | tail -2; uptime
