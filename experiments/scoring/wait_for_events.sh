#!/bin/bash
# Read-only waiter for a Claude session (run it in the background). wait_for_events.sh main_sets | chain_end | run_end [deadline]
#   main_sets: the testing chain has finished Real-Text and SA-Text level 2 for the two no-text runs
#   chain_end: the testing chain has ended
#   run_end:   the sentence run with the OCR loss has finished (or stopped early, or looks stuck)
# Every mode also exits when the disk gets low. Starts and stops nothing.
R=/work/pixeltair_runs; mode=${1:?mode}
L=$R/logs/score_after_no_text_runs.log; run=sentence_ocr_loss
deadline=$(date -d "${2:-2026-12-27 11:30}" +%s)
chain_alive() { pgrep -f 'score_after_no_text_runs.sh' > /dev/null; }
run_alive() { pgrep -f "paths.output_dir=$R/train/$run\$" > /dev/null || pgrep -f "train_here.sh $run " > /dev/null; }
while true; do
  free=$(df --output=avail -BG /mnt/nvme1n1 | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 30 ]; then echo "TONIGHT_EVENT: DISK LOW, $free GB free on /mnt/nvme1n1"; break; fi
  case $mode in
    main_sets|chain_end)
      if grep -qE '^CHAIN_END exit=' "$L"; then echo "TONIGHT_EVENT: the testing chain has ended"; break; fi
      if grep -qE 'FAILED' "$L"; then echo "TONIGHT_EVENT: a testing step failed"; break; fi
      if [ $mode = main_sets ] && grep -q 'IQA_SCORING_DONE satext_lv2' "$L"; then echo "TONIGHT_EVENT: the two main test sets are done for the no-text runs"; break; fi
      if ! chain_alive; then sleep 5; grep -qE '^CHAIN_END exit=' "$L" || { echo "TONIGHT_EVENT: the testing chain is gone without an end line"; break; }; fi ;;
    run_end)
      if ! run_alive; then
        sleep 30
        if ! run_alive; then
          if [ -e $R/train/$run/state/step-5000/complete ]; then echo "TONIGHT_EVENT: the sentence run with the OCR loss has finished"; else echo "TONIGHT_EVENT: the sentence run with the OCR loss has stopped WITHOUT its final checkpoint"; fi
          break
        fi
      else
        age=$(( $(date +%s) - $(stat -c %Y $R/train/$run/train.log) ))
        if [ "$age" -gt 2700 ]; then echo "TONIGHT_EVENT: the run is alive but its log has been silent for $((age / 60)) minutes"; break; fi
      fi ;;
  esac
  if [ "$(date +%s)" -gt "$deadline" ]; then echo "TONIGHT_EVENT: deadline reached in mode $mode"; break; fi
  sleep 30
done
date '+%F %T'; grep -vE 'exists already, skipped|not there' "$L" | tail -6 | cut -c1-200
echo "run: $(grep -E '^step=' $R/train/$run/train.log | tail -1 | cut -c1-12)  disk: $(df -h /mnt/nvme1n1 | tail -1 | awk '{print $4}') free"
