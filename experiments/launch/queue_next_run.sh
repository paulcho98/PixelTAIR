#!/bin/bash
# Starts the next training run in a tmux pane as soon as another run has finished properly.
#
#   queue_next_run.sh <running run> <next run> <cards> <tmux pane>
#   e.g. queue_next_run.sh bind_ocr_loss sentence 0,1,2,3 %122
#
# It waits until the running run's launcher and processes are gone, then starts the next run
# ONLY IF all of this holds: the running run wrote its final checkpoint, the given cards are
# empty, the next run has no output folder yet, and the pane is free. Then it types
# "bash train_here.sh <next run> <cards>" into the pane, as a person would. If a condition
# fails it starts nothing and says why. Ctrl-C in this window cancels the queue; it never
# touches the running training.
R=/work/pixeltair_runs
OUT_ROOT=${OUT_ROOT:-$R/train}
first=${1:?running run} next=${2:?next run} cards=${3:?cards} pane=${4:?tmux pane}
COMMAND=${COMMAND:-bash $R/train_here.sh $next $cards}   # COMMAND and OUT_ROOT can be replaced for a test
log=$OUT_ROOT/queue_${next}_after_${first}.log
say() { echo "$(date '+%F %T') $*" | tee -a "$log"; }
launcher() { pgrep -f "train_here.sh $first " > /dev/null; }
training() { pgrep -f "paths.output_dir=$OUT_ROOT/$first\$" > /dev/null; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$cards" | sort -n | tail -1 | tr -d ' '; }

tmux display-message -p -t "$pane" '#{pane_id}' > /dev/null 2>&1 || { echo "no tmux pane $pane"; exit 1; }
steps=$(grep -m1 'max_steps:' "$OUT_ROOT/$first/config.yaml" | tr -dc 0-9)
final=$(printf 'step-%04d' "${steps:?no max_steps in the config of $first}")
launcher || training || { echo "$first is not running: nothing to wait for"; exit 1; }
say "queued: when $first has finished ($final), type into pane $pane: $COMMAND"

while launcher || training; do sleep 20; done
say "$first: launcher and training processes are gone"

if [ ! -e "$OUT_ROOT/$first/state/$final/complete" ] || [ ! -s "$OUT_ROOT/$first/weights/ema-$final.safetensors" ]; then
  say "NOT STARTED: $first ended without its final checkpoint ($final). Look at $OUT_ROOT/$first.out"; exit 2
fi
if [ -e "$OUT_ROOT/$next" ]; then
  say "NOT STARTED: $OUT_ROOT/$next exists already"; exit 2
fi
for i in $(seq 1 30); do [ "$(used)" -lt 1000 ] && break; sleep 20; done
if [ "$(used)" -ge 1000 ]; then
  say "NOT STARTED: cards $cards are not empty after 10 minutes ($(used) MiB in use)"; exit 2
fi
if [ "$(tmux display-message -p -t "$pane" '#{pane_dead}')" != 0 ]; then
  say "NOT STARTED: tmux pane $pane is gone"; exit 2
fi
state=$(tmux display-message -p -t "$pane" '#{pane_current_command}')
case $state in bash|zsh|sh|fish) ;; *) say "NOT STARTED: pane $pane is busy with $state"; exit 2 ;; esac
[ "$(tmux display-message -p -t "$pane" '#{pane_in_mode}')" = 0 ] || tmux send-keys -t "$pane" -X cancel   # leave scroll mode
tmux send-keys -t "$pane" C-u                      # clear anything half-typed at the prompt
tmux send-keys -t "$pane" "$COMMAND" Enter
say "typed into pane $pane: $COMMAND"
for i in $(seq 1 30); do
  pgrep -f "paths.output_dir=$OUT_ROOT/$next\$" > /dev/null && { say "$next is running"; exit 0; }
  sleep 10
done
say "the command was typed, but no $next training process appeared within 5 minutes: look at the pane"
exit 3
