#!/bin/bash
# One 5,000-step training run on this machine, in the foreground: run it in a tmux window.
#
#   train_here.sh <run> <cards> [--resume]
#   train_here.sh <run> upload        send to W&B what it is missing of that run (see below)
#
#   run    no_text            no text input, no OCR loss          two cards, e.g. 4,5
#          no_text_ocr_loss   no text input, OCR loss on          two cards
#          bind               each word with its box as input     four cards, e.g. 0,1,2,3
#          bind_ocr_loss      the same, plus the OCR loss         four cards
#          sentence           all words in one prompt sentence    four cards
#          sentence_ocr_loss  the same, plus the OCR loss         four cards
#   cards  no-text runs: the two cards that train.
#          text runs: the two cards that train, then the two that hold the understanding weights
#          (three cards also work: the third then holds both copies of the understanding weights).
#   --resume  continue a stopped run of the same name (same command, cards may differ)
#
# Two processes, one image per micro-batch, 16 images per optimizer step, a checkpoint every 1,000
# steps, validation every 250 steps, logged to W&B (entity wandb-entity, project PixelTAIR, run name =
# the run). Output: train/<run>/ (train.log, metrics.jsonl, validation/, weights/, state/) and
# train/<run>.out (everything printed).
#
# W&B: the training only writes train/<run>/metrics.jsonl and pictures; a second process that it
# starts uploads them (what it does: train/<run>/upload.log). Training never waits for W&B. If W&B
# is missing something after an outage, a crash or a stop, "train_here.sh <run> upload" sends the
# rest with the right key; it can be repeated and sends nothing twice.
#
# The code copy a run starts from is noted in train/<run>.tree; a resume and an upload use that one,
# because a run can only be continued with exactly the code it was started with.
#
# For checks only: PRINT_ONLY=1 shows the command and does nothing; OFFLINE=1 keeps W&B offline;
# OUT_ROOT=<folder> writes somewhere else than train/; TREE=<folder> uses another code copy.
set -euo pipefail
R=/work/pixeltair_runs
TREE_DEFAULT=$R/train_tree_r20
OUT_ROOT=${OUT_ROOT:-$R/train}
KEY_FILE=/secrets/wandb_key
name=${1:?run name} cards=${2:?cards} resume=${3:-}
case $name in  # run name -> config file of the reviewed tree, is it a text run, port for the two processes
  no_text)          config=a0l0; text=0; port=29510 ;;
  no_text_ocr_loss) config=a0l1; text=0; port=29520 ;;
  bind)             config=a1l0; text=1; port=29530 ;;
  bind_ocr_loss)    config=a1l1; text=1; port=29540 ;;
  sentence)         config=asl0; text=1; port=29550 ;;
  # added on 26 Dec: train_tree_r20 plus the one config file asl1.yaml (train_tree_r20 itself is never edited)
  sentence_ocr_loss) config=asl1; text=1; port=29560; TREE_DEFAULT=$R/train_tree_r20_sentence_ocr_loss ;;
  *) echo "unknown run: $name (no_text, no_text_ocr_loss, bind, bind_ocr_loss, sentence, sentence_ocr_loss)"; exit 1 ;;
esac
kept=$OUT_ROOT/$name.tree   # the code copy this run was started from
if [ -z "${TREE:-}" ]; then
  if [ -s "$kept" ] && [ -d "$OUT_ROOT/$name" ]; then TREE=$(cat "$kept"); else TREE=$TREE_DEFAULT; fi
fi
if [ "$cards" = upload ]; then
  [ -z "$resume" ] || { echo "upload takes no further argument"; exit 1; }
  [ -d "$TREE" ] || { echo "the code copy $TREE does not exist"; exit 1; }
  [ -s "$KEY_FILE" ] || { echo "no W&B key in $KEY_FILE"; exit 1; }
  [ -s "$OUT_ROOT/$name/wandb_run.json" ] || { echo "$OUT_ROOT/$name has no W&B run"; exit 1; }
  if [ -n "${PRINT_ONLY:-}" ]; then echo "cd $TREE && python scalesr/upload.py $OUT_ROOT/$name"; exit 0; fi
  export PATH=/envs/scalesr/bin:$PATH PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
  export WANDB_API_KEY="$(tr -d '\n\r ' < $KEY_FILE)"   # the user's own key; overrides the machine's
  cd $TREE
  exec python scalesr/upload.py ${OFFLINE:+--offline} $OUT_ROOT/$name
fi
count=$(echo "$cards" | tr ',' '\n' | grep -c .)
extra=()
if [ "$text" = 1 ]; then
  case $count in
    4) extra=("text.prompt_device=[cuda:2,cuda:3]") ;;
    3) extra=("text.prompt_device=[cuda:2,cuda:2]") ;;
    *) echo "$name is a text run: give four cards (train,train,understanding,understanding) or three, got: $cards"; exit 1 ;;
  esac
else
  [ "$count" -eq 2 ] || { echo "$name needs two cards, got: $cards"; exit 1; }
fi
[ -z "$resume" ] || [ "$resume" = "--resume" ] || { echo "the third argument can only be --resume"; exit 1; }
[ -d "$TREE" ] || { echo "the code copy $TREE does not exist"; exit 1; }
[ -s "$KEY_FILE" ] || { echo "no W&B key in $KEY_FILE"; exit 1; }
export PATH=/envs/scalesr/bin:$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor
export WANDB_API_KEY="$(tr -d '\n\r ' < $KEY_FILE)"   # the user's own key; overrides the machine's
[ -z "${OFFLINE:-}" ] || extra+=("logging.offline=true")
command=(accelerate launch --multi_gpu --num_machines 1 --num_processes 2 --main_process_port $port
  --mixed_precision bf16 train.py --config configs/pixeltair/$config.yaml $resume "${extra[@]}"
  data.batch_size=1 train.gradient_accumulation_steps=8 train.save_every=1000
  logging.wandb=true logging.entity=wandb-entity logging.project=PixelTAIR logging.name=$name
  validation.every=250 paths.output_dir=$OUT_ROOT/$name)
if [ -n "${PRINT_ONLY:-}" ]; then echo "cd $TREE && CUDA_VISIBLE_DEVICES=$cards ${command[*]}"; exit 0; fi
mkdir -p $OUT_ROOT
[ -n "$resume" ] || [ -d "$OUT_ROOT/$name" ] || echo "$TREE" > "$kept"   # noted once, when the run is new
cd $TREE
echo "$(date '+%F %T') $name on cards $cards $resume, code $TREE" | tee -a $OUT_ROOT/$name.out
CUDA_VISIBLE_DEVICES=$cards "${command[@]}" 2>&1 | tee -a $OUT_ROOT/$name.out
