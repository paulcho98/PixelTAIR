#!/bin/bash
# The owner's launch of the bind run with OCR loss, W&B offline, 16 validation images at every step, a checkpoint every
# 2 steps. Stopped with Ctrl-C after the validation of step 3, then resumed from step 2 to step 4. Cards 4-7.
R=/work/pixeltair_runs
export PATH=/envs/scalesr/bin:$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor CUDA_VISIBLE_DEVICES=4,5,6,7
export NETRC=/dev/null; unset WANDB_API_KEY
cd $R/frozen_r20 || exit 1; O=$R/smoke_r20/bind_ocr_loss_short; mkdir -p $R/smoke_r20
( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,5,6,7 | tr '\n' ' ') uploads: $(pgrep -f "upload.py $O" | wc -l)"; sleep 1; done ) > $R/logs/smoke_r20_launch_memory.log &
S=$!
command=(accelerate launch --multi_gpu --num_machines 1 --num_processes 2 --main_process_port 29541 --mixed_precision bf16
  train.py --config configs/pixeltair/a1l1.yaml "text.prompt_device=[cuda:2,cuda:3]" logging.offline=true
  data.batch_size=1 train.gradient_accumulation_steps=8 train.save_every=2 train.max_steps=4
  logging.wandb=true logging.entity=wandb-entity logging.project=PixelTAIR logging.name=bind_ocr_loss
  validation.every=1 validation.images=16 paths.output_dir=$O)
setsid "${command[@]}" > $R/logs/smoke_r20_launch.log 2>&1 &
L=$!
until grep -q '"step": 3, "validation' $O/metrics.jsonl 2>/dev/null || ! kill -0 $L; do sleep 0.2; done
kill -INT -- -$L; echo "stopped at $(date +%T)" >> $R/logs/smoke_r20_launch.log
wait $L; echo "LAUNCH_R20_EXIT $? at $(date +%T)" >> $R/logs/smoke_r20_launch.log
"${command[@]}" --resume > $R/logs/smoke_r20_launch_resumed.log 2>&1
echo "LAUNCH_R20_EXIT $? at $(date +%T)" >> $R/logs/smoke_r20_launch_resumed.log
kill $S
