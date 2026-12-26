#!/bin/bash
# The owner's launch of the bind run with OCR loss, short and with W&B offline: 3 steps, then resumed to 4. Cards 0-3.
R=/work/pixeltair_runs; T=$R/${1:-frozen_r19}
export PATH=/envs/scalesr/bin:$PATH PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$R/tmp HF_HOME=$R/cache/hf TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor CUDA_VISIBLE_DEVICES=0,1,2,3
export NETRC=/dev/null; unset WANDB_API_KEY
cd $T || exit 1; O=$R/smoke_r19/bind_ocr_loss_short; mkdir -p $R/smoke_r19
( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3 | tr '\n' ' ') uploads: $(pgrep -f "upload.py $O" | wc -l)"; sleep 1; done ) > $R/logs/smoke_r19_launch_memory.log &
S=$!
run() {
  accelerate launch --multi_gpu --num_machines 1 --num_processes 2 --main_process_port 29540 --mixed_precision bf16 \
    train.py --config configs/pixeltair/a1l1.yaml "$@" "text.prompt_device=[cuda:2,cuda:3]" logging.offline=true \
    data.batch_size=1 train.gradient_accumulation_steps=8 train.save_every=1000 \
    logging.wandb=true logging.entity=wandb-entity logging.project=PixelTAIR logging.name=bind_ocr_loss \
    validation.every=2 paths.output_dir=$O
  echo "LAUNCH_R19_EXIT $? at $(date +%T)"
}
run train.max_steps=3 > $R/logs/smoke_r19_launch.log 2>&1
run --resume train.max_steps=4 > $R/logs/smoke_r19_launch_resumed.log 2>&1
kill $S
